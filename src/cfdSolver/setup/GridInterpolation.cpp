/**
 * @file GridInterpolation.cpp
 * @ingroup cfd_solver
 * @brief Implementation of grid_interpolation.
 */

#include "GridInterpolation.h"

#include <cmath>
#include <stdexcept>
#include <vector>

#include "GhostLayers.h"
#include "../config/PlainText.h"

namespace grid_interpolation {

namespace {

/// @return Whether `quantity` is staggered along `axis`, which puts its values at the cell corners there.
bool isStaggeredAlong(Quantity quantity, size_t axis) {
    return (quantity == Quantity::VelocityX && axis == 0) || (quantity == Quantity::VelocityY && axis == 1) ||
           (quantity == Quantity::VelocityZ && axis == 2);
}

/**
 * @brief For every new cell along one axis, the old cell that holds it and the positions that bound that cell.
 *
 * Indices are the original's: the first cell of a padded array is 0.
 */
struct AxisPlan {
    std::vector<size_t> low;        ///< Offset within the old array of the lower corner of the old cell that holds each new cell.
    std::vector<double> towardsLow; ///< For each new cell, the distance from the old cell's upper bound to the new position: the original's xx1 - xx.
    std::vector<double> fromLow;    ///< The distance from the old cell's lower bound to the new position: xx - xx0.
    std::vector<double> width;      ///< The old cell's width: xx1 - xx0.

    /**
     * @brief Adds the plan of one new cell.
     * @param oldLow Offset within the old array of the lower corner of the old cell that holds the new cell.
     * @param lowerBound Position of the lower end of that old cell.
     * @param upperBound Position of its upper end.
     * @param position The position of the new cell.
     */
    void add(size_t oldLow, double lowerBound, double upperBound, double position) {
        low.push_back(oldLow);
        towardsLow.push_back(upperBound - position);
        fromLow.push_back(position - lowerBound);
        width.push_back(upperBound - lowerBound);
    }
};

/**
 * @brief The original's search for the old cell that holds a position.
 *
 * It starts at `searchFrom` and steps up while the position lies beyond the cell's upper end. The
 * original's loop, `Do While((x-p(ii))*(x-p(ii+1)) > 0)`, steps up whenever the position lies
 * outside the cell, which includes a position below the cell's lower end; the grid lines increase,
 * so for a position at or above the starting cell the two loops stop at the same cell. A position
 * below the starting cell is given that cell, and one beyond the last cell the search may reach is
 * given the last, so the blend there extrapolates; the original's loop would run past the end of its arrays.
 * @param oldPositions Positions of the old array's points, indexed as the original indexes them.
 * @param x The position.
 * @param searchFrom The index the search starts at.
 * @param lastLow The highest index a cell may start at.
 * @return The index of the lower corner of the old cell.
 */
int findOldCell(const std::vector<double>& oldPositions, double x, int searchFrom, int lastLow) {
    int low = searchFrom;
    while (low < lastLow && x > oldPositions[low + 1]) ++low;
    return low;
}

/**
 * @brief Plans one axis.
 * @param oldPositions Positions of the old array's points.
 * @param newPositions Positions of the new grid's points.
 * @param arrayStart The original's index of the old array's first element: 0, or 1 for the pressure.
 * @param searchFrom The index the search for a cell starts at.
 * @param lastLow The highest index a cell may start at.
 * @param firstNew The original's index of the first new cell computed.
 * @param lastNew The original's index of the last new cell computed.
 * @param fixedFrom The first new index that skips the search and takes `fixedLow` instead.
 * @param fixedLow The lower corner such a new cell takes.
 * @return The plan.
 */
AxisPlan planAxis(const std::vector<double>& oldPositions, const std::vector<double>& newPositions, int arrayStart, int searchFrom, int lastLow,
                  int firstNew, int lastNew, int fixedFrom, int fixedLow) {
    AxisPlan plan;
    for (int n = firstNew; n <= lastNew; ++n) {
        const double x = newPositions[(size_t)n];
        const int low = n >= fixedFrom ? fixedLow : findOldCell(oldPositions, x, searchFrom, lastLow);
        plan.add((size_t)(low - arrayStart), oldPositions[(size_t)low], oldPositions[(size_t)low + 1], x);
    }
    return plan;
}

/// @return The plan for `axis` of `quantity`, following the rules of Mesh_Intrp.f90 for where each field sits and where its search starts.
AxisPlan planFor(Quantity quantity, size_t axis, int intervalsOld, int intervalsNew, const Mesh<double>& oldMesh, const Mesh<double>& newMesh) {
    if (quantity == Quantity::Pressure)
        return planAxis(oldMesh.centres()[axis], newMesh.centres()[axis], 1, 1, intervalsOld, 1, intervalsNew + 1, intervalsNew + 1, intervalsOld);
    if (isStaggeredAlong(quantity, axis))
        return planAxis(oldMesh.nodes()[axis], newMesh.nodes()[axis], 0, 0, intervalsOld, 1, intervalsNew, intervalsNew + 1, intervalsOld);
    return planAxis(oldMesh.centres()[axis], newMesh.centres()[axis], 0, 0, intervalsOld + 1, 1, intervalsNew + 1, intervalsNew + 2, intervalsOld + 1);
}

/// @brief The plans of the three axes of a field.
struct Plans {
    AxisPlan x; ///< The plan along x.
    AxisPlan y; ///< The plan along y.
    AxisPlan z; ///< The plan along z.
};

/// @return The plans of the three axes of `quantity`, from the old grid and mesh to the new.
Plans plansOf(Quantity quantity, const StaggeredGrid& oldGrid, const Mesh<double>& oldMesh, const StaggeredGrid& newGrid, const Mesh<double>& newMesh) {
    return {planFor(quantity, 0, oldGrid.intervals.x, newGrid.intervals.x, oldMesh, newMesh),
            planFor(quantity, 1, oldGrid.intervals.y, newGrid.intervals.y, oldMesh, newMesh),
            planFor(quantity, 2, oldGrid.intervals.z, newGrid.intervals.z, oldMesh, newMesh)};
}

/// @brief The values of an old field at the eight corners of one old cell; the digits of the name are the corner's offset along x, y and z.
struct Corners {
    double f000, f100, f010, f110, f001, f101, f011, f111;
};

/// @return The eight values of `from` around the old cell whose lower corner has the offset `corner`.
Corners cornersOf(const HostField<double>& from, size_t corner) {
    const size_t row = (size_t)from.extents.x;
    const size_t plane = row * (size_t)from.extents.y;
    const std::vector<double>& v = from.cells;
    return {v[corner], v[corner + 1], v[corner + row], v[corner + row + 1], v[corner + plane], v[corner + plane + 1], v[corner + plane + row], v[corner + plane + row + 1]};
}

/// @return The eight corner values, each times its three distances, added in the order of the original's Mesh_Intrp.f90, for the new cell at (i, j, k).
double weightedSum(const Corners& f, const Plans& p, size_t i, size_t j, size_t k) {
    return f.f000 * p.x.towardsLow[i] * p.y.towardsLow[j] * p.z.towardsLow[k] + f.f010 * p.x.towardsLow[i] * p.y.fromLow[j] * p.z.towardsLow[k] +
           f.f100 * p.x.fromLow[i] * p.y.towardsLow[j] * p.z.towardsLow[k] + f.f110 * p.x.fromLow[i] * p.y.fromLow[j] * p.z.towardsLow[k] +
           f.f001 * p.x.towardsLow[i] * p.y.towardsLow[j] * p.z.fromLow[k] + f.f011 * p.x.towardsLow[i] * p.y.fromLow[j] * p.z.fromLow[k] +
           f.f101 * p.x.fromLow[i] * p.y.towardsLow[j] * p.z.fromLow[k] + f.f111 * p.x.fromLow[i] * p.y.fromLow[j] * p.z.fromLow[k];
}

/// @return The value of the new cell at (i, j, k): the weighted sum of the eight old values around it, over the volume of the old cell that holds it.
double blendedAt(const HostField<double>& from, const Plans& plans, size_t i, size_t j, size_t k) {
    const size_t row = (size_t)from.extents.x;
    const size_t corner = plans.x.low[i] + row * plans.y.low[j] + row * (size_t)from.extents.y * plans.z.low[k];
    return weightedSum(cornersOf(from, corner), plans, i, j, k) / (plans.x.width[i] * plans.y.width[j] * plans.z.width[k]);
}

/// @return `blended`, or 0 for a pressure that is below 1e-10 in magnitude, which the original does not carry over as round-off.
double withoutPressureRoundOff(Quantity quantity, double blended) { return (quantity == Quantity::Pressure && std::fabs(blended) < 1e-10) ? 0.0 : blended; }

/// @brief Requires `from` to have the extents that the old grid gives `quantity`.
/// @throws std::invalid_argument if it does not.
void requireExtentsOfTheOldGrid(Quantity quantity, const HostField<double>& from, const StaggeredGrid& oldGrid) {
    const XYZ<int> expected = storedExtents(quantity, oldGrid);
    if (!sameExtents(from.extents, expected))
        throw std::invalid_argument("grid_interpolation: the field to interpolate has extents " + plain_text::gridName(from.extents) +
                                    ", but the old grid gives it " + plain_text::gridName(expected));
}

} // namespace

XYZ<int> storedExtents(Quantity quantity, const StaggeredGrid& grid) {
    switch (quantity) {
        case Quantity::Pressure: return grid.cellCentred();
        case Quantity::Temperature: return ghost_layers::paddedExtents(grid.cellCentred());
        case Quantity::VelocityX: return ghost_layers::paddedExtents(grid.velocity(0));
        case Quantity::VelocityY: return ghost_layers::paddedExtents(grid.velocity(1));
        case Quantity::VelocityZ: return ghost_layers::paddedExtents(grid.velocity(2));
    }
    throw std::logic_error("grid_interpolation: unknown quantity");
}

XYZ<int> interiorExtents(Quantity quantity, const StaggeredGrid& grid) {
    switch (quantity) {
        case Quantity::Pressure:
        case Quantity::Temperature: return grid.cellCentred();
        case Quantity::VelocityX: return grid.velocity(0);
        case Quantity::VelocityY: return grid.velocity(1);
        case Quantity::VelocityZ: return grid.velocity(2);
    }
    throw std::logic_error("grid_interpolation: unknown quantity");
}

HostField<double> interpolate(Quantity quantity, const HostField<double>& from, const StaggeredGrid& oldGrid, const Mesh<double>& oldMesh,
                              const StaggeredGrid& newGrid, const Mesh<double>& newMesh) {
    requireExtentsOfTheOldGrid(quantity, from, oldGrid);
    const Plans plans = plansOf(quantity, oldGrid, oldMesh, newGrid, newMesh);
    HostField<double> result = HostField<double>::zeros(interiorExtents(quantity, newGrid));
    size_t at = 0;
    for (size_t k = 0; k < plans.z.low.size(); ++k)
        for (size_t j = 0; j < plans.y.low.size(); ++j)
            for (size_t i = 0; i < plans.x.low.size(); ++i) result.cells[at++] = withoutPressureRoundOff(quantity, blendedAt(from, plans, i, j, k));
    return result;
}

} // namespace grid_interpolation
