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
        const double x0 = oldPositions[(size_t)low], x1 = oldPositions[(size_t)low + 1];
        plan.low.push_back((size_t)(low - arrayStart));
        plan.towardsLow.push_back(x1 - x);
        plan.fromLow.push_back(x - x0);
        plan.width.push_back(x1 - x0);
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
    const XYZ<int> expected = storedExtents(quantity, oldGrid);
    if (from.extents.x != expected.x || from.extents.y != expected.y || from.extents.z != expected.z)
        throw std::invalid_argument("grid_interpolation: the field to interpolate has extents " + std::to_string(from.extents.x) + "x" +
                                    std::to_string(from.extents.y) + "x" + std::to_string(from.extents.z) + ", but the old grid gives it " +
                                    std::to_string(expected.x) + "x" + std::to_string(expected.y) + "x" + std::to_string(expected.z));
    const AxisPlan x = planFor(quantity, 0, oldGrid.intervals.x, newGrid.intervals.x, oldMesh, newMesh);
    const AxisPlan y = planFor(quantity, 1, oldGrid.intervals.y, newGrid.intervals.y, oldMesh, newMesh);
    const AxisPlan z = planFor(quantity, 2, oldGrid.intervals.z, newGrid.intervals.z, oldMesh, newMesh);

    HostField<double> result = HostField<double>::zeros(interiorExtents(quantity, newGrid));
    const size_t rowStride = (size_t)from.extents.x;
    const size_t planeStride = rowStride * (size_t)from.extents.y;
    size_t at = 0;
    for (size_t k = 0; k < z.low.size(); ++k) {
        for (size_t j = 0; j < y.low.size(); ++j) {
            for (size_t i = 0; i < x.low.size(); ++i) {
                const size_t corner = x.low[i] + rowStride * y.low[j] + planeStride * z.low[k];
                const double f000 = from.cells[corner];
                const double f100 = from.cells[corner + 1];
                const double f010 = from.cells[corner + rowStride];
                const double f110 = from.cells[corner + rowStride + 1];
                const double f001 = from.cells[corner + planeStride];
                const double f101 = from.cells[corner + planeStride + 1];
                const double f011 = from.cells[corner + planeStride + rowStride];
                const double f111 = from.cells[corner + planeStride + rowStride + 1];
                const double blended = (f000 * x.towardsLow[i] * y.towardsLow[j] * z.towardsLow[k] +
                                        f010 * x.towardsLow[i] * y.fromLow[j] * z.towardsLow[k] +
                                        f100 * x.fromLow[i] * y.towardsLow[j] * z.towardsLow[k] +
                                        f110 * x.fromLow[i] * y.fromLow[j] * z.towardsLow[k] +
                                        f001 * x.towardsLow[i] * y.towardsLow[j] * z.fromLow[k] +
                                        f011 * x.towardsLow[i] * y.fromLow[j] * z.fromLow[k] +
                                        f101 * x.fromLow[i] * y.towardsLow[j] * z.fromLow[k] +
                                        f111 * x.fromLow[i] * y.fromLow[j] * z.fromLow[k]) /
                                       (x.width[i] * y.width[j] * z.width[k]);
                result.cells[at++] = (quantity == Quantity::Pressure && std::fabs(blended) < 1e-10) ? 0.0 : blended;
            }
        }
    }
    return result;
}

} // namespace grid_interpolation
