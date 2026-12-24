/**
 * @file GridInterpolationTest.cpp
 * @brief GoogleTest verification of grid_interpolation, the port of the original's Mesh_Intrp.f90.
 *
 * The strongest check is a transcription of Mesh_Intrp.f90's loops into this file, which is run on
 * the same random arrays as the production code and must agree with it at every point where the
 * original is defined. Each of its rows below is the loop range, the `If` condition and the array
 * of one axis of one field, copied from the Fortran text, and the search for the cell and the
 * interpolation formula follow the Fortran statement by statement. The other tests check
 * properties the original has by construction: it reproduces a linear function exactly, it maps a
 * grid onto itself unchanged, and it sets small pressures to zero.
 */
#include <gtest/gtest.h>
#include "setup/GridInterpolation.h"
#include "setup/GhostLayers.h"
#include "config/PlainText.h"
#include "CfdTestHelpers.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using grid_interpolation::Quantity;

namespace {

/// @return A configuration of a run on a grid of nx by ny by nz intervals, whose mesh is the one Mesh_Intrp.f90 builds: clustering strength 13 on every axis.
SimulationConfig runConfig(int nx, int ny, int nz) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(nx, ny, nz);
    config.aspectRatio = 1.3;
    config.widthRatio = 0.7;
    config.meshStretchingFactor = 13.0;
    return config;
}

/// @brief Mesh_Intrp.f90's own grid lines: X, Y, Z are the cell corners, Xp, Yp, Zp the cell centres with both walls.
struct IntrpMesh {
    std::vector<double> X, Y, Z, Xp, Yp, Zp;
};

/**
 * @brief One axis of Mesh_Intrp.f90's Mesh subroutine, statement by statement.
 * @param n The number of intervals.
 * @param scale AspRa, WidRa or 1.
 * @param corners Receives X, Y or Z, indices 0 to n + 1.
 * @param centres Receives Xp, Yp or Zp, indices 0 to n + 2.
 */
void meshAxisOfMeshIntrp(int n, double scale, std::vector<double>& corners, std::vector<double>& centres) {
    const double delta = 13.0;
    const int n1 = n + 1, n2 = n + 2;
    const double h = 1.0 / n1;
    corners.assign((size_t)n1 + 1, 0.0);
    corners[0] = 0.0;
    for (int i = 1; i <= n1; ++i) corners[(size_t)i] = corners[(size_t)i - 1] + h;
    for (double& x : corners) x = 0.5 + 0.5 * std::tanh(delta * (x - 0.5)) / std::tanh(0.5 * delta);
    for (double& x : corners) x = x * scale;
    centres.assign((size_t)n2 + 1, 0.0);
    centres[0] = 0.0;
    centres[(size_t)n2] = scale;
    for (int i = 1; i <= n1; ++i) centres[(size_t)i] = (corners[(size_t)i] + corners[(size_t)i - 1]) / 2.0;
}

/// @return Mesh_Intrp.f90's grid for these intervals and cavity ratios.
IntrpMesh meshOfMeshIntrp(int nx, int ny, int nz, double aspectRatio, double widthRatio) {
    IntrpMesh mesh;
    meshAxisOfMeshIntrp(nx, aspectRatio, mesh.X, mesh.Xp);
    meshAxisOfMeshIntrp(ny, widthRatio, mesh.Y, mesh.Yp);
    meshAxisOfMeshIntrp(nz, 1.0, mesh.Z, mesh.Zp);
    return mesh;
}

/**
 * @brief Whether the run's grid lines of one axis are those of Mesh_Intrp.f90 to the project's tolerance, cfdtest::IsClose.
 *
 * The two lists come from two compiled copies of one formula, the run's and this file's transcription. A compiler whose default
 * floating-point model lets it fuse multiplications with additions, reorder arithmetic and call vector versions of the maths functions
 * (the default `-fp-model=fast` of Intel's icpx) may round the copies differently in the last digit, so it does not promise equal bits.
 * A wrong clustering strength, cavity length or number of intervals moves the lines by many orders of magnitude more than the tolerance.
 * @param run The positions the run's mesh holds.
 * @param original The positions of the transcription.
 * @return Success, or a failure that names the first position that differs.
 */
::testing::AssertionResult sameGridLines(const std::vector<double>& run, const std::vector<double>& original) {
    if (run.size() != original.size()) return ::testing::AssertionFailure() << run.size() << " positions where the original has " << original.size();
    for (size_t i = 0; i < run.size(); ++i)
        if (!cfdtest::IsClose(original[i], run[i]))
            return ::testing::AssertionFailure() << std::setprecision(17) << "position " << i << " is " << run[i] << " where the original has " << original[i];
    return ::testing::AssertionSuccess();
}

/**
 * @brief How far an interpolated number may be from the transcription's.
 *
 * The interpolation divides by cell widths and gaps as small as 1e-5 (clustering strength 13), so a last-digit difference of 1e-16 between
 * the two copies of the mesh formula (see sameGridLines) becomes a difference of a few 1e-12 in an interpolated number.
 */
constexpr double kInterpolationTolerance = 1e-10;

/// @brief An array with the bounds of a Fortran declaration, which refuses an index outside them, and a record of which elements were set.
class FortranArray {
public:
    /// @param lower The lowest index along x, y and z.
    /// @param upper The highest index along x, y and z.
    FortranArray(const std::array<int, 3>& lower, const std::array<int, 3>& upper)
        : lower_(lower), count_{upper[0] - lower[0] + 1, upper[1] - lower[1] + 1, upper[2] - lower[2] + 1},
          values_((size_t)count_[0] * (size_t)count_[1] * (size_t)count_[2], 0.0), set_(values_.size(), false) {}

    /// @return The element at (i, j, k).
    /// @throws std::out_of_range if the index is outside the declared bounds.
    double get(int i, int j, int k) const { return values_[offset(i, j, k)]; }

    /// @brief Sets the element at (i, j, k).
    void set(int i, int j, int k, double value) {
        values_[offset(i, j, k)] = value;
        set_[offset(i, j, k)] = true;
    }

    /// @return Whether the element at (i, j, k) was set.
    bool isSet(int i, int j, int k) const { return set_[offset(i, j, k)]; }

private:
    /// @return The place of the element in the values, after checking that its index is inside the declared bounds.
    size_t offset(int i, int j, int k) const {
        const int index[3] = {i - lower_[0], j - lower_[1], k - lower_[2]};
        for (int axis = 0; axis < 3; ++axis)
            if (index[axis] < 0 || index[axis] >= count_[axis]) throw std::out_of_range("outside the declared bounds");
        return (size_t)index[0] + (size_t)count_[0] * ((size_t)index[1] + (size_t)count_[1] * (size_t)index[2]);
    }

    std::array<int, 3> lower_;
    std::array<int, 3> count_;
    std::vector<double> values_;
    std::vector<bool> set_;
};

/// @return The field's numbers as a Fortran array whose first element has index `firstIndex` along every axis.
FortranArray asFortranArray(const HostField<double>& field, int firstIndex) {
    FortranArray array({firstIndex, firstIndex, firstIndex},
                       {firstIndex + field.extents.x - 1, firstIndex + field.extents.y - 1, firstIndex + field.extents.z - 1});
    size_t at = 0;
    for (int k = 0; k < field.extents.z; ++k)
        for (int j = 0; j < field.extents.y; ++j)
            for (int i = 0; i < field.extents.x; ++i) array.set(firstIndex + i, firstIndex + j, firstIndex + k, field.cells[at++]);
    return array;
}

/// @brief What Mesh_Intrp.f90 does along one axis of one field: which points it computes, which it searches for, and what it takes for the rest.
struct AxisRule {
    const std::vector<double>* newPositions; ///< Xp, X, Yp, Y, Zp or Z of the new grid.
    const std::vector<double>* oldPositions; ///< The same of the old grid.
    int first;                               ///< The first index of the loop `Do i = first, last`.
    int last;                                ///< The last index of the loop.
    int searchFrom;                          ///< The index `ii` starts at in the `Do While` search.
    int searchBelow;                         ///< The search happens for an index below this one: the `If( i < Nx1 )` of the original.
    int fixed;                               ///< The bracket `ii` of the points above that.
};

/// @return The original's search: `ii` from `start` upwards until the position lies within [old(ii), old(ii+1)]. @throws std::out_of_range where it runs past the array.
int searchForCell(const std::vector<double>& old, int start, double position) {
    int ii = start;
    while ((position - old.at((size_t)ii)) * (position - old.at((size_t)ii + 1)) > 0.0) ii = ii + 1;
    return ii;
}

/// @return Fint4 of Mesh_Intrp.f90, from its eight corner values and the bounds of the cell.
double fint4(const std::array<double, 8>& f, double xx, double xx0, double xx1, double yy, double yy0, double yy1, double zz, double zz0, double zz1) {
    const double f000 = f[0], f010 = f[1], f100 = f[2], f110 = f[3], f001 = f[4], f011 = f[5], f101 = f[6], f111 = f[7];
    return (f000 * (xx1 - xx) * (yy1 - yy) * (zz1 - zz) + f010 * (xx1 - xx) * (yy - yy0) * (zz1 - zz) + f100 * (xx - xx0) * (yy1 - yy) * (zz1 - zz) +
            f110 * (xx - xx0) * (yy - yy0) * (zz1 - zz) + f001 * (xx1 - xx) * (yy1 - yy) * (zz - zz0) + f011 * (xx1 - xx) * (yy - yy0) * (zz - zz0) +
            f101 * (xx - xx0) * (yy1 - yy) * (zz - zz0) + f111 * (xx - xx0) * (yy - yy0) * (zz - zz0)) /
           ((xx1 - xx0) * (yy1 - yy0) * (zz1 - zz0));
}

/**
 * @brief One of the five loop nests of Mesh_Intrp.f90.
 * @param old The old array with the original's bounds.
 * @param rules x, y and z.
 * @param cleanSmall Whether the nest sets a result below 1e-10 in magnitude to 0, as the pressure's does.
 * @return The new array. An element is set only where the original's search stays inside its arrays.
 */
FortranArray literalNest(const FortranArray& old, const std::array<AxisRule, 3>& rules, bool cleanSmall) {
    FortranArray result({rules[0].first, rules[1].first, rules[2].first}, {rules[0].last, rules[1].last, rules[2].last});
    const auto cellOf = [](const AxisRule& rule, int index) {
        try {
            return index < rule.searchBelow ? searchForCell(*rule.oldPositions, rule.searchFrom, (*rule.newPositions)[(size_t)index]) : rule.fixed;
        } catch (const std::out_of_range&) {
            return -1;
        }
    };
    for (int i = rules[0].first; i <= rules[0].last; ++i) {
        const int ii = cellOf(rules[0], i);
        for (int j = rules[1].first; j <= rules[1].last; ++j) {
            const int jj = cellOf(rules[1], j);
            for (int k = rules[2].first; k <= rules[2].last; ++k) {
                const int kk = cellOf(rules[2], k);
                if (ii < 0 || jj < 0 || kk < 0) continue;
                try {
                    const std::array<double, 8> f = {old.get(ii, jj, kk),         old.get(ii, jj + 1, kk),     old.get(ii + 1, jj, kk),
                                                     old.get(ii + 1, jj + 1, kk), old.get(ii, jj, kk + 1),     old.get(ii, jj + 1, kk + 1),
                                                     old.get(ii + 1, jj, kk + 1), old.get(ii + 1, jj + 1, kk + 1)};
                    const std::vector<double>& xo = *rules[0].oldPositions;
                    const std::vector<double>& yo = *rules[1].oldPositions;
                    const std::vector<double>& zo = *rules[2].oldPositions;
                    double value = fint4(f, (*rules[0].newPositions)[(size_t)i], xo.at((size_t)ii), xo.at((size_t)ii + 1), (*rules[1].newPositions)[(size_t)j],
                                         yo.at((size_t)jj), yo.at((size_t)jj + 1), (*rules[2].newPositions)[(size_t)k], zo.at((size_t)kk), zo.at((size_t)kk + 1));
                    if (cleanSmall && std::fabs(value) < 1.0e-10) value = 0.0;
                    result.set(i, j, k, value);
                } catch (const std::out_of_range&) {
                }
            }
        }
    }
    return result;
}

/**
 * @brief Mesh_Intrp.f90's nest for one field, with the loop ranges and conditions of its text.
 * @param quantity The field.
 * @param old The old array.
 * @param oldN The old grid's intervals.
 * @param newN The new grid's intervals.
 * @param oldMesh The old grid's lines.
 * @param newMesh The new grid's lines.
 * @return The new array.
 */
FortranArray literalMeshIntrp(Quantity quantity, const FortranArray& old, const XYZ<int>& oldN, const XYZ<int>& newN, const IntrpMesh& oldMesh, const IntrpMesh& newMesh) {
    const int nx = newN.x, ny = newN.y, nz = newN.z, nxOld = oldN.x, nyOld = oldN.y, nzOld = oldN.z;
    const int nx1 = nx + 1, nx2 = nx + 2, ny1 = ny + 1, ny2 = ny + 2, nz1 = nz + 1, nz2 = nz + 2;
    const auto centresX = AxisRule{&newMesh.Xp, &oldMesh.Xp, 0, nx2, 0, nx2, nxOld + 1};
    const auto centresY = AxisRule{&newMesh.Yp, &oldMesh.Yp, 0, ny2, 0, ny2, nyOld + 1};
    const auto centresZ = AxisRule{&newMesh.Zp, &oldMesh.Zp, 0, nz2, 0, nz2, nzOld + 1};
    switch (quantity) {
        case Quantity::Temperature: return literalNest(old, {centresX, centresY, centresZ}, false);
        case Quantity::Pressure:
            return literalNest(old,
                               {AxisRule{&newMesh.Xp, &oldMesh.Xp, 1, nx1, 1, nx1, nxOld}, AxisRule{&newMesh.Yp, &oldMesh.Yp, 1, ny1, 1, ny1, nyOld},
                                AxisRule{&newMesh.Zp, &oldMesh.Zp, 1, nz1, 1, nz1, nzOld}},
                               true);
        case Quantity::VelocityX:
            return literalNest(old, {AxisRule{&newMesh.X, &oldMesh.X, 0, nx1, 0, nx1, nxOld}, centresY, centresZ}, false);
        case Quantity::VelocityY:
            return literalNest(old, {centresX, AxisRule{&newMesh.Y, &oldMesh.Y, 0, ny1, 0, ny1, nyOld}, centresZ}, false);
        case Quantity::VelocityZ:
            return literalNest(old, {centresX, centresY, AxisRule{&newMesh.Z, &oldMesh.Z, 0, nz1, 0, nz1, nzOld}}, false);
    }
    throw std::logic_error("unknown quantity");
}

/// @return Every quantity, for loops.
std::array<Quantity, 5> allQuantities() {
    return {Quantity::Temperature, Quantity::Pressure, Quantity::VelocityX, Quantity::VelocityY, Quantity::VelocityZ};
}

/// @return The quantity's name, for failure messages.
const char* nameOf(Quantity quantity) {
    switch (quantity) {
        case Quantity::Temperature: return "temperature";
        case Quantity::Pressure: return "pressure";
        case Quantity::VelocityX: return "x velocity";
        case Quantity::VelocityY: return "y velocity";
        case Quantity::VelocityZ: return "z velocity";
    }
    return "?";
}

/// @return The field of a quantity as the original stores it on a grid, filled with reproducible random numbers in [-1, 1].
HostField<double> randomField(Quantity quantity, const StaggeredGrid& grid, unsigned seed) {
    HostField<double> field = HostField<double>::zeros(grid_interpolation::storedExtents(quantity, grid));
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    for (double& value : field.cells) value = distribution(generator);
    return field;
}

/// @return The positions along an axis of the cells of a quantity, wall layers included: the nodes where the quantity is staggered along the axis, the cell centres where it is not.
std::vector<double> positionsWithWallLayers(Quantity quantity, size_t axis, const Mesh<double>& mesh) {
    const bool staggered = (quantity == Quantity::VelocityX && axis == 0) || (quantity == Quantity::VelocityY && axis == 1) ||
                           (quantity == Quantity::VelocityZ && axis == 2);
    return staggered ? mesh.nodes()[axis] : mesh.centres()[axis];
}

/// @return The positions without the first and the last, which are the wall layers.
std::vector<double> withoutWallLayers(const std::vector<double>& positions) {
    return std::vector<double>(positions.begin() + 1, positions.end() - 1);
}

/// @return The positions that the elements of a field's array have along an axis, as the array is stored: wall layers included, except for the pressure.
std::vector<double> storedPositions(Quantity quantity, size_t axis, const Mesh<double>& mesh) {
    const std::vector<double> all = positionsWithWallLayers(quantity, axis, mesh);
    return quantity == Quantity::Pressure ? withoutWallLayers(all) : all;
}

/// @return The positions of the cells inside the walls along an axis.
std::vector<double> interiorPositions(Quantity quantity, size_t axis, const Mesh<double>& mesh) {
    return withoutWallLayers(positionsWithWallLayers(quantity, axis, mesh));
}

/// @return A field whose value at each cell is `function` of the cell's position, given the position of each index along each axis.
template<typename Function>
HostField<double> fieldOfFunction(const XYZ<int>& extents, const std::array<std::vector<double>, 3>& positions, Function function) {
    HostField<double> field = HostField<double>::zeros(extents);
    size_t at = 0;
    for (int k = 0; k < extents.z; ++k)
        for (int j = 0; j < extents.y; ++j)
            for (int i = 0; i < extents.x; ++i) field.cells[at++] = function(positions[0][(size_t)i], positions[1][(size_t)j], positions[2][(size_t)k]);
    return field;
}

/// @brief The grids the comparisons run on: a grid, and one to interpolate it onto.
struct GridPair {
    const char* what;
    XYZ<int> from;
    XYZ<int> to;
};

/// @return Coarser, finer, mixed and equal grids, with a different number of intervals on every axis.
std::vector<GridPair> gridPairs() {
    return {{"coarser", XYZ<int>(9, 8, 7), XYZ<int>(5, 4, 3)},
            {"finer", XYZ<int>(4, 5, 3), XYZ<int>(9, 8, 7)},
            {"finer in x and coarser in y", XYZ<int>(5, 9, 4), XYZ<int>(8, 5, 4)},
            {"mixed", XYZ<int>(6, 4, 8), XYZ<int>(4, 7, 5)},
            {"the same", XYZ<int>(5, 6, 4), XYZ<int>(5, 6, 4)}};
}

} // namespace

TEST(GridInterpolationTest, StoredAndInteriorExtentsAreTheOriginalsDeclarations) {
    const StaggeredGrid grid = StaggeredGrid(XYZ<int>(4, 5, 6));
    const auto stored = [&](Quantity q) { return plain_text::gridName(grid_interpolation::storedExtents(q, grid)); };
    const auto interior = [&](Quantity q) { return plain_text::gridName(grid_interpolation::interiorExtents(q, grid)); };
    EXPECT_EQ(stored(Quantity::Temperature), "7x8x9") << "Tmpr(0:Nx2, 0:Ny2, 0:Nz2)";
    EXPECT_EQ(stored(Quantity::VelocityX), "6x8x9") << "VMx(0:Nx1, 0:Ny2, 0:Nz2)";
    EXPECT_EQ(stored(Quantity::VelocityY), "7x7x9") << "VMy(0:Nx2, 0:Ny1, 0:Nz2)";
    EXPECT_EQ(stored(Quantity::VelocityZ), "7x8x8") << "VMz(0:Nx2, 0:Ny2, 0:Nz1)";
    EXPECT_EQ(stored(Quantity::Pressure), "5x6x7") << "Prs(1:Nx1, 1:Ny1, 1:Nz1)";
    EXPECT_EQ(interior(Quantity::Temperature), "5x6x7");
    EXPECT_EQ(interior(Quantity::VelocityX), "4x6x7");
    EXPECT_EQ(interior(Quantity::VelocityY), "5x5x7");
    EXPECT_EQ(interior(Quantity::VelocityZ), "5x6x6");
    EXPECT_EQ(interior(Quantity::Pressure), "5x6x7");
}

TEST(GridInterpolationTest, TheRunsMeshWithClusteringStrength13IsMeshIntrpsMesh) {
    const SimulationConfig config = runConfig(7, 5, 9);
    const Mesh<double> mesh = Mesh<double>::generate(config);
    const IntrpMesh literal = meshOfMeshIntrp(7, 5, 9, config.aspectRatio, config.widthRatio);
    EXPECT_TRUE(sameGridLines(mesh.nodes()[0], literal.X));
    EXPECT_TRUE(sameGridLines(mesh.nodes()[1], literal.Y));
    EXPECT_TRUE(sameGridLines(mesh.nodes()[2], literal.Z));
    EXPECT_TRUE(sameGridLines(mesh.centres()[0], literal.Xp));
    EXPECT_TRUE(sameGridLines(mesh.centres()[1], literal.Yp));
    EXPECT_TRUE(sameGridLines(mesh.centres()[2], literal.Zp));
}

TEST(GridInterpolationTest, AgreesWithATranscriptionOfMeshIntrpAtEveryPointWhereTheOriginalIsDefined) {
    for (const GridPair& pair : gridPairs()) {
        const StaggeredGrid oldGrid(pair.from), newGrid(pair.to);
        const SimulationConfig oldConfig = runConfig(pair.from.x, pair.from.y, pair.from.z), newConfig = runConfig(pair.to.x, pair.to.y, pair.to.z);
        const Mesh<double> oldMesh = Mesh<double>::generate(oldConfig), newMesh = Mesh<double>::generate(newConfig);
        const IntrpMesh oldLiteral = meshOfMeshIntrp(pair.from.x, pair.from.y, pair.from.z, oldConfig.aspectRatio, oldConfig.widthRatio);
        const IntrpMesh newLiteral = meshOfMeshIntrp(pair.to.x, pair.to.y, pair.to.z, newConfig.aspectRatio, newConfig.widthRatio);
        for (Quantity quantity : allQuantities()) {
            SCOPED_TRACE(std::string(pair.what) + " (" + plain_text::gridName(pair.from) + " to " + plain_text::gridName(pair.to) + "), " + nameOf(quantity));
            const HostField<double> from = randomField(quantity, oldGrid, 12345u + (unsigned)static_cast<int>(quantity));
            const HostField<double> production = grid_interpolation::interpolate(quantity, from, oldGrid, oldMesh, newGrid, newMesh);
            const FortranArray reference =
                literalMeshIntrp(quantity, asFortranArray(from, quantity == Quantity::Pressure ? 1 : 0), pair.from, pair.to, oldLiteral, newLiteral);

            size_t compared = 0, undefined = 0;
            size_t at = 0;
            for (int k = 0; k < production.extents.z; ++k)
                for (int j = 0; j < production.extents.y; ++j)
                    for (int i = 0; i < production.extents.x; ++i, ++at) {
                        if (!reference.isSet(i + 1, j + 1, k + 1)) {
                            ++undefined;
                            continue;
                        }
                        ++compared;
                        ASSERT_NEAR(production.cells[at], reference.get(i + 1, j + 1, k + 1), kInterpolationTolerance) << "at (" << i + 1 << ", " << j + 1 << ", " << k + 1 << ")";
                    }
            EXPECT_EQ(compared + undefined, production.cells.size());
            if (quantity != Quantity::Pressure) EXPECT_EQ(undefined, 0u) << "the original's search stays inside its arrays for every point of this field";
            EXPECT_GT(compared, production.cells.size() / 2) << "most points must be compared";
        }
    }
}

TEST(GridInterpolationTest, ReproducesALinearFunctionOfPositionEverywhereIncludingBesideTheWalls) {
    const auto linear = [](double x, double y, double z) { return 1.5 + 0.8 * x - 0.6 * y + 0.9 * z; };
    for (const GridPair& pair : gridPairs()) {
        const StaggeredGrid oldGrid(pair.from), newGrid(pair.to);
        const Mesh<double> oldMesh = Mesh<double>::generate(runConfig(pair.from.x, pair.from.y, pair.from.z));
        const Mesh<double> newMesh = Mesh<double>::generate(runConfig(pair.to.x, pair.to.y, pair.to.z));
        for (Quantity quantity : allQuantities()) {
            SCOPED_TRACE(std::string(pair.what) + " (" + plain_text::gridName(pair.from) + " to " + plain_text::gridName(pair.to) + "), " + nameOf(quantity));
            const HostField<double> from = fieldOfFunction(grid_interpolation::storedExtents(quantity, oldGrid),
                                                           {storedPositions(quantity, 0, oldMesh), storedPositions(quantity, 1, oldMesh), storedPositions(quantity, 2, oldMesh)}, linear);
            const HostField<double> expected = fieldOfFunction(grid_interpolation::interiorExtents(quantity, newGrid),
                                                               {interiorPositions(quantity, 0, newMesh), interiorPositions(quantity, 1, newMesh), interiorPositions(quantity, 2, newMesh)}, linear);
            const HostField<double> result = grid_interpolation::interpolate(quantity, from, oldGrid, oldMesh, newGrid, newMesh);
            ASSERT_EQ(result.cells.size(), expected.cells.size());
            for (size_t i = 0; i < result.cells.size(); ++i) ASSERT_NEAR(result.cells[i], expected.cells[i], 1e-12) << "cell " << i;
        }
    }
}

TEST(GridInterpolationTest, MapsAGridOntoItselfUnchanged) {
    const StaggeredGrid grid(XYZ<int>(5, 6, 4));
    const Mesh<double> mesh = Mesh<double>::generate(runConfig(5, 6, 4));
    for (Quantity quantity : allQuantities()) {
        SCOPED_TRACE(nameOf(quantity));
        const HostField<double> from = randomField(quantity, grid, 777u);
        const HostField<double> result = grid_interpolation::interpolate(quantity, from, grid, mesh, grid, mesh);
        const HostField<double> expected = quantity == Quantity::Pressure ? from : ghost_layers::withoutWalls<double>(from);
        ASSERT_EQ(result.cells.size(), expected.cells.size());
        for (size_t i = 0; i < result.cells.size(); ++i) ASSERT_NEAR(result.cells[i], expected.cells[i], 1e-12) << "cell " << i;
    }
}

/**
 * Which cells of the old field the interpolation reads is part of what the original does. Where a new grid line falls exactly on an old one the
 * original's search takes the cell below, and the cell above is multiplied by exactly zero or not read at all; a value in the wrong cell changes
 * the result only in its last bit, which no tolerance sees. A number that is not a number marks the cells that are read, because it reaches the
 * result wherever it is read, even with the weight zero. A NaN is planted in the old field, and the results must have NaNs where the transcription
 * of the original has them and nowhere else.
 */
TEST(GridInterpolationTest, ReadsExactlyTheCellsOfTheOldFieldThatTheOriginalReads) {
    const double notANumber = std::numeric_limits<double>::quiet_NaN();
    for (const GridPair& pair : gridPairs()) {
        const StaggeredGrid oldGrid(pair.from), newGrid(pair.to);
        const SimulationConfig oldConfig = runConfig(pair.from.x, pair.from.y, pair.from.z), newConfig = runConfig(pair.to.x, pair.to.y, pair.to.z);
        const Mesh<double> oldMesh = Mesh<double>::generate(oldConfig), newMesh = Mesh<double>::generate(newConfig);
        const IntrpMesh oldLiteral = meshOfMeshIntrp(pair.from.x, pair.from.y, pair.from.z, oldConfig.aspectRatio, oldConfig.widthRatio);
        const IntrpMesh newLiteral = meshOfMeshIntrp(pair.to.x, pair.to.y, pair.to.z, newConfig.aspectRatio, newConfig.widthRatio);
        for (Quantity quantity : allQuantities()) {
            for (size_t planted : {size_t(1), size_t(2), size_t(3)}) {
                SCOPED_TRACE(std::string(pair.what) + " (" + plain_text::gridName(pair.from) + " to " + plain_text::gridName(pair.to) + "), " + nameOf(quantity) + ", NaN planted at " + std::to_string(planted) + "/4 of the cells");
                HostField<double> from = randomField(quantity, oldGrid, 4242u + (unsigned)static_cast<int>(quantity));
                from.cells[from.cells.size() * planted / 4] = notANumber;
                const HostField<double> production = grid_interpolation::interpolate(quantity, from, oldGrid, oldMesh, newGrid, newMesh);
                const FortranArray reference =
                    literalMeshIntrp(quantity, asFortranArray(from, quantity == Quantity::Pressure ? 1 : 0), pair.from, pair.to, oldLiteral, newLiteral);

                size_t at = 0;
                for (int k = 0; k < production.extents.z; ++k)
                    for (int j = 0; j < production.extents.y; ++j)
                        for (int i = 0; i < production.extents.x; ++i, ++at)
                            if (reference.isSet(i + 1, j + 1, k + 1))
                                ASSERT_EQ(std::isnan(production.cells[at]), std::isnan(reference.get(i + 1, j + 1, k + 1)))
                                    << "at (" << i + 1 << ", " << j + 1 << ", " << k + 1 << "): the cells read are not the cells the original reads";
            }
        }
    }
}

TEST(GridInterpolationTest, PressureBesideAWallIsExtrapolatedFromTheTwoNearestCellCentres) {
    const XYZ<int> fromIntervals(4, 3, 3), toIntervals(9, 3, 3);
    const StaggeredGrid oldGrid(fromIntervals), newGrid(toIntervals);
    const Mesh<double> oldMesh = Mesh<double>::generate(runConfig(4, 3, 3));
    const Mesh<double> newMesh = Mesh<double>::generate(runConfig(9, 3, 3));
    const std::vector<double>& oldCentres = oldMesh.centres()[0];
    const std::vector<double>& newCentres = newMesh.centres()[0];
    ASSERT_LT(newCentres[1], oldCentres[1]) << "the new grid's first cell must lie nearer the wall than the old grid's";

    /* The pressure depends on x alone, so the result along x is the one-dimensional rule. */
    const std::vector<double> valueAtCentre = {0.0, 2.0, 3.5, 3.0, 4.5, 7.0};
    HostField<double> from = HostField<double>::zeros(oldGrid.cellCentred());
    size_t at = 0;
    for (int k = 0; k < from.extents.z; ++k)
        for (int j = 0; j < from.extents.y; ++j)
            for (int i = 0; i < from.extents.x; ++i) from.cells[at++] = valueAtCentre[(size_t)i + 1];
    const HostField<double> result = grid_interpolation::interpolate(Quantity::Pressure, from, oldGrid, oldMesh, newGrid, newMesh);

    const auto line = [&](int first, int second, double x) {
        return valueAtCentre[(size_t)first] + (valueAtCentre[(size_t)second] - valueAtCentre[(size_t)first]) * (x - oldCentres[(size_t)first]) /
                                                  (oldCentres[(size_t)second] - oldCentres[(size_t)first]);
    };
    int nearTheFirstWall = 0;
    for (int i = 0; i < result.extents.x; ++i) {
        const double x = newCentres[(size_t)i + 1];
        double expected;
        if (i == result.extents.x - 1) expected = line(fromIntervals.x, fromIntervals.x + 1, x);
        else if (x < oldCentres[1]) {
            expected = line(1, 2, x);
            ++nearTheFirstWall;
        } else {
            int low = 1;
            while (x > oldCentres[(size_t)low + 1]) ++low;
            expected = line(low, low + 1, x);
        }
        for (int k = 0; k < result.extents.z; ++k)
            for (int j = 0; j < result.extents.y; ++j)
                ASSERT_NEAR(result.cells[(size_t)i + (size_t)result.extents.x * ((size_t)j + (size_t)result.extents.y * (size_t)k)], expected, 1e-12)
                    << "new cell " << i << " along x";
    }
    EXPECT_GT(nearTheFirstWall, 0) << "the test must reach a pressure cell nearer the first wall than the old first cell centre";
}

TEST(GridInterpolationTest, PressureBelowOneTenBillionthIsSetToZeroAndOtherFieldsAreNot) {
    const StaggeredGrid oldGrid(XYZ<int>(4, 4, 4)), newGrid(XYZ<int>(6, 5, 4));
    const Mesh<double> oldMesh = Mesh<double>::generate(runConfig(4, 4, 4));
    const Mesh<double> newMesh = Mesh<double>::generate(runConfig(6, 5, 4));
    const auto constantField = [&](Quantity quantity, double value) {
        HostField<double> field = HostField<double>::zeros(grid_interpolation::storedExtents(quantity, oldGrid));
        std::fill(field.cells.begin(), field.cells.end(), value);
        return field;
    };
    const HostField<double> tiny = grid_interpolation::interpolate(Quantity::Pressure, constantField(Quantity::Pressure, 3e-11), oldGrid, oldMesh, newGrid, newMesh);
    for (double value : tiny.cells) ASSERT_EQ(value, 0.0);
    const HostField<double> small = grid_interpolation::interpolate(Quantity::Pressure, constantField(Quantity::Pressure, 3e-10), oldGrid, oldMesh, newGrid, newMesh);
    for (double value : small.cells) ASSERT_NEAR(value, 3e-10, 1e-20);
    const HostField<double> negative = grid_interpolation::interpolate(Quantity::Pressure, constantField(Quantity::Pressure, -3e-11), oldGrid, oldMesh, newGrid, newMesh);
    for (double value : negative.cells) ASSERT_EQ(value, 0.0);
    for (Quantity quantity : {Quantity::Temperature, Quantity::VelocityX, Quantity::VelocityY, Quantity::VelocityZ}) {
        const HostField<double> other = grid_interpolation::interpolate(quantity, constantField(quantity, 3e-11), oldGrid, oldMesh, newGrid, newMesh);
        for (double value : other.cells) ASSERT_NEAR(value, 3e-11, 1e-20) << nameOf(quantity) << " must keep its small values";
    }
}

TEST(GridInterpolationTest, ThrowsWhenTheFieldDoesNotHaveTheExtentsOfTheOldGrid) {
    const StaggeredGrid oldGrid(XYZ<int>(4, 4, 4)), newGrid(XYZ<int>(5, 5, 5));
    const Mesh<double> oldMesh = Mesh<double>::generate(runConfig(4, 4, 4));
    const Mesh<double> newMesh = Mesh<double>::generate(runConfig(5, 5, 5));
    for (Quantity quantity : allQuantities()) {
        HostField<double> wrong = randomField(quantity, oldGrid, 1u);
        wrong.cells.push_back(0.0);
        wrong.extents = XYZ<int>(wrong.extents.x + 1, wrong.extents.y, wrong.extents.z);
        EXPECT_THROW(grid_interpolation::interpolate(quantity, wrong, oldGrid, oldMesh, newGrid, newMesh), std::invalid_argument) << nameOf(quantity);
    }
    try {
        grid_interpolation::interpolate(Quantity::Temperature, randomField(Quantity::Pressure, oldGrid, 1u), oldGrid, oldMesh, newGrid, newMesh);
        FAIL() << "a pressure array is not a padded temperature array";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("7x7x7"), std::string::npos) << error.what();
        EXPECT_NE(std::string(error.what()).find("5x5x5"), std::string::npos) << error.what();
    }
}
