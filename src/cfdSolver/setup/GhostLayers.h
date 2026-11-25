/**
 * @file GhostLayers.h
 * @ingroup cfd_solver
 * @brief The wall layers of the original's arrays, which this program does not store.
 *
 * The original dimensions every array from index 0, so each carries one extra layer of cells on
 * both sides of every axis: the walls and the cells beyond them. Its restart file Conv.ddd holds
 * the arrays with those layers. This program stores the cells inside the walls only and answers a
 * read past a wall from the boundary condition (BoundaryConditions), so reading Conv.ddd drops the
 * layers and writing it puts them back. The values put back are the ones the original's
 * EVDbounds routine (bounds_3D.f90) leaves in its arrays after every step: zero in the velocity
 * layers, and in the temperature layers zero past a Dirichlet wall and a copy of the adjacent
 * cell past a Neumann wall, where a corner takes zero if any of its three axes is Dirichlet.
 * The pressure has no layers.
 */

#ifndef CFDSOLVER_GHOSTLAYERS_H
#define CFDSOLVER_GHOSTLAYERS_H

#include <algorithm>
#include <cstddef>

#include "../fields/HostField.h"
#include "../output/FieldSampling.h"

namespace ghost_layers {

/**
 * @ingroup cfd_solver
 * @param interior Cell counts of a field inside its walls.
 * @return The cell counts once a layer is added on each side of every axis.
 */
inline XYZ<int> paddedExtents(const XYZ<int>& interior) { return XYZ<int>(interior.x + 2, interior.y + 2, interior.z + 2); }

/**
 * @ingroup cfd_solver
 * @param padded Cell counts of a field with its wall layers.
 * @return The cell counts once the layer on each side of every axis is taken off.
 */
inline XYZ<int> interiorExtents(const XYZ<int>& padded) { return XYZ<int>(padded.x - 2, padded.y - 2, padded.z - 2); }

/**
 * @ingroup cfd_solver
 * @brief Adds the wall layers of a velocity component, which hold zero: the fluid does not slip at a wall.
 * @tparam Real Floating-point type of the cells given.
 * @param interior The component inside the walls.
 * @return The component with its layers, in double precision, which is what the original's file holds.
 */
template<typename Real>
HostField<double> velocityWithWalls(const HostField<Real>& interior) {
    const std::vector<Real> samples = ::velocityWithWalls(interior.view());
    return HostField<double>{std::vector<double>(samples.begin(), samples.end()), paddedExtents(interior.extents)};
}

/**
 * @ingroup cfd_solver
 * @brief Adds the wall layers of the temperature, as the original's EVDbounds leaves them.
 * @tparam Real Floating-point type of the cells given.
 * @param interior The temperature deviation inside the walls.
 * @param boundaries The kind of wall on each axis: Dirichlet layers hold zero, Neumann layers a copy of the adjacent cell.
 * @return The temperature with its layers, in double precision.
 */
template<typename Real>
HostField<double> temperatureWithWalls(const HostField<Real>& interior, const WallBoundaries& boundaries) {
    const std::vector<Real> samples = ::scalarWithWalls(interior.view(), boundaries);
    return HostField<double>{std::vector<double>(samples.begin(), samples.end()), paddedExtents(interior.extents)};
}

/**
 * @ingroup cfd_solver
 * @brief Takes the wall layers off a field.
 * @tparam Real Floating-point type to return.
 * @param padded The field with its layers, at least 3 cells along every axis.
 * @return The cells inside the walls.
 */
template<typename Real>
HostField<Real> withoutWalls(const HostField<double>& padded) {
    HostField<Real> interior = HostField<Real>::zeros(interiorExtents(padded.extents));
    const size_t rowLength = (size_t)interior.extents.x;
    for (int k = 0; k < interior.extents.z; ++k) {
        for (int j = 0; j < interior.extents.y; ++j) {
            const size_t from = 1 + (size_t)padded.extents.x * ((size_t)(j + 1) + (size_t)padded.extents.y * (size_t)(k + 1));
            const size_t to = rowLength * ((size_t)j + (size_t)interior.extents.y * (size_t)k);
            std::transform(padded.cells.begin() + from, padded.cells.begin() + from + rowLength, interior.cells.begin() + to,
                           [](double value) { return (Real)value; });
        }
    }
    return interior;
}

} // namespace ghost_layers

#endif //CFDSOLVER_GHOSTLAYERS_H
