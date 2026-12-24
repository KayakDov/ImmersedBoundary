/**
 * @file FieldSampling.h
 * @ingroup cfd_solver
 * @brief Fields as the output files show them: every cell plus the wall values around them.
 */

#ifndef CFDSOLVER_FIELDSAMPLING_H
#define CFDSOLVER_FIELDSAMPLING_H

#include <vector>

#include "../fields/BoundaryConditions.cuh"
#include "../setup/Mesh.h"
#include "Tecplot.h"

/**
 * @ingroup cfd_solver
 * @brief Evaluates `read(cell)` from index 0 to extent + 1 along each axis: the cells and one layer past each wall.
 * @param extents Cell counts along (x, y, z).
 * @param read Returns the value at an index, walls included.
 * @return The values, x fastest.
 */
template<typename Real, typename Read>
std::vector<Real> sampleWithWalls(const XYZ<int>& extents, Read&& read) {
    std::vector<Real> samples;
    samples.reserve((size_t)(extents.x + 2) * (size_t)(extents.y + 2) * (size_t)(extents.z + 2));
    XYZ<int> cell = XYZ<int>::fill(0);
    for (cell.z = 0; cell.z <= extents.z + 1; ++cell.z)
        for (cell.y = 0; cell.y <= extents.y + 1; ++cell.y)
            for (cell.x = 0; cell.x <= extents.x + 1; ++cell.x) samples.push_back(read(cell));
    return samples;
}

/// @return A no-slip velocity component with its wall values.
template<typename Real>
std::vector<Real> velocityWithWalls(FieldView<const Real> component) {
    return sampleWithWalls<Real>(component.extents(), [&](const XYZ<int>& cell) { return BoundaryConditions::readVelocity(component, cell); });
}

/// @return A field with the wall values its boundary kinds give it.
template<typename Real>
std::vector<Real> scalarWithWalls(FieldView<const Real> field, WallBoundaries boundaries) {
    return sampleWithWalls<Real>(field.extents(), [&](const XYZ<int>& cell) { return BoundaryConditions::readScalar(field, cell, boundaries); });
}

/// @brief Adds a profile that varies along x only to samples whose x count is the profile's length.
template<typename Real>
void addProfileAlongX(std::vector<Real>& samples, const std::vector<Real>& profile) {
    for (size_t sample = 0; sample < samples.size(); ++sample) samples[sample] += profile[sample % profile.size()];
}

/**
 * @ingroup cfd_solver
 * @brief Where a field's samples with walls lie.
 * @param mesh The mesh.
 * @param staggered Per axis, whether the field is staggered there.
 * @return Per axis, the cell corners where the field is staggered and the cell centres elsewhere.
 */
template<typename Real>
GridAxes<Real> axesWithWalls(const Mesh<Real>& mesh, const XYZ<bool>& staggered) {
    const auto along = [&](size_t axis) { return staggered[axis] ? mesh.nodes()[axis] : mesh.centres()[axis]; };
    return GridAxes<Real>(along(0), along(1), along(2));
}

/// @return Per axis, the cell centres without the walls: where a cell-centred field's own cells lie.
template<typename Real>
GridAxes<Real> cellCentreAxes(const Mesh<Real>& mesh) {
    const auto along = [&](size_t axis) {
        const std::vector<Real>& centres = mesh.centres()[axis];
        return std::vector<Real>(centres.begin() + 1, centres.end() - 1);
    };
    return GridAxes<Real>(along(0), along(1), along(2));
}

#endif //CFDSOLVER_FIELDSAMPLING_H
