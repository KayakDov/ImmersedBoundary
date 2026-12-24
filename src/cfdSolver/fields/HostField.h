/**
 * @file HostField.h
 * @ingroup cfd_solver
 * @brief Fields in host memory.
 */

#ifndef CFDSOLVER_HOSTFIELD_H
#define CFDSOLVER_HOSTFIELD_H

#include <algorithm>
#include <array>
#include <vector>

#include "BoundaryConditions.cuh"
#include "StaggeredGrid.h"

/**
 * @ingroup cfd_solver
 * @brief A field's cells in host memory.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct HostField {
    std::vector<Real> cells; ///< Cell values, x fastest.
    XYZ<int> extents;        ///< Cell counts along (x, y, z).

    /// @return A field of zeros with these extents.
    static HostField zeros(const XYZ<int>& extents) {
        return HostField{std::vector<Real>(cellCount(extents)), extents};
    }

    /// @return A read-only view, for the per-cell functions that kernels also use.
    FieldView<const Real> view() const { return FieldView<const Real>(cells.data(), extents); }

    /// @return The same field with every number converted to `To`.
    template<typename To>
    HostField<To> convertedTo() const {
        HostField<To> converted{std::vector<To>(cells.size()), extents};
        std::transform(cells.begin(), cells.end(), converted.cells.begin(), [](Real value) { return (To)value; });
        return converted;
    }
};

/**
 * @ingroup cfd_solver
 * @brief One time level of the temperature and the velocity, in host memory.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct HostFlow {
    HostField<Real> temperature;             ///< Cell-centred.
    XYZ<HostField<Real>> velocity; ///< Components along x, y, z, each staggered along its own axis.

    /// @return A flow of zeros with the extents `grid` gives each field.
    static HostFlow zeros(const StaggeredGrid& grid) {
        return {HostField<Real>::zeros(grid.cellCentred()),
                {HostField<Real>::zeros(grid.velocity(0)), HostField<Real>::zeros(grid.velocity(1)),
                 HostField<Real>::zeros(grid.velocity(2))}};
    }

    /// @return The same flow with every number converted to `To`.
    template<typename To>
    HostFlow<To> convertedTo() const {
        return {temperature.template convertedTo<To>(),
                {velocity[0].template convertedTo<To>(), velocity[1].template convertedTo<To>(), velocity[2].template convertedTo<To>()}};
    }
};

#endif //CFDSOLVER_HOSTFIELD_H
