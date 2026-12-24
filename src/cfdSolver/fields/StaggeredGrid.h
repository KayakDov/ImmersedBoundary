/**
 * @file StaggeredGrid.h
 * @ingroup cfd_solver
 * @brief Where each field lives on the staggered grid, and how many cells it has.
 */

#ifndef CFDSOLVER_STAGGEREDGRID_H
#define CFDSOLVER_STAGGEREDGRID_H

#include "../config/SimulationConfig.h"
#include "BoundaryConditions.cuh"
#include "math/XYZ.cuh"

/**
 * @ingroup cfd_solver
 * @brief Cell counts (x, y, z) of every field on a grid of Nx by Ny by Nz intervals.
 *
 * Temperature and pressure sit at cell centres, Nx+1 by Ny+1 by Nz+1 of them. A field staggered
 * along an axis sits on the faces between those centres, so it has one cell fewer there.
 */
struct StaggeredGrid {
    XYZ<int> intervals; ///< (Nx, Ny, Nz).

    /// @param config The run's configuration.
    explicit StaggeredGrid(const SimulationConfig& config) : intervals(config.gridIntervals) {}

    /// @param intervals Grid intervals (Nx, Ny, Nz); for a grid that is not the run's, such as the one a restart file was written for.
    explicit StaggeredGrid(const XYZ<int>& intervals) : intervals(intervals) {}

    /// @return Extents of a cell-centred field: temperature, pressure and pressure correction.
    XYZ<int> cellCentred() const { return XYZ<int>(intervals.x + 1, intervals.y + 1, intervals.z + 1); }

    /// @return Extents of the velocity component along `axis` (0 = x, 1 = y, 2 = z), staggered along that axis.
    XYZ<int> velocity(size_t axis) const {
        XYZ<int> extents = cellCentred();
        --extents[axis];
        return extents;
    }

    /// @return Extents of the electric potential, staggered along x and z.
    XYZ<int> potential() const { return XYZ<int>(intervals.x, intervals.y + 1, intervals.z); }

    /// @return Per axis, whether a field of these extents is staggered there.
    XYZ<bool> staggered(const XYZ<int>& extents) const {
        return XYZ<bool>(extents.x == intervals.x, extents.y == intervals.y, extents.z == intervals.z);
    }
};

#endif //CFDSOLVER_STAGGEREDGRID_H
