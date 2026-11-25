/**
 * @file GridInterpolation.h
 * @ingroup cfd_solver
 * @brief Moves a field from one grid to another by trilinear interpolation. Port of Mesh_Intrp.f90.
 *
 * The original's Mesh_Intrp program reads a restart file written on one grid and writes one for
 * another. For every point of the new grid it finds the cell of the old grid that holds it,
 * along each axis, and blends the eight corner values of that cell with weights proportional to
 * the opposite distances. This file does the same for one field at a time, with the same rules
 * for which positions each field sits at and where the search for the cell begins and ends:
 *
 * - The temperature and the pressure sit at the cell centres. So does a velocity component along
 *   the axes it is not staggered on; along its own axis it sits at the cell corners.
 * - The old arrays carry their wall layers, so a new point between the wall and the first old
 *   cell centre is blended from the wall value and that centre. The pressure has no wall layers.
 *   A new pressure point beyond the old pressure's first or last cell centre is extrapolated from
 *   the nearest two. The original has a fixed rule for the last point; for a first point that
 *   lies nearer the wall than the old grid's (a finer grid) its search runs past the end of
 *   its arrays, and what it then gives depends on what memory holds there.
 * - The new pressure is set to 0 wherever its magnitude is below 1e-10.
 *
 * Only the cells inside the new walls are computed, because those are the cells this program stores.
 * The mesh of each grid is generated from the run's own settings, so the old grid's cavity
 * ratios and mesh spacing are taken to be the new grid's, with only the number of intervals changed.
 * The original's Mesh_Intrp has its own copy of the tanh clustering with the strength fixed at 13.
 */

#ifndef CFDSOLVER_GRIDINTERPOLATION_H
#define CFDSOLVER_GRIDINTERPOLATION_H

#include "../fields/HostField.h"
#include "Mesh.h"

namespace grid_interpolation {

/// @brief Which field is interpolated; it decides where on the grid the field's values sit.
enum class Quantity { Temperature, Pressure, VelocityX, VelocityY, VelocityZ };

/**
 * @ingroup cfd_solver
 * @brief Interpolates one field from the old grid onto the new one.
 * @param quantity Which field.
 * @param from The field on the old grid, in double precision, as the original's arrays hold it:
 * with a wall layer on every side for the temperature and the velocity, without for the pressure.
 * @param oldGrid The old grid.
 * @param oldMesh The old grid's mesh.
 * @param newGrid The new grid.
 * @param newMesh The new grid's mesh.
 * @return The field's cells inside the walls of the new grid.
 * @throws std::invalid_argument if `from` does not have the extents the old grid gives the field.
 */
HostField<double> interpolate(Quantity quantity, const HostField<double>& from, const StaggeredGrid& oldGrid, const Mesh<double>& oldMesh,
                              const StaggeredGrid& newGrid, const Mesh<double>& newMesh);

/**
 * @ingroup cfd_solver
 * @param quantity Which field.
 * @param grid A grid.
 * @return The extents of the field as the original's arrays hold it on that grid: with wall layers for all but the pressure.
 */
XYZ<int> storedExtents(Quantity quantity, const StaggeredGrid& grid);

/**
 * @ingroup cfd_solver
 * @param quantity Which field.
 * @param grid A grid.
 * @return The extents of the field's cells inside the walls on that grid.
 */
XYZ<int> interiorExtents(Quantity quantity, const StaggeredGrid& grid);

} // namespace grid_interpolation

#endif //CFDSOLVER_GRIDINTERPOLATION_H
