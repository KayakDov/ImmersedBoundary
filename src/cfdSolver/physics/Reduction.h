/**
 * @file Reduction.h
 * @ingroup cfd_solver
 * @brief Host side of the reduction kernels in Diagnostics.cuh.
 */

#ifndef CFDSOLVER_REDUCTION_H
#define CFDSOLVER_REDUCTION_H

#include "Operators.cuh"
#include "deviceArrays/headers/Singleton.h"
#include "deviceArrays/headers/Support/KernelPrep.cuh"
#include "deviceArrays/headers/handle.h"

/**
 * @ingroup cfd_solver
 * @brief Reduces a field to one number on a stream, and brings that number to the host.
 *
 * A launch returns at once; result() waits. Launch on several streams first and read
 * afterwards, and the reductions overlap. One launch may be pending per Reduction.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class Reduction {
public:
    /// @param hand The stream the reductions run on. The result lives on its GPU.
    explicit Reduction(Handle& hand);

    /**
     * @brief Reduces on `hand` into a scalar the caller provides, such as a slot of a ResultBatch.
     * @param hand The stream the reductions run on.
     * @param result A device scalar on `hand`'s GPU that no other reduction writes.
     */
    Reduction(Handle& hand, Singleton<Real> result);

    /// @brief Launches the largest Diagnostics::relativeDifferenceCell(newer, older) over all cells.
    void launchMaxRelativeDifference(FieldView<Real> newer, FieldView<Real> older);

    /// @brief Launches the largest |field| over all cells.
    void launchMaxAbsoluteValue(FieldView<Real> field);

    /**
     * @brief Launches the total kinetic energy.
     * @param velocity Velocity components (x, y, z).
     * @param spacing Mesh spacing.
     * @param extents Cell-centred cell counts (x, y, z).
     */
    void launchKineticEnergy(XYZ<FieldView<Real>> velocity, Spacing<Real> spacing, XYZ<int> extents);

    /// @brief Launches the sum of Diagnostics::nusseltCell over the x = 0 wall.
    void launchNusselt(FieldView<Real> temperature, WallBoundaries bc, Spacing<Real> spacing);

    /// @brief Launches the sum of Diagnostics::nusseltMiddleCell over the line y = midplaneY of the x = 0 wall.
    void launchNusseltMiddle(FieldView<Real> temperature, WallBoundaries bc, Spacing<Real> spacing, int midplaneY);

    /// @return The launched reduction's value, once it has finished.
    Real result();

private:
    /// @brief Zeroes the result for a new launch. @return The geometry for one thread per cell of `extents`.
    KernelPrep begin(const XYZ<int>& extents);

    Handle& hand_;
    Singleton<Real> result_;
};

#endif //CFDSOLVER_REDUCTION_H
