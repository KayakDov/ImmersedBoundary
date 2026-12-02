/**
 * @file FirstCellZero.h
 * @ingroup cfd_solver
 * @brief Fixes the free constant of a field that is only defined up to a constant.
 */

#ifndef CFDSOLVER_FIRSTCELLZERO_H
#define CFDSOLVER_FIRSTCELLZERO_H

#include "GpuField.h"

/**
 * @ingroup cfd_solver
 * @brief Shifts a field so that its first stored cell is zero, as the original does to the electric potential.
 *
 * The first cell is copied on the GPU, negated and added to every cell, all on the stream the shifter was made with, so the host
 * never reads the field and nothing waits.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class FirstCellZero {
public:
    /// @param hand The stream and GPU of the fields this shifts; must outlive this object.
    explicit FirstCellZero(Handle& hand);

    /// @brief Subtracts the first cell of `field` from every cell of it, without waiting.
    /// @param field A field on the GPU of the stream this was made with.
    void apply(const GpuField<Real>& field);

private:
    Singleton<Real> negativeFirst_;
    Handle* hand_;
};

#endif //CFDSOLVER_FIRSTCELLZERO_H
