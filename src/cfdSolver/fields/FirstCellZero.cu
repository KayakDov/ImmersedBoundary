/**
 * @file FirstCellZero.cu
 * @ingroup cfd_solver
 * @brief Implementation of FirstCellZero.
 */

#include "FirstCellZero.h"

template<typename Real>
FirstCellZero<Real>::FirstCellZero(Handle& hand) : negativeFirst_(Singleton<Real>::create(hand)), hand_(&hand) {}

/**
 * The stream is passed as a `cudaStream_t` so that the library's add of a single value is the overload chosen, not its matrix add
 * that takes a `Handle`.
 */
template<typename Real>
void FirstCellZero<Real>::apply(const GpuField<Real>& field) {
    SimpleArray<Real> cells = field.array();
    negativeFirst_.set(cells.get(0), *hand_);
    negativeFirst_.mult(GPUScalar<Real>::get(-1, *hand_), hand_);
    const cudaStream_t stream = *hand_;
    cells.add(negativeFirst_, cells, stream);
}

template class FirstCellZero<double>;
template class FirstCellZero<float>;
