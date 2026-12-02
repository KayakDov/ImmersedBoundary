/**
 * @file RunningTotal.cu
 * @ingroup cfd_solver
 * @brief Implementation of RunningTotal.
 */

#include "RunningTotal.h"

template<typename Real>
RunningTotal<Real>::RunningTotal(const GpuField<Real>& like, Handle& hand)
    : cells_(GpuField<Real>::allocate(like.extents(), hand)), scale_(Singleton<Real>::create(hand)), hand_(&hand) {}

template<typename Real>
void RunningTotal<Real>::add(const GpuField<Real>& source, Real scale) {
    scale_.set(scale, *hand_);
    SimpleArray<Real> total = cells_.array();
    total.add(source.array(), &scale_, hand_);
}

template<typename Real>
void RunningTotal<Real>::multiply(Real scale) {
    scale_.set(scale, *hand_);
    SimpleArray<Real> total = cells_.array();
    total.mult(scale_, hand_);
}

template class RunningTotal<double>;
template class RunningTotal<float>;
