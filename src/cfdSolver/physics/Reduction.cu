/**
 * @file Reduction.cu
 * @ingroup cfd_solver
 * @brief Implementation of Reduction.
 */

#include "Reduction.h"

#include "Diagnostics.cuh"
#include "KernelLaunch.h"

namespace {

/// @brief Dynamic shared memory a block reduction of `Real` values needs.
template<typename Real>
size_t sharedBytes(const KernelPrep& threads) {
    return (size_t)threads.threadsPerBlock.x * threads.threadsPerBlock.y * threads.threadsPerBlock.z * sizeof(Real);
}

} // namespace

template<typename Real>
Reduction<Real>::Reduction(Handle& hand) : hand_(hand), result_(Singleton<Real>::create(hand)) {}

template<typename Real>
Reduction<Real>::Reduction(Handle& hand, Singleton<Real> result) : hand_(hand), result_(std::move(result)) {}

template<typename Real>
KernelPrep Reduction<Real>::begin(const XYZ<int>& extents) {
    result_.fill(Real(0), hand_);
    return threadPerCell(extents);
}

template<typename Real>
void Reduction<Real>::launchMaxRelativeDifference(FieldView<Real> newer, FieldView<Real> older) {
    const KernelPrep threads = begin(newer.extents());
    maxRelativeDifferenceKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, sharedBytes<Real>(threads), hand_>>>(
        newer, older, result_.data());
}

template<typename Real>
void Reduction<Real>::launchMaxAbsoluteValue(FieldView<Real> field) {
    const KernelPrep threads = begin(field.extents());
    maxAbsoluteValueKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, sharedBytes<Real>(threads), hand_>>>(
        field, result_.data());
}

template<typename Real>
void Reduction<Real>::launchKineticEnergy(XYZ<FieldView<Real>> velocity, Spacing<Real> spacing, XYZ<int> extents) {
    const KernelPrep threads = begin(extents);
    kineticEnergyKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, sharedBytes<Real>(threads), hand_>>>(
        velocity, spacing, extents, result_.data());
}

template<typename Real>
void Reduction<Real>::launchNusselt(FieldView<Real> temperature, WallBoundaries bc, Spacing<Real> spacing) {
    const KernelPrep threads = begin(XYZ<int>(1, temperature.extents().y, temperature.extents().z));
    nusseltKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, sharedBytes<Real>(threads), hand_>>>(
        temperature, bc, spacing, temperature.extents().y, temperature.extents().z, result_.data());
}

template<typename Real>
void Reduction<Real>::launchNusseltMiddle(FieldView<Real> temperature, WallBoundaries bc, Spacing<Real> spacing, int midplaneY) {
    const KernelPrep threads = begin(XYZ<int>(temperature.extents().z, 1, 1));
    nusseltMiddleKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, sharedBytes<Real>(threads), hand_>>>(
        temperature, bc, spacing, midplaneY, temperature.extents().z, result_.data());
}

template<typename Real>
Real Reduction<Real>::result() {
    return result_.get(hand_);
}

template class Reduction<double>;
template class Reduction<float>;
