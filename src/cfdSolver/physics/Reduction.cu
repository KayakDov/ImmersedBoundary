/**
 * @file Reduction.cu
 * @ingroup cfd_solver
 * @brief Implementation of Reduction.
 */

#include "Reduction.h"

#include "Diagnostics.cuh"
#include "KernelLaunch.h"

template<typename Real>
Reduction<Real>::Reduction(Handle& hand) : hand_(hand), result_(Singleton<Real>::create(hand)) {}

template<typename Real>
Reduction<Real>::Reduction(Handle& hand, Singleton<Real> result) : hand_(hand), result_(std::move(result)) {}

template<typename Real>
void Reduction<Real>::launchMaxRelativeDifference(FieldView<Real> newer, FieldView<Real> older) {
    result_.fill(Real(0), hand_);
    launchPerCell<Real>(newer.extents(), hand_, maxRelativeDifferenceKernel<Real>, newer, older, result_.data());
}

template<typename Real>
void Reduction<Real>::launchMaxAbsoluteValue(FieldView<Real> field) {
    result_.fill(Real(0), hand_);
    launchPerCell<Real>(field.extents(), hand_, maxAbsoluteValueKernel<Real>, field, result_.data());
}

template<typename Real>
void Reduction<Real>::launchKineticEnergy(XYZ<FieldView<Real>> velocity, Spacing<Real> spacing, XYZ<int> extents) {
    result_.fill(Real(0), hand_);
    launchPerCell<Real>(extents, hand_, kineticEnergyKernel<Real>, velocity, spacing, extents, result_.data());
}

template<typename Real>
void Reduction<Real>::launchNusselt(FieldView<Real> temperature, WallBoundaries bc, Spacing<Real> spacing) {
    result_.fill(Real(0), hand_);
    launchPerCell<Real>(XYZ<int>(1, temperature.extents().y, temperature.extents().z), hand_, nusseltKernel<Real>, temperature, bc, spacing,
                        temperature.extents().y, temperature.extents().z, result_.data());
}

template<typename Real>
void Reduction<Real>::launchNusseltMiddle(FieldView<Real> temperature, WallBoundaries bc, Spacing<Real> spacing, int midplaneY) {
    result_.fill(Real(0), hand_);
    launchPerCell<Real>(XYZ<int>(temperature.extents().z, 1, 1), hand_, nusseltMiddleKernel<Real>, temperature, bc, spacing, midplaneY,
                        temperature.extents().z, result_.data());
}

template<typename Real>
Real Reduction<Real>::result() {
    return result_.get(hand_);
}

template class Reduction<double>;
template class Reduction<float>;
