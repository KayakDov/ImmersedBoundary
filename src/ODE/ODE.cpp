/**
 * @file ODE.cpp
 * @brief Allocation-free classical (4-stage) RK4 implementation for ODE.
 */

#include "ODE.h"
#include "deviceArrays/headers/Singleton.h"
#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/Mat.h"
#include <stdexcept>

template<typename Real>
ODE<Real>::ODE(Real stepSize, Handle& hand)
    : deviceScalars(SimpleArray<Real>::create(4, hand)),
      deviceStepSizeOver6(deviceScalars.get(2)),
      deviceStepSizeOver3(deviceScalars.get(1)),
      deviceStepSizeOver2(deviceScalars.get(0)),
      deviceStepSize(deviceScalars.get(3)),
      hostStepSize(stepSize) {
    deviceStepSizeOver2.set(stepSize / 2, hand);
    deviceStepSizeOver3.set(stepSize / 3, hand);
    deviceStepSizeOver6.set(stepSize / 6, hand);
    deviceStepSize.set(stepSize, hand);
    hand.synch();
}

template<typename Real>
void ODE<Real>::rungeKutta4(Real t, const Vec<Real>& x, Vec<Real> dst, Mat<Real> scratch, Handle& hand) const {
    scratch.fill(0, hand);
    auto runningSum = scratch.col(0), slopeA = scratch.col(1), slopeB = scratch.col(2);
    const auto addStage = [&](Real time, Vec<Real> slope, Vec<Real> previousSlope, const Singleton<Real>& stepOfPreviousSlope, const Singleton<Real>& weight) {
        dxdt(time, x, slope, previousSlope, stepOfPreviousSlope, hand);
        runningSum.add(slope, &weight, &hand);
    };
    addStage(t, slopeA, slopeB, deviceStepSizeOver2, deviceStepSizeOver6);
    addStage(t + hostStepSize / 2, slopeB, slopeA, deviceStepSizeOver2, deviceStepSizeOver3);
    addStage(t + hostStepSize / 2, slopeA, slopeB, deviceStepSizeOver2, deviceStepSizeOver3);
    addStage(t + hostStepSize, slopeB, slopeA, deviceStepSize, deviceStepSizeOver6);
    const auto one = GPUScalar<Real>::get(1, hand);
    dst.setSum(runningSum, x, one, one, &hand);
}

template class ODE<float>;
template class ODE<double>;
