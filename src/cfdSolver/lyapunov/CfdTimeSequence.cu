/**
 * @file CfdTimeSequence.cu
 * @ingroup cfd_solver
 * @brief Implementation of CfdTimeSequence.
 */

#include "CfdTimeSequence.h"

#include <set>
#include <stdexcept>

#include "../fields/ZeroMean.h"

namespace {

/**
 * @param config A run's configuration.
 * @return The GPU that holds every field of the run.
 * @throws std::invalid_argument if the fields are on more than one GPU: a point is one array, which one GPU holds.
 */
GpuIndex theOnlyGpuOf(const SimulationConfig& config) {
    const std::set<int> devices = config.fieldDevices();
    if (devices.size() != 1) throw std::invalid_argument("CfdTimeSequence: every field must be on one GPU, as the configuration for a computer with one GPU has it");
    return GpuIndex(static_cast<size_t>(*devices.begin()));
}

} // namespace

template<typename Real>
CfdTimeSequence<Real>::CfdTimeSequence(const SimulationConfig& config) : gpu_(theOnlyGpuOf(config)), simulation_(config) {}

template<typename Real>
void CfdTimeSequence<Real>::startingPoint(Vec<Real> point, Handle& hand) {
    startFlow();
    simulation_.copyStateTo(point, hand);
    hand.synch();
}

template<typename Real>
void CfdTimeSequence<Real>::copyIntoTheSolver(const Vec<Real>& point, Handle& hand) const {
    simulation_.copyStateFrom(point, hand);
    hand.synch();
}

/// The copy out waits for `hand`: the solver's fields are the one place that every path steps in, so a path that left its copy out unfinished could be written over by the next path's copy in.
template<typename Real>
void CfdTimeSequence<Real>::copyOutOfTheSolver(Vec<Real> point, Handle& hand) const {
    simulation_.copyStateTo(point, hand);
    hand.synch();
}

template<typename Real>
void CfdTimeSequence<Real>::nextPoint(const Vec<Real>& currentPoint, Vec<Real> nextPoint, Handle& hand, Mat<Real>) const {
    copyIntoTheSolver(currentPoint, hand);
    takeStepInTheSolver();
    copyOutOfTheSolver(nextPoint, hand);
}

template<typename Real>
void CfdTimeSequence<Real>::advancePoint(Vec<Real> point, size_t steps, Handle& hand, Mat<Real>) const {
    if (steps == 0) return;
    copyIntoTheSolver(point, hand);
    for (size_t stepIndex = 0; stepIndex < steps; ++stepIndex) takeStepInTheSolver();
    copyOutOfTheSolver(point, hand);
}

template<typename Real>
void CfdTimeSequence<Real>::projection(Vec<Real>& deviation, Handle& hand) const {
    subtractMean<Real>(simulation_.pressureOf(deviation), hand);
}

template class CfdTimeSequence<double>;
template class CfdTimeSequence<float>;
