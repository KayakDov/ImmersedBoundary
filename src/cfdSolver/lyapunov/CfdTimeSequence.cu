/**
 * @file CfdTimeSequence.cu
 * @ingroup cfd_solver
 * @brief Implementation of CfdTimeSequence.
 */

#include "CfdTimeSequence.h"

#include <set>
#include <stdexcept>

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
    simulation_.initialize();
    simulation_.copyStateTo(point, hand);
    hand.synch();
}

/// The copy in and the copy out each wait for `hand`: the solver's fields are the one place that every path steps in, so a path that left its copy out unfinished could be written over by the next path's copy in.
template<typename Real>
void CfdTimeSequence<Real>::nextPoint(const Vec<Real>& currentPoint, Vec<Real> nextPoint, Handle& hand, Mat<Real>) const {
    simulation_.copyStateFrom(currentPoint, hand);
    hand.synch();
    simulation_.takeBareStep();
    simulation_.copyStateTo(nextPoint, hand);
    hand.synch();
}

template class CfdTimeSequence<double>;
template class CfdTimeSequence<float>;
