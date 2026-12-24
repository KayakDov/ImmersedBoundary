/**
 * @file CfdEngines.cu
 * @ingroup cfd_solver
 * @brief Implementation of CfdEngines.
 */

#include "CfdEngines.h"

#include <stdexcept>
#include <string>

#include "EngineShares.h"
#include "../runs/ReadyForThreads.h"
#include "../runs/RunAtTheSameTime.h"
#include "src/cfdSolver/resources/ResourceEstimate.h"

namespace {

/// @return The GPUs of the engines.
/// @throws std::invalid_argument if the configuration lists none.
const std::vector<int>& gpusOfTheEngines(const SimulationConfig& config) {
    if (!config.lyapunov.gpuOfEachEngine) throw std::invalid_argument(std::string("CfdEngines needs ") + kEngineGpusSetting + ", and the configuration gives null");
    return *config.lyapunov.gpuOfEachEngine;
}

/// @return The configuration of the first engine, which is `config` with every field on the first GPU of the list, once this computer is known to have every GPU of it.
SimulationConfig configOfTheFirstEngine(const SimulationConfig& config) {
    const int firstGpu = gpusOfTheEngines(config).front();
    resource_estimate::requireTheGpus(config);
    return config.withEveryFieldOn(firstGpu);
}

} // namespace

template<typename Real>
CfdEngines<Real>::Helper::Helper(const SimulationConfig& config)
    : solver(config), hands(1, solver.gpuIndex()), stage(Vec<Real>::create(solver.stateSize(), hands[0])) {
    ready_for_threads::makeReady(hands[0]);
    solver.startingPoint(stage, hands[0]);
}

template<typename Real>
void CfdEngines<Real>::Helper::advance(std::vector<Iterator>& paths, const std::vector<size_t>& which, size_t steps) {
    for (const size_t path : which) advanceOne(paths[path].point(), steps);
}

template<typename Real>
void CfdEngines<Real>::Helper::advanceOne(Vec<Real> home, size_t steps) {
    stage.set(home, hands[0]);
    for (size_t step = 0; step < steps; ++step) solver.nextPoint(stage, stage, hands[0], Mat<Real>::empty());
    home.set(stage, hands[0]);
    hands[0].synch();
}

template<typename Real>
CfdEngines<Real>::CfdEngines(const SimulationConfig& config) : CfdTimeSequence<Real>(configOfTheFirstEngine(config)) {
    Handles hands(1, this->gpuIndex());
    ready_for_threads::makeReady(hands[0]);
    const std::vector<int>& gpus = gpusOfTheEngines(config);
    for (size_t engine = 1; engine < gpus.size(); ++engine) helpers_.push_back(std::make_unique<Helper>(config.withEveryFieldOn(gpus[engine])));
}

template<typename Real>
std::vector<std::function<void()>> CfdEngines<Real>::tasksToAdvance(std::vector<Iterator>& paths, const std::vector<std::vector<size_t>>& shares, size_t steps) const {
    std::vector<std::function<void()>> tasks = {[&paths, &shares, steps] { for (const size_t path : shares[0]) paths[path].advance(steps); }};
    for (size_t helper = 0; helper < helpers_.size(); ++helper)
        tasks.push_back([&paths, &shares, steps, this, helper] { helpers_[helper]->advance(paths, shares[helper + 1], steps); });
    return tasks;
}

/**
 * The paths of the other engines are made ready before the engines start: the work that was enqueued on their handles, which the first engine's GPU does, is waited for, because the
 * engine that steps a path reads it on a stream of its own, which nothing orders after those handles.
 */
template<typename Real>
void CfdEngines<Real>::advanceTogether(std::vector<Iterator>& paths, size_t steps) const {
    const std::vector<std::vector<size_t>> shares = engine_shares::pathsOfEachEngine(paths.size(), engines());
    for (size_t engine = 1; engine < shares.size(); ++engine)
        for (const size_t path : shares[engine]) paths[path].handle().synch();
    run_at_the_same_time::runAll(tasksToAdvance(paths, shares, steps));
}

template class CfdEngines<double>;
template class CfdEngines<float>;
