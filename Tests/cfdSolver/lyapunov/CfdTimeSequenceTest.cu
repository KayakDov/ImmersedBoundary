/**
 * @file CfdTimeSequenceTest.cu
 * @brief GoogleTest verification of CfdTimeSequence, the solver's time step as a TimeSequence, of the copies between the solver's fields and an array that it rests on, of the
 * Lyapunov exponents measured through it, and of the file that asks for them.
 *
 * What a sequence's step does has a reference in the solver itself: a run of the configuration ends in a checkpoint, which holds the nine arrays of the state in a known order, and
 * the sequence, started from the same flow and stepped as often as the run stepped, must end in the same numbers. That one comparison covers the order of the nine arrays, which
 * level of each field is which, and the step. The other tests check what that comparison cannot: that paths which take turns do not disturb each other, that a step in place
 * is the same as a step to other storage, and that a measurement of the exponents depends on nothing but what it was asked.
 *
 * The runs need a CUDA device and skip themselves without one; the refusal of fields on more than one GPU needs none.
 *
 * CfdEngines, the sequence whose paths several solvers step at once, is tested here too, because it is a CfdTimeSequence and its tests use the same configuration and helpers: that
 * paths stepped together end where they end when one solver steps each, that a measurement shared between engines gives what one solver gives, and what is refused. Engines may share
 * a GPU, which is how a computer with one GPU tries them; the tests of engines on two GPUs skip themselves on a computer with one.
 *
 * The last suites are of the start-up that a measurement takes before its warm-up (the flow it hands over is that of a run of the start-up alone, and a measurement that takes it gives the
 * exponents of one that resumes from that flow), and of the stops at a flow that is not finite, which a checkpoint with a NaN in it makes: in the start-up, in the steps in single precision and in the warm-up.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "lyapunov/CfdEngines.h"
#include "lyapunov/CfdLyapunov.h"
#include "CfdSimulation.h"
#include "lyapunov/CfdTimeSequence.h"
#include "lyapunov/EngineShares.h"
#include "ODE/AttractorDim.h"
#include "ODE/LyapunovExponent.h"
#include "common/ArrayComparison.h"
#include "common/TemporaryFolder.h"
#include "fields/StaggeredGrid.h"
#include "setup/CheckpointIO.h"
#include "resources/MachineResources.h"
#include "resources/ResourceEstimate.h"
#include "resources/SpeedMeasurement.h"
#include "common/CapturedStreams.h"
#include "common/FileText.h"
#include "common/TemporaryFile.h"
#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "CommandResult.h"
#include "BlownUpFlow.h"
#include "ConfigInFolder.h"

namespace {

using cfd_commands::CommandResult;
using cfd_commands::runFile;
using cfd_configs::askingForRuns;
using cfd_configs::configInFolder;
using cfd_configs::runningAtTheSameTimeOn;
using cfd_configs::sayingToDo;
using resource_estimate::countGpus;
using test_arrays::cellsThatDiffer;
using test_arrays::largestRelativeDifference;
using test_files::TemporaryFile;
using test_files::TemporaryFolder;
using test_errors::runtimeErrorOf;
using test_streams::printedBy;
using test_text::contains;
using test_text::flat;
using test_text::occurrences;

/// A cavity of 4 by 5 by 6 intervals that runs for six steps, every field on GPU 0 and each starting from a constant of its own (kStartTemperature and the constants below).
constexpr const char* kConfigText = R"json({
  "grid_length": { "x": 4, "y": 5, "z": 6 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
  "mesh": { "apply_tanh_clustering_towards_walls": false },
  "numerics": { "total_time": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": "double" },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
  "gpu": {
    "temperature": { "gpu_index_that_holds_and_solves_this_field": 0 },
    "velocity": {
      "x": { "gpu_index_that_holds_and_solves_this_field": 0 },
      "y": { "gpu_index_that_holds_and_solves_this_field": 0 },
      "z": { "gpu_index_that_holds_and_solves_this_field": 0 }
    },
    "pressure": { "gpu_index_that_holds_and_solves_this_field": 0 },
    "electric_potential": { "gpu_index_that_holds_and_solves_this_field": 0 }
  }
})json";

constexpr double kStartTemperature = 0.05; ///< What the configuration starts the temperature from, in every cell.
constexpr double kStartVelocityX = 0.02;   ///< What it starts the x velocity from.
constexpr double kStartVelocityY = -0.03;  ///< What it starts the y velocity from.
constexpr double kStartVelocityZ = 0.04;   ///< What it starts the z velocity from.
constexpr double kStartPressure = 0.0;     ///< What it starts the pressure from.

const XYZ<int> kFieldExtents(3, 4, 5); ///< The extents of the field that the copy tests use.

/// @return The configuration that kConfigText describes, whose run would write into `folder`.
SimulationConfig configOf(const std::filesystem::path& folder) {
    return configInFolder(folder.string(), kConfigText);
}

/// @brief The test configuration, and the folder that a run of it writes into. Needs no GPU.
struct TestSetting {
    TemporaryFolder folder{"cfd_time_sequence_test_"}; ///< Emptied and removed with the setting.
    const SimulationConfig config; ///< The configuration, with its output folder inside `folder`.

    /// Makes the folder and reads the configuration.
    TestSetting() : config(configOf(folder.inside("run"))) {}
};

/// @return The numbers of `array`, once they have been copied to the host.
std::vector<double> hostCopyOf(const Vec<double>& array, Handle& hand) {
    std::vector<double> numbers(array.size());
    array.get(numbers.data(), hand);
    hand.synch();
    return numbers;
}

/// @return An array on the GPU that holds `numbers`, once the copy is done.
Vec<double> deviceCopyOf(const std::vector<double>& numbers, Handle& hand) {
    Vec<double> array = Vec<double>::create(numbers.size(), hand);
    array.set(numbers.data(), hand);
    hand.synch();
    return array;
}

/// @return A second array that holds what `point` holds, once the copy is done.
Vec<double> cloneOf(const Vec<double>& point, Handle& hand) {
    Vec<double> clone = Vec<double>::create(point.size(), hand);
    clone.set(point, hand);
    hand.synch();
    return clone;
}

/// @return The starting point of `sequence`, in an array on `hand`'s GPU.
Vec<double> startedPoint(CfdTimeSequence<double>& sequence, Handle& hand) {
    Vec<double> point = Vec<double>::create(sequence.stateSize(), hand);
    sequence.startingPoint(point, hand);
    return point;
}

/// @brief Steps `point` `times` times, in place, as a path through `sequence` does.
void stepTimes(const CfdTimeSequence<double>& sequence, Vec<double> point, Handle& hand, size_t times) {
    sequence.iterator(point, hand, Mat<double>::empty()).advance(times);
}

/// @brief The test configuration with a sequence of it and the handle that the sequence and its arrays are used with. Needs a GPU.
class Cavity : public TestSetting {
public:
    CfdTimeSequence<double> sequence; ///< The sequence of the configuration.
    Handle hand;                      ///< On GPU 0, where the configuration puts every field.

    /// Builds the solver of the configuration.
    Cavity() : sequence(config) {}

    /// @return The starting point of the sequence, in a new array.
    Vec<double> started() { return startedPoint(sequence, hand); }

    /// @return A new array that holds what `point` holds.
    Vec<double> clone(const Vec<double>& point) { return cloneOf(point, hand); }

    /// @return The numbers of `array`, on the host.
    std::vector<double> onHost(const Vec<double>& array) { return hostCopyOf(array, hand); }

    /// @brief Steps `point` `times` times, in place.
    void step(Vec<double> point, size_t times) { stepTimes(sequence, point, hand, times); }
};

/// Expects two arrays of numbers to be as long as each other and to agree, to a relative `tolerance` of the largest number in either; if they do not, says how far apart they are.
void expectSameNumbers(const std::vector<double>& a, const std::vector<double>& b, double tolerance) {
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(cellsThatDiffer(a, b, tolerance), 0u) << "of " << a.size() << " numbers; the largest difference is " << largestRelativeDifference(a, b) << " of the largest number, and the tolerance is " << tolerance;
}

/// Expects the points `a` and `b` to hold the same numbers, to rounding.
void expectSamePoints(Cavity& cavity, const Vec<double>& a, const Vec<double>& b) {
    expectSameNumbers(cavity.onHost(a), cavity.onHost(b), 1e-12);
}

/// @return Every array of `data`, one after the other, in the order that a checkpoint holds them.
std::vector<double> flattened(CheckpointData<double> data) {
    std::vector<double> numbers;
    data.forEachArray([&](const char*, const HostField<double>& array) { numbers.insert(numbers.end(), array.cells.begin(), array.cells.end()); });
    return numbers;
}

/// @return The nine arrays of the checkpoint that a run of `config` writes into its output folder, one after the other.
std::vector<double> checkpointState(const SimulationConfig& config) {
    const std::filesystem::path file = std::filesystem::path(config.outputDirectory) / "checkpoint.cfdc";
    return flattened(CheckpointIO::readData<double>(file.string(), StaggeredGrid(config)));
}

/// Runs `run` to its end without letting it print.
void runSilently(CfdSimulation<double>& run) { printedBy([&] { run.run(); }); }

/// @brief What a run of a configuration ends in.
struct RunEnd {
    int steps;                 ///< How many steps the run took.
    std::vector<double> state; ///< The nine arrays of its checkpoint, one after the other.
};

/// @return Where a run of `config` ends: the steps it took and its checkpoint.
RunEnd endOfARun(const SimulationConfig& config) {
    CfdSimulation<double> run(config);
    run.initialize();
    runSilently(run);
    return {run.stepsTaken(), checkpointState(config)};
}

/// @return Where `steps` steps from the starting point of the sequence of `cavity` end.
std::vector<double> stateAfter(Cavity& cavity, size_t steps) {
    Vec<double> point = cavity.started();
    cavity.step(point, steps);
    return cavity.onHost(point);
}

/// @return How many cells a field has whose extents are `extents`.
size_t cellsOf(const XYZ<int>& extents) { return HostField<double>::zeros(extents).cells.size(); }

/// @return The four fields of one level of the solution, in the order of a checkpoint, as how many cells each has and what the configuration starts it from.
std::vector<std::pair<size_t, double>> levelOf(const StaggeredGrid& grid) {
    return {{cellsOf(grid.cellCentred()), kStartTemperature},
            {cellsOf(grid.velocity(0)), kStartVelocityX},
            {cellsOf(grid.velocity(1)), kStartVelocityY},
            {cellsOf(grid.velocity(2)), kStartVelocityZ}};
}

/// @return The nine arrays of the state in the order of a checkpoint, as how many cells each has and what the configuration starts it from: the current level, the pressure, the old level.
std::vector<std::pair<size_t, double>> expectedArrays(const StaggeredGrid& grid) {
    std::vector<std::pair<size_t, double>> arrays = levelOf(grid);
    arrays.push_back({cellsOf(grid.cellCentred()), kStartPressure});
    const std::vector<std::pair<size_t, double>> old = levelOf(grid);
    arrays.insert(arrays.end(), old.begin(), old.end());
    return arrays;
}

/// Expects the `count` numbers of `state` from number `at` on to be `value`, every one.
void expectConstantArray(const std::vector<double>& state, size_t at, size_t count, double value) {
    ASSERT_LE(at + count, state.size());
    const auto first = state.begin() + static_cast<std::ptrdiff_t>(at);
    EXPECT_EQ(std::count(first, first + static_cast<std::ptrdiff_t>(count), value), static_cast<std::ptrdiff_t>(count)) << "the array that starts at number " << at;
}

/// Expects `state` to be the arrays of `expected`, one after the other, and nothing more.
void expectArraysInOrder(const std::vector<double>& state, const std::vector<std::pair<size_t, double>>& expected) {
    size_t at = 0;
    for (const auto& [count, value] : expected) {
        expectConstantArray(state, at, count, value);
        at += count;
    }
    EXPECT_EQ(at, state.size());
}

/// @brief A sequence that lets a test call projection(), which only a measurement does.
class OpenSequence : public CfdTimeSequence<double> {
public:
    using CfdTimeSequence<double>::projection;

    /// Builds the solver of the configuration.
    explicit OpenSequence(const SimulationConfig& config) : CfdTimeSequence<double>(config) {}
};

/// @return Where the pressure begins in a state of the cavity, which puts it after the four current levels, and how many numbers it has.
std::pair<size_t, size_t> pressurePlaceOf(const StaggeredGrid& grid) {
    const std::vector<std::pair<size_t, double>> arrays = expectedArrays(grid);
    const auto cells = [](size_t sum, const std::pair<size_t, double>& array) { return sum + array.first; };
    return {std::accumulate(arrays.begin(), arrays.begin() + 4, size_t(0), cells), arrays[4].first};
}

/// @return `state` with `raise` added to each number of the pressure.
std::vector<double> withThePressureRaised(std::vector<double> state, double raise, const StaggeredGrid& grid) {
    const auto [first, count] = pressurePlaceOf(grid);
    for (size_t at = first; at < first + count; ++at) state[at] += raise;
    return state;
}

/// @return The mean of the numbers of the pressure in `state`.
double pressureMeanOf(const std::vector<double>& state, const StaggeredGrid& grid) {
    const auto [first, count] = pressurePlaceOf(grid);
    const auto pressure = state.begin() + static_cast<std::ptrdiff_t>(first);
    return std::accumulate(pressure, pressure + static_cast<std::ptrdiff_t>(count), 0.0) / static_cast<double>(count);
}

/// Expects every number of `after` that is not the pressure's to be what it is in `before`, exactly.
void expectOtherNumbersAsTheyWere(const std::vector<double>& after, const std::vector<double>& before, const StaggeredGrid& grid) {
    const auto [first, count] = pressurePlaceOf(grid);
    for (size_t at = 0; at < before.size(); ++at)
        if (at < first || at >= first + count) EXPECT_EQ(after[at], before[at]) << "number " << at << " is not the pressure's";
}

/// Expects `after` to be `before` with the mean of the pressure taken out of each number of the pressure, and every other number as it was.
void expectOnlyThePressureMeanGone(const std::vector<double>& after, const std::vector<double>& before, const StaggeredGrid& grid) {
    expectOtherNumbersAsTheyWere(after, before, grid);
    expectSameNumbers(after, withThePressureRaised(before, -pressureMeanOf(before, grid), grid), 1e-12);
}

/// @return What one step from `point` gives, written to storage of its own; `point` is only read.
Vec<double> stepToOtherStorage(Cavity& cavity, const Vec<double>& point) {
    Vec<double> elsewhere = Vec<double>::create(cavity.sequence.stateSize(), cavity.hand);
    cavity.sequence.nextPoint(point, elsewhere, cavity.hand, Mat<double>::empty());
    return elsewhere;
}

/// Expects a step from `point` to other storage to leave `point` as it was.
void expectStepToOtherStorageLeavesThePoint(Cavity& cavity, const Vec<double>& point) {
    const std::vector<double> before = cavity.onHost(point);
    stepToOtherStorage(cavity, point);
    expectSameNumbers(cavity.onHost(point), before, 0.0);
}

/// @return What one step from `point` gives when it is taken in place.
std::vector<double> stepInPlace(Cavity& cavity, Vec<double> point) {
    cavity.step(point, 1);
    return cavity.onHost(point);
}

/// @return A copy of `point` that has been stepped `times` times on its own.
Vec<double> steppedAlone(Cavity& cavity, const Vec<double>& point, size_t times) {
    Vec<double> alone = cavity.clone(point);
    cavity.step(alone, times);
    return alone;
}

/// Expects the point `start` stepped `steps` times to be what it is when `raise` is added to its pressure first, plus `raise` on the pressure.
void expectRaisedPressureStays(Cavity& cavity, const Vec<double>& start, double raise, size_t steps) {
    const StaggeredGrid grid(cavity.config);
    const Vec<double> raised = deviceCopyOf(withThePressureRaised(cavity.onHost(start), raise, grid), cavity.hand);
    const std::vector<double> plain = cavity.onHost(steppedAlone(cavity, start, steps));
    expectSameNumbers(cavity.onHost(steppedAlone(cavity, raised, steps)), withThePressureRaised(plain, raise, grid), 1e-12);
}

/// @return A copy of `point` that has been stepped `times` times, with a call of nextPoint() for each step, which copies the flow into the solver and out of it at every one.
Vec<double> steppedByNextPoint(Cavity& cavity, const Vec<double>& point, size_t times) {
    Vec<double> stepped = cavity.clone(point);
    for (size_t step = 0; step < times; ++step) cavity.sequence.nextPoint(stepped, stepped, cavity.hand, Mat<double>::empty());
    return stepped;
}

/// Steps `a` and `b` `turns` times each, `stepsPerTurn` steps of each in turn.
void stepInTurns(Cavity& cavity, Vec<double> a, Vec<double> b, size_t turns, size_t stepsPerTurn) {
    for (size_t turn = 0; turn < turns; ++turn) {
        cavity.step(a, stepsPerTurn);
        cavity.step(b, stepsPerTurn);
    }
}

/// Expects `a` and `b`, stepped in `turns` turns of `stepsPerTurn` steps each, to end where they end when each is stepped alone the same number of steps.
void expectTurnsAgreeWithAlone(Cavity& cavity, const Vec<double>& a, const Vec<double>& b, size_t turns, size_t stepsPerTurn) {
    Vec<double> turnsA = cavity.clone(a), turnsB = cavity.clone(b);
    stepInTurns(cavity, turnsA, turnsB, turns, stepsPerTurn);
    expectSamePoints(cavity, turnsA, steppedAlone(cavity, a, turns * stepsPerTurn));
    expectSamePoints(cavity, turnsB, steppedAlone(cavity, b, turns * stepsPerTurn));
}

/// @return `count` numbers that differ from one another.
std::vector<double> distinctNumbers(size_t count) {
    std::vector<double> numbers(count);
    for (size_t i = 0; i < count; ++i) numbers[i] = std::sin(0.7 * static_cast<double>(i)) + 2.0;
    return numbers;
}

/// @return A field of kFieldExtents that holds `numbers`, once they are copied in from an array.
GpuField<double> fieldHolding(const std::vector<double>& numbers, Handle& hand) {
    GpuField<double> field = GpuField<double>::allocate(kFieldExtents, hand);
    const Vec<double> source = deviceCopyOf(numbers, hand);
    field.copyFrom(source, hand);
    hand.synch();
    return field;
}

/// Expects `field`, which was given `numbers`, to hand them back to the host and to an array.
void expectFieldHolds(const GpuField<double>& field, const std::vector<double>& numbers, Handle& hand) {
    expectSameNumbers(field.download(hand).cells, numbers, 0.0);
    Vec<double> back = Vec<double>::create(numbers.size(), hand);
    field.copyTo(back, hand);
    expectSameNumbers(hostCopyOf(back, hand), numbers, 0.0);
}

/// Expects `field` to refuse an array of another length, whether it is to be copied into the field or out of it.
void expectCopiesRefused(GpuField<double>& field, Vec<double> wrongLength, Handle& hand) {
    EXPECT_THROW(field.copyFrom(wrongLength, hand), std::invalid_argument);
    EXPECT_THROW(field.copyTo(wrongLength, hand), std::invalid_argument);
}

/// @return The exponents of the test configuration over a short run, `count` of them asked for.
LyapunovResult measuredFor(const SimulationConfig& config, size_t count) { return measureLyapunov(config, {count, 4, 25, 1e-6, 10, 0}); }

/// @return Three exponents of the test configuration over a short run.
LyapunovResult threeExponentsOf(const SimulationConfig& config) { return measureLyapunov(config, {3, 3, 20, 1e-6, 5, 0}); }

/// @return The exponents of the test configuration over the short run of measuredFor(), `count` of them asked for, with every number of the solver in single precision and deviations of length 1e-2, which single precision can tell from the flow.
LyapunovResult measuredInSinglePrecisionFor(const SimulationConfig& config, size_t count) {
    return measureLyapunov(config.withPrecision(Precision::Single), {count, 4, 25, 1e-2, 10, 0});
}

/// Expects `value` to be within `relative` of the size of `reference` from it, and a little more than rounding allows.
void expectNearRelative(double value, double reference, double relative) {
    EXPECT_NEAR(value, reference, relative * std::fabs(reference) + 1e-9);
}

/// @return kConfigText with the settings of a measurement of one exponent over 2 intervals of 3 steps, with no warm-up, which are what ask the program to measure, and with the total time of those 6 steps
/// in place of the time of the 5.5 that kConfigText runs for.
std::string askingToMeasureTheLyapunovExponents() {
    std::string text = kConfigText;
    const std::string fiveAndAHalfSteps = "5.5e-4";
    text.replace(text.find(fiveAndAHalfSteps), fiveAndAHalfSteps.size(), "6e-4");
    text.insert(text.find('{') + 1, R"(
  "lyapunov_exponents": { "number_of_exponents_to_find": 1, "time_steps_per_interval": 3,
                          "perturbation_length": 1e-6, "warm_up_time_steps_before_measuring": 0 },)");
    return text;
}

/// @return What askingToMeasureTheLyapunovExponents() says, with a warm-up of 10 steps, the first 4 of them taken in single precision.
std::string askingToMeasureWithAWarmUpInSinglePrecision() {
    std::string text = askingToMeasureTheLyapunovExponents();
    const std::string warmUp = "\"warm_up_time_steps_before_measuring\": 0";
    text.replace(text.find(warmUp), warmUp.size(), "\"warm_up_time_steps_before_measuring\": 10, \"warm_up_time_steps_taken_in_single_precision\": 4");
    return text;
}

/// @return The flow of a solver of `config` with its numbers in single precision, started as a run starts it and stepped `steps` times.
std::vector<float> flowOfASolverInSinglePrecisionAfter(const SimulationConfig& config, size_t steps) {
    CfdTimeSequence<float> sequence(config.withPrecision(Precision::Single));
    Handles hands(1, sequence.gpuIndex());
    Vec<float> point = Vec<float>::create(sequence.stateSize(), hands[0]);
    sequence.startingPoint(point, hands[0]);
    sequence.advancePoint(point, steps, hands[0], Mat<float>::empty());
    return point.toHost(hands[0]);
}

/// @return `numbers` as numbers of double precision.
std::vector<double> asDoubles(const std::vector<float>& numbers) { return std::vector<double>(numbers.begin(), numbers.end()); }

/// @return What askingToMeasureTheLyapunovExponents() says, with the list of the GPUs of the engines, written as `gpus` such as "[0, 0]", added to its lyapunov_exponents section as earlier versions gave it, lyapunov_exponents.gpu_of_each_engine, which the loader reads as program.use_gpus and which leaves out the places of the fields that the file gives.
std::string askingToMeasureOnEnginesAt(const std::string& gpus) {
    std::string text = askingToMeasureTheLyapunovExponents();
    const std::string lastSetting = "\"warm_up_time_steps_before_measuring\": 0";
    text.insert(text.find(lastSetting) + lastSetting.size(), ", \"gpu_of_each_engine\": " + gpus);
    return text;
}

/// @return What askingToMeasureTheLyapunovExponents() says, with a start-up of four steps at half the time step, and the settings that end the measurement once its latest 2 estimates, kept every interval,
/// differ by less than 0.001, as the file of an experiment gives them.
std::string askingToMeasureAfterAStartUpAndToEndWhenTheEstimatesSettle() {
    std::string text = askingToMeasureTheLyapunovExponents();
    const std::string noResidual = "\"stop_early_when_largest_residual_is_below\": 0";
    text.replace(text.find(noResidual), noResidual.size(), "\"stop_early_when_largest_residual_is_below\": 1e-3, \"start_up_time_step_size\": 5e-5, \"start_up_total_time\": 1.75e-4");
    const std::string lastSetting = "\"warm_up_time_steps_before_measuring\": 0";
    text.insert(text.find(lastSetting) + lastSetting.size(), ", \"compare_estimates_every_this_many_intervals\": 1, \"number_of_estimates_compared\": 2");
    return text;
}

/// @return What the report of the measurement that askingToMeasureTheLyapunovExponents() asks for must say, for a file at `path`.
std::vector<std::string> partsOfTheShortReport(const std::string& path) {
    return {"Measuring 1 exponents takes 12 steps of the solver", "Lyapunov exponents of the flow in " + path, "lambda 1 = ", "Kaplan-Yorke dimension"};
}

/// @return `text`, a configuration, with the setting that has a measurement write its progress after every `every` intervals, given in an output section added at its start.
std::string writingTheProgressEvery(std::string text, int every) {
    text.insert(text.find('{') + 1, "\n  \"output\": { \"write_lyapunov_progress_every_this_many_intervals\": " + std::to_string(every) + " },");
    return text;
}

/// @return The lines of the progress file at `path` that report something, those that do not begin with "#", each as its words.
std::vector<std::vector<std::string>> reportsOfTheProgressFile(const std::filesystem::path& path) {
    std::vector<std::vector<std::string>> reports;
    std::istringstream lines(test_files::textOf(path));
    for (std::string line; std::getline(lines, line);)
        if (!line.empty() && line[0] != '#') reports.push_back(test_text::wordsOf(line));
    return reports;
}

/// @return How many states a measurement of `exponents` exponents keeps on the GPU, which the estimate counts.
size_t statesHeldBy(size_t exponents) { return LyapunovPlan{exponents, 1, 1, 1e-6, 0, 0}.statesHeld(); }

/// @return The configuration of askingToMeasureTheLyapunovExponents(), whose run would write into `folder`.
SimulationConfig measuringConfigOf(const std::filesystem::path& folder) { return configInFolder(folder.string(), askingToMeasureTheLyapunovExponents()); }

/// Expects the program to have succeeded, and to have printed every one of `parts`, however it wrapped them.
void expectSuccessThatPrints(const CommandResult& result, const std::vector<std::string>& parts) {
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_EQ(result.err, "");
    for (const std::string& part : parts) EXPECT_TRUE(contains(flat(result.out), flat(part))) << part << "\n" << result.out;
}

/// @return `config` with the engines of a measurement on `gpus`, one engine on each.
SimulationConfig withEngines(SimulationConfig config, const std::vector<int>& gpus) {
    config.lyapunov.gpuOfEachEngine = gpus;
    return config;
}

/// Sets `next` to the point of the flow of `sequence` that is three steps on from `previous`, once the copy and the steps are enqueued on `hand`.
void setThreeStepsOn(CfdTimeSequence<double>& sequence, Vec<double> next, const Vec<double>& previous, Handle& hand) {
    next.set(previous, hand);
    stepTimes(sequence, next, hand, 3);
}

/// @return `count` points of the flow of `sequence` that differ: its starting point, and then each one three steps after the one before. They are the columns of one block, as the points of a measurement are.
std::vector<Vec<double>> distinctPaths(CfdTimeSequence<double>& sequence, Handle& hand, size_t count) {
    const Mat<double> block = Mat<double>::create(sequence.stateSize(), count, hand);
    std::vector<Vec<double>> paths{block.col(0)};
    sequence.startingPoint(paths.back(), hand);
    for (size_t at = 1; at < count; ++at) {
        paths.push_back(block.col(at));
        setThreeStepsOn(sequence, paths[at], paths[at - 1], hand);
    }
    return paths;
}

/// @return A copy of each of the `points`, in storage of its own.
std::vector<Vec<double>> copiesOf(const std::vector<Vec<double>>& points, Handle& hand) {
    std::vector<Vec<double>> copies;
    for (const Vec<double>& point : points) copies.push_back(cloneOf(point, hand));
    return copies;
}

/// @return An iterator of `sequence` over each of the `points`, every one on `hand`.
std::vector<TimeSequence<double>::Iterator> iteratorsOver(const CfdTimeSequence<double>& sequence, const std::vector<Vec<double>>& points, Handle& hand) {
    std::vector<TimeSequence<double>::Iterator> iterators;
    for (const Vec<double>& point : points) iterators.push_back(sequence.iterator(point, hand, Mat<double>::empty()));
    return iterators;
}

/// Advances the `paths` of `engines` together `calls` times, each time by `steps` steps.
void advanceTogetherTimes(const CfdEngines<double>& engines, std::vector<TimeSequence<double>::Iterator>& paths, size_t calls, size_t steps) {
    for (size_t call = 0; call < calls; ++call) engines.advanceTogether(paths, steps);
}

/// Steps each of the points `alone` `steps` steps on the first engine, one engine and one path at a time, and expects each to hold what the same one of `together` holds.
void expectEachToAgreeWithSteppingAlone(CfdEngines<double>& engines, const std::vector<Vec<double>>& together, const std::vector<Vec<double>>& alone, Handle& hand, size_t steps) {
    for (size_t at = 0; at < together.size(); ++at) {
        stepTimes(engines, alone[at], hand, steps);
        expectSameNumbers(hostCopyOf(together[at], hand), hostCopyOf(alone[at], hand), 1e-12);
    }
}

/// Expects `count` distinct paths that `engines` advance together, `calls` times by `steps` steps, to end where they end when each is stepped alone `calls` times `steps` steps.
void expectTogetherAgreesWithAlone(CfdEngines<double>& engines, Handle& hand, size_t count, size_t calls, size_t steps) {
    const std::vector<Vec<double>> together = distinctPaths(engines, hand, count), alone = copiesOf(together, hand);
    std::vector<TimeSequence<double>::Iterator> paths = iteratorsOver(engines, together, hand);
    advanceTogetherTimes(engines, paths, calls, steps);
    expectEachToAgreeWithSteppingAlone(engines, together, alone, hand, calls * steps);
}

/// @return The numbers of each of the `points`, on the host.
std::vector<std::vector<double>> hostCopiesOf(const std::vector<Vec<double>>& points, Handle& hand) {
    std::vector<std::vector<double>> copies;
    for (const Vec<double>& point : points) copies.push_back(hostCopyOf(point, hand));
    return copies;
}

/// @return The numbers of the point that starts as `start`, after a solver of `config` with every field on GPU `gpu` has stepped it `steps` times. They pass through the host, so no copy between GPUs is involved.
std::vector<double> steppedOnGpu(const SimulationConfig& config, int gpu, const std::vector<double>& start, size_t steps) {
    CfdTimeSequence<double> sequence(config.withEveryFieldOn(gpu));
    Handle hand{GpuIndex(gpu)};
    Vec<double> point = deviceCopyOf(start, hand);
    stepTimes(sequence, point, hand, steps);
    return hostCopyOf(point, hand);
}

/// Expects the numbers `end` of the path called `which`, which an engine on GPU `gpu` stepped from `start`, to be those that a solver on that GPU gives when it steps `start` alone `steps` times.
void expectSteppedAsOnGpu(const std::string& which, const SimulationConfig& config, int gpu, const std::vector<double>& start, const std::vector<double>& end, size_t steps) {
    SCOPED_TRACE(which + ", which the engine on GPU " + std::to_string(gpu) + " stepped");
    expectSameNumbers(end, steppedOnGpu(config, gpu, start, steps), 1e-12);
}

/// Expects each path of the engines of `config` to end at `ends`, where a solver on the GPU of the engine that stepped it ends when it steps the path's `starts` alone `steps` times.
void expectEachToAgreeWithSteppingOnItsGpu(const SimulationConfig& config, const std::vector<std::vector<double>>& starts, const std::vector<std::vector<double>>& ends, size_t steps) {
    const std::vector<int>& gpus = *config.lyapunov.gpuOfEachEngine;
    const std::vector<std::vector<size_t>> shares = engine_shares::pathsOfEachEngine(ends.size(), gpus.size());
    for (size_t engine = 0; engine < shares.size(); ++engine)
        for (const size_t path : shares[engine]) expectSteppedAsOnGpu("path " + std::to_string(path), config, gpus[engine], starts[path], ends[path], steps);
}

/// Expects `count` distinct paths that `engines`, which `config` describes, advance together `calls` times by `steps` steps to end where a solver on the GPU of each path's engine ends when it steps the path alone.
void expectTogetherAgreesWithSolversOnTheGpus(CfdEngines<double>& engines, const SimulationConfig& config, Handle& hand, size_t count, size_t calls, size_t steps) {
    const std::vector<Vec<double>> together = distinctPaths(engines, hand, count);
    const std::vector<std::vector<double>> starts = hostCopiesOf(together, hand);
    std::vector<TimeSequence<double>::Iterator> paths = iteratorsOver(engines, together, hand);
    advanceTogetherTimes(engines, paths, calls, steps);
    expectEachToAgreeWithSteppingOnItsGpu(config, starts, hostCopiesOf(together, hand), calls * steps);
}

/// Expects the exponents and the dimension of `shared` to be those of `alone`, to far less than a different path or a stale state would change them.
void expectSameMeasurement(const LyapunovResult& shared, const LyapunovResult& alone) {
    ASSERT_EQ(shared.exponents.size(), alone.exponents.size());
    for (size_t at = 0; at < alone.exponents.size(); ++at) expectNearRelative(shared.exponents[at], alone.exponents[at], 1e-6);
    expectNearRelative(shared.dimension, alone.dimension, 1e-6);
}

} // namespace

/// A configuration that puts fields on two GPUs cannot be one array, and the refusal comes before anything is built, so that it needs no GPU.
TEST(CfdTimeSequenceTest, FieldsOnMoreThanOneGpuAreRefused) {
    EXPECT_THROW(CfdTimeSequence<double>{SimulationConfig()}, std::invalid_argument);
}

/// The state has one number for each cell of the nine fields, and the starting point lists them in the order of a checkpoint: each field holds the constant that the configuration starts it from.
TEST(CfdTimeSequenceTest, StartingPointHoldsTheNineFieldsInTheOrderOfACheckpoint) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    Cavity cavity;
    const std::vector<double> state = cavity.onHost(cavity.started());
    expectArraysInOrder(state, expectedArrays(StaggeredGrid(cavity.config)));
    EXPECT_EQ(cavity.sequence.stateSize(), state.size());
}

/// The sequence, started as a run is and stepped as often as the run stepped, ends in the checkpoint's numbers.
TEST(CfdTimeSequenceTest, StepsReachTheStateThatARunReaches) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    Cavity cavity;
    const RunEnd run = endOfARun(cavity.config);
    ASSERT_GT(run.steps, 0);
    expectSameNumbers(stateAfter(cavity, static_cast<size_t>(run.steps)), run.state, 1e-12);
}

/// A step to other storage leaves the point it stepped from as it was.
TEST(CfdTimeSequenceTest, AStepToOtherStorageLeavesThePointItSteppedFrom) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    Cavity cavity;
    expectStepToOtherStorageLeavesThePoint(cavity, cavity.started());
}

/// A step to other storage gives what a step in place gives.
TEST(CfdTimeSequenceTest, AStepToOtherStorageIsAStepInPlace) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    Cavity cavity;
    const Vec<double> point = cavity.started();
    const std::vector<double> elsewhere = cavity.onHost(stepToOtherStorage(cavity, point));
    expectSameNumbers(stepInPlace(cavity, cavity.clone(point)), elsewhere, 1e-12);
}

/// Two paths that take turns end where they end when each walks alone: the solver's fields are set afresh by every step.
TEST(CfdTimeSequenceTest, PathsThatTakeTurnsAreNotDisturbedByEachOther) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    Cavity cavity;
    const Vec<double> first = cavity.started();
    expectTurnsAgreeWithAlone(cavity, first, steppedAlone(cavity, first, 3), 2, 1);
}

/// Two paths that take turns of several steps each end where they end when each walks alone: the solver's fields are set afresh by every call, whatever the other path left in them.
TEST(CfdTimeSequenceTest, PathsThatTakeTurnsOfSeveralStepsAreNotDisturbedByEachOther) {
    Cavity cavity;
    const Vec<double> first = cavity.started();
    expectTurnsAgreeWithAlone(cavity, first, steppedAlone(cavity, first, 3), 2, 3);
}

/// Steps taken at once end where the same steps taken one at a time end: the flow that stays in the solver between steps is the flow that a copy out and back in gives.
TEST(CfdTimeSequenceTest, StepsTakenAtOnceEndWhereStepsTakenOneAtATimeEnd) {
    Cavity cavity;
    const Vec<double> start = cavity.started();
    expectSamePoints(cavity, steppedAlone(cavity, start, 5), steppedByNextPoint(cavity, start, 5));
}

/// No steps leave a point as it was.
TEST(CfdTimeSequenceTest, NoStepsLeaveAPointAsItWas) {
    Cavity cavity;
    const Vec<double> point = cavity.started();
    const std::vector<double> before = cavity.onHost(point);
    cavity.step(point, 0);
    expectSameNumbers(cavity.onHost(point), before, 0.0);
}

/// A constant added to the pressure stays in the flow through the steps, and nothing else of the flow notices it: the solver never changes the constant, which is why a measurement must not count it.
TEST(CfdTimeSequenceTest, AConstantAddedToThePressureStaysInTheFlowAndChangesNothingElse) {
    Cavity cavity;
    expectRaisedPressureStays(cavity, cavity.started(), 1.0, 5);
}

/// The projection of a deviation takes the mean out of its pressure and changes no other number.
TEST(CfdTimeSequenceTest, TheProjectionOfADeviationTakesTheMeanOutOfThePressureAndNothingElse) {
    TestSetting setting;
    OpenSequence sequence(setting.config);
    Handle hand;
    const std::vector<double> before = distinctNumbers(sequence.stateSize());
    Vec<double> deviation = deviceCopyOf(before, hand);
    sequence.projection(deviation, hand);
    expectOnlyThePressureMeanGone(hostCopyOf(deviation, hand), before, StaggeredGrid(setting.config));
}

/// A deviation of another length than the state's is refused by the projection.
TEST(CfdTimeSequenceTest, TheProjectionOfADeviationOfAnotherLengthIsRefused) {
    TestSetting setting;
    OpenSequence sequence(setting.config);
    Handle hand;
    Vec<double> tooShort = Vec<double>::create(sequence.stateSize() - 1, hand);
    EXPECT_THROW(sequence.projection(tooShort, hand), std::invalid_argument);
}

/// A point of another length than the state's is refused, before any of the fields is changed.
TEST(CfdTimeSequenceTest, APointOfAnotherLengthIsRefused) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    Cavity cavity;
    Vec<double> tooShort = Vec<double>::create(cavity.sequence.stateSize() - 1, cavity.hand);
    EXPECT_THROW(cavity.sequence.nextPoint(tooShort, tooShort, cavity.hand, Mat<double>::empty()), std::invalid_argument);
}

/// A field takes an array of its own length and gives one back.
TEST(GpuFieldArrayCopyTest, AnArrayGoesIntoAFieldAndComesBackOut) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    Handle hand;
    const std::vector<double> numbers = distinctNumbers(cellsOf(kFieldExtents));
    const GpuField<double> field = fieldHolding(numbers, hand);
    expectFieldHolds(field, numbers, hand);
}

/// An array of another length is refused in both directions.
TEST(GpuFieldArrayCopyTest, AnArrayOfAnotherLengthIsRefusedInBothDirections) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    Handle hand;
    GpuField<double> field = GpuField<double>::allocate(kFieldExtents, hand);
    expectCopiesRefused(field, Vec<double>::create(cellsOf(kFieldExtents) + 1, hand), hand);
}

/// The largest exponent does not depend on how many are asked for: the first perturbation is orthonormalized against nothing.
TEST(CfdLyapunovTest, TheLargestExponentDoesNotDependOnHowManyAreAskedFor) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    const std::vector<double> one = measuredFor(setting.config, 1).exponents, two = measuredFor(setting.config, 2).exponents;
    ASSERT_TRUE(one.size() == 1 && two.size() == 2);
    expectNearRelative(two[0], one[0], 1e-4);
}

/// Two measurements of the same plan agree: nothing of the first is left in the solver for the second.
TEST(CfdLyapunovTest, AMeasurementThatIsRepeatedGivesTheSameExponent) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    const std::vector<double> first = measuredFor(setting.config, 1).exponents;
    ASSERT_EQ(first.size(), 1u);
    expectNearRelative(measuredFor(setting.config, 1).exponents.at(0), first[0], 1e-9);
}

/// The dimension is that of the exponents the result holds, in whatever order a short run leaves them: they come largest first only once the run has settled.
TEST(CfdLyapunovTest, TheDimensionIsThatOfTheExponentsTheResultHolds) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    const LyapunovResult result = threeExponentsOf(setting.config);
    ASSERT_EQ(result.exponents.size(), 3u);
    EXPECT_DOUBLE_EQ(result.dimension, AttractorDim<double>::kaplanYorke(result.exponents));
}

/// The time that the exponents are averaged over is the length of the run, and the state is the one that the sequence has.
TEST(CfdLyapunovTest, TheResultSaysWhatWasMeasured) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    const LyapunovResult result = threeExponentsOf(setting.config);
    EXPECT_NEAR(result.timeMeasured, 3 * 20 * setting.config.timeStep, 1e-12);
    EXPECT_EQ(result.stateSize, CfdTimeSequence<double>(setting.config).stateSize());
}

/// @return Three exponents of the test configuration over at most 12 intervals of 20 steps, which end at the first look at which the latest 2 estimates, kept every 3 intervals, differ by less than `tolerance`.
LyapunovResult threeExponentsEndingWhenTheyAgreeWithin(const SimulationConfig& config, double tolerance) {
    LyapunovPlan plan{3, 12, 20, 1e-6, 5, 0};
    plan.settling = SettlingRule{3, 2, tolerance};
    return measureLyapunov(config, plan);
}

/// A measurement whose rule is met at its first full window ends there: it takes the intervals of that look, the time that it averages over is theirs, and no exponent is said not to have settled.
TEST(CfdLyapunovTest, AMeasurementWhoseEstimatesSettleEndsAtTheFirstLookThatFindsThemSettled) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    const LyapunovResult result = threeExponentsEndingWhenTheyAgreeWithin(setting.config, 1e9);
    EXPECT_EQ(result.intervalsTaken, 6u) << "the window of 2 estimates, kept every 3 intervals, is full at the second look";
    EXPECT_NEAR(result.timeMeasured, 6 * 20 * setting.config.timeStep, 1e-12);
    EXPECT_TRUE(result.comparedEstimates());
    EXPECT_EQ(result.settled, (std::vector<bool>{true, true, true}));
    EXPECT_EQ(result.spread.size(), 3u);
    EXPECT_FALSE(result.anyUnsettled());
}

/// A measurement whose rule is never met takes every interval and says that every exponent did not settle, which flags the dimension too.
TEST(CfdLyapunovTest, AMeasurementWhoseEstimatesNeverSettleTakesEveryIntervalAndSaysThatNoExponentSettled) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    const LyapunovResult result = threeExponentsEndingWhenTheyAgreeWithin(setting.config, 1e-30);
    EXPECT_EQ(result.intervalsTaken, 12u);
    EXPECT_NEAR(result.timeMeasured, 12 * 20 * setting.config.timeStep, 1e-12);
    EXPECT_EQ(result.settled, (std::vector<bool>{false, false, false}));
    EXPECT_TRUE(result.anyUnsettled());
    EXPECT_EQ(result.unsettledNames(), (std::vector<std::string>{"lambda 1", "lambda 2", "lambda 3"}));
}

/// The exponents of a measurement that ended early are those of a measurement as long, so ending early changes how long the measurement is and nothing else about it.
TEST(CfdLyapunovTest, TheExponentsOfAMeasurementThatEndedEarlyAreThoseOfAMeasurementOfThatManyIntervals) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    const LyapunovResult early = threeExponentsEndingWhenTheyAgreeWithin(setting.config, 1e9);
    const LyapunovResult plain = measureLyapunov(setting.config, {3, early.intervalsTaken, 20, 1e-6, 5, 0});
    ASSERT_EQ(early.exponents.size(), plain.exponents.size());
    for (size_t index = 0; index < plain.exponents.size(); ++index) expectNearRelative(early.exponents[index], plain.exponents[index], 1e-9);
}

/// A measurement without a rule takes every interval and says nothing of settling: it has no verdicts, no spreads, and no exponent that did not settle.
TEST(CfdLyapunovTest, AMeasurementWithoutARuleTakesEveryIntervalAndSaysNothingOfSettling) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    const LyapunovResult result = threeExponentsOf(setting.config);
    EXPECT_EQ(result.intervalsTaken, 3u);
    EXPECT_TRUE(result.settled.empty());
    EXPECT_TRUE(result.spread.empty());
    EXPECT_FALSE(result.comparedEstimates());
    EXPECT_FALSE(result.anyUnsettled());
}

/// The dimension lies between none and the count of exponents.
TEST(CfdLyapunovTest, TheDimensionLiesBetweenNoneAndTheCountOfExponents) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    const LyapunovResult result = threeExponentsOf(setting.config);
    EXPECT_GE(result.dimension, 0.0);
    EXPECT_LE(result.dimension, 3.0);
}

/// The flow that the steps in single precision hand over is the flow of a solver in single precision after those steps, converted to double precision as it is, and not the flow that they started from.
TEST(CfdLyapunovSinglePrecisionTest, TheFlowHandedOverIsTheFlowOfASolverInSinglePrecisionAfterTheSteps) {
    const TestSetting setting;
    const std::vector<double> handedOver = warmedUpInSinglePrecision<double>(setting.config, {1, 2, 3, 1e-6, 10, 4}, nullptr);
    const std::vector<double> reference = asDoubles(flowOfASolverInSinglePrecisionAfter(setting.config, 4));
    ASSERT_EQ(handedOver.size(), reference.size());
    EXPECT_LT(largestRelativeDifference(handedOver, reference), 1e-5);
    EXPECT_GT(largestRelativeDifference(handedOver, asDoubles(flowOfASolverInSinglePrecisionAfter(setting.config, 0))), 1e-6) << "four steps change the flow";
}

/// A plan that takes no steps in single precision hands over nothing, and builds no solver in single precision.
TEST(CfdLyapunovSinglePrecisionTest, APlanThatTakesNoStepsInSinglePrecisionHandsOverNothing) {
    const TestSetting setting;
    EXPECT_TRUE(warmedUpInSinglePrecision<double>(setting.config, {1, 2, 3, 1e-6, 10, 0}, nullptr).empty());
}

/// The steps are told after each stretch of as many steps as an interval has, for each interval that the progress is told after, the last stretch shorter if need be, counting from none.
TEST(CfdLyapunovSinglePrecisionTest, TheStepsAreToldAfterEachStretchCountingFromNone) {
    const TestSetting setting;
    std::vector<size_t> told;
    const LyapunovProgress progress{1, [&](size_t taken) { told.push_back(taken); }, [](size_t, const std::vector<double>&, double) {}};
    warmedUpInSinglePrecision<double>(setting.config, {1, 2, 3, 1e-6, 10, 7}, &progress);
    EXPECT_EQ(told, (std::vector<size_t>{3, 6, 7}));
}

/// A measurement that takes some of its warm-up in single precision tells the warm-up of both stages as one count, the steps of the second counted on from those of the first.
TEST(CfdLyapunovSinglePrecisionTest, AMeasurementTellsTheWarmUpOfBothStagesAsOneCount) {
    const TestSetting setting;
    std::vector<size_t> warmUp, intervals;
    const LyapunovProgress progress{1, [&](size_t taken) { warmUp.push_back(taken); }, [&](size_t done, const std::vector<double>&, double) { intervals.push_back(done); }};
    measureLyapunov(setting.config, {1, 2, 3, 1e-6, 10, 4}, progress);
    EXPECT_EQ(warmUp, (std::vector<size_t>{3, 4, 7, 10}));
    EXPECT_EQ(intervals, (std::vector<size_t>{1, 2}));
}

/// A measurement that takes some of its warm-up in single precision, or all of it, gives the result of any other: as many exponents, finite, of the same state and the same time.
TEST(CfdLyapunovSinglePrecisionTest, AMeasurementThatTakesSomeOrAllOfItsWarmUpInSinglePrecisionHasTheShapeOfAnyOther) {
    const TestSetting setting;
    const LyapunovResult plain = measureLyapunov(setting.config, {2, 3, 20, 1e-6, 10, 0});
    for (const size_t single : {6u, 10u}) {
        const LyapunovResult mixed = measureLyapunov(setting.config, {2, 3, 20, 1e-6, 10, single});
        ASSERT_EQ(mixed.exponents.size(), 2u) << single;
        for (const double exponent : mixed.exponents) EXPECT_TRUE(std::isfinite(exponent)) << single;
        EXPECT_EQ(mixed.stateSize, plain.stateSize) << single;
        EXPECT_DOUBLE_EQ(mixed.timeMeasured, plain.timeMeasured) << single;
    }
}

/// The largest exponent after a warm-up that began in single precision is that of the same warm-up in double precision, to far more than the rounding of single precision changes it: a flow that
/// is a few steps from its start has an exponent that depends smoothly on where it is.
TEST(CfdLyapunovSinglePrecisionTest, TheLargestExponentAfterAWarmUpThatBeganInSinglePrecisionIsThatOfTheWarmUpInDoublePrecision) {
    const TestSetting setting;
    const double plain = measureLyapunov(setting.config, {1, 3, 20, 1e-6, 10, 0}).exponents.at(0);
    const double mixed = measureLyapunov(setting.config, {1, 3, 20, 1e-6, 10, 6}).exponents.at(0);
    EXPECT_NEAR(mixed, plain, 1e-3 * std::max(1.0, std::fabs(plain))) << "with the warm-up in double precision, the exponent is " << plain;
}

/// A measurement with every number of the solver in single precision, which is what the precision of the configuration asks for, gives the result of any other: as many exponents, finite, of the same state and the same time.
TEST(CfdLyapunovInSinglePrecisionTest, AMeasurementHasTheShapeOfOneInDoublePrecision) {
    const TestSetting setting;
    const LyapunovResult single = measuredInSinglePrecisionFor(setting.config, 3), plain = measuredFor(setting.config, 3);
    ASSERT_EQ(single.exponents.size(), 3u);
    for (const double exponent : single.exponents) EXPECT_TRUE(std::isfinite(exponent));
    EXPECT_TRUE(std::isfinite(single.dimension));
    EXPECT_EQ(single.stateSize, plain.stateSize);
    EXPECT_DOUBLE_EQ(single.timeMeasured, plain.timeMeasured);
}

/// Two measurements of the same plan in single precision agree: nothing of the first is left in the solver for the second, and no work of the first is still on a stream during the second.
TEST(CfdLyapunovInSinglePrecisionTest, AMeasurementThatIsRepeatedGivesTheSameExponents) {
    const TestSetting setting;
    const std::vector<double> first = measuredInSinglePrecisionFor(setting.config, 2).exponents, second = measuredInSinglePrecisionFor(setting.config, 2).exponents;
    ASSERT_EQ(second.size(), first.size());
    for (size_t at = 0; at < first.size(); ++at) expectNearRelative(second[at], first[at], 1e-3);
}

/// The largest exponent in single precision does not depend on how many are asked for, as it does not in double precision: the first perturbation is orthonormalized against nothing.
TEST(CfdLyapunovInSinglePrecisionTest, TheLargestExponentDoesNotDependOnHowManyAreAskedFor) {
    const TestSetting setting;
    const std::vector<double> one = measuredInSinglePrecisionFor(setting.config, 1).exponents, two = measuredInSinglePrecisionFor(setting.config, 2).exponents;
    ASSERT_TRUE(one.size() == 1 && two.size() == 2);
    expectNearRelative(two[0], one[0], 1e-3);
}

/// A plan that asks for nothing is refused before anything is built, so that it needs no GPU.
TEST(CfdLyapunovTest, APlanThatAsksForNothingIsRefused) {
    const SimulationConfig config;
    EXPECT_THROW(measureLyapunov(config, {0, 4, 25, 1e-6, 10, 0}), std::invalid_argument);
    EXPECT_THROW(measureLyapunov(config, {1, 0, 25, 1e-6, 10, 0}), std::invalid_argument);
    EXPECT_THROW(measureLyapunov(config, {1, 4, 0, 1e-6, 10, 0}), std::invalid_argument);
    EXPECT_THROW(measureLyapunov(config, {1, 4, 25, 0.0, 10, 0}), std::invalid_argument);
}

/// A file that gives the settings, and says nothing of what to do with it or of the progress, measures the exponents in place of a run, prints them with the dimension, and makes no folder.
TEST(CfdLyapunovFileTest, AFileThatGivesTheSettingsMeasuresTheExponentsInPlaceOfARunAndWritesNothing) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_file_test_");
    const TemporaryFile file("cfd_lyapunov_file_test.json", askingToMeasureTheLyapunovExponents());
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    expectSuccessThatPrints(result, partsOfTheShortReport(file.path()));
    EXPECT_FALSE(contains(result.out, "was not run")) << "it measured, and a measurement is what the file asked for\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made"))) << "a measurement makes no output_<i> folder, nor the folder that would hold it";
}

/// A file that asks for the progress of the measurement makes a folder of its own, tells where the progress is written, and writes a line after each interval, a last line that holds
/// what the measurement found, and nothing in the folder but that file and a copy of the configuration.
TEST(CfdLyapunovFileTest, AFileThatAsksForTheProgressOfAMeasurementWritesItInAFolderOfItsOwnAsItGoes) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_progress_test_");
    const TemporaryFile file("cfd_lyapunov_progress_test.json", writingTheProgressEvery(askingToMeasureTheLyapunovExponents(), 1));
    const CommandResult result = runFile(file.path(), folders.path());
    expectSuccessThatPrints(result, partsOfTheShortReport(file.path()));
    expectSuccessThatPrints(result, {"Its progress is written to " + (folders.inside("output_1") / "Lyapunov.dat").string() + " after every 1 intervals, and nothing else is printed until it is done."});
    const std::vector<std::vector<std::string>> reports = reportsOfTheProgressFile(folders.inside("output_1") / "Lyapunov.dat");
    ASSERT_EQ(reports.size(), 3u) << "no warm-up, two intervals, and the last line";
    EXPECT_EQ(reports[0][0], "measuring");
    EXPECT_EQ(reports[0][3], "1");
    EXPECT_EQ(reports[1][0], "measuring");
    EXPECT_EQ(reports[1][3], "2");
    EXPECT_EQ(reports[2][0], "done");
    EXPECT_EQ(reports[2][3], "2");
}

/// The last interval's line and the last line of the file give the same exponent and dimension, since the exponents after all the intervals are what the measurement found, and the line of
/// the first interval gives the exponent of an average over that one alone.
TEST(CfdLyapunovFileTest, TheExponentsOfTheLastIntervalAreTheExponentsTheMeasurementFound) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_progress_test_");
    const TemporaryFile file("cfd_lyapunov_progress_last_test.json", writingTheProgressEvery(askingToMeasureTheLyapunovExponents(), 1));
    expectSuccessThatPrints(runFile(file.path(), folders.path()), partsOfTheShortReport(file.path()));
    const std::vector<std::vector<std::string>> reports = reportsOfTheProgressFile(folders.inside("output_1") / "Lyapunov.dat");
    ASSERT_EQ(reports.size(), 3u);
    EXPECT_EQ(reports[1][5], reports[2][5]) << "the one exponent after the last interval is the one that the measurement found";
    EXPECT_EQ(reports[1].back(), reports[2].back()) << "and so is the dimension";
}

/// A file that asks for the progress and for three runs makes a folder for each, with the progress of its own measurement in it, and ends with the table of the runs as before.
TEST(CfdLyapunovFileTest, AFileThatAsksForTheProgressAndForSeveralRunsWritesAFileInAFolderForEach) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_progress_test_");
    const TemporaryFile file("cfd_lyapunov_progress_runs_test.json", askingForRuns(writingTheProgressEvery(sayingToDo(askingToMeasureTheLyapunovExponents(), "run"), 1), 3));
    const CommandResult result = runFile(file.path(), folders.path());
    expectSuccessThatPrints(result, {"Run 1 of 3: no starting value is random", "Run 3 of 3: no starting value is random", "run dimension lambda 1", "mean", "deviation"});
    for (int run = 1; run <= 3; ++run) {
        const std::filesystem::path progress = folders.inside("output_" + std::to_string(run)) / "Lyapunov.dat";
        ASSERT_TRUE(std::filesystem::exists(progress)) << progress;
        EXPECT_EQ(reportsOfTheProgressFile(progress).back()[0], "done") << progress;
    }
}

/// A file that takes a start-up and ends each measurement once its estimates have settled, and that asks for two measurements at the same time with their progress written, as the file of the
/// experiment does, measures each of them after its start-up: the solver of the start-up is made from settings that compare no estimates, as the start-up has no residual to stop below.
TEST(CfdLyapunovFileTest, AFileThatTakesAStartUpAndEndsWhenTheEstimatesSettleMeasuresEachRunAfterItsStartUp) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_start_up_settle_test_");
    const std::string text = writingTheProgressEvery(sayingToDo(askingToMeasureAfterAStartUpAndToEndWhenTheEstimatesSettle(), "run"), 1);
    const TemporaryFile file("cfd_lyapunov_start_up_settle_test.json", runningAtTheSameTimeOn(askingForRuns(text, 2), "[0, 0]"));
    const CommandResult result = runFile(file.path(), folders.path());
    expectSuccessThatPrints(result, {"The start-up takes 4 more steps", "Lyapunov exponents of the flow in " + file.path() + ", from 2 runs, per unit of simulated time"});
    EXPECT_EQ(occurrences(result.out, "lambda 1 = "), 2) << "each run has the report of its own\n" << result.out;
    for (int run = 1; run <= 2; ++run) {
        const std::filesystem::path progress = folders.inside("output_" + std::to_string(run)) / "Lyapunov.dat";
        ASSERT_TRUE(std::filesystem::exists(progress)) << progress;
        EXPECT_EQ(reportsOfTheProgressFile(progress).back()[0], "done") << progress;
    }
}

/// A file that asks for no progress makes no folder and no file, which is what every earlier file got.
TEST(CfdLyapunovFileTest, AFileThatAsksForNoProgressMakesNoFolder) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_progress_test_");
    const TemporaryFile file("cfd_lyapunov_no_progress_test.json", writingTheProgressEvery(askingToMeasureTheLyapunovExponents(), 0));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    expectSuccessThatPrints(result, partsOfTheShortReport(file.path()));
    EXPECT_TRUE(contains(flat(result.out), "Nothing is printed until they are done.")) << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

/// A file that takes some of the warm-up in single precision says so before it measures and in its report, and its progress file has a line after each stretch of both stages, with the
/// steps of the second counted on from those of the first: 4 steps in two stretches, 6 in two more, 2 intervals, and the last line.
TEST(CfdLyapunovFileTest, AFileThatTakesSomeOfTheWarmUpInSinglePrecisionTellsTheProgressOfBothStages) {
    const TemporaryFolder folders("cfd_lyapunov_single_precision_test_");
    const TemporaryFile file("cfd_lyapunov_single_precision_test.json", writingTheProgressEvery(askingToMeasureWithAWarmUpInSinglePrecision(), 1));
    const CommandResult result = runFile(file.path(), folders.path());
    expectSuccessThatPrints(result, {"Measuring 1 exponents takes 22 steps of the solver", "except the first 4 of the warm-up, which are taken in single precision and which it times too",
                                     "after 10 warm-up steps, the first 4 of them in single precision", "lambda 1 = "});
    const std::filesystem::path progress = folders.inside("output_1") / "Lyapunov.dat";
    EXPECT_TRUE(contains(flat(test_files::textOf(progress)), "the first 4 of them in single precision.")) << "the top of the progress file says it too";
    const std::vector<std::vector<std::string>> reports = reportsOfTheProgressFile(progress);
    ASSERT_EQ(reports.size(), 7u);
    const std::vector<std::string> stages = {"warm_up", "warm_up", "warm_up", "warm_up", "measuring", "measuring", "done"};
    const std::vector<std::string> steps = {"3", "4", "7", "10", "13", "16", "16"};
    for (size_t line = 0; line < reports.size(); ++line) {
        EXPECT_EQ(reports[line][0], stages[line]) << line;
        EXPECT_EQ(reports[line][1], steps[line]) << line;
    }
}

/// A file that takes some of the warm-up in single precision and says "check_settings" is told how long the steps in single precision take, beside the steps in the precision of the run.
TEST(CfdLyapunovFileTest, AFileThatTakesSomeOfTheWarmUpInSinglePrecisionAndSaysToCheckItsSettingsIsToldHowLongTheStepsInSinglePrecisionTake) {
    const TemporaryFolder folders("cfd_lyapunov_file_test_");
    const TemporaryFile file("cfd_lyapunov_single_speed_test.json", sayingToDo(askingToMeasureWithAWarmUpInSinglePrecision(), "check_settings"));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    expectSuccessThatPrints(result, {"The first 4 of the warm-up steps are taken in single precision (lyapunov_exponents.warm_up_time_steps_taken_in_single_precision)",
                                     "Single precision: the first 4 steps of the warm-up take ", " a step, the mean of ", " steps timed (the fastest took ", "and setting up that solver takes ",
                                     "The measurement: 22 steps, which are 10 of warm-up and then 2 paths times 2 intervals times 3 steps, so about "});
    EXPECT_FALSE(contains(result.out, "lambda 1")) << "nothing was measured\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

/// A file that says "check_settings" and asks for the progress lists Lyapunov.dat among the files that the measurement writes, takes the disk that it needs into account, and makes no folder.
TEST(CfdLyapunovFileTest, AFileThatAsksForTheProgressAndSaysToCheckItsSettingsIsToldWhatTheFileTakesAndMakesNoFolder) {
    const TemporaryFolder folders("cfd_lyapunov_progress_test_");
    const TemporaryFile file("cfd_lyapunov_progress_check_test.json", sayingToDo(writingTheProgressEvery(askingToMeasureTheLyapunovExponents(), 1), "check_settings"));
    const CommandResult result = runFile(file.path(), folders.path());
    expectSuccessThatPrints(result, {"Disk space for the progress of each measurement, in a new folder, output_<i>, in the folder the program is run from:",
                                     "Lyapunov.dat (the progress of the measurement: at most 3 lines, one every 1 intervals)",
                                     "The Lyapunov exponents were not measured: program.what_to_do_with_this_file is \"check_settings\" in this file. Set it to \"run\" to measure them."});
    EXPECT_FALSE(std::filesystem::exists(folders.inside("output_1")));
}

/// A file written for earlier versions, which says "measure_lyapunov_exponents" and gives the settings, measures as it did.
TEST(CfdLyapunovFileTest, AFileThatSaysTheEarlierValueForMeasuringAndGivesTheSettingsStillMeasures) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_file_test_");
    const TemporaryFile file("cfd_lyapunov_earlier_test.json", sayingToDo(askingToMeasureTheLyapunovExponents(), "measure_lyapunov_exponents"));
    expectSuccessThatPrints(runFile(file.path(), folders.inside("never_made")), partsOfTheShortReport(file.path()));
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

/// A file that gives the settings and says "check_settings" is told what the measurement will need, in place of what a run needs, measures nothing, and says how to make it measure; this
/// needs no GPU.
TEST(CfdLyapunovFileTest, AFileThatGivesTheSettingsAndSaysToCheckItsSettingsIsToldWhatTheMeasurementNeedsAndMeasuresNothing) {
    const TemporaryFolder folders("cfd_lyapunov_file_test_");
    const TemporaryFile file("cfd_lyapunov_check_test.json", sayingToDo(askingToMeasureTheLyapunovExponents(), "check_settings"));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    expectSuccessThatPrints(result, {"What this measurement of the Lyapunov exponents will need, worked out from the settings alone (nothing was run):",
                                     "Time steps: 12 steps of the solver, which are 0 of warm-up", "the states of the measurement",
                                     "Disk space: none. A measurement of the Lyapunov exponents that writes no progress file writes no file and makes no folder.",
                                     "The Lyapunov exponents were not measured: program.what_to_do_with_this_file is \"check_settings\" in this file. Set it to \"run\" to measure them."});
    EXPECT_FALSE(contains(result.out, "lambda 1")) << "nothing was measured\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

/// The parts of what a file that says "check_settings" prints about the time that it takes, when this computer has a GPU to take a few steps on, for a measurement of the settings that
/// askingToMeasureTheLyapunovExponents() gives.
std::vector<std::string> partsOfTheTimingOfTheShortMeasurement(const std::string& path) {
    return {"Timing a few steps of " + path + " on this computer. Nothing is written.",
            "How long this measurement of the Lyapunov exponents takes on this computer, from a rehearsal of a few steps (nothing was written):",
            "A measurement does that once.", " a step in double precision, the mean of ", " steps timed after 3 warm-up steps",
            "The measurement: 12 steps, which are 0 of warm-up and then 2 paths times 2 intervals times 3 steps, so about ",
            "Not included, and added to this: the orthonormalization of the perturbations"};
}

/// A file that gives the settings and says "check_settings" is told, after what the measurement needs, how long it takes, where this computer has a GPU to take a few steps on, and why it
/// cannot be timed, where it has none; either way nothing is measured.
TEST(CfdLyapunovFileTest, AFileThatGivesTheSettingsAndSaysToCheckItsSettingsIsToldHowLongTheMeasurementTakesOrWhyItCannotBeTimed) {
    const TemporaryFolder folders("cfd_lyapunov_file_test_");
    const TemporaryFile file("cfd_lyapunov_speed_test.json", sayingToDo(askingToMeasureTheLyapunovExponents(), "check_settings"));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    if (countGpus() < 1) {
        expectSuccessThatPrints(result, {"Not timed: this computer cannot take a few steps of this file as it stands.", "this computer has no CUDA GPU"});
        EXPECT_FALSE(contains(result.out, "Timing a few steps")) << result.out;
    } else {
        expectSuccessThatPrints(result, partsOfTheTimingOfTheShortMeasurement(file.path()));
        EXPECT_LT(result.out.find("will need, worked out from the settings alone"), result.out.find("Timing a few steps of")) << "what it needs comes first, and then how long it takes";
        EXPECT_FALSE(contains(result.out, "Not timed")) << result.out;
    }
    EXPECT_FALSE(contains(result.out, "lambda 1")) << "nothing was measured\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

/// A file that says to check its settings, and lists a GPU that this computer lacks, is told what the measurement needs and why it cannot be timed, whatever computer it is checked on, and
/// nothing is measured or made.
TEST(CfdLyapunovFileTest, AFileThatListsAGpuTheComputerLacksAndSaysToCheckItsSettingsIsToldThatItCannotBeTimed) {
    const TemporaryFolder folders("cfd_lyapunov_file_test_");
    const TemporaryFile file("cfd_lyapunov_check_lacking_test.json", sayingToDo(askingToMeasureOnEnginesAt("[0, 1000]"), "check_settings"));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    expectSuccessThatPrints(result, {"What this measurement of the Lyapunov exponents will need, worked out from the settings alone (nothing was run):",
                                     "Not timed: this computer cannot take a few steps of this file as it stands.", "GPU 1000 (engine 2)", "Set program.use_gpus to GPUs that this computer has.",
                                     "The Lyapunov exponents were not measured: program.what_to_do_with_this_file is \"check_settings\" in this file. Set it to \"run\" to measure them."});
    EXPECT_FALSE(contains(result.out, "Timing a few steps")) << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

/// A rehearsal of a measurement takes the warm-up steps and times as many steps as the plan says, in the numbers of the run, and says how long setting up took.
TEST(CfdLyapunovSpeedTest, ARehearsalTimesTheStepsThatThePlanAsksForAndSaysHowLongSettingUpTook) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_speed_test_");
    const resource_estimate::SpeedMeasurement measurement = measureLyapunovSpeed(measuringConfigOf(folders.inside("run")), {1, 2, 2, 0.0});
    EXPECT_EQ(measurement.warmUpSteps, 1);
    EXPECT_EQ(measurement.timedSteps, 2);
    EXPECT_EQ(measurement.precision, Precision::Double);
    EXPECT_GT(measurement.setupSeconds, 0.0);
    EXPECT_GT(measurement.secondsPerStep, 0.0);
}

/// A rehearsal of a measurement refuses fields on more than one GPU, as the measurement does, before anything is built, so that it needs no GPU.
TEST(CfdLyapunovSpeedTest, ARehearsalRefusesFieldsOnMoreThanOneGpu) {
    EXPECT_THROW(measureLyapunovSpeed(SimulationConfig(), {0, 1, 1, 0.0}), std::invalid_argument);
}

/// The states that the estimate counts on the GPU are the starting point and the columns of the workspace that LyapunovExponent asks of the sequence, each of the length of its state.
TEST(CfdLyapunovSpeedTest, TheStatesTheEstimateCountsAreTheStartingPointAndTheWorkspaceOfTheMeasurement) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_speed_test_");
    const SimulationConfig config = measuringConfigOf(folders.inside("run"));
    const CfdTimeSequence<double> sequence(config);
    const resource_estimate::Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.stateBytes, sequence.stateSize() * sizeof(double));
    EXPECT_EQ(estimate.gpus[0].measurementBytes, (LyapunovExponent<double>::bufferColumns(sequence, 1) + 1) * estimate.stateBytes);
    for (size_t exponents : {1u, 2u, 5u}) EXPECT_EQ(statesHeldBy(exponents), LyapunovExponent<double>::bufferColumns(sequence, exponents) + 1);
}

/// A file that asks for three runs measures each, says which run each report is of, and ends with a table of the runs; nothing is written.
TEST(CfdLyapunovFileTest, AFileThatAsksForSeveralRunsMeasuresEachOfThemAndEndsWithATableOfThem) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_lyapunov_file_test_");
    const TemporaryFile file("cfd_lyapunov_runs_test.json", askingForRuns(sayingToDo(askingToMeasureTheLyapunovExponents(), "run"), 3));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    expectSuccessThatPrints(result, {"Run 1 of 3: no starting value is random, so it starts from the same state as the other runs.", "Run 3 of 3: no starting value is random",
                                     "Lyapunov exponents of the flow in " + file.path() + ", from 3 runs, per unit of simulated time", "run dimension lambda 1", "mean", "deviation"});
    EXPECT_EQ(occurrences(result.out, "lambda 1 = "), 3) << "each run has the report of its own\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made"))) << "a measurement makes no folder, however many runs the file asks for";
}

namespace {

/// @return The table over the runs that the program ends its report with, from the line that heads it to the end of `out`.
std::string tableOverTheRunsIn(const std::string& out) { return out.substr(out.find("\n  run ")); }

/// The path of a file that asks for three measurements, and what the program printed and did when it was run on it.
struct ThreeMeasurements {
    std::string path;
    CommandResult result;
};

/// @return The file that asks for three measurements that go at the same time on `gpus`, or one after the other if `gpus` is empty, run on; no folder is meant to be made.
ThreeMeasurements runThreeMeasurements(const std::string& gpus, const TemporaryFolder& folders) {
    const std::string inTurn = askingForRuns(sayingToDo(askingToMeasureTheLyapunovExponents(), "run"), 3);
    const TemporaryFile file(gpus.empty() ? "cfd_lyapunov_runs_in_turn_test.json" : "cfd_lyapunov_runs_together_test.json", gpus.empty() ? inTurn : runningAtTheSameTimeOn(inTurn, gpus));
    return {file.path(), runFile(file.path(), folders.inside("never_made"))};
}

/// Expects measurements that went at the same time to have printed a report for each run, and to end with the table that the same measurements one after the other end with.
void expectAReportForEachRunAndTheTableOfThoseOneAfterTheOther(const ThreeMeasurements& together, const ThreeMeasurements& inTurn) {
    expectSuccessThatPrints(together.result, {"Run 1 of 3: no starting value is random", "Run 3 of 3: no starting value is random", "Lyapunov exponents of the flow in " + together.path + ", run 2 of 3",
                                              "Lyapunov exponents of the flow in " + together.path + ", from 3 runs, per unit of simulated time"});
    EXPECT_EQ(occurrences(together.result.out, "lambda 1 = "), 3) << "each run has the report of its own\n" << together.result.out;
    EXPECT_EQ(tableOverTheRunsIn(together.result.out), tableOverTheRunsIn(inTurn.result.out));
}

/// Expects the program, given the file that asks for three measurements that go at the same time on `gpus`, to print what it prints when they go one after the other: a report for each run, and the same table.
void expectMeasurementsAtTheSameTimeToEndWithTheTableOfThoseOneAfterTheOther(const std::string& gpus) {
    const TemporaryFolder folders("cfd_lyapunov_file_test_");
    const ThreeMeasurements inTurn = runThreeMeasurements("", folders), together = runThreeMeasurements(gpus, folders);
    ASSERT_EQ(inTurn.result.status, 0) << inTurn.result.err;
    expectAReportForEachRunAndTheTableOfThoseOneAfterTheOther(together, inTurn);
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made"))) << "a measurement makes no folder, however many runs go at the same time";
}

} // namespace

/// Measurements that go at the same time, here on the one GPU that the computer has listed twice, end with the table that the same measurements one after the other end with.
TEST(CfdLyapunovFileTest, MeasurementsThatGoAtTheSameTimeOnOneGpuEndWithTheTableOfThoseOneAfterTheOther) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    expectMeasurementsAtTheSameTimeToEndWithTheTableOfThoseOneAfterTheOther("[0, 0]");
}

/// The same on two GPUs, a measurement on each at a time; the test that needs two CUDA devices.
TEST(CfdLyapunovFileTest, MeasurementsThatGoAtTheSameTimeOnTwoGpusEndWithTheTableOfThoseOneAfterTheOther) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two CUDA devices";
    expectMeasurementsAtTheSameTimeToEndWithTheTableOfThoseOneAfterTheOther("[0, 1]");
}

/// A file that lists the GPUs of its runs and the GPUs of the engines of a measurement is refused, with both settings named, and nothing is measured or made.
TEST(CfdLyapunovFileTest, AFileThatListsTheGpusOfItsRunsAndOfItsEnginesIsRefusedWithoutMeasuringAnything) {
    const TemporaryFolder folders("cfd_lyapunov_file_test_");
    const TemporaryFile file("cfd_lyapunov_both_lists_test.json", runningAtTheSameTimeOn(sayingToDo(askingToMeasureOnEnginesAt("[0, 0]"), "run"), "[0, 0]"));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    EXPECT_EQ(result.status, 1) << result.out;
    EXPECT_TRUE(contains(flat(result.err), "program.gpu_of_each_run_at_the_same_time and lyapunov_exponents.gpu_of_each_engine")) << result.err;
    EXPECT_FALSE(contains(result.out, "lambda 1")) << "nothing was measured\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

// ------------------------------------------------------------------------------------------------------------------
// Engines: solvers that take the paths of a measurement between them
// ------------------------------------------------------------------------------------------------------------------

/// Two engines that share three paths end each path where one solver ends it: a path of the second engine is copied to its solver, stepped there and copied back.
TEST(CfdEnginesTest, TwoEnginesStepThreePathsAsOneSolverDoes) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    CfdEngines<double> engines(withEngines(setting.config, {0, 0}));
    Handle hand;
    ASSERT_EQ(engines.engines(), 2u);
    expectTogetherAgreesWithAlone(engines, hand, 3, 1, 5);
}

/// Three engines share four paths, which are advanced in two calls: nothing of a path is left in an engine to disturb the next path or the next call.
TEST(CfdEnginesTest, ThreeEnginesStepFourPathsInTwoCallsAsOneSolverDoes) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    CfdEngines<double> engines(withEngines(setting.config, {0, 0, 0}));
    Handle hand;
    ASSERT_EQ(engines.engines(), 3u);
    expectTogetherAgreesWithAlone(engines, hand, 4, 2, 3);
}

/// An engine that has no path to step, because there are more engines than paths, does nothing and disturbs nothing.
TEST(CfdEnginesTest, AnEngineWithoutAPathLeavesTheOthersAlone) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    CfdEngines<double> engines(withEngines(setting.config, {0, 0, 0}));
    Handle hand;
    expectTogetherAgreesWithAlone(engines, hand, 2, 1, 4);
}

/// No steps change nothing, whichever engine a path is given to.
TEST(CfdEnginesTest, AdvancingByNoStepsChangesNothing) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    CfdEngines<double> engines(withEngines(setting.config, {0, 0}));
    Handle hand;
    expectTogetherAgreesWithAlone(engines, hand, 3, 1, 0);
}

/// Engines on two GPUs step the paths as one solver does: each path of the second GPU's engine is copied across and back. Each path is compared with a solver on the GPU of its own engine, to the last digits, since what two GPUs make of a step may differ by rounding, which the next test measures.
TEST(CfdEnginesTest, EnginesOnTwoGpusStepThePathsAsOneSolverDoes) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two CUDA devices";
    const TestSetting setting;
    const SimulationConfig twoEngines = withEngines(setting.config, {0, 1});
    CfdEngines<double> engines(twoEngines);
    Handle hand;
    expectTogetherAgreesWithSolversOnTheGpus(engines, twoEngines, hand, 3, 2, 4);
}

/// Two GPUs step a flow to the same numbers to far less than a stale or a wrong state would change them, though not always to the last digit, since two GPUs may add in another order. The difference is printed.
TEST(CfdEnginesTest, TwoGpusStepAFlowToTheSameNumbersToRounding) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two CUDA devices";
    Cavity cavity;
    const std::vector<double> start = cavity.onHost(distinctPaths(cavity.sequence, cavity.hand, 3).back());
    const std::vector<double> first = steppedOnGpu(cavity.config, 0, start, 8), second = steppedOnGpu(cavity.config, 1, start, 8);
    std::cout << "Two GPUs step a flow to numbers that differ by " << largestRelativeDifference(first, second) << " of the largest number.\n";
    expectSameNumbers(first, second, 1e-9);
}

/// A measurement that two engines on one GPU share gives the exponents and the dimension that one solver gives.
TEST(CfdEnginesTest, AMeasurementSharedBetweenTwoEnginesGivesWhatOneSolverGives) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    expectSameMeasurement(measuredFor(withEngines(setting.config, {0, 0}), 2), measuredFor(setting.config, 2));
}

/// With as many engines as paths each engine steps one path, and the first also takes the warm-up; the exponents are still those of one solver.
TEST(CfdEnginesTest, AMeasurementWithAnEngineForEachPathGivesWhatOneSolverGives) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    expectSameMeasurement(measuredFor(withEngines(setting.config, {0, 0, 0}), 2), measuredFor(setting.config, 2));
}

/// More engines than paths is allowed here, where nothing checks it: the engine that has no path waits, and the measurement is that of one solver.
TEST(CfdEnginesTest, AMeasurementWithMoreEnginesThanPathsGivesWhatOneSolverGives) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TestSetting setting;
    expectSameMeasurement(measuredFor(withEngines(setting.config, {0, 0, 0}), 1), measuredFor(setting.config, 1));
}

/// A measurement shared between two GPUs gives what one solver gives, whichever GPU holds the paths: the first engine's, which is the first of the list.
TEST(CfdEnginesTest, AMeasurementSharedBetweenTwoGpusGivesWhatOneSolverGivesWhicheverGpuIsFirst) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two CUDA devices";
    const TestSetting setting;
    const LyapunovResult alone = measuredFor(setting.config, 2);
    expectSameMeasurement(measuredFor(withEngines(setting.config, {0, 1}), 2), alone);
    expectSameMeasurement(measuredFor(withEngines(setting.config, {1, 0}), 2), alone);
}

/// Engines are made from the list of their GPUs, and a configuration that gives none is refused before anything is built, so that it needs no GPU.
TEST(CfdEnginesTest, AConfigurationWithoutAListOfEnginesIsRefused) {
    EXPECT_THROW(CfdEngines<double>{SimulationConfig()}, std::invalid_argument);
}

/// A GPU in the list that this computer lacks is refused before anything is built, and the message names its engine and the setting to change, so that it needs no GPU.
TEST(CfdEnginesTest, AGpuThatTheComputerLacksIsRefusedWithItsEngineAndTheSettingToChange) {
    const TemporaryFolder folders("cfd_engines_test_");
    const std::string message = runtimeErrorOf([&] { CfdEngines<double> engines(withEngines(measuringConfigOf(folders.inside("run")), {0, 1000})); });
    EXPECT_TRUE(contains(message, "GPU 1000 (engine 2)")) << message;
    EXPECT_TRUE(contains(message, "Set program.use_gpus to GPUs that this computer has.")) << message;
}

/// The measurement of a configuration that lists a GPU this computer lacks is refused in the same way, before any step.
TEST(CfdEnginesTest, AMeasurementOnAGpuThatTheComputerLacksIsRefusedBeforeItBegins) {
    const TemporaryFolder folders("cfd_engines_test_");
    const std::string message = runtimeErrorOf([&] { measureLyapunov(withEngines(measuringConfigOf(folders.inside("run")), {0, 1000}), {1, 2, 3, 1e-6, 0, 0}); });
    EXPECT_TRUE(contains(message, "GPU 1000 (engine 2)")) << message;
}

/// A file that lists two engines and says "check_settings" is told how they share the paths, how long the busiest takes and what each GPU holds for them, and measures nothing; the part
/// that says what it needs takes no GPU.
TEST(CfdEnginesFileTest, AFileThatListsEnginesAndSaysToCheckItsSettingsIsToldHowTheyShareThePathsAndMeasuresNothing) {
    const TemporaryFolder folders("cfd_engines_file_test_");
    const TemporaryFile file("cfd_engines_check_test.json", sayingToDo(askingToMeasureOnEnginesAt("[0, 0]"), "check_settings"));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    expectSuccessThatPrints(result, {"Time steps: 12 steps of the solver in all, which are 0 of warm-up",
                                     "They are shared between 2 engines, a complete solver on each GPU that program.use_gpus lists, which step at the same time: "
                                     "the busiest has 1 of the 2 paths of every interval, so the measurement takes as long as 6 steps in a row.",
                                     "holding engine 1, engine 2.",
                                     "The Lyapunov exponents were not measured: program.what_to_do_with_this_file is \"check_settings\" in this file. Set it to \"run\" to measure them."});
    EXPECT_FALSE(contains(result.out, "lambda 1")) << "nothing was measured\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

/// A file that lists two engines and says "check_settings" is told, on a computer with a GPU, how long the busiest engine's steps take, and that the steps timed are the first engine's.
TEST(CfdEnginesFileTest, AFileThatListsEnginesAndSaysToCheckItsSettingsIsToldHowLongTheBusiestEngineTakes) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_engines_file_test_");
    const TemporaryFile file("cfd_engines_speed_test.json", sayingToDo(askingToMeasureOnEnginesAt("[0, 0]"), "check_settings"));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    expectSuccessThatPrints(result, {"The measurement: 6 steps in a row on the busiest of 2 engines, which are 0 of warm-up and then 1 paths times 2 intervals times 3 steps, so about ",
                                     "The steps timed are the first engine's, which stands for the others"});
    EXPECT_FALSE(contains(result.out, "lambda 1")) << "nothing was measured\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

/// A file that lists two engines measures with them, prints the exponents and the dimension as a file without the list does, says how many engines there were and where, and writes nothing.
TEST(CfdEnginesFileTest, AFileThatListsEnginesMeasuresWithThemAndSaysWhereTheyWere) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders("cfd_engines_file_test_");
    const TemporaryFile file("cfd_engines_run_test.json", askingToMeasureOnEnginesAt("[0, 0]"));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    expectSuccessThatPrints(result, {"Lyapunov exponents of the flow in " + file.path(), "Engines: 2, each a complete solver, on GPUs 0, 0; the paths of the measurement were shared between them",
                                     "lambda 1 = ", "Kaplan-Yorke dimension"});
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

/// A file that lists a GPU this computer lacks is refused, with the engine and the setting to change, before anything is built, and nothing is made.
TEST(CfdEnginesFileTest, AFileThatListsAGpuTheComputerLacksIsRefusedWithoutMakingAnything) {
    const TemporaryFolder folders("cfd_engines_file_test_");
    const TemporaryFile file("cfd_engines_lacking_test.json", askingToMeasureOnEnginesAt("[0, 1000]"));
    const CommandResult result = runFile(file.path(), folders.inside("never_made"));
    EXPECT_EQ(result.status, 2) << result.out;
    EXPECT_TRUE(contains(flat(result.err), "GPU 1000 (engine 2)")) << result.err;
    EXPECT_TRUE(contains(flat(result.err), "Set program.use_gpus to GPUs that this computer has.")) << result.err;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
}

namespace {

constexpr double kStartUpTimeStep = 5e-5;                ///< The time step of a start-up in the tests below, half the time step of the configuration.
constexpr double kStartUpTime = 3.5 * kStartUpTimeStep;  ///< Its time, which takes four steps whatever the rounding of the clock.

/// @return `config` with a start-up of four steps of half its time step.
SimulationConfig withAStartUp(SimulationConfig config) {
    config.startUpTimeStep = kStartUpTimeStep;
    config.startUpDuration = kStartUpTime;
    return config;
}

/// @return The run of the start-up of `config` alone, made by hand: the run at the time step of the start-up for its time, from the starting values, which writes into `folder`.
SimulationConfig theStartUpAlone(SimulationConfig config, const std::filesystem::path& folder) {
    config.timeStep = kStartUpTimeStep;
    config.runDuration = kStartUpTime;
    config.outputDirectory = folder.string();
    return config;
}

/// @return `setting`'s configuration changed to resume from a checkpoint with a NaN in it, which is written into the setting's folder.
SimulationConfig blownUp(const TestSetting& setting) { return cfd_blown_up::resumingFromANaN(setting.config, setting.folder.inside("nan.cfdc")); }

}  // namespace

/// The flow that the start-up hands over is the flow that a run of the start-up alone ends in.
TEST(CfdLyapunovStartUpTest, TheFlowAfterTheStartUpIsTheCheckpointOfARunOfTheStartUpAlone) {
    const TestSetting setting;
    const SimulationConfig alone = theStartUpAlone(setting.config, setting.folder.inside("alone"));
    printedBy([&] { runSimulation(alone); });
    expectSameNumbers(startedUpFlow<double>(withAStartUp(setting.config)), checkpointState(alone), 1e-12);
}

/// The same in single precision, which is the precision of the experiment that takes a start-up.
TEST(CfdLyapunovStartUpTest, TheFlowAfterTheStartUpInSinglePrecisionIsTheCheckpointOfARunOfTheStartUpAloneInSinglePrecision) {
    const TestSetting setting;
    const SimulationConfig single = setting.config.withPrecision(Precision::Single);
    const SimulationConfig alone = theStartUpAlone(single, setting.folder.inside("alone"));
    printedBy([&] { runSimulation(alone); });
    expectSameNumbers(asDoubles(startedUpFlow<float>(withAStartUp(single))), checkpointState(alone), 1e-5);
}

TEST(CfdLyapunovStartUpTest, AConfigurationWithoutAStartUpHasNoFlowAfterIt) {
    const TestSetting setting;
    EXPECT_TRUE(startedUpFlow<double>(setting.config).empty());
    EXPECT_TRUE(startedUpFlow<float>(setting.config.withPrecision(Precision::Single)).empty());
}

/// A measurement that takes a start-up gives the exponents of a measurement that resumes from the flow that a run of the start-up alone leaves.
TEST(CfdLyapunovStartUpTest, AMeasurementThatTakesAStartUpGivesTheExponentsOfOneThatResumesFromTheFlowTheStartUpLeaves) {
    const TestSetting setting;
    const SimulationConfig alone = theStartUpAlone(setting.config, setting.folder.inside("alone"));
    printedBy([&] { runSimulation(alone); });
    SimulationConfig resumed = setting.config;
    resumed.restartFile = (std::filesystem::path(alone.outputDirectory) / "checkpoint.cfdc").string();
    const LyapunovResult withStartUp = measuredFor(withAStartUp(setting.config), 2), fromTheFlow = measuredFor(resumed, 2);
    ASSERT_EQ(withStartUp.exponents.size(), fromTheFlow.exponents.size());
    for (size_t at = 0; at < fromTheFlow.exponents.size(); ++at) expectNearRelative(withStartUp.exponents[at], fromTheFlow.exponents[at], 1e-6);
}

/// A start-up that finds the flow not finite stops and says that it was the start-up, and after how many steps.
TEST(CfdLyapunovNotFiniteTest, AStartUpThatFindsTheFlowNotFiniteStopsAndSaysSo) {
    const TestSetting setting;
    const std::string said = runtimeErrorOf([&] { startedUpFlow<double>(withAStartUp(blownUp(setting))); });
    EXPECT_TRUE(contains(said, "The flow is not finite after 4 steps of the start-up")) << said;
}

/// Steps in single precision that find the flow not finite stop and say that they were those.
TEST(CfdLyapunovNotFiniteTest, AWarmUpInSinglePrecisionThatFindsTheFlowNotFiniteStopsAndSaysSo) {
    const TestSetting setting;
    const std::string said = runtimeErrorOf([&] { warmedUpInSinglePrecision<double>(blownUp(setting), {1, 2, 3, 1e-6, 10, 4}, nullptr); });
    EXPECT_TRUE(contains(said, "The flow is not finite after 4 steps of the warm-up in single precision")) << said;
}

/// A warm-up that finds the reference path not finite stops the measurement, and says after how many steps of the warm-up.
TEST(CfdLyapunovNotFiniteTest, AWarmUpThatFindsTheReferencePathNotFiniteStopsTheMeasurementAndSaysSo) {
    const TestSetting setting;
    const std::string said = runtimeErrorOf([&] { measureLyapunov(blownUp(setting), {1, 2, 3, 1e-6, 10, 0}); });
    EXPECT_TRUE(contains(said, "The reference path is not finite after 10 steps of the warm-up")) << said;
}
