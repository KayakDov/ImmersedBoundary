/**
 * @file ResidualsMeasurementTest.cu
 * @brief GoogleTest verification that a step measures its five residuals only when it is asked to, and that leaving them out changes nothing else a run does.
 *
 * Which steps are asked is a rule of the configuration, tested without a GPU in ResidualsTest.cpp. Here the stepper is asked step by step and the flow it leaves
 * is compared with the flow of a stepper that is always asked; then two whole runs are compared, one that measures the residuals at every step and one that
 * measures them only at the steps that print a report. Both need a CUDA device and skip themselves without one.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "BuiltRun.h"
#include "CfdSimulation.h"
#include "config/SimulationConfig.h"
#include "TimeStepper.h"
#include "fields/StaggeredGrid.h"
#include "physics/Coefficients.h"
#include "setup/CheckpointIO.h"
#include "setup/DeviceMesh.h"
#include "setup/GpuSolverSetup.h"
#include "setup/Mesh.h"
#include "common/FileText.h"
#include "common/ArrayComparison.h"
#include "resources/MachineResources.h"
#include "common/TemporaryFolder.h"
#include "common/CapturedStreams.h"
#include "ConfigInFolder.h"

namespace {

using cfd_configs::configInFolder;
using resource_estimate::countGpus;
using test_arrays::agree;
using test_files::TemporaryFolder;
using test_files::textOf;
using test_streams::printedBy;

constexpr double kSameRun = 1e-10; ///< How closely two runs that go through the same arithmetic must agree.

/// What the names of the folders that the tests of this file make start with.
constexpr const char* kFolderName = "cfd_residual_measurement_test_";

/// @return A small cavity with every field on GPU 0, a heated wall along x and walls that let no heat through along y and z.
SimulationConfig smallCavity() {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(6, 5, 7);
    config.aspectRatio = 1.5;
    config.widthRatio = 0.8;
    config.grashof = 1000.0;
    config.prandtl = 0.054;
    config.hartmann = 10.0;
    config.timeStep = 1e-4;
    config.temperatureBoundaries = WallBoundaries(BoundaryKind::Dirichlet, BoundaryKind::Neumann, BoundaryKind::Neumann);
    for (FieldGpuConfig* field : {&config.gpuTemperature, &config.gpuVelocity.x, &config.gpuVelocity.y, &config.gpuVelocity.z, &config.gpuPressure, &config.gpuPotential})
        field->device = 0;
    return config;
}

/// @brief Starts a run as a run from rest starts: every field at the small constant of the configuration.
template<typename Real>
void startFromRest(cfdtest::BuiltRun<Real>& run) {
    run.fields.temperature.fillLevels((Real)run.config.initialTemperature.number());
    run.fields.velocity[0].fillLevels((Real)run.config.initialVelocity.x.number());
    run.fields.velocity[1].fillLevels((Real)run.config.initialVelocity.y.number());
    run.fields.velocity[2].fillLevels((Real)run.config.initialVelocity.z.number());
    run.fields.pressure.fill((Real)run.config.initialPressure.number(), run.fields.pressureCorrection.handle());
    run.fields.synch();
}

/// @brief A run built as CfdSimulation builds it, and started from rest.
template<typename Real>
struct StartedRun : cfdtest::BuiltRun<Real> {
    /// @brief Builds the run and starts it from rest.
    explicit StartedRun(SimulationConfig configuration) : cfdtest::BuiltRun<Real>(std::move(configuration)) { startFromRest(*this); }
};

/// @return How many cells of two arrays, counted together, differ by more than `tolerance`; arrays of different sizes count as differing.
size_t cellsThatDiffer(const std::vector<double>& first, const std::vector<double>& second, double tolerance) {
    size_t differing = first.size() == second.size() ? 0 : 1;
    for (size_t cell = 0; cell < std::min(first.size(), second.size()); ++cell) differing += !agree(first[cell], second[cell], tolerance);
    return differing;
}

/// @return How many cells of the current temperature, velocity and pressure of two sets of fields differ by more than `tolerance`.
size_t cellsThatDiffer(const FlowFields<double>& first, const FlowFields<double>& second, double tolerance) {
    const HostFlow<double> firstFlow = first.downloadCurrent(), secondFlow = second.downloadCurrent();
    size_t differing = cellsThatDiffer(firstFlow.temperature.cells, secondFlow.temperature.cells, tolerance);
    for (size_t axis = 0; axis < 3; ++axis) differing += cellsThatDiffer(firstFlow.velocity[axis].cells, secondFlow.velocity[axis].cells, tolerance);
    return differing + cellsThatDiffer(first.pressure.download(first.pressureCorrection.handle()).cells,
                                       second.pressure.download(second.pressureCorrection.handle()).cells, tolerance);
}

/// @brief Expects two sets of residuals to agree, each of the five numbers to `kSameRun`.
void expectSameResiduals(const Residuals<double>& first, const Residuals<double>& second) {
    EXPECT_TRUE(agree(first.velocity.x, second.velocity.x, kSameRun)) << first.velocity.x << " and " << second.velocity.x;
    EXPECT_TRUE(agree(first.velocity.y, second.velocity.y, kSameRun)) << first.velocity.y << " and " << second.velocity.y;
    EXPECT_TRUE(agree(first.velocity.z, second.velocity.z, kSameRun)) << first.velocity.z << " and " << second.velocity.z;
    EXPECT_TRUE(agree(first.temperature, second.temperature, kSameRun)) << first.temperature << " and " << second.temperature;
    EXPECT_TRUE(agree(first.pressureCorrection, second.pressureCorrection, kSameRun)) << first.pressureCorrection << " and " << second.pressureCorrection;
}

/**
 * @param stopBelow The text of the value of numerics.stop_early_when_largest_residual_is_below.
 * @return A file that gives only what the original's Conv.dat must give, on a tiny grid that takes six steps, with a progress report at every second step, and
 * the stop test at `stopBelow`; every other setting is at its default.
 */
std::string fileStoppingBelow(const std::string& stopBelow) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    return R"({
  "grid_length": { "x": 6, "y": 6, "z": 6 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
               "prandtl": 0.054, "hartmann": 10.0 },
  "numerics": { "total_time": 5.5e-4, "stop_early_when_largest_residual_is_below": )" + stopBelow + R"(, "print_every_n_steps": 2 },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
})";
}

/// @brief What a finished run left.
struct FinishedRun {
    SimulationConfig config;      ///< What the run was given.
    std::filesystem::path folder; ///< The folder the run's files are in.
};

/**
 * @param folders Where the test's runs may leave their files.
 * @param name The name of this run's own folder.
 * @param stopBelow The text of the value of numerics.stop_early_when_largest_residual_is_below.
 * @return The run of a file that stops below `stopBelow`, with what it printed to the terminal taken back from the capture.
 */
FinishedRun runStoppingBelow(const TemporaryFolder& folders, const std::string& name, const std::string& stopBelow) {
    SimulationConfig config = configInFolder(folders.inside(name).string(), fileStoppingBelow(stopBelow));
    printedBy([&] { runSimulation(config); });
    return FinishedRun{config, folders.inside(name)};
}

/// @return The lines of a Conv.out that a progress report writes: the one with the step and the clock, and the one with the five residuals.
std::vector<std::string> progressLinesOf(const std::string& convOut) {
    std::vector<std::string> lines;
    std::istringstream in(convOut);
    for (std::string line; std::getline(in, line);)
        if (line.find("Istp=") != std::string::npos || line.find("RNSx=") != std::string::npos) lines.push_back(line);
    return lines;
}

/// @return How many cells, over every array of two checkpoints of double precision runs of one grid, differ by more than `tolerance`; the clock counts as one array.
size_t cellsThatDifferBetween(const FinishedRun& first, const FinishedRun& second, double tolerance) {
    const StaggeredGrid grid(first.config);
    const CheckpointData<double> a = CheckpointIO::readData<double>((first.folder / "checkpoint.cfdc").string(), grid);
    const CheckpointData<double> b = CheckpointIO::readData<double>((second.folder / "checkpoint.cfdc").string(), grid);
    std::vector<std::vector<double>> arraysOfFirst, arraysOfSecond;
    a.forEachArray([&](const char*, const HostField<double>& array) { arraysOfFirst.push_back(array.cells); });
    b.forEachArray([&](const char*, const HostField<double>& array) { arraysOfSecond.push_back(array.cells); });
    arraysOfFirst.push_back({(double)a.elapsedTime});
    arraysOfSecond.push_back({(double)b.elapsedTime});
    size_t differing = arraysOfFirst.size() == arraysOfSecond.size() ? 0 : 1;
    for (size_t array = 0; array < std::min(arraysOfFirst.size(), arraysOfSecond.size()); ++array)
        differing += cellsThatDiffer(arraysOfFirst[array], arraysOfSecond[array], tolerance);
    return differing;
}

} // namespace

/**
 * A step that is not asked for its residuals gives none, and the flow it leaves is the flow that a step which measures them leaves. One stepper is asked at
 * every step and the other only at the last, so that a measurement that follows steps without one is also the measurement that follows steps with them.
 */
TEST(ResidualMeasurementTest, AStepThatIsNotAskedForItsResidualsGivesNoneAndLeavesTheFlowAsAMeasuringStepLeavesIt) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    StartedRun<double> measuring(smallCavity()), leavingOut(smallCavity());
    TimeStepper<double> measuringStepper(measuring.config, measuring.coefficients, measuring.meshes, measuring.fields);
    TimeStepper<double> leavingOutStepper(leavingOut.config, leavingOut.coefficients, leavingOut.meshes, leavingOut.fields);
    constexpr int steps = 5;
    for (int step = 1; step <= steps; ++step) {
        const std::optional<Residuals<double>> always = measuringStepper.advance(true);
        const std::optional<Residuals<double>> atTheEnd = leavingOutStepper.advance(step == steps);
        ASSERT_TRUE(always.has_value()) << "step " << step << " was asked for its residuals";
        EXPECT_GT(always->worst(), 0.0) << "step " << step << ": a flow that is still changing has residuals above 0";
        ASSERT_EQ(atTheEnd.has_value(), step == steps) << "step " << step << ": only the last was asked";
        if (atTheEnd) expectSameResiduals(*always, *atTheEnd);
    }
    EXPECT_EQ(cellsThatDiffer(measuring.fields, leavingOut.fields, kSameRun), 0u);
}

/**
 * A run with the stop test off, which measures the residuals only at the steps that print a report, prints what a run that measures them at every step prints,
 * and ends with the same flow. The second run's threshold is so small that it measures every step and still never stops early in six steps.
 */
TEST(ResidualMeasurementTest, ARunThatMeasuresResidualsOnlyWhereItPrintsThemPrintsAndLeavesWhatARunThatMeasuresThemAtEveryStepDoes) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const FinishedRun atReportsOnly = runStoppingBelow(folders, "at_reports_only", "0");
    const FinishedRun everyStep = runStoppingBelow(folders, "every_step", "1e-30");
    const std::vector<std::string> printed = progressLinesOf(textOf(atReportsOnly.folder / "Conv.out"));
    EXPECT_EQ(printed.size(), 6u) << "three reports, at steps 2, 4 and 6, of two lines each";
    EXPECT_EQ(printed, progressLinesOf(textOf(everyStep.folder / "Conv.out")));
    ASSERT_FALSE(textOf(atReportsOnly.folder / "checkpoint.cfdc").empty());
    EXPECT_EQ(cellsThatDifferBetween(atReportsOnly, everyStep, kSameRun), 0u);
}
