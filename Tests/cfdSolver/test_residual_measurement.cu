/**
 * @file test_residual_measurement.cu
 * @brief GoogleTest verification that a step measures its five residuals only when it is asked to, and that leaving them out changes nothing else a run does.
 *
 * Which steps are asked is a rule of the configuration, tested without a GPU in test_residuals.cpp. Here the stepper is asked step by step and the flow it leaves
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

#include "CfdSimulation.h"
#include "SimulationConfig.h"
#include "TimeStepper.h"
#include "fields/StaggeredGrid.h"
#include "physics/Coefficients.h"
#include "setup/CheckpointIO.h"
#include "setup/DeviceMesh.h"
#include "setup/GpuSolverSetup.h"
#include "setup/Mesh.h"

namespace {

constexpr double kSameRun = 1e-10; ///< How closely two runs that go through the same arithmetic must agree.

/// @return The number of CUDA devices; 0 if the query fails.
int deviceCount() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

/// @return Whether two numbers agree to `tolerance` of the larger magnitude; two zeros agree.
bool agree(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance * std::max(std::fabs(a), std::fabs(b)); }

/// @return The text of the file at `path`, or an empty string if there is no such file.
std::string textOf(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/// @brief A folder in the temporary directory that is emptied and removed when the object goes.
class TemporaryFolder {
public:
    TemporaryFolder() : path_(std::filesystem::temp_directory_path() / ("cfd_residual_measurement_test_" + std::to_string(::getpid()))) {
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~TemporaryFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TemporaryFolder(const TemporaryFolder&) = delete;
    TemporaryFolder& operator=(const TemporaryFolder&) = delete;

    /// @return The path of the folder `name` inside this one, which the run will create.
    std::filesystem::path inside(const std::string& name) const { return path_ / name; }

private:
    std::filesystem::path path_;
};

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

/// @brief A run's mesh, fields and device meshes, built as CfdSimulation builds them, and started as a run from rest starts: every field at the small constant of the configuration.
template<typename Real>
struct Rig {
    explicit Rig(SimulationConfig configuration)
        : config(std::move(configuration)), coefficients(config), mesh(Mesh<Real>::generate(config)), meshes(mesh, config),
          fields(GpuSolverBuilder::build<Real>(config, coefficients, mesh)) {
        fields.temperature.fillLevels((Real)config.initialTemperature);
        fields.velocity[0].fillLevels((Real)config.initialVelocityX);
        fields.velocity[1].fillLevels((Real)config.initialVelocityY);
        fields.velocity[2].fillLevels((Real)config.initialVelocityZ);
        fields.pressure.fill((Real)config.initialPressure, fields.pressureCorrection.handle());
        fields.synch();
    }

    SimulationConfig config;
    Coefficients<Real> coefficients;
    Mesh<Real> mesh;
    DeviceMeshes<Real> meshes;
    FlowFields<Real> fields;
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
  "grid": { "grid_length_x": 6, "grid_length_y": 6, "grid_length_z": 6 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
               "prandtl": 0.054, "hartmann": 10.0 },
  "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": )" + stopBelow + R"(, "print_every_n_steps": 2 },
  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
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
    SimulationConfig config = SimulationConfig::loadFromText(fileStoppingBelow(stopBelow), "the test");
    config.outputDirectory = folders.inside(name).string();
    testing::internal::CaptureStdout();
    try {
        runSimulation(config);
    } catch (...) {
        testing::internal::GetCapturedStdout();
        throw;
    }
    testing::internal::GetCapturedStdout();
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
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    Rig<double> measuring(smallCavity()), leavingOut(smallCavity());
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
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun atReportsOnly = runStoppingBelow(folders, "at_reports_only", "0");
    const FinishedRun everyStep = runStoppingBelow(folders, "every_step", "1e-30");
    const std::vector<std::string> printed = progressLinesOf(textOf(atReportsOnly.folder / "Conv.out"));
    EXPECT_EQ(printed.size(), 6u) << "three reports, at steps 2, 4 and 6, of two lines each";
    EXPECT_EQ(printed, progressLinesOf(textOf(everyStep.folder / "Conv.out")));
    ASSERT_FALSE(textOf(atReportsOnly.folder / "checkpoint.cfdc").empty());
    EXPECT_EQ(cellsThatDifferBetween(atReportsOnly, everyStep, kSameRun), 0u);
}
