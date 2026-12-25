/**
 * @file ResourceEstimateRunsTest.cu
 * @brief GoogleTest verification that what a file that says "check_settings" (program.what_to_do_with_this_file) gets told about what a run will need (ResourceEstimate.h) is what a real run takes: every file that a run
 * leaves is in the estimate, each file has the length the estimate gives it or stays under the ceiling that the estimate gives, the number of steps is the number
 * of lines the run writes, and the GPU memory of a simulation is not below what the estimate counts for its fields. Also that MachineResources.h reads what this
 * computer has, and that checking a file puts the estimate in its report and writes nothing.
 *
 * The figures that ResourceEstimateTest.cpp works out by hand are here compared with files that the program writes: the files are the ground truth, and the
 * estimate may not contradict them. The runs need a CUDA device and skip themselves without one; the reading of the computer's resources and the report of
 * check of a file do not.
 *
 * The runs are six steps of a cavity of 4 by 5 by 6 intervals, with every optional file switched on, in both precisions, and a second configuration with every
 * optional file off. Every run starts from fields that a few steps visibly change, as in the other run tests.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "CfdSimulation.h"
#include "FileActions.h"
#include "resources/MachineResources.h"
#include "resources/ResourceEstimate.h"
#include "config/SimulationConfig.h"
#include "common/TextChecks.h"
#include "common/FileText.h"
#include "CfdTestCudaHelpers.cuh"
#include "common/TemporaryFolder.h"
#include "CommandResult.h"
#include "common/CapturedStreams.h"
#include "ConfigInFolder.h"

using namespace resource_estimate;

namespace {

using cfd_commands::CommandResult;
using cfd_commands::runFile;
using cfd_configs::askingForRuns;
using cfd_configs::configInFolder;
using cfd_configs::sayingToDo;
using cfdtest::RestoresTheCurrentGpu;
using cfdtest::freeBytesOf;
using cfdtest::gpuOfTheThread;
using cfdtest::moveThreadTo;
using test_files::TemporaryFolder;
using test_files::lineCountOf;
using test_streams::printedBy;
using test_text::contains;
using test_text::flat;

constexpr uint64_t kCudaOverheadBytes = 512ull << 20; ///< What CUDA and its libraries may keep on a GPU beside the arrays of a small simulation: its context, its handles and their workspaces.

/// The most of a GPU's free memory that the estimate of a grid may count for the grid to be run by the test of how the uncounted memory grows: the rest is for CUDA's own memory and the working space of the solvers.
constexpr double kLargestShareOfFreeMemory = 0.4;

/// How much of every further byte that the estimate counts may go uncounted. The report of a file that says "check_settings" calls a run safe while what it counts is at most nine tenths of the free memory of the GPU, and the last tenth has to hold CUDA's own memory too:
/// a larger share than this left uncounted would use that tenth up on a grid that nearly fills the GPU.
constexpr double kUncountedShareOfGrowth = 0.05;

/// What a larger grid may take beside the estimate more than the smallest does for reasons that do not grow with the arrays: the working space of the solvers grows with the squares of the grid sizes, and the driver and the pool of the solvers' allocator round what they hand out.
constexpr uint64_t kRoundingSlackBytes = 64ull << 20;

/// What the names of the folders that the tests of this file make start with.
constexpr const char* kFolderName = "cfd_resource_estimate_test_";

/// @brief What the configuration of a test run says besides its grid.
struct RunOptions {
    std::string precision;         ///< `single` or `double`.
    std::string restartEntries;    ///< Entries of the restart section, each beginning with a comma, or nothing.
    std::string outputEntries;     ///< Entries of the output section, separated by commas; a test that adds one begins it with a comma.
    std::string timeAveraging;     ///< The entries of the time_averaging section, without the braces.
    std::string historyProbe;      ///< The entries of the history_probe_extra_positions section, without the braces; empty for no extra probe.
    std::string numericsEntries;   ///< Entries of the numerics section besides the duration, the precision and the printing, each beginning with a comma; they say when the run stops.
    int intervalsX, intervalsY, intervalsZ; ///< The grid.
    std::string gpuOfVelocityZAndPotential; ///< The index of the GPU that holds the z velocity and the potential, as JSON; every other field is on GPU 0.
};

/// @return The text of a configuration file for `options`.
std::string configText(const RunOptions& options) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    const std::string onOtherDevice = R"({ "gpu_index_that_holds_and_solves_this_field": )" + options.gpuOfVelocityZAndPotential + " }";
    return R"({
  "grid_length": { "x": )" + std::to_string(options.intervalsX) + R"(, "y": )" + std::to_string(options.intervalsY) + R"(, "z": )" +
           std::to_string(options.intervalsZ) + R"( },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
  "mesh": { "apply_tanh_clustering_towards_walls": false },
  "numerics": { "total_time": 5.5e-4, "floating_point_precision": ")" + options.precision + R"(", "print_every_n_steps": 2)" + options.numericsEntries + R"( },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
  "time_averaging": { )" + options.timeAveraging + R"( },
  "history_probe_extra_positions": { )" + options.historyProbe + R"( },
  "restart": { "write_checkpoint_every_this_many_time_steps": 3 )" + options.restartEntries + R"( },
  "output": { )" + options.outputEntries + R"( },
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onOtherDevice +
           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onOtherDevice + R"( }
})";
}

/// @return Options for a run of the grid with every optional file switched on: snapshots at the end and every third step, both time averages and two frequencies, the pressure average, SteadyState.ddd, Cpu.dat, Conv.ddd, two extra probes and the mesh tables.
RunOptions everythingOn(const std::string& precision) {
    return {precision,
            R"(, "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint": true)",
            R"("write_tecplot_field_snapshots_at_end_of_run": true, "write_tecplot_field_snapshots_every_this_many_time_steps": 3, "write_steady_state_ddd_at_end_of_run": true, )"
            R"("write_pres_av_dat_pressure_average": true, "write_wall_clock_seconds_to_cpu_dat": true, "print_mesh_tables_to_conv_out": true)",
            R"("accumulate_time_averages_and_fourier_modes": true, "fourier_angular_frequencies": [1.17114, 3.32])",
            R"("x": [0.3, 0.6], "y": [0.3, 0.6], "z": [0.3, 0.6])",
            R"(, "stop_early_when_largest_residual_is_below": 0)",
            4, 5, 6, "0"};
}

/// @return Options for a run with every optional file switched off, which leaves the checkpoint, the averages along y and Conv.out, and whatever the original always writes.
RunOptions everythingOff() {
    return {"double",
            R"(, "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint": false)",
            R"("write_serie_dat_and_history_dat_every_this_many_time_steps": false, "print_mesh_tables_to_conv_out": false)",
            R"("accumulate_time_averages_and_fourier_modes": false)",
            "",
            R"(, "stop_early_when_largest_residual_is_below": 0)",
            4, 5, 6, "0"};
}

/**
 * @param folder Where the run of this configuration would write its files. A file cannot say where, so the test says it here.
 * @param options What the run is asked to do.
 * @return What `options` describes, loaded the way main loads a file, with its output folder set.
 */
SimulationConfig configOf(const std::string& folder, const RunOptions& options) {
    return configInFolder(folder, configText(options));
}

/// @brief Runs the simulation, taking back from the capture what it printed.
void runQuietly(const SimulationConfig& config) { printedBy([&] { runSimulation(config); }); }

/// @brief How the files that an estimate's row stands for lie on the disk.
enum class Layout {
    OneOfEach,           ///< The row's `bytesOfOne` is the length of all the listed files together, and there is one such set.
    EachLikeTheOthers,   ///< Each listed file that exists is at most `bytesOfOne` long, or exactly that if the row is exact, and `howMany` of them exist.
    FoldersOfFiles       ///< There are `howMany` folders whose names begin with the first listed name; in each, the files listed after it together are `bytesOfOne` long.
};

/// @brief One row of the estimate, and the files it stands for.
struct RowOnDisk {
    std::string rowBeginning;        ///< How the row's name begins.
    Layout layout;                   ///< How its files lie.
    bool isExact;                    ///< Whether the files have exactly the length the estimate gives, or the estimate is only a ceiling because their lengths grow with what the run does.
    std::vector<std::string> files;  ///< Their names, or for folders the beginning of the folders' names and then the names of the files inside.
};

/// @return Where each row of the estimate is on the disk.
std::vector<RowOnDisk> theTable() {
    return {{"checkpoint.cfdc", Layout::OneOfEach, true, {"checkpoint.cfdc"}},
            {"Conv.ddd", Layout::OneOfEach, true, {"Conv.ddd"}},
            {"snapshot_step_", Layout::FoldersOfFiles, true, {"snapshot_step_", "Tmpr.dat", "Vx.dat", "Vy.dat", "Vz.dat", "Potential.dat", "Pres.dat"}},
            {"Tmpr.dat, Vx.dat", Layout::OneOfEach, true, {"Tmpr.dat", "Vx.dat", "Vy.dat", "Vz.dat", "Potential.dat", "Pres.dat"}},
            {"Vx_av.dat", Layout::OneOfEach, true, {"Vx_av.dat", "Vy_av.dat", "Vz_av.dat", "Tmpr_av.dat"}},
            {"Amplitudes.dat", Layout::OneOfEach, true, {"Amplitudes.dat"}},
            {"Average_velocity.ddd", Layout::OneOfEach, true, {"Average_velocity.ddd"}},
            {"Pres_av.dat", Layout::OneOfEach, true, {"Pres_av.dat"}},
            {"SteadyState.ddd", Layout::OneOfEach, true, {"SteadyState.ddd"}},
            {"Psi_Yaverage.dat", Layout::OneOfEach, true, {"Psi_Yaverage.dat", "Tmpr_Yaverage.dat"}},
            {"Serie.dat", Layout::EachLikeTheOthers, false, {"Serie.dat", "History.dat", "History_extra_1.dat", "History_extra_2.dat", "History_extra_3.dat"}},
            {"Cpu.dat", Layout::OneOfEach, false, {"Cpu.dat"}},
            {"Conv.out", Layout::OneOfEach, false, {"Conv.out"}}};
}

/// @return The length of the file at `path`, or 0 if there is none.
uint64_t sizeOf(const std::filesystem::path& path) {
    std::error_code error;
    const uint64_t size = std::filesystem::is_regular_file(path, error) ? std::filesystem::file_size(path, error) : 0;
    return error ? 0 : size;
}

/// @return The paths, relative to `folder`, of every file inside it and its folders.
std::set<std::string> everyFileIn(const std::filesystem::path& folder) {
    std::set<std::string> files;
    for (const std::filesystem::directory_entry& entry : std::filesystem::recursive_directory_iterator(folder))
        if (entry.is_regular_file()) files.insert(std::filesystem::relative(entry.path(), folder).string());
    return files;
}

/**
 * @brief Expects every file in `folder` that has anything in it to be one that a row of `estimate` stands for, and every row to have the length it says.
 * @param estimate What the estimate says about the run that left the files.
 * @param folder The run's output folder.
 * @param stoppedEarly Whether the run may have taken fewer steps than the estimate counts, which makes every row a ceiling.
 */
void expectEstimateToMatchFiles(const Estimate& estimate, const std::filesystem::path& folder, bool stoppedEarly) {
    const std::vector<RowOnDisk> table = theTable();
    std::set<std::string> accounted;
    for (const FileUse& row : estimate.files) {
        SCOPED_TRACE("row: " + row.name);
        const RowOnDisk* found = nullptr;
        for (const RowOnDisk& candidate : table)
            if (row.name.rfind(candidate.rowBeginning, 0) == 0) found = &candidate;
        ASSERT_NE(found, nullptr) << "the test does not know where this row's files are, so it cannot say whether the estimate is right";
        EXPECT_EQ(row.isExact, found->isExact) << "a row is exact when the length of its files is fixed by the grid and the settings, and a bound when it grows with what the run writes";
        const bool exact = row.isExact && !stoppedEarly;
        auto expectLength = [&](uint64_t actual, uint64_t expected) {
            if (exact) EXPECT_EQ(actual, expected);
            else EXPECT_LE(actual, expected);
        };
        if (found->layout == Layout::OneOfEach) {
            uint64_t together = 0;
            for (const std::string& name : found->files) {
                EXPECT_TRUE(std::filesystem::exists(folder / name)) << name << " is in the estimate and the run did not write it";
                together += sizeOf(folder / name);
                accounted.insert(name);
            }
            EXPECT_EQ(row.howMany, 1u);
            expectLength(together, row.bytesOfOne);
        } else if (found->layout == Layout::EachLikeTheOthers) {
            uint64_t existing = 0;
            for (const std::string& name : found->files) {
                if (!std::filesystem::exists(folder / name)) continue;
                ++existing;
                accounted.insert(name);
                expectLength(sizeOf(folder / name), row.bytesOfOne);
            }
            EXPECT_EQ(existing, row.howMany);
        } else {
            uint64_t folders = 0;
            const std::string prefix = found->files.front();
            for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(folder)) {
                if (!entry.is_directory() || entry.path().filename().string().rfind(prefix, 0) != 0) continue;
                ++folders;
                uint64_t together = 0;
                for (size_t i = 1; i < found->files.size(); ++i) {
                    together += sizeOf(entry.path() / found->files[i]);
                    accounted.insert((std::filesystem::path(entry.path().filename()) / found->files[i]).string());
                }
                expectLength(together, row.bytesOfOne);
            }
            if (stoppedEarly) EXPECT_LE(folders, row.howMany);
            else EXPECT_EQ(folders, row.howMany);
        }
    }
    uint64_t total = 0;
    for (const std::string& name : everyFileIn(folder)) {
        total += sizeOf(folder / name);
        if (sizeOf(folder / name) > 0) EXPECT_TRUE(accounted.count(name)) << name << " is in the folder and in no row of the estimate";
    }
    EXPECT_LE(total, estimate.filesBytes());
    if (!stoppedEarly) EXPECT_GT(total, estimate.filesBytes() / 2) << "an estimate of more than twice what the run wrote is not much of an estimate";
    std::printf("[ resource estimate ] the run left %llu bytes in %s; the estimate says %llu\n", (unsigned long long)total, folder.c_str(), (unsigned long long)estimate.filesBytes());
}

} // namespace

namespace {

class ResourceEstimateRunTest : public RestoresTheCurrentGpu {};
class MachineResourcesTest : public RestoresTheCurrentGpu {};
class CheckConfigEstimateTest : public RestoresTheCurrentGpu {};
class MissingGpuTest : public RestoresTheCurrentGpu {};

} // namespace

TEST_F(ResourceEstimateRunTest, EveryFileARunLeavesIsInTheEstimateWithTheLengthItGivesInDoublePrecision) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::string folder = folders.inside("everything_double").string();
    const SimulationConfig config = configOf(folder, everythingOn("double"));
    runQuietly(config);
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.steps, 6);
    expectEstimateToMatchFiles(estimate, folder, false);
    EXPECT_EQ(lineCountOf(folder + "/Serie.dat"), (size_t)estimate.steps) << "a line a step";
    EXPECT_EQ(lineCountOf(folder + "/History_extra_2.dat"), (size_t)estimate.steps);
}

TEST_F(ResourceEstimateRunTest, EveryFileARunLeavesIsInTheEstimateWithTheLengthItGivesInSinglePrecision) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::string folder = folders.inside("everything_single").string();
    const SimulationConfig config = configOf(folder, everythingOn("single"));
    runQuietly(config);
    expectEstimateToMatchFiles(resource_estimate::estimate(config), folder, false);
}

TEST_F(ResourceEstimateRunTest, TheAmplitudesFileOfSixFrequenciesHasTheLengthTheEstimateGives) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::string folder = folders.inside("six_frequencies").string();
    RunOptions options = everythingOn("double");
    options.timeAveraging = R"("accumulate_time_averages_and_fourier_modes": true, "fourier_angular_frequencies": [0.5, 1.17114, 2.0, 3.32, 4.1, 5.9])";
    const SimulationConfig config = configOf(folder, options);
    runQuietly(config);
    const Estimate estimate = resource_estimate::estimate(config);
    expectEstimateToMatchFiles(estimate, folder, false);
    uint64_t expected = 0;
    for (const FileUse& row : estimate.files)
        if (row.name == "Amplitudes.dat") expected = row.bytesOfOne;
    EXPECT_GT(expected, 0u);
    EXPECT_EQ(sizeOf(folder + "/Amplitudes.dat"), expected) << "sixteen numbers a point, which take two lines";
}

TEST_F(ResourceEstimateRunTest, ARunWithEveryOptionalFileOffLeavesWhatTheEstimateSays) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::string folder = folders.inside("everything_off").string();
    const SimulationConfig config = configOf(folder, everythingOff());
    runQuietly(config);
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.files.size(), 3u) << "the checkpoint, the averages along y and Conv.out";
    expectEstimateToMatchFiles(estimate, folder, false);
    EXPECT_EQ(sizeOf(folder + "/Serie.dat"), 0u);
}

TEST_F(ResourceEstimateRunTest, TheStepsAreTheLinesWhateverTheIntervalBetweenLines) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::string folder = folders.inside("every_second").string();
    RunOptions options = everythingOn("double");
    options.outputEntries += R"(, "write_serie_dat_and_history_dat_every_this_many_time_steps": 2)";
    options.timeAveraging = R"("accumulate_time_averages_and_fourier_modes": true, "fourier_angular_frequencies": [1.17114])";
    const SimulationConfig config = configOf(folder, options);
    runQuietly(config);
    const Estimate estimate = resource_estimate::estimate(config);
    expectEstimateToMatchFiles(estimate, folder, false);
    EXPECT_EQ(lineCountOf(folder + "/Serie.dat"), (size_t)estimate.steps / 2);
}

TEST_F(ResourceEstimateRunTest, ARunThatStopsEarlyLeavesNoMoreThanTheEstimateSays) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::string folder = folders.inside("stops_early").string();
    RunOptions options = everythingOn("double");
    options.numericsEntries = R"(, "stop_early_when_largest_residual_is_below": 1e30)";
    SimulationConfig config = configOf(folder, options);
    runQuietly(config);
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.steps, 6);
    EXPECT_EQ(lineCountOf(folder + "/Serie.dat"), 1u) << "every residual is below the threshold after the first step";
    expectEstimateToMatchFiles(estimate, folder, true);
}

namespace {

/// @brief Builds the simulation of `config` on the GPUs, starts it, and says how much memory each GPU has less than before.
/// @return For each GPU the estimate has an entry for, the bytes that its free memory fell by.
template<typename Real>
std::map<int, uint64_t> memoryTaken(const SimulationConfig& config, const std::vector<GpuUse>& gpus) {
    std::map<int, uint64_t> before, taken;
    for (const GpuUse& gpu : gpus) before[gpu.device] = freeBytesOf(gpu.device);
    {
        CfdSimulation<Real> simulation(config);
        simulation.initialize();
        for (const GpuUse& gpu : gpus) {
            const uint64_t after = freeBytesOf(gpu.device);
            taken[gpu.device] = before[gpu.device] > after ? before[gpu.device] - after : 0;
        }
    }
    return taken;
}

/**
 * @brief Expects the memory that a simulation took on each GPU to be at least what the estimate counts for its arrays, and not to exceed the estimate by more than CUDA keeps for itself.
 * @param estimate What the estimate says.
 * @param taken What the simulation took on each GPU.
 */
void expectMemoryToBeWhatTheEstimateSays(const Estimate& estimate, const std::map<int, uint64_t>& taken) {
    for (const GpuUse& gpu : estimate.gpus) {
        SCOPED_TRACE("GPU " + std::to_string(gpu.device));
        const uint64_t arrays = gpu.fieldBytes + gpu.meshBytes + gpu.averageBytes;
        const uint64_t measured = taken.at(gpu.device);
        std::printf("[ resource estimate ] GPU %d: estimated %llu bytes (arrays %llu, solver matrices %llu); the simulation took %llu\n", gpu.device, (unsigned long long)gpu.total(),
                    (unsigned long long)arrays, (unsigned long long)gpu.solverBytes, (unsigned long long)measured);
        EXPECT_GE((double)measured, 0.9 * (double)arrays) << "the arrays are certainly on the GPU, so it must have lost at least their size";
        EXPECT_LE(measured, gpu.total() + kCudaOverheadBytes) << "more than the estimate and what CUDA keeps for itself";
    }
}

/**
 * @brief The memory of one grid of the test of how the uncounted memory grows: what the estimate counted on the GPU, and what the GPU lost.
 */
struct MemoryOfOneGrid {
    int intervals;     ///< The grid has this many intervals along each axis.
    uint64_t counted;  ///< Everything that the estimate counts for the GPU: the arrays, the matrices of the solvers and the mesh.
    uint64_t taken;    ///< How much the free memory of the GPU fell by when the simulation was built and started.

    /// @return What the GPU took beside what the estimate counts; negative when the estimate counts the solvers' matrices at their most and the run takes fewer.
    double uncounted() const { return (double)taken - (double)counted; }
};

} // namespace

TEST_F(ResourceEstimateRunTest, TheMemoryASimulationTakesOnAGpuIsAtLeastTheArraysTheEstimateCountsAndNotMuchMore) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunOptions options = everythingOff();
    options.intervalsX = options.intervalsY = options.intervalsZ = 64;
    options.gpuOfVelocityZAndPotential = "0";
    SimulationConfig config = configOf(folders.inside("memory").string(), options);
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 1u);
    expectMemoryToBeWhatTheEstimateSays(estimate, memoryTaken<double>(config, estimate.gpus));

    config.precision = Precision::Single;
    const Estimate single = resource_estimate::estimate(config);
    expectMemoryToBeWhatTheEstimateSays(single, memoryTaken<float>(config, single.gpus));
}

TEST_F(ResourceEstimateRunTest, TheMemoryOfTimeAveragingIsOnTheGpusOfTheFieldsItAverages) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunOptions options = everythingOn("double");
    options.intervalsX = options.intervalsY = options.intervalsZ = 48;
    options.gpuOfVelocityZAndPotential = "0";
    const SimulationConfig config = configOf(folders.inside("averages").string(), options);
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 1u);
    EXPECT_GT(estimate.gpus[0].averageBytes, 0u);
    expectMemoryToBeWhatTheEstimateSays(estimate, memoryTaken<double>(config, estimate.gpus));
}

/**
 * What a GPU holds beside the arrays of a simulation is CUDA's own memory: its context, the handles of its libraries and their workspaces, and what the driver adds
 * by rounding. That is a fixed amount, about the same for a small grid and a large one. If the estimate left uncounted something that grows with the grid, such as an
 * array of the size of a field, the report of a file that says "check_settings" would call a large grid safe that does not fit, although it is right for the small grids of the other
 * tests. So the same simulation is built at 64, 128 and 192 intervals along each axis, as many of them as fit comfortably in the free memory, and what is taken beside
 * the estimate at each larger grid may exceed what is taken at the smallest by no more than a small share of the arrays that it counts more.
 */
TEST_F(ResourceEstimateRunTest, WhatTheGpuTakesBesideTheEstimateDoesNotGrowWithTheGrid) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunOptions options = everythingOff();
    options.gpuOfVelocityZAndPotential = "0";
    std::vector<MemoryOfOneGrid> grids;
    for (const int intervals : {64, 128, 192}) {
        options.intervalsX = options.intervalsY = options.intervalsZ = intervals;
        const SimulationConfig config = configOf(folders.inside("grid_" + std::to_string(intervals)).string(), options);
        const Estimate estimate = resource_estimate::estimate(config);
        ASSERT_EQ(estimate.gpus.size(), 1u);
        if ((double)estimate.gpus[0].total() > kLargestShareOfFreeMemory * (double)freeBytesOf(estimate.gpus[0].device)) break;
        const std::map<int, uint64_t> taken = memoryTaken<double>(config, estimate.gpus);
        expectMemoryToBeWhatTheEstimateSays(estimate, taken);
        grids.push_back({intervals, estimate.gpus[0].total(), taken.at(estimate.gpus[0].device)});
        std::printf("[ resource estimate ] %d intervals along each axis: the estimate counts %llu bytes, the GPU took %llu, so %.1f MiB beside the estimate\n", intervals,
                    (unsigned long long)grids.back().counted, (unsigned long long)grids.back().taken, grids.back().uncounted() / (1024.0 * 1024.0));
    }
    if (grids.size() < 2) GTEST_SKIP() << "this GPU has too little free memory for two grids";
    const MemoryOfOneGrid& smallest = grids.front();
    for (size_t larger = 1; larger < grids.size(); ++larger) {
        const MemoryOfOneGrid& grid = grids[larger];
        SCOPED_TRACE(std::to_string(grid.intervals) + " intervals along each axis");
        const double countedMore = (double)grid.counted - (double)smallest.counted;
        const double uncountedMore = grid.uncounted() - smallest.uncounted();
        EXPECT_LE(uncountedMore, kUncountedShareOfGrowth * countedMore + (double)kRoundingSlackBytes)
            << "the GPU takes " << uncountedMore << " bytes more beside the estimate than it does at " << smallest.intervals << " intervals, for arrays that the estimate counts " << countedMore
            << " bytes more of: something that grows with the grid is not in the estimate";
    }
}

TEST_F(ResourceEstimateRunTest, FieldsSplitOverTwoGpusTakeMemoryOnEachGpuAsTheEstimateSays) {
    if (countGpus() < 2) GTEST_SKIP() << "fewer than two CUDA devices";
    const TemporaryFolder folders(kFolderName);
    RunOptions options = everythingOff();
    options.intervalsX = options.intervalsY = options.intervalsZ = 64;
    options.gpuOfVelocityZAndPotential = "1";
    const SimulationConfig config = configOf(folders.inside("two_gpus").string(), options);
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 2u);
    expectMemoryToBeWhatTheEstimateSays(estimate, memoryTaken<double>(config, estimate.gpus));
}

namespace {

/// @brief Moves the calling thread to the last of the `count` GPUs of this computer, if it has any.
/// @return The GPU that CUDA says the thread is using afterwards; nothing if CUDA cannot say.
std::optional<int> moveToTheLastGpu(int count) {
    if (count > 0) moveThreadTo(count - 1);
    return gpuOfTheThread();
}

} // namespace

TEST_F(MachineResourcesTest, ReadsWhatThisComputerHasAndLeavesTheCurrentGpuAlone) {
    const TemporaryFolder folders(kFolderName);
    SimulationConfig config = configOf(folders.inside("not/made/yet").string(), everythingOff());
    const int count = countGpus();
    const std::optional<int> before = moveToTheLastGpu(count);
    if (count > 0) ASSERT_TRUE(before.has_value());
    const MachineResources machine = readMachineResources(config);
    if (count > 0) EXPECT_EQ(gpuOfTheThread(), before) << "asking about the GPUs must not move the calling thread to another one";
    EXPECT_EQ(machine.gpuCount, count);
    std::set<int> listed;
    for (const GpuMemory& gpu : machine.gpus) {
        listed.insert(gpu.device);
        EXPECT_GE(gpu.device, 0);
        EXPECT_LT(gpu.device, count);
        EXPECT_GT(gpu.totalBytes, 0u);
        EXPECT_GT(gpu.freeBytes, 0u);
        EXPECT_LE(gpu.freeBytes, gpu.totalBytes);
        EXPECT_FALSE(gpu.name.empty());
        std::printf("[ machine resources ] GPU %d, %s: %llu bytes free of %llu\n", gpu.device, gpu.name.c_str(), (unsigned long long)gpu.freeBytes, (unsigned long long)gpu.totalBytes);
    }
    std::set<int> expected;
    for (const int device : config.fieldDevices())
        if (device < count) expected.insert(device);
    EXPECT_EQ(listed, expected) << "the GPUs that the configuration uses and this computer has, and no others";
    EXPECT_EQ(machine.diskFolder, folders.inside("").parent_path().string()) << "the folder of the output directory that exists is the one measured";
    ASSERT_TRUE(machine.diskFreeBytes.has_value());
    EXPECT_GT(*machine.diskFreeBytes, 0u);
    ASSERT_TRUE(machine.hostAvailableBytes.has_value()) << "Linux says how much memory is available";
    EXPECT_GT(*machine.hostAvailableBytes, 0u);
    EXPECT_FALSE(std::filesystem::exists(folders.inside("not"))) << "asking must not create the output directory";
}

namespace {

/// @return What /proc/meminfo says is available, in bytes, read here and not by the program; nothing if this system does not say.
std::optional<uint64_t> memoryAvailableAccordingToTheSystem() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        unsigned long long kibibytes = 0;
        if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kibibytes) == 1) return (uint64_t)kibibytes * 1024;
    }
    return std::nullopt;
}

} // namespace

TEST_F(MachineResourcesTest, TheAvailableComputerMemoryIsWhatTheSystemSaysAndInBytes) {
    const TemporaryFolder folders(kFolderName);
    const SimulationConfig config = configOf(folders.inside("x").string(), everythingOff());
    const std::optional<uint64_t> before = memoryAvailableAccordingToTheSystem();
    const MachineResources machine = readMachineResources(config);
    const std::optional<uint64_t> after = memoryAvailableAccordingToTheSystem();
    if (!before || !after) GTEST_SKIP() << "this system does not say how much memory is available";
    ASSERT_TRUE(machine.hostAvailableBytes.has_value());
    EXPECT_GE(*machine.hostAvailableBytes, std::min(*before, *after) / 2) << "the system counts in kibibytes and the figure is in bytes";
    EXPECT_LE(*machine.hostAvailableBytes, std::max(*before, *after) * 2);
}

TEST_F(MachineResourcesTest, TheDiskFolderIsNamedWithoutDotsAndWithoutAFinalSlash) {
    const TemporaryFolder folders(kFolderName);
    std::filesystem::create_directories(folders.inside("exists"));
    const SimulationConfig config = configOf(folders.inside(".").string() + "/exists/", everythingOff());
    EXPECT_EQ(readMachineResources(config).diskFolder, folders.inside("exists").string()) << "the folder is the one that exists, as a person would write it";
    const SimulationConfig deeper = configOf(folders.inside(".").string() + "/exists/not/made/yet/", everythingOff());
    EXPECT_EQ(readMachineResources(deeper).diskFolder, folders.inside("exists").string()) << "and so is the nearest one that exists when the output folder does not";
}

TEST_F(MachineResourcesTest, CountingTheGpusAgreesWithCudaAndMovesNoThread) {
    const int count = countGpus();
    const std::optional<int> before = moveToTheLastGpu(count);
    if (count > 0) ASSERT_TRUE(before.has_value());
    EXPECT_EQ(countGpus(), count);
    if (count > 0) EXPECT_EQ(gpuOfTheThread(), before);
    const TemporaryFolder folders(kFolderName);
    EXPECT_EQ(readMachineResources(configOf(folders.inside("x").string(), everythingOff())).gpuCount, countGpus());
}

TEST_F(MachineResourcesTest, AGpuTheComputerLacksIsNotListed) {
    const TemporaryFolder folders(kFolderName);
    RunOptions options = everythingOff();
    options.gpuOfVelocityZAndPotential = std::to_string(countGpus());
    const SimulationConfig config = configOf(folders.inside("far").string(), options);
    const MachineResources machine = readMachineResources(config);
    EXPECT_EQ(machine.gpuCount, countGpus());
    for (const GpuMemory& gpu : machine.gpus) EXPECT_NE(gpu.device, countGpus()) << "the first number that the computer lacks is not asked about";
}

namespace {

/// @return The message of the std::runtime_error that `action` throws; "no exception" if it throws nothing and "another exception" if it throws anything else.
template<typename Action>
std::string messageThrownBy(Action action) {
    try {
        action();
    } catch (const std::runtime_error& error) {
        return error.what();
    } catch (...) {
        return "another exception";
    }
    return "no exception";
}

/// @return How this computer's GPUs are said in the message of a GPU that it lacks.
std::string whatTheComputerHas(int count) {
    return count == 0 ? "no CUDA GPU" : count == 1 ? "1 GPU, numbered 0" : std::to_string(count) + " GPUs, numbered 0 to " + std::to_string(count - 1);
}

} // namespace

TEST_F(MissingGpuTest, TheMessageNamesTheGpusThatThisComputerLacksAndTheFieldsOnThem) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const int count = countGpus();
    RunOptions options = everythingOff();
    options.gpuOfVelocityZAndPotential = std::to_string(count + 4);
    const SimulationConfig config = configOf(folders.inside("far").string(), options);
    const std::string expected = "The configuration puts fields on GPU " + std::to_string(count + 4) + " (gpu.velocity.z, gpu.electric_potential), and this computer has " +
                                 whatTheComputerHas(count) + ". Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has.";
    EXPECT_EQ(lackingGpusMessage(config), expected);
    EXPECT_EQ(lackingGpusMessage(resource_estimate::estimate(config), count), expected) << "the configuration's message is the estimate's message for the GPUs that CUDA reports";
}

TEST_F(MissingGpuTest, ACompleteComputerIsToldNothing) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunOptions options = everythingOff();
    options.gpuOfVelocityZAndPotential = std::to_string(countGpus() - 1);
    EXPECT_EQ(lackingGpusMessage(configOf(folders.inside("here").string(), options)), "");
}

TEST_F(MissingGpuTest, TheMessageNamesTheGpusThatRunsAtTheSameTimeAreMeantToBeOnAndTheSettingToChange) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const int count = countGpus();
    SimulationConfig config = configOf(folders.inside("far").string(), everythingOff());
    config.gpuOfEachRunAtTheSameTime = std::vector<int>{0, count + 2};
    const std::string expected = "The configuration puts runs on GPU " + std::to_string(count + 2) + " (run worker 2), and this computer has " + whatTheComputerHas(count) +
                                 ". Set program.use_gpus to GPUs that this computer has.";
    EXPECT_EQ(lackingGpusMessage(config), expected);
    EXPECT_EQ(lackingGpusMessage(resource_estimate::estimate(config), count), expected) << "the configuration's message is the estimate's message for the GPUs that CUDA reports";
}

TEST_F(MissingGpuTest, TheGpusThatARunListNeedsAreRequiredByTheLoopAndAComputerThatHasThemIsToldNothing) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    SimulationConfig config = configOf(folders.inside("far").string(), everythingOff());
    config.gpuOfEachRunAtTheSameTime = std::vector<int>{0, countGpus()};
    EXPECT_EQ(messageThrownBy([&] { requireTheGpus(config); }), lackingGpusMessage(config));
    config.gpuOfEachRunAtTheSameTime = std::vector<int>{0, countGpus() - 1};
    EXPECT_EQ(messageThrownBy([&] { requireTheGpus(config); }), "no exception");
}

TEST_F(MissingGpuTest, ARunThatNeedsAMissingGpuIsRefusedBeforeAnythingIsMadeOrWritten) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path output = folders.inside("never_made");
    RunOptions options = everythingOn("double");
    options.gpuOfVelocityZAndPotential = std::to_string(countGpus() + 1);
    const SimulationConfig config = configOf(output.string(), options);
    const std::string expected = lackingGpusMessage(config);
    ASSERT_FALSE(expected.empty());
    EXPECT_EQ(messageThrownBy([&] { CfdSimulation<double> simulation(config); }), expected);
    EXPECT_EQ(messageThrownBy([&] { CfdSimulation<float> simulation(config); }), expected);
    EXPECT_EQ(messageThrownBy([&] { runQuietly(config); }), expected);
    EXPECT_EQ(messageThrownBy([&] { (void)measureSpeed(config, SpeedPlan{0, 1, 1, 0.0}); }), expected);
    EXPECT_FALSE(std::filesystem::exists(output)) << "no folder is made for a run that cannot start";
}

/// @return `text`, a configuration, with program.what_to_do_with_this_file given as "check_settings".
std::string sayingToCheck(const std::string& text) { return sayingToDo(text, "check_settings"); }

TEST_F(CheckConfigEstimateTest, TheReportOfAFileThatSaysToCheckItsSettingsHasWhatTheRunWillNeedAfterTheSettingsAndWritesNothing) {
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path whereTheRunFolderWouldGo = folders.inside("never_made");
    const std::filesystem::path file = folders.inside("config.json");
    {
        std::ofstream out(file);
        out << sayingToCheck(configText(everythingOn("double")));
    }
    const CommandResult result = runFile(file.string(), whereTheRunFolderWouldGo);
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_EQ(result.err, "");
    EXPECT_TRUE(contains(result.out, "is a valid configuration.")) << result.out;
    const size_t settings = result.out.find("Every setting, with where its value came from");
    const size_t needs = result.out.find("What this run will need, worked out from the settings alone");
    ASSERT_NE(settings, std::string::npos);
    ASSERT_NE(needs, std::string::npos);
    EXPECT_LT(settings, needs) << "the estimate follows the settings";
    for (const char* heading : {"Time steps: at most 6 ", "GPU memory, in double precision on a grid of 4 x 5 x 6 intervals:", "Computer memory: at most", "Disk space for the files in ",
                                "must be free."})
        EXPECT_TRUE(contains(flat(result.out), heading)) << heading << "\n" << result.out;
    EXPECT_TRUE(contains(result.out, "Timing a few steps of " + file.string() + " on this computer. Nothing is written.") || contains(result.out, "Not timed: this computer cannot take a few steps of this file as it stands."))
        << "it says how long the run takes, or why that cannot be said here\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(whereTheRunFolderWouldGo)) << "checking a file makes no output_<i> folder, nor the folder that would hold it";
    EXPECT_TRUE(contains(result.out, "The simulation was not run: program.what_to_do_with_this_file is \"check_settings\" in this file. Set it to \"run\" to run it.")) << result.out;
    std::printf("%s\n", result.out.substr(needs).c_str());
}

/// A file that says to check its settings and asks for several runs is told what all of them take, and that they start from the same state when nothing is random; nothing is written.
TEST_F(CheckConfigEstimateTest, AFileThatAsksForSeveralRunsIsToldWhatAllOfThemTakeAndWritesNothing) {
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path whereTheRunFolderWouldGo = folders.inside("never_made");
    const std::filesystem::path file = folders.inside("config.json");
    {
        std::ofstream out(file);
        out << askingForRuns(sayingToCheck(configText(everythingOn("double"))), 4);
    }
    const CommandResult result = runFile(file.string(), whereTheRunFolderWouldGo);
    EXPECT_EQ(result.status, 0) << result.err;
    for (const char* part : {"so the program takes up to 24 in all", "and those of the 4 runs, which have a folder each, take",
                             "The file asks for 4 runs, one after the other (program.what_to_do_with_this_file), but no starting value is random, so every run starts from the same state."})
        EXPECT_TRUE(contains(flat(result.out), part)) << part << "\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(whereTheRunFolderWouldGo)) << "checking a file makes no folder, however many runs it asks for";
}

TEST_F(CheckConfigEstimateTest, AFileThatIsNotAcceptedGetsNoEstimate) {
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path file = folders.inside("bad.json");
    {
        std::ofstream out(file);
        out << sayingToCheck(R"({ "grid_length": { "x": 4 } })");
    }
    const CommandResult result = runFile(file.string(), folders.inside("where_the_run_would_go"));
    EXPECT_EQ(result.status, 1);
    EXPECT_FALSE(contains(result.out, "What this run will need"));
    EXPECT_TRUE(contains(result.err, "Config error:")) << result.err;
}
