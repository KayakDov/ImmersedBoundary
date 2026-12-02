/**
 * @file test_measure_speed.cu
 * @brief GoogleTest verification of `cfdSolver --measure-speed`: that a rehearsal takes the steps its plan asks for and times each of them, that it
 * writes nothing and creates no folder, that it fails where the run would fail, and that the command reports it and refuses what it cannot do.
 *
 * What the rehearsal measures cannot be checked against a known time, so these tests check what can be known: how many steps were taken and timed, that the
 * times are positive and ordered, that the stopping rule of the plan is the rule that the plan states, and that the files and folders that a run would make
 * are not made. test_resource_estimate.cpp checks the words of the report.
 *
 * The rehearsals need a CUDA device and skip themselves without one; the command's refusals need none.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "CfdSimulation.h"
#include "ConfigCommands.h"
#include "ResourceEstimate.h"
#include "SimulationConfig.h"
#include "SpeedCommand.h"
#include "SpeedMeasurement.h"

using namespace resource_estimate;

namespace {

/**
 * @brief Captures what the code under test prints to standard output or to standard error, from its construction until finish() is called or the object ends.
 *
 * googletest stops the whole run with a fatal error when a capture is begun while another of the same stream is still open, so a test that fails, or whose code
 * throws, between the start and the end of a capture would take down every later test that captures. The destructor ends the capture whatever happened.
 * @tparam kStandardError Whether the stream is standard error; if not, it is standard output.
 */
template<bool kStandardError>
class CapturedStream {
public:
    CapturedStream() {
        if constexpr (kStandardError) testing::internal::CaptureStderr();
        else testing::internal::CaptureStdout();
    }
    CapturedStream(const CapturedStream&) = delete;
    CapturedStream& operator=(const CapturedStream&) = delete;
    ~CapturedStream() {
        if (open_) take();
    }

    /// @return What was printed since the capture began; the capture ends.
    std::string finish() {
        open_ = false;
        return take();
    }

private:
    static std::string take() {
        if constexpr (kStandardError) return testing::internal::GetCapturedStderr();
        else return testing::internal::GetCapturedStdout();
    }

    bool open_ = true;
};

using CapturedStdout = CapturedStream<false>;
using CapturedStderr = CapturedStream<true>;

/// @return The number of CUDA devices; 0 if the query fails.
int deviceCount() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

/// @return Whether `text` contains `part`.
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

/// @return `text` with every run of spaces and line breaks made into one space, so that a phrase can be looked for where a report broke a line in it.
std::string flat(const std::string& text) {
    std::string joined;
    bool pending = false;
    for (const char c : text) {
        if (c == ' ' || c == '\n') {
            pending = !joined.empty();
            continue;
        }
        if (pending) joined += ' ';
        pending = false;
        joined += c;
    }
    return joined;
}

/// @return The bytes of the file at `path`, or an empty string if there is no such file.
std::string bytesOf(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/// @brief A folder in the temporary directory that is emptied and removed when the object goes.
class TemporaryFolder {
public:
    TemporaryFolder() : path_(std::filesystem::temp_directory_path() / ("cfd_measure_speed_test_" + std::to_string(::getpid()))) {
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~TemporaryFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TemporaryFolder(const TemporaryFolder&) = delete;
    TemporaryFolder& operator=(const TemporaryFolder&) = delete;

    /// @return The path of the folder or file `name` inside this one.
    std::filesystem::path inside(const std::string& name) const { return path_ / name; }

private:
    std::filesystem::path path_;
};

/**
 * @param folder The run's output folder.
 * @param precision `single` or `double`.
 * @param moreSections Further sections of the file, each beginning with a comma.
 * @return The text of a configuration file for six steps of a cavity of 4 by 5 by 6 intervals.
 */
std::string configText(const std::string& folder, const std::string& precision, const std::string& moreSections) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    return R"({
  "grid": { "grid_length_x": 4, "grid_length_y": 5, "grid_length_z": 6 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "biot": 0.0, "prandtl": 0.054, "hartmann": 10.0 },
  "mesh": { "apply_tanh_clustering_towards_walls": false },
  "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + precision + R"(" },
  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
  "output": { "output_directory": ")" + folder + R"(" },
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( })" + moreSections + R"(
})";
}

/// @brief The sections that switch on everything that a step does besides the time scheme.
const char* const kEveryOptionalPartOfAStep =
    R"(, "time_averaging": { "accumulate_time_averages_and_fourier_modes": true, "fourier_angular_frequencies": [1.17114, 3.32] },
  "history_probe": { "x_positions_of_extra_probes": [0.3, 0.6], "y_positions_of_extra_probes": [0.3, 0.6], "z_positions_of_extra_probes": [0.3, 0.6] },
  "diagnostics": { "print_conservation_checks_to_terminal": true, "conservation_check_every_this_many_time_steps": 2 })";

/// @return The configuration that `configText` describes, loaded the way main loads a file.
SimulationConfig configOf(const std::string& folder, const std::string& precision, const std::string& moreSections) {
    return SimulationConfig::loadFromText(configText(folder, precision, moreSections), "the test");
}

/// @return A simulation of the configuration in double precision, its starting flow set.
std::unique_ptr<CfdSimulation<double>> startedSimulation(const SimulationConfig& config) {
    auto simulation = std::make_unique<CfdSimulation<double>>(config);
    simulation->initialize();
    return simulation;
}

} // namespace

namespace {

/**
 * @brief The fixture of every test here that asks about GPUs or runs on them: each test finds the thread using the GPU it was using, and leaves it using that GPU.
 *
 * Asking a GPU for its memory, or running a simulation on several, moves the thread to another GPU. The tests that run after these expect the thread where it
 * was, as they would find it if these had not run.
 */
class RestoresTheCurrentGpu : public testing::Test {
protected:
    void SetUp() override { known_ = cudaGetDevice(&current_) == cudaSuccess; }
    void TearDown() override {
        if (known_) cudaSetDevice(current_);
    }

private:
    int current_ = 0;
    bool known_ = false;
};
class SpeedPlanTest : public RestoresTheCurrentGpu {};
class MeasureSpeedTest : public RestoresTheCurrentGpu {};
class SpeedCommandTest : public RestoresTheCurrentGpu {};

} // namespace

TEST_F(SpeedPlanTest, TheCommandRehearsesThreeWarmUpStepsThenThreeToTwentyTimedStepsForUpToTenSeconds) {
    const SpeedPlan plan = speedCommandPlan();
    EXPECT_EQ(plan.warmUpSteps, 3);
    EXPECT_EQ(plan.fewestTimedSteps, 3);
    EXPECT_EQ(plan.mostTimedSteps, 20);
    EXPECT_DOUBLE_EQ(plan.secondsToSpend, 10.0);
}

TEST_F(SpeedPlanTest, TheUsageTextListsTheRequest) {
    const std::string usage = config_schema::usageText();
    EXPECT_TRUE(contains(usage, "cfdSolver --measure-speed <config.json>")) << usage;
}

TEST_F(MeasureSpeedTest, TheRehearsalTakesTheWarmUpStepsAndTheFewestTimedStepsWhenNoTimeIsToBeSpent) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    EXPECT_EQ(simulation->stepsTaken(), 0);
    const SpeedMeasurement measurement = simulation->timeSteps({2, 3, 10, 0.0});
    EXPECT_EQ(measurement.warmUpSteps, 2);
    EXPECT_EQ(measurement.timedSteps, 3) << "the budget of no seconds is spent at once, but three steps are timed whatever the budget";
    EXPECT_EQ(simulation->stepsTaken(), 5);
}

TEST_F(MeasureSpeedTest, TheRehearsalTakesAsManyTimedStepsAsAreAllowedWhileTheBudgetIsNotSpent) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    const SpeedMeasurement measurement = simulation->timeSteps({1, 2, 5, 120.0});
    EXPECT_EQ(measurement.warmUpSteps, 1);
    EXPECT_EQ(measurement.timedSteps, 5) << "two minutes are not spent by five steps, so the most are taken";
    EXPECT_EQ(simulation->stepsTaken(), 6);
}

TEST_F(MeasureSpeedTest, TheRehearsalHasNoWarmUpWhenThePlanAsksForNone) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    const SpeedMeasurement measurement = simulation->timeSteps({0, 1, 1, 0.0});
    EXPECT_EQ(measurement.warmUpSteps, 0);
    EXPECT_EQ(measurement.timedSteps, 1);
    EXPECT_EQ(simulation->stepsTaken(), 1);
    EXPECT_GT(measurement.secondsPerStep, 0.0);
}

TEST_F(MeasureSpeedTest, TheRehearsalStopsOnceTheBudgetIsSpentAndNotMoreThanOneStepLater) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    constexpr double kBudget = 0.02;
    const TemporaryFolder folders;
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    const SpeedMeasurement measurement = simulation->timeSteps({0, 2, 10000, kBudget});
    const double spent = measurement.secondsPerStep * measurement.timedSteps;
    EXPECT_GE(measurement.timedSteps, 2);
    EXPECT_LT(measurement.timedSteps, 10000) << "a rehearsal that spends 0.02 seconds on steps that take a millisecond or more does not take ten thousand of them";
    EXPECT_GE(spent, kBudget) << "it stopped before the budget was spent";
    if (measurement.timedSteps > 2) EXPECT_LT((measurement.timedSteps - 1) * measurement.fastestStepSeconds, kBudget) << "it went on after the budget was spent";
}

TEST_F(MeasureSpeedTest, TheTimesArePositiveAndTheMeanLiesBetweenTheFastestAndTheSlowestStep) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    const SpeedMeasurement measurement = simulation->timeSteps({1, 4, 4, 0.0});
    EXPECT_GT(measurement.fastestStepSeconds, 0.0);
    EXPECT_LE(measurement.fastestStepSeconds, measurement.secondsPerStep);
    EXPECT_LE(measurement.secondsPerStep, measurement.slowestStepSeconds);
    EXPECT_EQ(measurement.setupSeconds, 0.0) << "timeSteps() leaves the setting up to its caller, who timed it";
}

TEST_F(MeasureSpeedTest, APlanMustAskForATimedStepAndNothingNegative) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    EXPECT_THROW(simulation->timeSteps({-1, 1, 1, 0.0}), std::invalid_argument) << "a negative warm-up";
    EXPECT_THROW(simulation->timeSteps({0, 0, 1, 0.0}), std::invalid_argument) << "no timed step";
    EXPECT_THROW(simulation->timeSteps({0, 3, 2, 0.0}), std::invalid_argument) << "fewer at most than at least";
    EXPECT_THROW(simulation->timeSteps({0, 1, 1, -0.5}), std::invalid_argument) << "a negative budget";
    EXPECT_EQ(simulation->stepsTaken(), 0) << "a plan that is refused takes no step";
    EXPECT_NO_THROW(simulation->timeSteps({0, 1, 1, 0.0}));
}

TEST_F(MeasureSpeedTest, ARehearsalCreatesNoFolderAndWritesNoFileAndPrintsNothing) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const std::filesystem::path outputFolder = folders.inside("never_made/not_even_this");
    const SimulationConfig config = configOf(outputFolder.string(), "double", kEveryOptionalPartOfAStep);
    CapturedStdout capture;
    const SpeedMeasurement measurement = measureSpeed(config, {1, 2, 4, 0.0});
    const std::string printed = capture.finish();
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
    EXPECT_EQ(printed, "") << "the conservation check, which a run prints, is not made in a rehearsal";
    EXPECT_EQ(measurement.timedSteps, 2);
    EXPECT_GT(measurement.setupSeconds, 0.0);
}

TEST_F(MeasureSpeedTest, ARehearsalLeavesTheFilesOfAnEarlierRunInItsFolderAsTheyWere) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const std::filesystem::path outputFolder = folders.inside("earlier_run");
    const SimulationConfig config = configOf(outputFolder.string(), "double", "");
    {
        const CapturedStdout hidden;
        runSimulation(config);
    }
    std::map<std::string, std::string> before;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(outputFolder)) before[entry.path().filename().string()] = bytesOf(entry.path());
    ASSERT_FALSE(before.empty());
    measureSpeed(config, {1, 2, 2, 0.0});
    std::map<std::string, std::string> after;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(outputFolder)) after[entry.path().filename().string()] = bytesOf(entry.path());
    EXPECT_EQ(before, after) << "not a file added, removed or changed";
}

TEST_F(MeasureSpeedTest, ARehearsalOfARunThatResumesReadsItsRestartFileAndLeavesItAlone) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const std::filesystem::path firstFolder = folders.inside("first");
    {
        const CapturedStdout hidden;
        runSimulation(configOf(firstFolder.string(), "double", ""));
    }
    const std::filesystem::path checkpoint = firstFolder / "checkpoint.cfdc";
    ASSERT_TRUE(std::filesystem::exists(checkpoint));
    const std::string before = bytesOf(checkpoint);
    const std::filesystem::path secondFolder = folders.inside("second");
    const SimulationConfig resuming = configOf(secondFolder.string(), "double", R"(, "restart": { "resume_from_this_restart_file": ")" + checkpoint.string() + R"(" })");
    const SpeedMeasurement measurement = measureSpeed(resuming, {1, 2, 2, 0.0});
    EXPECT_EQ(measurement.timedSteps, 2);
    EXPECT_EQ(bytesOf(checkpoint), before);
    EXPECT_FALSE(std::filesystem::exists(secondFolder));
}

TEST_F(MeasureSpeedTest, ARestartFileThatCannotBeReadFailsTheRehearsalAsItWouldFailTheRun) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const SimulationConfig config = configOf(folders.inside("out").string(), "double",
                                             R"(, "restart": { "resume_from_this_restart_file": ")" + folders.inside("there_is_no_such_file.cfdc").string() + R"(" })");
    EXPECT_THROW(measureSpeed(config, {1, 2, 2, 0.0}), std::runtime_error);
}

TEST_F(MeasureSpeedTest, EveryPartOfAStepIsRehearsedInBothPrecisions) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    for (const char* precision : {"double", "single"}) {
        SCOPED_TRACE(precision);
        const SimulationConfig config = configOf(folders.inside(std::string("out_") + precision).string(), precision, kEveryOptionalPartOfAStep);
        CapturedStdout capture;
        const SpeedMeasurement measurement = measureSpeed(config, {1, 3, 3, 0.0});
        const std::string printed = capture.finish();
        EXPECT_EQ(measurement.timedSteps, 3);
        EXPECT_EQ(printed, "");
        EXPECT_GT(measurement.secondsPerStep, 0.0);
        EXPECT_GT(measurement.setupSeconds, 0.0);
        EXPECT_EQ(measurement.precision, std::string(precision) == "single" ? Precision::Single : Precision::Double) << "the steps are taken in the precision of the run";
    }
}

TEST_F(MeasureSpeedTest, EveryPartOfAStepIsRehearsedWhenTheRunIsSplitOverTwoGpus) {
    if (deviceCount() < 2) GTEST_SKIP() << "fewer than two CUDA devices";
    const TemporaryFolder folders;
    std::string text = configText(folders.inside("out").string(), "double", kEveryOptionalPartOfAStep);
    const std::string onDevice0 = R"("velocity_z": { "gpu_index_that_holds_and_solves_this_field": 0 })";
    const std::string onDevice1 = R"("velocity_z": { "gpu_index_that_holds_and_solves_this_field": 1 })";
    ASSERT_NE(text.find(onDevice0), std::string::npos);
    text.replace(text.find(onDevice0), onDevice0.size(), onDevice1);
    const SimulationConfig config = SimulationConfig::loadFromText(text, "the test");
    const SpeedMeasurement measurement = measureSpeed(config, {1, 3, 3, 0.0});
    EXPECT_EQ(measurement.timedSteps, 3);
}

namespace {

/// @brief What the request printed and returned.
struct CommandResult {
    int status;
    std::string out, err;
};

/// @return What `cfdSolver` prints and returns for the speed request when started with `arguments`; the program's own name is added.
CommandResult runSpeed(std::vector<std::string> arguments) {
    arguments.insert(arguments.begin(), "cfdSolver");
    std::vector<char*> argv;
    for (std::string& argument : arguments) argv.push_back(argument.data());
    CapturedStdout out;
    CapturedStderr err;
    CommandResult result;
    result.status = runSpeedCommand((int)argv.size(), argv.data());
    result.out = out.finish();
    result.err = err.finish();
    return result;
}

/// @brief Writes `text` to the file `path`.
void writeFile(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

} // namespace

TEST_F(SpeedCommandTest, ArgumentsThatAreNotItsRequestAreLeftForTheOtherRequestsAndTheSimulation) {
    for (const std::vector<std::string>& arguments : std::vector<std::vector<std::string>>{
             {}, {"config.json"}, {"--check-config", "config.json"}, {"--explain", "x"}, {"--help"}, {"--measure"}, {"--measure-speed-please", "config.json"}, {"-measure-speed"}}) {
        const CommandResult result = runSpeed(arguments);
        EXPECT_EQ(result.status, -1) << (arguments.empty() ? "no argument" : arguments[0]);
        EXPECT_EQ(result.out, "");
        EXPECT_EQ(result.err, "");
    }
}

TEST_F(SpeedCommandTest, ItNeedsTheConfigurationFileAndNothingMore) {
    CommandResult result = runSpeed({"--measure-speed"});
    EXPECT_EQ(result.status, 1);
    EXPECT_EQ(result.out, "");
    EXPECT_TRUE(contains(result.err, "\"--measure-speed\" needs the configuration file and nothing more.")) << result.err;
    EXPECT_TRUE(contains(result.err, config_schema::usageText())) << "the usage text follows";

    result = runSpeed({"--measure-speed", "a.json", "b.json"});
    EXPECT_EQ(result.status, 1);
    EXPECT_TRUE(contains(result.err, "needs the configuration file and nothing more")) << result.err;
}

TEST_F(SpeedCommandTest, AFileThatCannotBeReadIsAConfigurationError) {
    const TemporaryFolder folders;
    const CommandResult result = runSpeed({"--measure-speed", folders.inside("no_such_file.json").string()});
    EXPECT_EQ(result.status, 1);
    EXPECT_EQ(result.out, "") << "nothing is said about timing before the file is read";
    EXPECT_TRUE(contains(result.err, "Config error:")) << result.err;
}

TEST_F(SpeedCommandTest, AFileThatIsNotAcceptedIsAConfigurationErrorAndNothingIsTimed) {
    const TemporaryFolder folders;
    const std::filesystem::path file = folders.inside("bad.json");
    writeFile(file, R"({ "grid": { "grid_length_x": 4 } })");
    const CommandResult result = runSpeed({"--measure-speed", file.string()});
    EXPECT_EQ(result.status, 1);
    EXPECT_EQ(result.out, "");
    EXPECT_TRUE(contains(result.err, "Config error:")) << result.err;
}

TEST_F(SpeedCommandTest, AFileThatIsAcceptedIsRehearsedAndTheReportSaysHowLongTheRunTakes) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const std::filesystem::path outputFolder = folders.inside("never_made");
    const std::filesystem::path file = folders.inside("config.json");
    writeFile(file, configText(outputFolder.string(), "double", ""));
    const CommandResult result = runSpeed({"--measure-speed", file.string()});
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_EQ(result.err, "");
    EXPECT_EQ(result.out.rfind("Timing a few steps of " + file.string() + " on this computer. Nothing is written.\n", 0), 0u) << result.out;
    for (const char* part : {"How long this run takes on this computer, from a rehearsal of a few steps (nothing was written):", "Setting up: ", "Stepping: ",
                             " a step in double precision, the mean of ", " steps timed after 3 warm-up steps", "The run: at most 6 steps, so about ",
                             "Not included, and added to this: writing the files"})
        EXPECT_TRUE(contains(flat(result.out), flat(part))) << part << "\n" << result.out;
    EXPECT_FALSE(std::filesystem::exists(outputFolder)) << "a rehearsal makes no output folder";
    std::printf("%s\n", result.out.c_str());
}

TEST_F(SpeedCommandTest, ARehearsalThatFailsIsASimulationErrorAndTheReportIsNotPrinted) {
    if (deviceCount() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders;
    const std::filesystem::path file = folders.inside("config.json");
    writeFile(file, configText(folders.inside("out").string(), "double",
                               R"(, "restart": { "resume_from_this_restart_file": ")" + folders.inside("there_is_no_such_file.cfdc").string() + R"(" })"));
    const CommandResult result = runSpeed({"--measure-speed", file.string()});
    EXPECT_EQ(result.status, 2);
    EXPECT_TRUE(contains(result.err, "Simulation error:")) << result.err;
    EXPECT_FALSE(contains(result.out, "How long this run takes")) << result.out;
    EXPECT_TRUE(contains(result.out, "Timing a few steps of ")) << "it said what it was about to do";
}

TEST_F(SpeedCommandTest, AGpuThatThisComputerLacksIsASimulationErrorThatNamesItAndTheFieldsOnIt) {
    const TemporaryFolder folders;
    std::string text = configText(folders.inside("out").string(), "double", "");
    const std::string onDevice0 = R"("pressure": { "gpu_index_that_holds_and_solves_this_field": 0 })";
    const std::string onDevice99 = R"("pressure": { "gpu_index_that_holds_and_solves_this_field": 99 })";
    ASSERT_NE(text.find(onDevice0), std::string::npos);
    text.replace(text.find(onDevice0), onDevice0.size(), onDevice99);
    const std::filesystem::path file = folders.inside("config.json");
    writeFile(file, text);
    const CommandResult result = runSpeed({"--measure-speed", file.string()});
    EXPECT_EQ(result.status, 2) << result.err;
    const int count = deviceCount();
    const std::string has = count == 0 ? "no CUDA GPU" : count == 1 ? "1 GPU, numbered 0" : std::to_string(count) + " GPUs, numbered 0 to " + std::to_string(count - 1);
    EXPECT_EQ(result.err, "Simulation error: The configuration puts fields on GPU 99 (gpu.pressure), and this computer has " + has +
                              ". Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has.\n");
    EXPECT_TRUE(contains(result.out, "Timing a few steps of ")) << "it said what it was about to do";
    EXPECT_FALSE(contains(result.out, "How long this run takes")) << "nothing was timed, so there is no report";
    EXPECT_FALSE(std::filesystem::exists(folders.inside("out"))) << "no folder is made for a run that cannot start";
}
