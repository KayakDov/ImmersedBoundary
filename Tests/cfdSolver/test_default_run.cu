/**
 * @file test_default_run.cu
 * @brief GoogleTest verification that a file giving only what the original's Conv.dat must give, so that every other setting is at
 * its default, makes a run behave as the original does: what it prints, what it writes, and what ends it.
 *
 * test_alex_defaults.cpp checks each default against the original's source. These tests run the program with those defaults, on a
 * small grid for a few steps, because a default that is right in the table can still fail to reach the program. They check the
 * original's observable behaviour only: the lines on the terminal and in Conv.out, the files that exist and the ones that stay
 * empty, the number of lines Serie.dat and History.dat get, and that nothing but the time and the residuals ends the run.
 * Nothing here depends on the numbers of the solution.
 *
 * The last tests run the two default files that ship in exampleConfigs, with nine values changed to make the case tiny: Alex copies a
 * default file, edits some values and gives the program the file's name, and nothing else. That trial was once a file of its own that
 * the README sent him to; a test is a GoogleTest.
 *
 * Needs a real CUDA device; the tests skip themselves without one.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "CfdSimulation.h"
#include "FileActions.h"
#include "SimulationConfig.h"
#include "SimulationConfigSchema.h"

namespace {

using json = nlohmann::json;

/// @return The number of CUDA devices; 0 if the query fails.
int deviceCount() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

/// @return Whether `text` contains `part`.
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

/// @return The text of the file at `path`, or an empty string if there is no such file.
std::string textOf(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/// @return How many times `part` occurs in `text`, not counting overlaps.
int occurrences(const std::string& text, const std::string& part) {
    int count = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++count;
    return count;
}

/// @brief Entries that a test adds to the file that gives only what Conv.dat must give.
struct MoreSettings {
    std::string numerics;       ///< Further entries of the numerics section, each beginning with a comma, or nothing.
    std::string output;         ///< Further entries of the output section, each beginning with a comma, or nothing.
    std::string restartSection; ///< A whole restart section beginning with a comma, such as `, "restart": { ... }`, or nothing.
};

/**
 * @param folder The folder the run's files go into.
 * @param more What the test adds.
 * @return A file that gives what the original's Conv.dat must give and nothing else: a small grid, the physics, the boundary kinds,
 * and a time to advance that takes six steps at the default time step. It also names the folder; puts every field on GPU 0 so that
 * it runs on a machine with one GPU; and sets the residual threshold to 0, which never stops early, so that the residuals of so short
 * a run, which these tests do not look at, cannot end it before its six steps.
 */
std::string fileGivingOnlyWhatConvDatMustGive(const std::string& folder, const MoreSettings& more) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    return R"({
  "grid": { "grid_length_x": 6, "grid_length_y": 6, "grid_length_z": 6 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
               "biot": 0.0, "prandtl": 0.054, "hartmann": 10.0 },
  "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0)" + more.numerics + R"( },
  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "output": { "output_directory": ")" + folder + "\"" + more.output + R"( })" + more.restartSection + R"(,
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 +
           R"(, "velocity_z": )" + onDevice0 + R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
})";
}

/// @brief What a run printed to the terminal, and the files it left.
struct FinishedRun {
    std::string terminal;         ///< Everything the run printed to the terminal.
    std::filesystem::path folder; ///< The folder the run's files are in.
    std::string convOut;          ///< The text of Conv.out.

    /// @return Whether the run left a file called `name`.
    bool left(const std::string& name) const { return std::filesystem::exists(folder / name); }

    /// @return The size in bytes of the file called `name`; 0 if it does not exist.
    uintmax_t sizeOf(const std::string& name) const { return left(name) ? std::filesystem::file_size(folder / name) : 0; }

    /// @return The number of lines of the file called `name`; 0 if it does not exist.
    int linesOf(const std::string& name) const {
        int lines = 0;
        for (char c : textOf(folder / name)) lines += c == '\n';
        return lines;
    }

    /// @return The names of the four outputs that are on by default and can each be switched off, those of them that this run produced, separated by spaces.
    std::string defaultOutputsPresent() const {
        std::string present;
        const auto add = [&present](bool produced, const char* name) { if (produced) present += (present.empty() ? "" : " ") + std::string(name); };
        add(contains(terminal, " Initial: Nu="), "initial-line");
        add(contains(convOut, "          X mesh\n"), "mesh-tables");
        add(left("Serie.dat") && left("History.dat"), "serie-and-history");
        add(left("Conv.ddd"), "conv-ddd");
        return present;
    }
};

/// @brief A folder in the temporary directory that is emptied and removed when the object goes.
class TemporaryFolder {
public:
    TemporaryFolder() : path_(std::filesystem::temp_directory_path() / ("cfd_default_run_test_" + std::to_string(::getpid()))) {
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
    std::filesystem::path subfolder(const std::string& name) const { return path_ / name; }

private:
    std::filesystem::path path_;
};

/**
 * @param folder The folder the run's files go into.
 * @param start Starts the run.
 * @return What the run printed to the terminal, and where its files are. A run that throws has its terminal taken back first, so that it is not left captured.
 */
FinishedRun capturedRun(const std::filesystem::path& folder, const std::function<void()>& start) {
    FinishedRun run;
    run.folder = folder;
    testing::internal::CaptureStdout();
    try {
        start();
    } catch (...) {
        run.terminal = testing::internal::GetCapturedStdout();
        throw;
    }
    run.terminal = testing::internal::GetCapturedStdout();
    run.convOut = textOf(run.folder / "Conv.out");
    return run;
}

/**
 * @param folders Where the test's runs may leave their files.
 * @param name The name of this run's own folder.
 * @param more What the file gives besides what Conv.dat must give.
 * @return What running the file printed and left.
 */
FinishedRun runOf(const TemporaryFolder& folders, const std::string& name, const MoreSettings& more) {
    const SimulationConfig config = SimulationConfig::loadFromText(fileGivingOnlyWhatConvDatMustGive(folders.subfolder(name).string(), more), "the test");
    return capturedRun(folders.subfolder(name), [&config] {
        CfdSimulation<double> simulation(config);
        simulation.initialize();
        simulation.run();
    });
}

/// @return The names of the files that README_Alex_CFD_ENGINE.md says a run writes, which are the files that a run with the default settings leaves in its folder.
std::set<std::string> filesTheReadmeSays() {
    return {"Conv.out", "Conv.ddd", "checkpoint.cfdc", "Serie.dat", "History.dat", "Cpu.dat", "SteadyState.ddd", "Tmpr.dat", "Vx.dat", "Vy.dat", "Vz.dat",
            "Pres.dat", "Potential.dat", "Tmpr_av.dat", "Vx_av.dat", "Vy_av.dat", "Vz_av.dat", "Pres_av.dat", "Psi_Yaverage.dat", "Tmpr_Yaverage.dat"};
}

/// @return The names of the files that `run` left in its folder.
std::set<std::string> filesLeftBy(const FinishedRun& run) {
    std::set<std::string> left;
    for (const auto& entry : std::filesystem::directory_iterator(run.folder)) left.insert(entry.path().filename().string());
    return left;
}

/// @return The path of the default file for `machine`, which ships in the folder exampleConfigs of cfdSolver's source folder, found from the place of this test file, which is two folders below the project root.
std::filesystem::path shippedDefaultFile(config_schema::ExampleFor machine) {
    return (std::filesystem::path(__FILE__).parent_path() / ".." / ".." / "src" / "cfdSolver" / "exampleConfigs" / config_schema::exampleFileName(machine)).lexically_normal();
}

/// @return What the file at `path` gives, read as the program reads a configuration, which leaves its comments out.
json parsedFile(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) throw std::runtime_error("there is no file " + path.string());
    return json::parse(textOf(path), nullptr, true, true);
}

/// @brief A setting that the tiny case changes: where it is in the file, as a JSON pointer, and the value that it takes.
using Change = std::pair<std::string, json>;

/**
 * @param folder Where the run's files go.
 * @return The nine settings that make a default file a tiny case, with the values that the README once had Alex run by hand: six intervals each way, the physics and the
 * time step of the original's smallest trial, which advances the time in six steps, no stop on the residuals, a line on the screen every second step, and the folder.
 */
std::vector<Change> theTinyCase(const std::string& folder) {
    return {{"/grid/grid_length_x", 6}, {"/grid/grid_length_y", 6}, {"/grid/grid_length_z", 6}, {"/physics/grashof", 1000.0}, {"/physics/hartmann", 10.0},
            {"/numerics/delta_t", 5.5e-4}, {"/numerics/stop_early_when_largest_residual_is_below", 0}, {"/numerics/print_every_n_steps", 2},
            {"/output/output_directory", folder}};
}

/**
 * @param machine Whose default file to start from.
 * @param folder Where the run's files go.
 * @return The default file for `machine` as it ships, with the nine settings of the tiny case changed and nothing else, which is what Alex does when he copies the file and
 * edits the values.
 * @throws std::runtime_error if the file has no such setting, which means that a setting of the tiny case has been renamed.
 */
json tinyCaseOfTheDefaultFor(config_schema::ExampleFor machine, const std::string& folder) {
    json document = parsedFile(shippedDefaultFile(machine));
    for (const Change& change : theTinyCase(folder)) {
        const json::json_pointer where(change.first);
        if (!document.contains(where)) throw std::runtime_error(config_schema::exampleFileName(machine) + " has no setting " + change.first);
        document[where] = change.second;
    }
    return document;
}

/**
 * @param folder Where to write; it is made if it is not there.
 * @param name What to call the file.
 * @param document What the file holds.
 * @return The path of the file.
 */
std::string writtenInto(const std::filesystem::path& folder, const std::string& name, const json& document) {
    std::filesystem::create_directories(folder);
    std::ofstream(folder / name, std::ios::binary) << document.dump(2) << '\n';
    return (folder / name).string();
}

/// @brief Checks that a run leaves what a run of the default settings leaves: the outputs that are on by default, a line of Serie.dat for each of the six steps, and no other file.
void expectTheRunOfTheTinyCase(const FinishedRun& run) {
    EXPECT_EQ(run.defaultOutputsPresent(), "initial-line mesh-tables serie-and-history conv-ddd") << run.terminal;
    EXPECT_EQ(run.linesOf("Serie.dat"), 6) << "one line for each of the six steps that the tiny case takes";
    EXPECT_EQ(filesLeftBy(run), filesTheReadmeSays()) << "README_Alex_CFD_ENGINE.md says which files a run writes; if a run now leaves others, or fewer, it is out of date";
}

/**
 * @brief Does what Alex does with a default file: changes the nine values that make the case tiny, and gives the program the file's name and nothing else, as `cfdSolver <file>` does.
 * @param machine Whose default file it starts from.
 * @param gpusTheFileUses The GPUs that the file puts the six fields on.
 */
void expectTheTinyDefaultToRun(config_schema::ExampleFor machine, const std::set<int>& gpusTheFileUses) {
    const TemporaryFolder folders;
    const std::string file = writtenInto(folders.subfolder("files"), config_schema::exampleFileName(machine), tinyCaseOfTheDefaultFor(machine, folders.subfolder("run").string()));
    EXPECT_EQ(SimulationConfig::loadFromFile(file).fieldDevices(), gpusTheFileUses);
    int status = -1;
    const FinishedRun run = capturedRun(folders.subfolder("run"), [&] { status = carryOutWhatTheFileSays(file); });
    EXPECT_EQ(status, 0) << run.terminal;
    expectTheRunOfTheTinyCase(run);
}

} // namespace

/**
 * With nothing but what Conv.dat must give, a run is the original's run: the screen shows the starting Nusselt number and kinetic
 * energy and, at the end, how long the integration took; Conv.out holds the three mesh tables; every step adds a line to Serie.dat
 * and to History.dat; the restart file is written in the original's format as well as this program's own; the files the original
 * opens and never writes exist and are empty; no check of conservation is printed; and the run goes on past ItMax, which the
 * original never looks at, until the simulated time has been advanced.
 */
TEST(DefaultRunTest, AFileThatGivesOnlyWhatConvDatMustGiveRunsAsTheOriginalDoes) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "defaults", {R"(, "maximum_number_of_time_steps": 3)", "", ""});

    EXPECT_TRUE(contains(run.terminal, " Initial: Nu=")) << run.terminal;
    EXPECT_TRUE(contains(run.terminal, "   Ekin=")) << run.terminal;
    EXPECT_TRUE(contains(run.terminal, " Time integration lasted ")) << run.terminal;
    EXPECT_TRUE(contains(run.terminal, "   seconds")) << run.terminal;
    EXPECT_FALSE(contains(run.terminal, "Div=")) << "Icheck of the shipped Conv.dat is 1, which is off";
    EXPECT_FALSE(contains(run.terminal, "X mesh")) << "the original's mesh tables go to Conv.out and not to the screen";

    EXPECT_FALSE(contains(run.convOut, "Initial: Nu=")) << "the original prints that line to the screen only";
    EXPECT_FALSE(contains(run.convOut, "Time integration lasted")) << "the original prints that line to the screen only";
    EXPECT_TRUE(contains(run.convOut, "          X mesh\n")) << run.convOut;
    EXPECT_TRUE(contains(run.convOut, "          Y mesh\n")) << run.convOut;
    EXPECT_TRUE(contains(run.convOut, "          Z mesh\n")) << run.convOut;
    EXPECT_TRUE(contains(run.convOut, "Nusselt number  =")) << run.convOut;
    EXPECT_FALSE(contains(run.convOut, "Stopped after")) << "nothing in the original stops a run at ItMax";

    EXPECT_EQ(run.linesOf("Serie.dat"), 6) << "one line per step, and the run does not stop at the 3 steps that ItMax names";
    EXPECT_EQ(run.linesOf("History.dat"), 6);

    EXPECT_TRUE(run.left("checkpoint.cfdc"));
    EXPECT_GT(run.sizeOf("checkpoint.cfdc"), 0u);
    EXPECT_TRUE(run.left("Conv.ddd")) << "the original's Outp writes Conv.ddd at the end of every run";
    EXPECT_GT(run.sizeOf("Conv.ddd"), 0u);

    for (const char* name : {"Cpu.dat", "SteadyState.ddd", "Tmpr.dat", "Vx.dat", "Vy.dat", "Vz.dat", "Pres.dat", "Potential.dat", "Pres_av.dat"}) {
        EXPECT_TRUE(run.left(name)) << "the original opens " << name << " in every run";
        EXPECT_EQ(run.sizeOf(name), 0u) << "and writes nothing to " << name << " unless asked to";
    }
    EXPECT_FALSE(run.left("Amplitudes.dat")) << "time averaging is off";
    EXPECT_EQ(run.defaultOutputsPresent(), "initial-line mesh-tables serie-and-history conv-ddd");

    std::set<std::string> left;
    for (const auto& entry : std::filesystem::directory_iterator(run.folder)) left.insert(entry.path().filename().string());
    const std::set<std::string> theReadmeSays = {
        "Conv.out", "Conv.ddd", "checkpoint.cfdc", "Serie.dat", "History.dat", "Cpu.dat", "SteadyState.ddd", "Tmpr.dat", "Vx.dat", "Vy.dat", "Vz.dat",
        "Pres.dat", "Potential.dat", "Tmpr_av.dat", "Vx_av.dat", "Vy_av.dat", "Vz_av.dat", "Pres_av.dat", "Psi_Yaverage.dat", "Tmpr_Yaverage.dat"};
    EXPECT_EQ(left, theReadmeSays) << "README_Alex_CFD_ENGINE.md says which files a run writes; if a run now leaves others, or fewer, it is out of date";
}

/**
 * Each output that is on by default has a setting that turns it off, and turning one off takes that output away and no other.
 * "Time integration lasted" is not among them: the original prints it whatever else is asked, and it stays in every run.
 */
TEST(DefaultRunTest, EachOutputThatIsOnByDefaultCanBeTurnedOffAndOnlyThatOutputGoes) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun noInitialLine = runOf(folders, "no_initial_line", {"", R"(, "print_initial_nusselt_and_kinetic_energy": false)", ""});
    EXPECT_EQ(noInitialLine.defaultOutputsPresent(), "mesh-tables serie-and-history conv-ddd");
    EXPECT_TRUE(contains(noInitialLine.terminal, " Time integration lasted "));

    const FinishedRun noMeshTables = runOf(folders, "no_mesh_tables", {"", R"(, "print_mesh_tables_to_conv_out": false)", ""});
    EXPECT_EQ(noMeshTables.defaultOutputsPresent(), "initial-line serie-and-history conv-ddd");
    EXPECT_TRUE(contains(noMeshTables.convOut, "Nusselt number  =")) << "the rest of Conv.out is still written";

    const FinishedRun noSerie = runOf(folders, "no_serie", {"", R"(, "write_serie_dat_and_history_dat": false)", ""});
    EXPECT_EQ(noSerie.defaultOutputsPresent(), "initial-line mesh-tables conv-ddd");

    const FinishedRun noConvDdd = runOf(folders, "no_conv_ddd", {"", "", R"(, "restart": { "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint": false })"});
    EXPECT_EQ(noConvDdd.defaultOutputsPresent(), "initial-line mesh-tables serie-and-history");
    EXPECT_TRUE(noConvDdd.left("checkpoint.cfdc")) << "this program's own checkpoint is written either way";
}

/**
 * The original has no step limit, so a file may add one: with the switch on, a run ends at the limit, says so in Conv.out, and
 * has written the lines of the steps it took.
 */
TEST(DefaultRunTest, TheStepLimitEndsARunWhenTheFileTurnsItOn) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "step_limit", {R"(, "maximum_number_of_time_steps": 3, "stop_run_when_maximum_number_of_time_steps_is_reached": true)", "", ""});
    EXPECT_EQ(run.linesOf("Serie.dat"), 3);
    EXPECT_TRUE(contains(run.convOut, "Stopped after 3 steps")) << run.convOut;
    EXPECT_TRUE(run.left("checkpoint.cfdc")) << "a run that ends at the limit still writes its final state";
}

/**
 * The step that reaches the limit may also be the step that completes the simulated time. The run has then done everything it was
 * asked, so it says nothing of a limit that stopped it. The six steps are those that the simulated time of these tests takes at the
 * default time step.
 */
TEST(DefaultRunTest, ALimitReachedOnTheStepThatCompletesTheTimeIsNotReportedAsAStop) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "limit_and_end_together", {R"(, "maximum_number_of_time_steps": 6, "stop_run_when_maximum_number_of_time_steps_is_reached": true)", "", ""});
    EXPECT_EQ(run.linesOf("Serie.dat"), 6);
    EXPECT_FALSE(contains(run.convOut, "Stopped after")) << run.convOut;
}

/**
 * The original opens Cpu.dat and writes nothing to it, so by default it is empty; the setting that fills it puts the integration's
 * wall-clock seconds in it, one line, and the screen line is there whether or not the file is filled.
 */
TEST(DefaultRunTest, CpuDatHoldsTheIntegrationTimeOnlyWhenAsked) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun empty = runOf(folders, "cpu_empty", {"", "", ""});
    EXPECT_TRUE(empty.left("Cpu.dat"));
    EXPECT_EQ(empty.sizeOf("Cpu.dat"), 0u);
    EXPECT_TRUE(contains(empty.terminal, " Time integration lasted "));

    const FinishedRun filled = runOf(folders, "cpu_filled", {"", R"(, "write_wall_clock_seconds_to_cpu_dat": true)", ""});
    EXPECT_EQ(filled.linesOf("Cpu.dat"), 1);
    EXPECT_GE(std::stod(textOf(filled.folder / "Cpu.dat")), 0.0);
    EXPECT_TRUE(contains(filled.terminal, " Time integration lasted "));
}

/**
 * A second run in the folder of a first one does what the original's second run does: Conv.out starts afresh, while Serie.dat and
 * History.dat go on from where they were, and a file that the original opens without writing to is left as it was found. The
 * setting for it makes Conv.out go on as well.
 */
TEST(DefaultRunTest, ASecondRunInTheSameFolderReplacesConvOutContinuesTheSeriesAndLeavesTheUnusedFilesAlone) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const std::string headerOfARun = "cfdSolver run:";
    const std::string earlierSnapshot = "a snapshot that an earlier run left\n";

    const FinishedRun first = runOf(folders, "twice", {"", "", ""});
    EXPECT_EQ(occurrences(first.convOut, headerOfARun), 1) << first.convOut;
    {
        std::ofstream snapshot(first.folder / "Tmpr.dat", std::ios::binary);
        snapshot << earlierSnapshot;
    }

    const FinishedRun second = runOf(folders, "twice", {"", "", ""});
    EXPECT_EQ(occurrences(second.convOut, headerOfARun), 1) << "the original's second run replaces Conv.out\n" << second.convOut;
    EXPECT_EQ(second.linesOf("Serie.dat"), 12) << "the original appends to Serie.dat";
    EXPECT_EQ(second.linesOf("History.dat"), 12) << "the original appends to History.dat";
    EXPECT_EQ(textOf(second.folder / "Tmpr.dat"), earlierSnapshot) << "the original opens Tmpr.dat and writes nothing to it, which leaves what was there";

    const FinishedRun third = runOf(folders, "twice", {"", R"(, "append_to_an_existing_conv_out_instead_of_replacing_it": true)", ""});
    EXPECT_EQ(occurrences(third.convOut, headerOfARun), 2) << "the setting keeps the Conv.out of the run before and adds this run's\n" << third.convOut;
    EXPECT_EQ(third.linesOf("Serie.dat"), 18);
}

/**
 * Alex copies the default file for a computer with one GPU, changes some values and gives the program the file's name and nothing else. With the nine values
 * that make the case tiny, the run is what the README says a run is: the outputs that are on by default, a line of Serie.dat for each step, and the files that the
 * README lists and no others. This is the trial that a file of its own once made, and it is made from the default file itself, so that the default file is the one
 * that is tried.
 */
TEST(ShippedDefaultRunTest, TheDefaultFileForOneGpuRunsByItsNameWithTheValuesOfATinyCase) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    expectTheTinyDefaultToRun(config_schema::ExampleFor::OneGpu, {0});
}

/// The same for the default file for two GPUs, which places the six fields on both and so needs both.
TEST(ShippedDefaultRunTest, TheDefaultFileForTwoGpusRunsByItsNameWithTheValuesOfATinyCase) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two CUDA devices";
    expectTheTinyDefaultToRun(config_schema::ExampleFor::TwoGpus, {0, 1});
}
