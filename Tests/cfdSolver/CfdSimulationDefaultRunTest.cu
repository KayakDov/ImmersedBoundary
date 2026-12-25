/**
 * @file CfdSimulationDefaultRunTest.cu
 * @brief GoogleTest verification that a file giving only what the original's Conv.dat must give, so that every other setting is at
 * its default, makes a run behave as the original does: what it prints, what it writes, and what ends it.
 *
 * SimulationConfigSchemaAlexDefaultsTest.cpp checks each default against the original's source. These tests run the program with those defaults, on a
 * small grid for a few steps, because a default that is right in the table can still fail to reach the program. They check the
 * original's observable behaviour only: the lines on the terminal and in Conv.out, the files that exist and the ones that stay
 * empty, the number of lines Serie.dat and History.dat get, and that nothing but the time and the residuals ends the run.
 * Nothing here depends on the numbers of the solution.
 *
 * The last tests run the two default files that ship in exampleConfigs, with eight values changed to make the case tiny: Alex copies a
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
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "common/TextChecks.h"
#include "common/FileText.h"
#include "resources/MachineResources.h"
#include "common/TemporaryFolder.h"
#include "FinishedRun.h"
#include "config/ShippedDocuments.h"
#include "ConfigInFolder.h"

namespace {

using json = nlohmann::json;
using cfd_configs::configInFolder;
using cfd_runs::FinishedRun;
using cfd_runs::capturedRun;
using resource_estimate::countGpus;
using shipped_documents::shippedExampleFilePath;
using test_files::TemporaryFolder;
using test_files::textOf;
using test_text::contains;
using test_text::occurrences;

/// @brief Entries that a test adds to the file that gives only what Conv.dat must give.
struct MoreSettings {
    std::string numerics;       ///< Further entries of the numerics section, each beginning with a comma, or nothing.
    std::string output;         ///< Further entries of the output section, each beginning with a comma, or nothing.
    std::string restartSection; ///< A whole restart section beginning with a comma, such as `, "restart": { ... }`, or nothing.
};

/// @return The output section that holds `entries`, which each begin with a comma, with a comma before the section; nothing if there are no entries.
std::string outputSectionHolding(const std::string& entries) { return entries.empty() ? "" : R"(, "output": {)" + entries.substr(1) + " }"; }

/**
 * @param more What the test adds.
 * @return A file that gives what the original's Conv.dat must give and nothing else: a small grid, the physics, the boundary kinds,
 * and a time to advance that takes six steps at the default time step. It also puts every field on GPU 0 so that it runs on a
 * machine with one GPU; and sets the residual threshold to 0, which never stops early, so that the residuals of so short a run,
 * which these tests do not look at, cannot end it before its six steps.
 */
std::string fileGivingOnlyWhatConvDatMustGive(const MoreSettings& more) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    return R"({
  "grid_length": { "x": 6, "y": 6, "z": 6 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
               "prandtl": 0.054, "hartmann": 10.0 },
  "numerics": { "total_time": 5.5e-4, "stop_early_when_largest_residual_is_below": 0)" + more.numerics + R"( },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" + outputSectionHolding(more.output) + more.restartSection + R"(,
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 +
           R"(, "z": )" + onDevice0 + R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
})";
}

/// @return The names of the four outputs that are on by default and can each be switched off, those of them that `run` produced, separated by spaces.
std::string defaultOutputsPresent(const FinishedRun& run) {
    const std::vector<std::pair<bool, std::string>> outputs = {{contains(run.terminal, " Initial: Nu="), "initial-line"}, {contains(run.convOut, "          X mesh\n"), "mesh-tables"},
                                                              {run.left("Serie.dat") && run.left("History.dat"), "serie-and-history"}, {run.left("Conv.ddd"), "conv-ddd"}};
    std::string present;
    for (const auto& [produced, name] : outputs) if (produced) present += (present.empty() ? "" : " ") + name;
    return present;
}

/// What the names of the folders that the tests of this file make start with.
constexpr const char* kFolderName = "cfd_default_run_test_";

/**
 * @param folders Where the test's runs may leave their files.
 * @param name The name of this run's own folder.
 * @param more What the file gives besides what Conv.dat must give.
 * @return What running the file printed and left.
 */
FinishedRun runOf(const TemporaryFolder& folders, const std::string& name, const MoreSettings& more) {
    SimulationConfig config = configInFolder(folders.inside(name).string(), fileGivingOnlyWhatConvDatMustGive(more));
    return capturedRun(folders.inside(name), [&config] {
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

/// @return What the file at `path` gives, read as the program reads a configuration, which leaves its comments out.
json parsedFile(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) throw std::runtime_error("there is no file " + path.string());
    return json::parse(textOf(path), nullptr, true, true);
}

/// @brief A setting that the tiny case changes: where it is in the file, as a JSON pointer, and the value that it takes.
using Change = std::pair<std::string, json>;

/**
 * @return The eight settings that make a default file a tiny case, with the values that the README once had Alex run by hand: six intervals each way, the physics and the
 * time step of the original's smallest trial, which advances the time in six steps, no stop on the residuals, and a line on the screen every second step.
 */
std::vector<Change> theTinyCase() {
    return {{"/grid_length/x", 6}, {"/grid_length/y", 6}, {"/grid_length/z", 6}, {"/physics/grashof", 1000.0}, {"/physics/hartmann", 10.0},
            {"/numerics/total_time", 5.5e-4}, {"/numerics/stop_early_when_largest_residual_is_below", 0}, {"/numerics/print_every_n_steps", 2}};
}

/**
 * @param machine Whose default file to start from.
 * @return The default file for `machine` as it ships, with the eight settings of the tiny case changed and nothing else, which is what Alex does when he copies the file and
 * edits the values.
 * @throws std::runtime_error if the file has no such setting, which means that a setting of the tiny case has been renamed.
 */
json tinyCaseOfTheDefaultFor(config_schema::ExampleFor machine) {
    json document = parsedFile(shippedExampleFilePath(machine));
    for (const Change& change : theTinyCase()) {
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

/**
 * @brief Checks that a run leaves what a run of the default settings leaves: the outputs that are on by default, a line of Serie.dat for each of the six steps, a copy of the file that
 * started it, and no other file.
 * @param run What the run printed and left.
 * @param nameOfTheCopy The name of the configuration file, which the run's folder holds a copy of.
 */
void expectTheRunOfTheTinyCase(const FinishedRun& run, const std::string& nameOfTheCopy) {
    EXPECT_EQ(defaultOutputsPresent(run), "initial-line mesh-tables serie-and-history conv-ddd") << run.terminal;
    EXPECT_EQ(run.linesOf("Serie.dat"), 6) << "one line for each of the six steps that the tiny case takes";
    std::set<std::string> expected = filesTheReadmeSays();
    expected.insert(nameOfTheCopy);
    EXPECT_EQ(filesLeftBy(run), expected) << "README_Alex_CFD_ENGINE.md says which files a run writes; if a run now leaves others, or fewer, it is out of date";
}

/**
 * @brief Does what Alex does with a default file: changes the eight values that make the case tiny, and gives the program the file's name and nothing else, as `cfdSolver <file>` does.
 * The run is made in the first numbered folder of the folder the program is given, output_1, which says so on the terminal and holds a copy of the file as it was.
 * @param machine Whose default file it starts from.
 * @param gpusTheFileUses The GPUs that the file puts the six fields on.
 */
void expectTheTinyDefaultToRun(config_schema::ExampleFor machine, const std::set<int>& gpusTheFileUses) {
    const TemporaryFolder folders(kFolderName);
    const std::string name = config_schema::exampleFileName(machine);
    const std::string file = writtenInto(folders.inside("files"), name, tinyCaseOfTheDefaultFor(machine));
    EXPECT_EQ(SimulationConfig::loadFromFile(file).fieldDevices(), gpusTheFileUses);
    const std::filesystem::path where = folders.inside("run");
    int status = -1;
    const FinishedRun run = capturedRun(where / "output_1", [&] { status = carryOutWhatTheFileSays(file, where.string()); });
    EXPECT_EQ(status, 0) << run.terminal;
    EXPECT_TRUE(contains(run.terminal, "This run's files go into " + (where / "output_1").string() + ", with a copy of " + name + ".")) << run.terminal;
    EXPECT_EQ(textOf(run.folder / name), textOf(file)) << "the run's folder holds the file that started it, as it was";
    expectTheRunOfTheTinyCase(run, name);
}

} // namespace

/**
 * With nothing but what Conv.dat must give, a run is the original's run: the screen shows the starting Nusselt number and kinetic
 * energy and, at the end, how long the integration took; Conv.out holds the three mesh tables; every step adds a line to Serie.dat
 * and to History.dat; the restart file is written in the original's format as well as this program's own; the files the original
 * opens and never writes exist and are empty; no check of conservation is printed; and the run goes on until the simulated time
 * has been advanced.
 */
TEST(DefaultRunTest, AFileThatGivesOnlyWhatConvDatMustGiveRunsAsTheOriginalDoes) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const FinishedRun run = runOf(folders, "defaults", {"", "", ""});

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

    EXPECT_EQ(run.linesOf("Serie.dat"), 6) << "one line per step, and the simulated time of these tests takes six steps";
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
    EXPECT_EQ(defaultOutputsPresent(run), "initial-line mesh-tables serie-and-history conv-ddd");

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
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const FinishedRun noInitialLine = runOf(folders, "no_initial_line", {"", R"(, "print_initial_nusselt_and_kinetic_energy": false)", ""});
    EXPECT_EQ(defaultOutputsPresent(noInitialLine), "mesh-tables serie-and-history conv-ddd");
    EXPECT_TRUE(contains(noInitialLine.terminal, " Time integration lasted "));

    const FinishedRun noMeshTables = runOf(folders, "no_mesh_tables", {"", R"(, "print_mesh_tables_to_conv_out": false)", ""});
    EXPECT_EQ(defaultOutputsPresent(noMeshTables), "initial-line serie-and-history conv-ddd");
    EXPECT_TRUE(contains(noMeshTables.convOut, "Nusselt number  =")) << "the rest of Conv.out is still written";

    const FinishedRun noSerie = runOf(folders, "no_serie", {"", R"(, "write_serie_dat_and_history_dat_every_this_many_time_steps": false)", ""});
    EXPECT_EQ(defaultOutputsPresent(noSerie), "initial-line mesh-tables conv-ddd");

    const FinishedRun noConvDdd = runOf(folders, "no_conv_ddd", {"", "", R"(, "restart": { "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint": false })"});
    EXPECT_EQ(defaultOutputsPresent(noConvDdd), "initial-line mesh-tables serie-and-history");
    EXPECT_TRUE(noConvDdd.left("checkpoint.cfdc")) << "this program's own checkpoint is written either way";
}

/**
 * The original opens Cpu.dat and writes nothing to it, so by default it is empty; the setting that fills it puts the integration's
 * wall-clock seconds in it, one line, and the screen line is there whether or not the file is filled.
 */
TEST(DefaultRunTest, CpuDatHoldsTheIntegrationTimeOnlyWhenAsked) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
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
 * A run that is given the folder of an earlier run, which the program never does and a test can, does what the original's second run
 * does: Conv.out starts afresh, while Serie.dat and History.dat go on from where they were, and a file that the original opens without
 * writing to is left as it was found.
 */
TEST(DefaultRunTest, ASecondRunInTheSameFolderReplacesConvOutContinuesTheSeriesAndLeavesTheUnusedFilesAlone) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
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
}

/**
 * Each run that the program makes takes the next numbered folder of the folder it is given, output_1, output_2 and so on, with a copy of the file that started it, and leaves the
 * folders of the runs before it as they were. Every folder is new, so each Serie.dat holds the six steps of its own run and no others.
 */
TEST(ShippedDefaultRunTest, EachRunTakesTheNextNumberedFolderWithACopyOfItsFileAndLeavesTheEarlierFoldersAlone) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::string file = writtenInto(folders.inside("files"), "my_run.json", tinyCaseOfTheDefaultFor(config_schema::ExampleFor::OneGpu));
    const std::filesystem::path where = folders.inside("run");
    for (const char* folder : {"output_1", "output_2", "output_3"}) {
        int status = -1;
        const FinishedRun run = capturedRun(where / folder, [&] { status = carryOutWhatTheFileSays(file, where.string()); });
        EXPECT_EQ(status, 0) << folder << "\n" << run.terminal;
        EXPECT_EQ(textOf(run.folder / "my_run.json"), textOf(file)) << folder;
        EXPECT_EQ(run.linesOf("Serie.dat"), 6) << folder;
    }
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(where), std::filesystem::directory_iterator()), 3) << "three runs, three folders, and nothing else";
}

/**
 * A run that cannot begin, here because the file puts a field on a GPU that no computer has, ends with the message of the run and leaves no folder behind, so a run that never began
 * does not use up a number: the next run that does begin is output_1.
 */
TEST(ShippedDefaultRunTest, ARunThatCannotBeginLeavesNoFolderAndDoesNotUseUpANumber) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    json document = tinyCaseOfTheDefaultFor(config_schema::ExampleFor::OneGpu);
    document[json::json_pointer("/gpu/temperature/gpu_index_that_holds_and_solves_this_field")] = 99;
    const std::string bad = writtenInto(folders.inside("files"), "bad.json", document);
    const std::string good = writtenInto(folders.inside("files"), "good.json", tinyCaseOfTheDefaultFor(config_schema::ExampleFor::OneGpu));
    const std::filesystem::path where = folders.inside("run");

    testing::internal::CaptureStderr();
    testing::internal::CaptureStdout();
    const int badStatus = carryOutWhatTheFileSays(bad, where.string());
    testing::internal::GetCapturedStdout();
    const std::string problem = testing::internal::GetCapturedStderr();
    EXPECT_EQ(badStatus, 2) << problem;
    EXPECT_TRUE(contains(problem, "Simulation error:")) << problem;
    EXPECT_FALSE(std::filesystem::exists(where / "output_1")) << "the run never began, so it leaves no folder";

    testing::internal::CaptureStdout();
    const int goodStatus = carryOutWhatTheFileSays(good, where.string());
    testing::internal::GetCapturedStdout();
    EXPECT_EQ(goodStatus, 0);
    EXPECT_TRUE(std::filesystem::exists(where / "output_1" / "good.json")) << "the run that began is the first, so the one that did not began used no number";
}

/**
 * Alex copies the default file for a computer with one GPU, changes some values and gives the program the file's name and nothing else. With the eight values
 * that make the case tiny, the run is what the README says a run is: the outputs that are on by default, a line of Serie.dat for each step, and the files that the
 * README lists and no others. This is the trial that a file of its own once made, and it is made from the default file itself, so that the default file is the one
 * that is tried.
 */
TEST(ShippedDefaultRunTest, TheDefaultFileForOneGpuRunsByItsNameWithTheValuesOfATinyCase) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    expectTheTinyDefaultToRun(config_schema::ExampleFor::OneGpu, {0});
}

/// The same for the default file for two GPUs, which places the six fields on both and so needs both.
TEST(ShippedDefaultRunTest, TheDefaultFileForTwoGpusRunsByItsNameWithTheValuesOfATinyCase) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two CUDA devices";
    expectTheTinyDefaultToRun(config_schema::ExampleFor::TwoGpus, {0, 1});
}
