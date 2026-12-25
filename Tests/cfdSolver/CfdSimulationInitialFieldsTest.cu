/**
 * @file CfdSimulationInitialFieldsTest.cu
 * @brief GoogleTest verification of the settings of the initial section that name a file, in whole runs: that a run which starts from
 * the file starts from the fields the file holds, in the cells they belong to, in both precisions.
 *
 * The test compares two ways of giving a run the same start. One writes the starting fields into a checkpoint, which the run resumes
 * from; that path was written and tested before the file existed, and it puts every number in its cell by the layout of the checkpoint.
 * The other writes the same numbers into a text file in the format of the setting. A run from either must go through the same steps,
 * so the checkpoints they end with, the lines of Serie.dat and the first Nusselt number and kinetic energy must agree. Every cell of
 * every field holds a different number, so a field read as another, or its cells read in another order, ends in another state.
 *
 * What agrees is judged to 1e-10 and not exactly, though the two runs do the same arithmetic, so that a GPU whose sums are not
 * reproduced to the last digit does not fail the test. The runs need a CUDA device and skip themselves without one.
 *
 * The last tests give the program a file that asks for several runs (run(n) in program.what_to_do_with_this_file): run n must go through the states of a single run that is given the seed of the
 * file plus n - 1, each run has a folder of its own, and the terminal and Conv.out say which run it is. Then the same for a file that gives a constant of the physics as a range, which
 * makes the runs at each of its points, and for a file that makes its runs at the same time on the GPUs that it lists (program.use_gpus): every run must go through
 * the states that it goes through when the runs are made one after the other. The runs that go at the same time on two GPUs need two CUDA devices and skip themselves without; the same on one
 * GPU, which two workers share, needs one.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "CfdSimulation.h"
#include "config/PlainText.h"
#include "config/RandomStart.h"
#include "config/SimulationConfig.h"
#include "setup/CheckpointIO.h"
#include "setup/InitialFieldsFile.h"
#include "setup/RandomField.h"
#include "setup/StartingValueFiles.h"
#include "common/TextChecks.h"
#include "common/ArrayComparison.h"
#include "resources/MachineResources.h"
#include "common/TemporaryFolder.h"
#include "output/RunFolder.h"
#include "CommandResult.h"
#include "FinishedRun.h"
#include "ConfigInFolder.h"
#include "SameRun.h"

namespace {

using cfd_commands::CommandResult;
using cfd_configs::configInFolder;
using cfd_runs::FinishedRun;
using cfd_runs::capturedRun;
using initial_fields_file::Field;
using resource_estimate::countGpus;
using test_arrays::agree;
using test_files::TemporaryFolder;
using test_text::contains;
using test_text::exactText;

constexpr int kCells = 6; ///< Intervals along each axis of the tests' grid.

/// What the names of the folders that the tests of this file make start with.
constexpr const char* kFolderName = "cfd_initial_fields_run_test_";

/// @brief The constants a fresh run starts the fields from, in the order of initial_fields_file::fieldNames().
struct Constants {
    double temperature, velocityX, velocityY, velocityZ, pressure;

    /// @return The constant of `field`.
    double of(Field field) const {
        switch (field) {
            case Field::TemperatureDeviation: return temperature;
            case Field::VelocityX: return velocityX;
            case Field::VelocityY: return velocityY;
            case Field::VelocityZ: return velocityZ;
            case Field::Pressure: break;
        }
        return pressure;
    }
};

const std::vector<Field> kEveryField = starting_value_files::everyField(); ///< The five fields, in the order of the file.

const Constants kOriginalsConstants{1e-6, 10e-6, 1e-6, 1e-6, 1e-6};  ///< What init_3D.f90 starts from, which a configuration that says nothing gets.
const Constants kOwnConstants{2e-5, 3e-5, -2e-5, 4e-5, 5e-5};        ///< Five different numbers, so that each field's start is told from the others'.

/// @brief A file that gives some of the starting fields of a run, each by a section.
struct StartingFile {
    std::string path;          ///< The file.
    std::vector<Field> fields; ///< The fields whose settings name the file; every other field starts from its constant.
};

/// @brief The fields that a run draws at random.
struct RandomStarts {
    int seed;                                          ///< The setting initial.random_seed.
    std::vector<std::pair<Field, std::string>> starts; ///< Each field that starts at random, with its random start as a configuration writes it, such as `uniform(-1, 1)`.
};

/// The random starts of every field, each of its own shape and size, as the first disturbance of a flow is small, with a seed.
const RandomStarts kEveryFieldAtRandom{4, {{Field::TemperatureDeviation, "gaussian(0, 1e-3)"},
                                           {Field::VelocityX, "uniform(-1e-4, 1e-4)"},
                                           {Field::VelocityY, "gaussian(0, 1e-4)"},
                                           {Field::VelocityZ, "uniform(-2e-4, 2e-4)"},
                                           {Field::Pressure, "gaussian(0, 1e-4)"}}};

/// @brief What a test asks of a run.
struct RunSettings {
    std::string precision;                    ///< `single` or `double`.
    Constants constants;                      ///< The numbers that the fields start from that the file does not give.
    std::optional<StartingFile> startingFile; ///< The file that gives some of the fields, or none.
    std::optional<std::string> restartFile;   ///< The restart file, or none.
    std::optional<RandomStarts> randomStarts; ///< The fields that the run draws at random, or none.
    int runs = 1;                             ///< How many runs the file asks for, in brackets after program.what_to_do_with_this_file.
    std::vector<int> runGpus;                 ///< The GPUs that the runs go at the same time on, program.use_gpus; none for runs that go one after the other.
    std::string grashof = "1000.0";           ///< The text that physics.grashof is given: a number, or a range in quotes such as "range(1000, 3000, 1000)".
};

/// @return The random start, as a configuration writes it, that `settings` gives `field`, or an empty string if it gives none.
std::string randomStartTextOf(const RunSettings& settings, Field field) {
    if (!settings.randomStarts) return "";
    for (const auto& [drawn, text] : settings.randomStarts->starts)
        if (drawn == field) return text;
    return "";
}

/// @return The text of the setting that starts `field`: the random start, in quotes, if the run draws the field, the name of the file, in quotes, if the file gives the field, and otherwise the constant.
std::string startingTextOf(const RunSettings& settings, Field field) {
    if (!randomStartTextOf(settings, field).empty()) return "\"" + randomStartTextOf(settings, field) + "\"";
    const std::optional<StartingFile>& file = settings.startingFile;
    const bool fromTheFile = file && std::find(file->fields.begin(), file->fields.end(), field) != file->fields.end();
    return fromTheFile ? "\"" + file->path + "\"" : exactText(settings.constants.of(field));
}

/// @return The text that gives the seed, with the comma that goes before it, if the run draws fields at random, and otherwise nothing.
std::string seedTextOf(const RunSettings& settings) { return settings.randomStarts ? R"(, "random_seed": )" + std::to_string(settings.randomStarts->seed) : ""; }

/// @return The text of the initial section that the run `settings` asks for.
std::string initialSectionOf(const RunSettings& settings) {
    return R"("initial": { "temperature_deviation": )" + startingTextOf(settings, Field::TemperatureDeviation) + R"(, "pressure": )" + startingTextOf(settings, Field::Pressure) +
           R"(, "velocity": { "x": )" + startingTextOf(settings, Field::VelocityX) + R"(, "y": )" + startingTextOf(settings, Field::VelocityY) +
           R"(, "z": )" + startingTextOf(settings, Field::VelocityZ) + " }" + seedTextOf(settings) + " }";
}

/// @return The settings of the program section that `settings` gives, each as the file writes it: the action with the number of runs in brackets, if more than one, and the GPUs of the runs that go at the same time, if it lists some.
std::vector<std::string> programSettingsOf(const RunSettings& settings) {
    std::vector<std::string> given;
    if (settings.runs > 1) given.push_back("\"what_to_do_with_this_file\": \"run(" + std::to_string(settings.runs) + ")\"");
    if (!settings.runGpus.empty()) given.push_back(R"("use_gpus": [)" + plain_text::commaSeparated(plain_text::numbersAsText(settings.runGpus)) + "]");
    return given;
}

/// @return The text of the program section, with the comma and the line break after it, if the file gives any of its settings; otherwise nothing.
std::string programSectionOf(const RunSettings& settings) {
    const std::vector<std::string> given = programSettingsOf(settings);
    return given.empty() ? "" : R"("program": { )" + plain_text::commaSeparated(given) + " },\n  ";
}

/// @return The gpu section that puts every field on GPU 0, with the comma and the line break before it, for runs that go one after the other; nothing for runs that go at the same time, which put a complete solver on each GPU that program.use_gpus lists.
std::string fieldPlacementsOf(const RunSettings& settings) {
    if (!settings.runGpus.empty()) return "";
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    return R"(,
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + " }";
}

/// @return The text of a configuration file for the run `settings` asks for.
std::string configText(const RunSettings& settings) {
    const std::string cells = std::to_string(kCells);
    const std::string restart = settings.restartFile ? R"(, "restart": { "resume_from_this_restart_file": ")" + *settings.restartFile + R"(" })" : "";
    return R"({
  "grid_length": { "x": )" + cells + R"(, "y": )" + cells + R"(, "z": )" + cells + R"( },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": )" + settings.grashof + R"(, "prandtl": 0.054, "hartmann": 10.0 },
  "mesh": { "tanh_clustering_strength_for_all_axes": 2.0 },
  "numerics": { "total_time": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  )" + programSectionOf(settings) + initialSectionOf(settings) + restart + fieldPlacementsOf(settings) + "\n}";
}

/**
 * @param folders Where the test's runs may leave their files.
 * @param name The name of this run's own folder.
 * @param settings What the run is asked to do.
 * @return What the run, started the way main starts it, printed and left.
 */
FinishedRun runOf(const TemporaryFolder& folders, const std::string& name, const RunSettings& settings) {
    SimulationConfig config = configInFolder(folders.inside(name).string(), configText(settings));
    return capturedRun(folders.inside(name), [&] { runSimulation(config); });
}

/**
 * @param folders Where the test's runs may leave their files.
 * @param name The name of the file, which is name.json, and of the folder in which the runs of the file make their folders.
 * @param settings What the runs are asked to do; its runs say how many.
 * @return What the program printed and returned when it was given the file that asks for them.
 */
CommandResult runsOfAFile(const TemporaryFolder& folders, const std::string& name, const RunSettings& settings) {
    const std::filesystem::path file = folders.inside(name + ".json");
    {
        std::ofstream out(file);
        out << configText(settings);
    }
    return cfd_commands::runFile(file.string(), folders.inside(name));
}

/// @return What the run number `number` of the file `name`, which made its folders in a folder of the same name, left in its folder.
FinishedRun runLeftBy(const TemporaryFolder& folders, const std::string& name, int number) {
    return capturedRun(folders.inside(name) / run_folder::nameOf(number), [] {});
}

/// @return The array of `data` that holds `field` at the current time level.
HostField<double>& arrayOf(CheckpointData<double>& data, Field field) {
    switch (field) {
        case Field::TemperatureDeviation: return data.current.temperature;
        case Field::VelocityX: return data.current.velocity[0];
        case Field::VelocityY: return data.current.velocity[1];
        case Field::VelocityZ: return data.current.velocity[2];
        case Field::Pressure: break;
    }
    return data.pressure;
}

/// @return The arrays of `data` that a run's old time level holds: the same as the current one's.
CheckpointData<double> withOldLevelAsCurrent(CheckpointData<double> data) {
    data.old = data.current;
    return data;
}

/// @return Every field of the grid with the number that the constants give it in each cell.
CheckpointData<double> constantFields(const StaggeredGrid& grid, const Constants& constants) {
    CheckpointData<double> data = CheckpointData<double>::zeros(grid);
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) {
        HostField<double>& array = arrayOf(data, known.field);
        for (double& cell : array.cells) cell = constants.of(known.field);
    }
    return withOldLevelAsCurrent(std::move(data));
}

/// @return Every field of the grid with a different number in every cell, small, as the first disturbance of a flow is.
CheckpointData<double> distinctFields(const StaggeredGrid& grid) {
    CheckpointData<double> data = CheckpointData<double>::zeros(grid);
    size_t which = 0;
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) {
        HostField<double>& array = arrayOf(data, known.field);
        const double amplitude = known.field == Field::TemperatureDeviation ? 1e-3 : 1e-4;
        for (size_t i = 0; i < array.cells.size(); ++i) array.cells[i] = amplitude * std::sin(0.37 * (double)(i + 1) + 1.3 * (double)which);
        ++which;
    }
    return withOldLevelAsCurrent(std::move(data));
}

/// @return Every field of the grid with the values that the random starts draw for the fields that they give, and the number that the constants give each cell of the others.
CheckpointData<double> drawnFields(const StaggeredGrid& grid, const Constants& constants, const RandomStarts& starts) {
    CheckpointData<double> data = constantFields(grid, constants);
    for (const auto& [field, text] : starts.starts) {
        HostField<double>& array = arrayOf(data, field);
        array.cells = random_field::draw<double>(*RandomStart::parse(text), starts.seed, (int)field, array.cells.size());
    }
    return withOldLevelAsCurrent(std::move(data));
}

/**
 * @brief Writes some of the fields of `data` as an initial fields file.
 * @param path The file.
 * @param data The fields; its current level is written.
 * @param fields The fields to write, in the order of the file.
 */
void writeInitialFieldsFile(const std::filesystem::path& path, CheckpointData<double> data, const std::vector<Field>& fields) {
    std::ofstream out(path);
    out << "# starting fields for a test, x running fastest\n";
    for (const Field field : fields) {
        for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) {
            if (known.field != field) continue;
            out << known.name << "\n";
            const HostField<double>& array = arrayOf(data, field);
            for (size_t i = 0; i < array.cells.size(); ++i) out << exactText(array.cells[i]) << (i % 4 == 3 ? "\n" : " ");
            out << "\n";
        }
    }
}

/// @return The grid of the tests' runs: kCells intervals along each axis.
StaggeredGrid testGrid() { return StaggeredGrid(XYZ<int>(kCells, kCells, kCells)); }

/// @return The Nusselt number and the kinetic energy that the line " Initial: Nu= .. Ekin= .." of the terminal gives, or NaNs if there is none.
std::pair<double, double> initialLineOf(const FinishedRun& run) {
    const size_t at = run.terminal.find(" Initial: Nu=");
    double nusselt = std::nan(""), energy = std::nan("");
    if (at != std::string::npos) std::sscanf(run.terminal.c_str() + at, " Initial: Nu= %lf Ekin= %lf", &nusselt, &energy);
    return {nusselt, energy};
}

/**
 * @brief Expects two runs to have gone through the same states: the same first Nusselt number and kinetic energy, the same
 * rows of Serie.dat and the same checkpoint at the end.
 * @tparam Real Precision the runs' checkpoints are written in.
 * @param a One run.
 * @param b The other run.
 * @param tolerance How closely the numbers must agree.
 */
template<typename Real>
void expectTheSameFromTheFirstLine(const FinishedRun& a, const FinishedRun& b, double tolerance) {
    const auto [nusseltA, energyA] = initialLineOf(a);
    const auto [nusseltB, energyB] = initialLineOf(b);
    ASSERT_TRUE(std::isfinite(nusseltA) && std::isfinite(energyA)) << a.terminal;
    EXPECT_TRUE(agree(nusseltA, nusseltB, tolerance)) << "Initial Nu " << nusseltA << " and " << nusseltB;
    EXPECT_TRUE(agree(energyA, energyB, tolerance)) << "Initial Ekin " << energyA << " and " << energyB;
    cfd_runs::expectTheSameRun<Real>(a, b, testGrid(), tolerance);
}

} // namespace

/**
 * Every field comes from the file, and the file's numbers are in the cells that the checkpoint puts the same numbers in. The run
 * that resumes from the checkpoint is the reference: it was tested against the original's files before the initial fields file existed.
 */
TEST(InitialFieldsRunTest, ARunThatStartsFromAFileGoesThroughTheStatesOfARunThatResumesFromTheSameFieldsInACheckpoint) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const CheckpointData<double> fields = distinctFields(testGrid());
    CheckpointIO::writeData<double>(folders.inside("start.cfdc").string(), testGrid(), fields);
    writeInitialFieldsFile(folders.inside("start.txt"), fields, kEveryField);

    const FinishedRun resumed = runOf(folders, "resumed", {"double", kOriginalsConstants, std::nullopt, folders.inside("start.cfdc").string()});
    const FinishedRun fromFile = runOf(folders, "from_file", {"double", kOriginalsConstants, StartingFile{folders.inside("start.txt").string(), kEveryField}, std::nullopt});
    expectTheSameFromTheFirstLine<double>(resumed, fromFile, 1e-10);
}

/**
 * A file that sets one field leaves the other four to their constants, each its own. Each field is tried alone, with constants that
 * are five different numbers, against a checkpoint that holds that field from the file and the constants elsewhere: so a field that
 * lands in another's cells, a constant that goes to another field, or a field that is not set at all each ends in another state.
 */
TEST(InitialFieldsRunTest, AFileThatSetsOneFieldLeavesTheOthersToTheirOwnConstants) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    CheckpointData<double> fromFile = distinctFields(testGrid());
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) {
        SCOPED_TRACE(known.name);
        CheckpointData<double> expected = constantFields(testGrid(), kOwnConstants);
        arrayOf(expected, known.field) = arrayOf(fromFile, known.field);
        expected = withOldLevelAsCurrent(std::move(expected));
        const std::string label = known.name;
        CheckpointIO::writeData<double>(folders.inside(label + ".cfdc").string(), testGrid(), expected);
        writeInitialFieldsFile(folders.inside(label + ".txt"), fromFile, {known.field});

        const FinishedRun resumed = runOf(folders, label + "_resumed", {"double", kOwnConstants, std::nullopt, folders.inside(label + ".cfdc").string()});
        const FinishedRun started = runOf(folders, label + "_from_file", {"double", kOwnConstants, StartingFile{folders.inside(label + ".txt").string(), {known.field}}, std::nullopt});
        expectTheSameFromTheFirstLine<double>(resumed, started, 1e-10);
    }
}

/// A file that holds the constants everywhere is the same start as no file.
TEST(InitialFieldsRunTest, AFileThatHoldsTheConstantsEverywhereStartsTheRunAsTheConstantsDo) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    writeInitialFieldsFile(folders.inside("constants.txt"), constantFields(testGrid(), kOwnConstants),
                           {Field::Pressure, Field::VelocityZ, Field::VelocityY, Field::VelocityX, Field::TemperatureDeviation});
    const FinishedRun constants = runOf(folders, "constants", {"double", kOwnConstants, std::nullopt, std::nullopt});
    const FinishedRun fromFile = runOf(folders, "from_file", {"double", kOwnConstants, StartingFile{folders.inside("constants.txt").string(), kEveryField}, std::nullopt});
    expectTheSameFromTheFirstLine<double>(constants, fromFile, 1e-10);
}

/**
 * The same comparison in single precision: the run reads the numbers of the file into 32 bits, and the checkpoint, written in 64 bits,
 * is converted to 32 when the run reads it, which is the same rounding. Both end in a 32-bit checkpoint.
 */
TEST(InitialFieldsRunTest, ASinglePrecisionRunStartsFromAFileAsItDoesFromACheckpoint) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const CheckpointData<double> fields = distinctFields(testGrid());
    CheckpointIO::writeData<double>(folders.inside("start.cfdc").string(), testGrid(), fields);
    writeInitialFieldsFile(folders.inside("start.txt"), fields, kEveryField);

    const FinishedRun resumed = runOf(folders, "resumed", {"single", kOriginalsConstants, std::nullopt, folders.inside("start.cfdc").string()});
    const FinishedRun fromFile = runOf(folders, "from_file", {"single", kOriginalsConstants, StartingFile{folders.inside("start.txt").string(), kEveryField}, std::nullopt});
    EXPECT_EQ(CheckpointIO::inspect(fromFile.checkpoint().string()).bytesPerNumber, 4);
    expectTheSameFromTheFirstLine<float>(resumed, fromFile, 1e-5);
}

/// A run that starts from a file differs from one that starts from the constants, so the file's numbers are in use and the tests above are not satisfied by a file that is ignored.
TEST(InitialFieldsRunTest, ARunThatStartsFromAFileIsNotTheRunThatStartsFromTheConstants) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::vector<Field> given = {Field::TemperatureDeviation, Field::VelocityX};
    writeInitialFieldsFile(folders.inside("start.txt"), distinctFields(testGrid()), given);
    const FinishedRun constants = runOf(folders, "constants", {"double", kOriginalsConstants, std::nullopt, std::nullopt});
    const FinishedRun fromFile = runOf(folders, "from_file", {"double", kOriginalsConstants, StartingFile{folders.inside("start.txt").string(), given}, std::nullopt});
    const auto [nusseltConstants, energyConstants] = initialLineOf(constants);
    const auto [nusseltFile, energyFile] = initialLineOf(fromFile);
    EXPECT_FALSE(agree(nusseltConstants, nusseltFile, 1e-10)) << "the temperature of the file is not the constant, so the first Nusselt number differs";
    EXPECT_FALSE(agree(energyConstants, energyFile, 1e-10)) << "and so is the x velocity, so the first kinetic energy differs";
}

/// @return What Conv.out says of the fields of `fields` that come from the file at `path`: each field's name and "from" and the file, joined with commas.
std::string fieldsFromTheFileText(const std::string& path, const std::vector<Field>& fields) {
    std::string text;
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames())
        if (std::find(fields.begin(), fields.end(), known.field) != fields.end()) text += (text.empty() ? "" : ", ") + known.name + " from " + path;
    return text;
}

/// Conv.out, which is what a person looks at afterwards, says which fields came from the file and what the others started from.
TEST(InitialFieldsRunTest, TheLogSaysWhichFieldsCameFromTheFileAndWhatTheOthersStartedFrom) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::string path = folders.inside("start.txt").string();
    const std::vector<Field> given = {Field::TemperatureDeviation, Field::VelocityY};
    writeInitialFieldsFile(folders.inside("start.txt"), distinctFields(testGrid()), given);
    const FinishedRun partial = runOf(folders, "partial", {"double", kOwnConstants, StartingFile{path, given}, std::nullopt});
    EXPECT_TRUE(contains(partial.convOut, "Starting values are read from files: " + fieldsFromTheFileText(path, given) + ".")) << partial.convOut;
    EXPECT_TRUE(contains(partial.convOut, "The other fields start from the numbers of the initial section: x_velocity = 3e-05, z_velocity = 4e-05, pressure = 5e-05."))
        << partial.convOut;

    writeInitialFieldsFile(folders.inside("start.txt"), distinctFields(testGrid()), kEveryField);
    const FinishedRun everything = runOf(folders, "everything", {"double", kOwnConstants, StartingFile{path, kEveryField}, std::nullopt});
    EXPECT_TRUE(contains(everything.convOut, "Starting values are read from files: " + fieldsFromTheFileText(path, kEveryField) + ".")) << everything.convOut;
    EXPECT_FALSE(contains(everything.convOut, "The other fields start")) << "every field came from the file";

    const FinishedRun constants = runOf(folders, "constants", {"double", kOwnConstants, std::nullopt, std::nullopt});
    EXPECT_FALSE(contains(constants.convOut, "Starting values are read from")) << "a run that starts from the constants says nothing of a file";
}

/**
 * Every field is drawn at random, and the values are those that the generator draws for each field, in the cells that the checkpoint puts the same numbers in. The run that
 * resumes from a checkpoint of the drawn values is the reference, as it is for a file.
 */
TEST(InitialFieldsRunTest, ARunThatStartsFromRandomValuesGoesThroughTheStatesOfARunThatResumesFromTheSameValuesInACheckpoint) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    CheckpointIO::writeData<double>(folders.inside("start.cfdc").string(), testGrid(), drawnFields(testGrid(), kOriginalsConstants, kEveryFieldAtRandom));

    const FinishedRun resumed = runOf(folders, "resumed", {"double", kOriginalsConstants, std::nullopt, folders.inside("start.cfdc").string()});
    const FinishedRun drawn = runOf(folders, "drawn", {"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom});
    expectTheSameFromTheFirstLine<double>(resumed, drawn, 1e-10);
}

/// A field that starts at random leaves the other four to their constants, each its own, as a field that is read from a file does.
TEST(InitialFieldsRunTest, AFieldThatStartsAtRandomLeavesTheOthersToTheirOwnConstants) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    for (const auto& start : kEveryFieldAtRandom.starts) {
        const initial_fields_file::FieldName& known = initial_fields_file::fieldNames()[(size_t)start.first];
        SCOPED_TRACE(known.name);
        const RandomStarts alone{kEveryFieldAtRandom.seed, {start}};
        CheckpointIO::writeData<double>(folders.inside(known.name + ".cfdc").string(), testGrid(), drawnFields(testGrid(), kOwnConstants, alone));

        const FinishedRun resumed = runOf(folders, known.name + "_resumed", {"double", kOwnConstants, std::nullopt, folders.inside(known.name + ".cfdc").string()});
        const FinishedRun drawn = runOf(folders, known.name + "_drawn", {"double", kOwnConstants, std::nullopt, std::nullopt, alone});
        expectTheSameFromTheFirstLine<double>(resumed, drawn, 1e-10);
    }
}

/// The same comparison in single precision, where the drawn values are rounded to 32 bits as the checkpoint's are when the run reads it.
TEST(InitialFieldsRunTest, ASinglePrecisionRunStartsFromRandomValuesAsItDoesFromACheckpointOfThem) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    CheckpointIO::writeData<double>(folders.inside("start.cfdc").string(), testGrid(), drawnFields(testGrid(), kOriginalsConstants, kEveryFieldAtRandom));

    const FinishedRun resumed = runOf(folders, "resumed", {"single", kOriginalsConstants, std::nullopt, folders.inside("start.cfdc").string()});
    const FinishedRun drawn = runOf(folders, "drawn", {"single", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom});
    EXPECT_EQ(CheckpointIO::inspect(drawn.checkpoint().string()).bytesPerNumber, 4);
    expectTheSameFromTheFirstLine<float>(resumed, drawn, 1e-5);
}

/// The same seed starts the same run twice, another seed starts another run, and a run that is drawn is not the run that starts from the constants.
TEST(InitialFieldsRunTest, TheSameSeedStartsTheSameRunAndAnotherSeedStartsAnotherOne) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    RandomStarts otherSeed = kEveryFieldAtRandom;
    ++otherSeed.seed;
    const FinishedRun first = runOf(folders, "first", {"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom});
    const FinishedRun again = runOf(folders, "again", {"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom});
    const FinishedRun other = runOf(folders, "other", {"double", kOriginalsConstants, std::nullopt, std::nullopt, otherSeed});
    const FinishedRun constants = runOf(folders, "constants", {"double", kOriginalsConstants, std::nullopt, std::nullopt});
    expectTheSameFromTheFirstLine<double>(first, again, 1e-10);
    const double energy = initialLineOf(first).second;
    EXPECT_FALSE(agree(energy, initialLineOf(other).second, 1e-6)) << "another seed gives another first kinetic energy";
    EXPECT_FALSE(agree(energy, initialLineOf(constants).second, 1e-6)) << "and so do the constants";
}

/// Conv.out says which fields were drawn, and with which seed, beside the files and the numbers.
TEST(InitialFieldsRunTest, TheLogSaysWhichFieldsWereDrawnAtRandomAndWithWhichSeed) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const RandomStarts some{9, {{Field::VelocityX, "uniform(-1e-4, 1e-4)"}, {Field::Pressure, "gaussian(0, 1e-4)"}}};
    const FinishedRun partial = runOf(folders, "partial", {"double", kOwnConstants, std::nullopt, std::nullopt, some});
    EXPECT_TRUE(contains(partial.convOut, "Starting values are drawn at random, with initial.random_seed = 9: x_velocity from uniform(-0.0001, 0.0001), pressure from gaussian(0, 0.0001).")) << partial.convOut;
    EXPECT_TRUE(contains(partial.convOut, "The other fields start from the numbers of the initial section: temperature_deviation = 2e-05, y_velocity = -2e-05, z_velocity = 4e-05."))
        << partial.convOut;

    const FinishedRun everything = runOf(folders, "everything", {"double", kOwnConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom});
    EXPECT_TRUE(contains(everything.convOut, "Starting values are drawn at random, with initial.random_seed = 4: temperature_deviation from gaussian(0, 0.001)")) << everything.convOut;
    EXPECT_FALSE(contains(everything.convOut, "The other fields start")) << "every field was drawn";
}

/// @return `settings` as the run of its own that the run at start `start` of a point of `settings` should be: one run, with the seed of the file plus `start` minus 1, and `grashof` for physics.grashof.
RunSettings asASingleRun(RunSettings settings, int start, int grashof) {
    settings.runs = 1;
    settings.runGpus.clear();
    settings.grashof = std::to_string(grashof) + ".0";
    settings.randomStarts->seed += start - 1;
    return settings;
}

/**
 * Expects each of the `runs` runs that the file `name` left, in the folders that `runsOfAFile` makes, to go through the states of the run of its own that `asASingleRun` makes of it, with `grashofs`
 * the constant of each point and `starts` the runs at each point.
 */
void expectEachRunToBeTheSingleRunOfItsPlace(const TemporaryFolder& folders, const std::string& name, const RunSettings& settings, const std::vector<int>& grashofs) {
    for (int run = 1; run <= (int)grashofs.size() * settings.runs; ++run) {
        SCOPED_TRACE(run);
        const int start = (run - 1) % settings.runs + 1, point = (run - 1) / settings.runs;
        const FinishedRun single = runOf(folders, name + "_single_" + std::to_string(run), asASingleRun(settings, start, grashofs[(size_t)point]));
        cfd_runs::expectTheSameRun<double>(runLeftBy(folders, name, run), single, testGrid(), 1e-10);
    }
}

/// The second of three runs goes through the states of a single run that is given the seed one above the file's, which is the seed that the second run draws with.
TEST(InitialFieldsRunTest, TheSecondOfSeveralRunsGoesThroughTheStatesOfASingleRunThatIsGivenTheNextSeed) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const CommandResult several = runsOfAFile(folders, "several", {"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom, 3});
    ASSERT_EQ(several.status, 0) << several.err;
    RandomStarts nextSeed = kEveryFieldAtRandom;
    ++nextSeed.seed;
    const FinishedRun single = runOf(folders, "single", {"double", kOriginalsConstants, std::nullopt, std::nullopt, nextSeed});
    cfd_runs::expectTheSameRun<double>(runLeftBy(folders, "several", 2), single, testGrid(), 1e-10);
}

/// The runs of a file are made one after the other, each in a folder of its own with a copy of the file; each says which run it is and which seed it drew with, in the terminal and in Conv.out.
TEST(InitialFieldsRunTest, SeveralRunsAreMadeOneAfterTheOtherEachInAFolderOfItsOwnThatSaysWhichRunItIsAndWhichSeedItDrewWith) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const CommandResult result = runsOfAFile(folders, "several", {"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom, 3});
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_EQ(result.err, "");
    for (int run = 1; run <= 3; ++run) {
        SCOPED_TRACE(run);
        const std::string number = std::to_string(run), seed = std::to_string(3 + run);
        const FinishedRun left = runLeftBy(folders, "several", run);
        EXPECT_TRUE(left.left("several.json")) << "each run's folder holds a copy of the file";
        EXPECT_TRUE(contains(result.out, "Run " + number + " of 3: its random starting values are drawn with the seed " + seed + ".")) << result.out;
        EXPECT_TRUE(contains(left.convOut, " This is run " + number + " of 3 (program.what_to_do_with_this_file).")) << left.convOut;
        EXPECT_TRUE(contains(left.convOut, "with the seed " + seed + " (initial.random_seed = 4 plus " + std::to_string(run - 1) + ")")) << left.convOut;
    }
    EXPECT_FALSE(std::filesystem::exists(folders.inside("several") / "output_4")) << "three runs make three folders";
    EXPECT_TRUE(contains(result.out, "The 3 runs, and the folders that hold their files:")) << result.out;
    EXPECT_TRUE(contains(result.out, "run 2 (seed 5): " + (folders.inside("several") / "output_2").lexically_normal().string())) << result.out;
    EXPECT_NE(test_files::textOf(folders.inside("several") / "output_1" / "Serie.dat"), test_files::textOf(folders.inside("several") / "output_2" / "Serie.dat"))
        << "other starts, other flows";
}

/// Runs that start from numbers only, with no seed in the file, are the same run, and the program says so.
TEST(InitialFieldsRunTest, SeveralRunsThatStartFromNumbersOnlyNeedNoSeedGoThroughTheSameStatesAndTheProgramSaysSo) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const CommandResult result = runsOfAFile(folders, "same", {"double", kOwnConstants, std::nullopt, std::nullopt, std::nullopt, 2});
    ASSERT_EQ(result.status, 0) << result.err;
    cfd_runs::expectTheSameRun<double>(runLeftBy(folders, "same", 1), runLeftBy(folders, "same", 2), testGrid(), 1e-10);
    EXPECT_TRUE(contains(result.out, "Run 2 of 2: no starting value is random, so it starts from the same state as the other runs.")) << result.out;
    const std::string convOut = runLeftBy(folders, "same", 2).convOut;
    EXPECT_TRUE(contains(convOut, " This is run 2 of 2 (program.what_to_do_with_this_file).")) << convOut;
    EXPECT_FALSE(contains(convOut, "seed")) << "nothing was drawn";
}

/// A file that asks for one run, as every file does that does not say otherwise, prints and writes nothing about runs, and draws with the seed itself, as it did before there were runs.
TEST(InitialFieldsRunTest, AFileThatAsksForOneRunSaysNothingOfRunsAndDrawsWithTheSeedItself) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const CommandResult result = runsOfAFile(folders, "one", {"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom});
    ASSERT_EQ(result.status, 0) << result.err;
    EXPECT_FALSE(contains(result.out, "Run 1 of")) << result.out;
    EXPECT_FALSE(contains(result.out, "folders that hold their files")) << result.out;
    const FinishedRun left = runLeftBy(folders, "one", 1);
    EXPECT_FALSE(contains(left.convOut, "This is run")) << left.convOut;
    EXPECT_TRUE(contains(left.convOut, "with initial.random_seed = 4: temperature_deviation from gaussian(0, 0.001)")) << left.convOut;
    cfd_runs::expectTheSameRun<double>(left, runOf(folders, "direct", {"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom}), testGrid(), 1e-10);
}

// ------------------------------------------------------------------------------------------------------------------
// Runs at the points of a range, and runs that go at the same time
// ------------------------------------------------------------------------------------------------------------------

/// The runs at the points of a range go through the states of runs of their own that are given the constant of their point: grashof as range(1000, 3000, 1000) makes a run at 1000 and one at 2000.
TEST(InitialFieldsRunTest, TheRunsAtThePointsOfARangeGoThroughTheStatesOfSingleRunsThatAreGivenTheConstantOfTheirPoint) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunSettings ranged{"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom};
    ranged.grashof = "\"range(1000, 3000, 1000)\"";
    const CommandResult result = runsOfAFile(folders, "ranged", ranged);
    ASSERT_EQ(result.status, 0) << result.err;
    EXPECT_EQ(result.err, "");
    expectEachRunToBeTheSingleRunOfItsPlace(folders, "ranged", ranged, {1000, 2000});
    EXPECT_NE(test_files::textOf(folders.inside("ranged") / "output_1" / "Serie.dat"), test_files::textOf(folders.inside("ranged") / "output_2" / "Serie.dat")) << "other constants, other flows";
}

/// The terminal and Conv.out say which point and which start each run is, and the constants of its point; the folders are numbered over all the points.
TEST(InitialFieldsRunTest, TheRunsAtThePointsOfARangeSayWhichPointAndStartTheyAreAndTheirConstantsInTheTerminalAndInConvOut) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunSettings ranged{"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom, 2};
    ranged.grashof = "\"range(1000, 3000, 1000)\"";
    const CommandResult result = runsOfAFile(folders, "ranged", ranged);
    ASSERT_EQ(result.status, 0) << result.err;
    EXPECT_TRUE(contains(result.out, "Run 3 of 4 (point 2 of 2, start 1 of 2): physics.grashof = 2000; its random starting values are drawn with the seed 4.")) << result.out;
    EXPECT_TRUE(contains(result.out, "Run 4 of 4 (point 2 of 2, start 2 of 2): physics.grashof = 2000; its random starting values are drawn with the seed 5.")) << result.out;
    EXPECT_TRUE(contains(result.out, "run 3 (physics.grashof = 2000; start 1; seed 4): " + (folders.inside("ranged") / "output_3").lexically_normal().string())) << result.out;
    const std::string convOut = runLeftBy(folders, "ranged", 4).convOut;
    EXPECT_TRUE(contains(convOut, " This is run 4 of 4 (point 2 of 2, start 2 of 2), with physics.grashof = 2000.")) << convOut;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("ranged") / "output_5")) << "two points of two runs make four folders";
}

/// Runs that go at the same time, here two workers that share the one GPU that the computer has, go through the states of the same runs one after the other, each in its own folder.
TEST(InitialFieldsRunTest, RunsThatGoAtTheSameTimeOnOneGpuGoThroughTheStatesOfTheSameRunsOneAfterTheOther) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunSettings settings{"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom, 3};
    ASSERT_EQ(runsOfAFile(folders, "in_turn", settings).status, 0);
    settings.runGpus = {0, 0};
    const CommandResult together = runsOfAFile(folders, "together", settings);
    ASSERT_EQ(together.status, 0) << together.err;
    EXPECT_EQ(together.err, "");
    for (int run = 1; run <= 3; ++run) {
        SCOPED_TRACE(run);
        cfd_runs::expectTheSameRun<double>(runLeftBy(folders, "together", run), runLeftBy(folders, "in_turn", run), testGrid(), 1e-10);
        EXPECT_TRUE(contains(together.out, "Run " + std::to_string(run) + " of 3: its random starting values are drawn with the seed " + std::to_string(3 + run) + ".")) << together.out;
    }
    EXPECT_TRUE(contains(together.out, "The 3 runs, and the folders that hold their files:")) << together.out;
}

/// One GPU in the list makes the runs one after the other on that GPU, and they go through the same states as runs that name no GPU.
TEST(InitialFieldsRunTest, OneGpuInTheListOfRunsMakesTheRunsOneAfterTheOtherThroughTheSameStates) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunSettings settings{"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom, 2};
    ASSERT_EQ(runsOfAFile(folders, "in_turn", settings).status, 0);
    settings.runGpus = {0};
    ASSERT_EQ(runsOfAFile(folders, "listed", settings).status, 0);
    for (int run = 1; run <= 2; ++run) cfd_runs::expectTheSameRun<double>(runLeftBy(folders, "listed", run), runLeftBy(folders, "in_turn", run), testGrid(), 1e-10);
}

/// Runs at the points of a range, with two starts at each, that go at the same time, go through the states of runs of their own with the constant of their point and the seed of their start.
TEST(InitialFieldsRunTest, RunsAtTheSameTimeAtThePointsOfARangeGoThroughTheStatesOfSingleRunsWithTheConstantAndTheSeedOfTheirPlace) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunSettings ranged{"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom, 2};
    ranged.grashof = "\"range(1000, 3000, 1000)\"";
    ranged.runGpus = {0, 0};
    const CommandResult result = runsOfAFile(folders, "ranged", ranged);
    ASSERT_EQ(result.status, 0) << result.err;
    expectEachRunToBeTheSingleRunOfItsPlace(folders, "ranged", ranged, {1000, 2000});
}

/// The same on two GPUs, one run on each at a time: the runs of a file go through the states of the same runs one after the other. This is the test that needs two CUDA devices.
TEST(InitialFieldsRunTest, RunsThatGoAtTheSameTimeOnTwoGpusGoThroughTheStatesOfTheSameRunsOneAfterTheOther) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two CUDA devices";
    const TemporaryFolder folders(kFolderName);
    RunSettings settings{"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom, 4};
    ASSERT_EQ(runsOfAFile(folders, "in_turn", settings).status, 0);
    settings.runGpus = {0, 1};
    const CommandResult together = runsOfAFile(folders, "together", settings);
    ASSERT_EQ(together.status, 0) << together.err;
    for (int run = 1; run <= 4; ++run) {
        SCOPED_TRACE(run);
        cfd_runs::expectTheSameRun<double>(runLeftBy(folders, "together", run), runLeftBy(folders, "in_turn", run), testGrid(), 1e-10);
    }
}

/// A GPU that the computer lacks, in the list of the GPUs of the runs, is refused before any run is made or any folder written, and the message names the setting to change.
TEST(InitialFieldsRunTest, AGpuTheComputerLacksInTheListOfRunsIsRefusedBeforeAnyRunIsMade) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    RunSettings settings{"double", kOriginalsConstants, std::nullopt, std::nullopt, kEveryFieldAtRandom, 2};
    settings.runGpus = {0, countGpus()};
    const CommandResult result = runsOfAFile(folders, "lacking", settings);
    EXPECT_EQ(result.status, 2) << result.out;
    EXPECT_TRUE(contains(test_text::flat(result.err), "Set program.use_gpus to GPUs that this computer has.")) << result.err;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("lacking") / "output_1")) << "no folder is made for a run that cannot start";
}

/**
 * The configuration checks the file when it is loaded, but a file can change between then and the start of the run. The run reads it
 * again and refuses a file that is wrong, naming it, before it steps.
 */
TEST(InitialFieldsRunTest, AFileThatHasBecomeWrongBeforeTheRunReadsItStopsTheRun) {
    if (countGpus() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::string path = folders.inside("start.txt").string();
    writeInitialFieldsFile(folders.inside("start.txt"), distinctFields(testGrid()), {Field::Pressure});
    SimulationConfig config = configInFolder(folders.inside("run").string(), configText({"double", kOwnConstants, StartingFile{path, {Field::Pressure}}, std::nullopt}));
    {
        std::ofstream spoilt(path);
        spoilt << "pressure\n1 2 3\n";
    }
    try {
        testing::internal::CaptureStdout();
        runSimulation(config);
        testing::internal::GetCapturedStdout();
        FAIL() << "expected an error";
    } catch (const std::runtime_error& error) {
        testing::internal::GetCapturedStdout();
        EXPECT_TRUE(contains(error.what(), path)) << error.what();
        EXPECT_TRUE(contains(error.what(), "the section pressure, which begins here, has 3 values")) << error.what();
    }
    EXPECT_FALSE(std::filesystem::exists(folders.inside("run") / "Serie.dat")) << "the run stopped before it began";
}
