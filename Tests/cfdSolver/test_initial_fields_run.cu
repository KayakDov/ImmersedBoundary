/**
 * @file test_initial_fields_run.cu
 * @brief GoogleTest verification of initial_conditions.read_initial_fields_from_this_file in whole runs: that a run which starts from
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
#include "SimulationConfig.h"
#include "setup/CheckpointIO.h"
#include "setup/InitialFieldsFile.h"

namespace {

using initial_fields_file::Field;

constexpr int kCells = 6; ///< Intervals along each axis of the tests' grid.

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

/// @return A number as text with the 17 significant digits that give the same double back.
std::string exactText(double value) {
    char text[40];
    std::snprintf(text, sizeof text, "%.17g", value);
    return text;
}

/// @brief A folder in the temporary directory that is emptied and removed when the object goes.
class TemporaryFolder {
public:
    TemporaryFolder() : path_(std::filesystem::temp_directory_path() / ("cfd_initial_fields_run_test_" + std::to_string(::getpid()))) {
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

const Constants kOriginalsConstants{1e-6, 10e-6, 1e-6, 1e-6, 1e-6};  ///< What init_3D.f90 starts from, which a configuration that says nothing gets.
const Constants kOwnConstants{2e-5, 3e-5, -2e-5, 4e-5, 5e-5};        ///< Five different numbers, so that each field's start is told from the others'.

/// @brief What a test asks of a run.
struct RunSettings {
    std::string precision;                       ///< `single` or `double`.
    Constants constants;                         ///< The constants of the initial_conditions section.
    std::optional<std::string> initialFieldsFile; ///< The initial fields file, or none.
    std::optional<std::string> restartFile;       ///< The restart file, or none.
};

/// @return The text of a configuration file for the run `settings` asks for, with its files in `folder`.
std::string configText(const std::string& folder, const RunSettings& settings) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    const std::string cells = std::to_string(kCells);
    const Constants& c = settings.constants;
    std::string initial = R"("initial_conditions": { "initial_temperature_deviation_everywhere": )" + exactText(c.temperature) +
                          R"(, "initial_x_velocity_everywhere": )" + exactText(c.velocityX) + R"(, "initial_y_velocity_everywhere": )" + exactText(c.velocityY) +
                          R"(, "initial_z_velocity_everywhere": )" + exactText(c.velocityZ) + R"(, "initial_pressure_everywhere": )" + exactText(c.pressure);
    if (settings.initialFieldsFile) initial += R"(, "read_initial_fields_from_this_file": ")" + *settings.initialFieldsFile + R"(")";
    initial += " }";
    const std::string restart = settings.restartFile ? R"(, "restart": { "resume_from_this_restart_file": ")" + *settings.restartFile + R"(" })" : "";
    return R"({
  "grid": { "grid_length_x": )" + cells + R"(, "grid_length_y": )" + cells + R"(, "grid_length_z": )" + cells + R"( },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "biot": 0.0, "prandtl": 0.054, "hartmann": 10.0 },
  "mesh": { "tanh_clustering_strength_for_all_axes": 2.0 },
  "numerics": { "delta_t": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  )" + initial + R"(,
  "output": { "output_directory": ")" + folder + R"(" })" + restart + R"(,
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
})";
}

/// @brief What a finished run printed and left.
struct FinishedRun {
    std::string terminal;         ///< Everything the run printed to the terminal.
    std::filesystem::path folder; ///< The folder the run's files are in.
    std::string convOut;          ///< The text of Conv.out.

    /// @return The checkpoint the run wrote.
    std::filesystem::path checkpoint() const { return folder / "checkpoint.cfdc"; }
};

/// @brief One row of Serie.dat: the time as the run wrote it, the kinetic energy and the Nusselt number.
struct SerieRow {
    std::string time;
    double kineticEnergy;
    double nusselt;
};

/// @return The rows of Serie.dat in `run`'s folder.
std::vector<SerieRow> serieOf(const FinishedRun& run) {
    std::vector<SerieRow> rows;
    std::ifstream in(run.folder / "Serie.dat");
    SerieRow row;
    while (in >> row.time >> row.kineticEnergy >> row.nusselt) rows.push_back(row);
    return rows;
}

/**
 * @param folders Where the test's runs may leave their files.
 * @param name The name of this run's own folder.
 * @param settings What the run is asked to do.
 * @return What the run, started the way main starts it, printed and left.
 */
FinishedRun runOf(const TemporaryFolder& folders, const std::string& name, const RunSettings& settings) {
    const SimulationConfig config = SimulationConfig::loadFromText(configText(folders.inside(name).string(), settings), "the test");
    FinishedRun run;
    run.folder = folders.inside(name);
    testing::internal::CaptureStdout();
    try {
        runSimulation(config);
    } catch (...) {
        run.terminal = testing::internal::GetCapturedStdout();
        throw;
    }
    run.terminal = testing::internal::GetCapturedStdout();
    run.convOut = textOf(run.folder / "Conv.out");
    return run;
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

/// @return Every array of the checkpoint, with the label it is read under, and then the clock.
template<typename Real>
std::vector<std::pair<std::string, std::vector<double>>> arraysOfCheckpoint(const std::filesystem::path& path) {
    CheckpointData<Real> data = CheckpointIO::readData<Real>(path.string(), testGrid());
    std::vector<std::pair<std::string, std::vector<double>>> arrays;
    data.forEachArray([&](const char* label, const HostField<Real>& array) { arrays.emplace_back(label, std::vector<double>(array.cells.begin(), array.cells.end())); });
    arrays.emplace_back("clock", std::vector<double>{(double)data.elapsedTime});
    return arrays;
}

/// @return The Nusselt number and the kinetic energy that the line " Initial: Nu= .. Ekin= .." of the terminal gives, or NaNs if there is none.
std::pair<double, double> initialLineOf(const FinishedRun& run) {
    const size_t at = run.terminal.find(" Initial: Nu=");
    double nusselt = std::nan(""), energy = std::nan("");
    if (at != std::string::npos) std::sscanf(run.terminal.c_str() + at, " Initial: Nu= %lf Ekin= %lf", &nusselt, &energy);
    return {nusselt, energy};
}

/// @return Whether two numbers agree to `tolerance` of the larger magnitude; two zeros agree.
bool agree(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance * std::max(std::fabs(a), std::fabs(b)); }

/**
 * @param a One array.
 * @param b Another array of the same length.
 * @param tolerance How far a cell may be from the other array's cell, as a fraction of the largest magnitude in either array.
 * @return How many cells differ by more than that. The measure is the array's own largest number and not each cell's, so that a
 * cell which is nearly zero is not held to a standard that rounding cannot meet, and an array of small numbers is not excused
 * for being small.
 */
size_t cellsThatDiffer(const std::vector<double>& a, const std::vector<double>& b, double tolerance) {
    double scale = 0.0;
    for (const double value : a) scale = std::max(scale, std::fabs(value));
    for (const double value : b) scale = std::max(scale, std::fabs(value));
    size_t differing = 0;
    for (size_t cell = 0; cell < a.size(); ++cell)
        if (std::fabs(a[cell] - b[cell]) > tolerance * scale) ++differing;
    return differing;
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
void expectTheSameRun(const FinishedRun& a, const FinishedRun& b, double tolerance) {
    const auto [nusseltA, energyA] = initialLineOf(a);
    const auto [nusseltB, energyB] = initialLineOf(b);
    ASSERT_TRUE(std::isfinite(nusseltA) && std::isfinite(energyA)) << a.terminal;
    EXPECT_TRUE(agree(nusseltA, nusseltB, tolerance)) << "Initial Nu " << nusseltA << " and " << nusseltB;
    EXPECT_TRUE(agree(energyA, energyB, tolerance)) << "Initial Ekin " << energyA << " and " << energyB;

    const std::vector<SerieRow> serieA = serieOf(a), serieB = serieOf(b);
    ASSERT_EQ(serieA.size(), 6u);
    ASSERT_EQ(serieA.size(), serieB.size());
    for (size_t step = 0; step < serieA.size(); ++step) {
        SCOPED_TRACE("step " + std::to_string(step + 1));
        EXPECT_EQ(serieA[step].time, serieB[step].time);
        EXPECT_TRUE(std::isfinite(serieA[step].kineticEnergy) && std::isfinite(serieA[step].nusselt));
        EXPECT_TRUE(agree(serieA[step].kineticEnergy, serieB[step].kineticEnergy, tolerance)) << serieA[step].kineticEnergy << " and " << serieB[step].kineticEnergy;
        EXPECT_TRUE(agree(serieA[step].nusselt, serieB[step].nusselt, tolerance)) << serieA[step].nusselt << " and " << serieB[step].nusselt;
    }

    const auto arraysA = arraysOfCheckpoint<Real>(a.checkpoint());
    const auto arraysB = arraysOfCheckpoint<Real>(b.checkpoint());
    ASSERT_EQ(arraysA.size(), arraysB.size());
    for (size_t array = 0; array < arraysA.size(); ++array) {
        ASSERT_EQ(arraysA[array].second.size(), arraysB[array].second.size()) << arraysA[array].first;
        const size_t differing = cellsThatDiffer(arraysA[array].second, arraysB[array].second, tolerance);
        EXPECT_EQ(differing, 0u) << differing << " cells of " << arraysA[array].first << " differ at the end of the run";
    }
}

} // namespace

/**
 * Every field comes from the file, and the file's numbers are in the cells that the checkpoint puts the same numbers in. The run
 * that resumes from the checkpoint is the reference: it was tested against the original's files before the initial fields file existed.
 */
TEST(InitialFieldsRunTest, ARunThatStartsFromAFileGoesThroughTheStatesOfARunThatResumesFromTheSameFieldsInACheckpoint) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const CheckpointData<double> fields = distinctFields(testGrid());
    CheckpointIO::writeData<double>(folders.inside("start.cfdc").string(), testGrid(), fields);
    writeInitialFieldsFile(folders.inside("start.txt"), fields,
                           {Field::TemperatureDeviation, Field::VelocityX, Field::VelocityY, Field::VelocityZ, Field::Pressure});

    const FinishedRun resumed = runOf(folders, "resumed", {"double", kOriginalsConstants, std::nullopt, folders.inside("start.cfdc").string()});
    const FinishedRun fromFile = runOf(folders, "from_file", {"double", kOriginalsConstants, folders.inside("start.txt").string(), std::nullopt});
    expectTheSameRun<double>(resumed, fromFile, 1e-10);
}

/**
 * A file that sets one field leaves the other four to their constants, each its own. Each field is tried alone, with constants that
 * are five different numbers, against a checkpoint that holds that field from the file and the constants elsewhere: so a field that
 * lands in another's cells, a constant that goes to another field, or a field that is not set at all each ends in another state.
 */
TEST(InitialFieldsRunTest, AFileThatSetsOneFieldLeavesTheOthersToTheirOwnConstants) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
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
        const FinishedRun started = runOf(folders, label + "_from_file", {"double", kOwnConstants, folders.inside(label + ".txt").string(), std::nullopt});
        expectTheSameRun<double>(resumed, started, 1e-10);
    }
}

/// A file that holds the constants everywhere is the same start as no file.
TEST(InitialFieldsRunTest, AFileThatHoldsTheConstantsEverywhereStartsTheRunAsTheConstantsDo) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    writeInitialFieldsFile(folders.inside("constants.txt"), constantFields(testGrid(), kOwnConstants),
                           {Field::Pressure, Field::VelocityZ, Field::VelocityY, Field::VelocityX, Field::TemperatureDeviation});
    const FinishedRun constants = runOf(folders, "constants", {"double", kOwnConstants, std::nullopt, std::nullopt});
    const FinishedRun fromFile = runOf(folders, "from_file", {"double", kOwnConstants, folders.inside("constants.txt").string(), std::nullopt});
    expectTheSameRun<double>(constants, fromFile, 1e-10);
}

/**
 * The same comparison in single precision: the run reads the numbers of the file into 32 bits, and the checkpoint, written in 64 bits,
 * is converted to 32 when the run reads it, which is the same rounding. Both end in a 32-bit checkpoint.
 */
TEST(InitialFieldsRunTest, ASinglePrecisionRunStartsFromAFileAsItDoesFromACheckpoint) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const CheckpointData<double> fields = distinctFields(testGrid());
    CheckpointIO::writeData<double>(folders.inside("start.cfdc").string(), testGrid(), fields);
    writeInitialFieldsFile(folders.inside("start.txt"), fields,
                           {Field::TemperatureDeviation, Field::VelocityX, Field::VelocityY, Field::VelocityZ, Field::Pressure});

    const FinishedRun resumed = runOf(folders, "resumed", {"single", kOriginalsConstants, std::nullopt, folders.inside("start.cfdc").string()});
    const FinishedRun fromFile = runOf(folders, "from_file", {"single", kOriginalsConstants, folders.inside("start.txt").string(), std::nullopt});
    EXPECT_EQ(CheckpointIO::inspect(fromFile.checkpoint().string()).bytesPerNumber, 4);
    expectTheSameRun<float>(resumed, fromFile, 1e-5);
}

/// A run that starts from a file differs from one that starts from the constants, so the file's numbers are in use and the tests above are not satisfied by a file that is ignored.
TEST(InitialFieldsRunTest, ARunThatStartsFromAFileIsNotTheRunThatStartsFromTheConstants) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    writeInitialFieldsFile(folders.inside("start.txt"), distinctFields(testGrid()), {Field::TemperatureDeviation, Field::VelocityX});
    const FinishedRun constants = runOf(folders, "constants", {"double", kOriginalsConstants, std::nullopt, std::nullopt});
    const FinishedRun fromFile = runOf(folders, "from_file", {"double", kOriginalsConstants, folders.inside("start.txt").string(), std::nullopt});
    const auto [nusseltConstants, energyConstants] = initialLineOf(constants);
    const auto [nusseltFile, energyFile] = initialLineOf(fromFile);
    EXPECT_FALSE(agree(nusseltConstants, nusseltFile, 1e-10)) << "the temperature of the file is not the constant, so the first Nusselt number differs";
    EXPECT_FALSE(agree(energyConstants, energyFile, 1e-10)) << "and so is the x velocity, so the first kinetic energy differs";
}

/// Conv.out, which is what a person looks at afterwards, says which fields came from the file and what the others started from.
TEST(InitialFieldsRunTest, TheLogSaysWhichFieldsCameFromTheFileAndWhatTheOthersStartedFrom) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const std::string path = folders.inside("start.txt").string();
    writeInitialFieldsFile(folders.inside("start.txt"), distinctFields(testGrid()), {Field::VelocityY, Field::TemperatureDeviation});
    const FinishedRun partial = runOf(folders, "partial", {"double", kOwnConstants, path, std::nullopt});
    EXPECT_TRUE(contains(partial.convOut, "Initial values are read from " + path + ", which sets: temperature_deviation, y_velocity.")) << partial.convOut;
    EXPECT_TRUE(contains(partial.convOut, "The fields it does not set start from their constants in the initial_conditions section: x_velocity = 3e-05, z_velocity = 4e-05, pressure = 5e-05."))
        << partial.convOut;

    writeInitialFieldsFile(folders.inside("start.txt"), distinctFields(testGrid()),
                           {Field::TemperatureDeviation, Field::VelocityX, Field::VelocityY, Field::VelocityZ, Field::Pressure});
    const FinishedRun everything = runOf(folders, "everything", {"double", kOwnConstants, path, std::nullopt});
    EXPECT_TRUE(contains(everything.convOut, "which sets: temperature_deviation, x_velocity, y_velocity, z_velocity, pressure.")) << everything.convOut;
    EXPECT_FALSE(contains(everything.convOut, "The fields it does not set")) << "every field came from the file";

    const FinishedRun constants = runOf(folders, "constants", {"double", kOwnConstants, std::nullopt, std::nullopt});
    EXPECT_FALSE(contains(constants.convOut, "Initial values are read from")) << "a run that starts from the constants says nothing of a file";
}

/**
 * The configuration checks the file when it is loaded, but a file can change between then and the start of the run. The run reads it
 * again and refuses a file that is wrong, naming it, before it steps.
 */
TEST(InitialFieldsRunTest, AFileThatHasBecomeWrongBeforeTheRunReadsItStopsTheRun) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const std::string path = folders.inside("start.txt").string();
    writeInitialFieldsFile(folders.inside("start.txt"), distinctFields(testGrid()), {Field::Pressure});
    const SimulationConfig config = SimulationConfig::loadFromText(configText(folders.inside("run").string(), {"double", kOwnConstants, path, std::nullopt}), "the test");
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
