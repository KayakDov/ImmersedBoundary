/**
 * @file test_field_snapshots_during_run.cu
 * @brief GoogleTest verification of output.write_tecplot_field_snapshots_every_this_many_time_steps: that a run writes the six Tecplot
 * files into a folder of its own after every step whose number is a multiple of the setting and after no other, that a snapshot is the
 * flow as it is after its step, that a run which resumes continues the numbering instead of writing over the run before it, that
 * writing snapshots leaves the run itself as it was, and that the cost the documentation gives for a snapshot is the cost of one.
 *
 * The setting's default and its refusal of a negative number need no GPU. The runs need a CUDA device and skip themselves without one.
 *
 * Every run starts from fields that a few steps visibly change. The program's own start is a disturbance of one part in a million,
 * which six steps hardly move in the six digits that a Tecplot file carries, and a test of which step a snapshot is of could not tell
 * one step's file from the next's. Here the fields start at a few hundredths, against walls that hold the velocity at zero and the
 * temperature at its boundary values, so that the flow near the walls changes by whole percents from one step to the next.
 *
 * What a snapshot holds is judged in three ways. The last snapshot of a run and the files that the run writes at its end by another
 * setting come from the same fields, so they are the same bytes. A snapshot after step k and the end-of-run files of a run that has
 * only k steps are two runs' views of one flow, so they agree to the six digits the files carry. And each file's first line, zone
 * line and size are set against the mesh, which is generated apart from the writer. That the right field is in the right file is
 * not shown by the first two, because the six files come through one routine for the snapshots and for the end of the run; it is
 * shown for the end of the run by test_golden_value, which compares those files with the original's.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "CfdSimulation.h"
#include "SimulationConfig.h"
#include "setup/CheckpointIO.h"
#include "setup/Mesh.h"

namespace {

constexpr std::array<int, 3> kIntervals = {4, 5, 6}; ///< Intervals along x, y and z of the tests' grid, all different so that a zone line says which axis is which.

constexpr double kBytesPerPoint = 54.0; ///< What each grid point of a snapshot file costs, as the documentation says: three positions and the value, each in the format 12.5E, on two lines.

constexpr double kSixSteps = 5.5e-4;  ///< numerics.delta_t of a run of six steps: at the default step of 1e-4 the sixth is the first whose clock is not below it.
constexpr double kFourSteps = 3.5e-4; ///< numerics.delta_t of a run of four steps.
constexpr double kTwoSteps = 1.5e-4;  ///< numerics.delta_t of a run of two steps.

constexpr double kSameFlow = 1e-4; ///< How closely two files of one flow must agree, as a fraction of the largest value in them: the files carry six digits, so rounding alone is a twentieth of this, and room is left for a GPU whose sums are not reproduced to the last digit.
constexpr double kSameRun = 1e-10; ///< How closely two runs that go through the same arithmetic must agree.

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

/// @brief A folder in the temporary directory that is emptied and removed when the object goes.
class TemporaryFolder {
public:
    TemporaryFolder() : path_(std::filesystem::temp_directory_path() / ("cfd_field_snapshots_test_" + std::to_string(::getpid()))) {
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

/// @brief What a test asks of a run.
struct RunSettings {
    std::string precision;                    ///< `single` or `double`.
    std::array<int, 3> intervals;             ///< The grid.
    std::optional<int> snapshotEvery;         ///< The setting under test; none leaves it out of the file.
    bool endOfRunSnapshots;                   ///< output.write_tecplot_field_snapshots_at_end_of_run.
    double simulatedTime;                     ///< numerics.delta_t, the time the run adds to its clock.
    std::optional<std::string> restartFile;   ///< The restart file to resume from, or none for a fresh start.
    bool resetClock;                          ///< restart.reset_clock_to_zero_after_reading, which counts only with a restart file.
};

/// @return The settings of a run in double precision from rest on the tests' grid.
RunSettings fromRest(std::optional<int> snapshotEvery, bool endOfRunSnapshots, double simulatedTime) {
    return {"double", kIntervals, snapshotEvery, endOfRunSnapshots, simulatedTime, std::nullopt, false};
}

/// @return The settings of a run in double precision that resumes from `restartFile` on the tests' grid.
RunSettings resumedFrom(const std::string& restartFile, bool resetClock, std::optional<int> snapshotEvery, double simulatedTime) {
    RunSettings settings = fromRest(snapshotEvery, false, simulatedTime);
    settings.restartFile = restartFile;
    settings.resetClock = resetClock;
    return settings;
}

/// @return A number as text with the 17 significant digits that give the same double back.
std::string exactText(double value) {
    char text[40];
    std::snprintf(text, sizeof text, "%.17g", value);
    return text;
}

/// @return The text of a configuration file for the run `settings` asks for.
std::string configText(const RunSettings& settings) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    std::string output = std::string(R"("output": { "write_tecplot_field_snapshots_at_end_of_run": )") + (settings.endOfRunSnapshots ? "true" : "false");
    if (settings.snapshotEvery) output += R"(, "write_tecplot_field_snapshots_every_this_many_time_steps": )" + std::to_string(*settings.snapshotEvery);
    output += " }";
    std::string restart;
    if (settings.restartFile)
        restart = R"(, "restart": { "resume_from_this_restart_file": ")" + *settings.restartFile + R"(", "reset_clock_to_zero_after_reading": )" +
                  (settings.resetClock ? "true" : "false") + " }";
    return R"({
  "grid": { "grid_length_x": )" + std::to_string(settings.intervals[0]) + R"(, "grid_length_y": )" + std::to_string(settings.intervals[1]) +
           R"(, "grid_length_z": )" + std::to_string(settings.intervals[2]) + R"( },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
  "mesh": { "tanh_clustering_strength_for_all_axes": 2.0 },
  "numerics": { "delta_t": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + settings.precision + R"(" },
  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03,
                          "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 },
  )" + output + restart + R"(,
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity_x": )" + onDevice0 + R"(, "velocity_y": )" + onDevice0 + R"(, "velocity_z": )" + onDevice0 +
           R"(, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
})";
}

/**
 * @param folder Where the run of this configuration would write its files. A file cannot say where, so the test says it here.
 * @param settings What the run is asked to do.
 * @return The configuration that `settings` describes, loaded the way main loads a file, with its output folder set.
 */
SimulationConfig configOf(const std::string& folder, const RunSettings& settings) {
    SimulationConfig config = SimulationConfig::loadFromText(configText(settings), "the test");
    config.outputDirectory = folder;
    return config;
}

/// @brief What a finished run printed and left.
struct FinishedRun {
    std::string terminal;         ///< Everything the run printed to the terminal.
    std::filesystem::path folder; ///< The folder the run's files are in.
    std::string convOut;          ///< The text of Conv.out.

    /// @return The checkpoint the run wrote.
    std::filesystem::path checkpoint() const { return folder / "checkpoint.cfdc"; }
};

/**
 * @param folders Where the test's runs may leave their files.
 * @param name The name of this run's own folder; two runs given one name share their folder.
 * @param settings What the run is asked to do.
 * @return What the run, started the way main starts it, printed and left.
 * @throws whatever the run throws, after the terminal's text has been taken back from the capture.
 */
FinishedRun runOf(const TemporaryFolder& folders, const std::string& name, const RunSettings& settings) {
    const SimulationConfig config = configOf(folders.inside(name).string(), settings);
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

/// @return The names, in order, of the folders called snapshot_step_... that `run` left in its folder.
std::vector<std::string> snapshotFoldersOf(const FinishedRun& run) {
    std::set<std::string> names;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(run.folder))
        if (entry.is_directory() && entry.path().filename().string().rfind("snapshot_step_", 0) == 0) names.insert(entry.path().filename().string());
    return std::vector<std::string>(names.begin(), names.end());
}

/// @return The names, in order, of everything inside `folder`.
std::vector<std::string> namesIn(const std::filesystem::path& folder) {
    std::set<std::string> names;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(folder)) names.insert(entry.path().filename().string());
    return std::vector<std::string>(names.begin(), names.end());
}

/// @brief One of the six files of a snapshot, and the label that its first line gives the field.
struct SnapshotFile {
    std::string name;
    std::string label;
};

/// The six files of a snapshot, with the labels the original's Tecplot files give them.
const std::vector<SnapshotFile> kSixFiles = {{"Tmpr.dat", "Tmpr"}, {"Vx.dat", "Vx"}, {"Vy.dat", "Vy"},
                                             {"Vz.dat", "Vz"},     {"Pres.dat", "Prs"}, {"Potential.dat", "Potential"}};

/// @return The names of the six files, sorted as a listing of a folder is.
std::vector<std::string> sortedNamesOfTheSixFiles() {
    std::set<std::string> names;
    for (const SnapshotFile& file : kSixFiles) names.insert(file.name);
    return std::vector<std::string>(names.begin(), names.end());
}

/// @return The first line of a Tecplot file of the field `label`, in which the label is padded to ten characters.
std::string firstLineFor(const std::string& label) {
    return " VARIABLES = \"X\",\"Y\",\"Z\",\"" + label + std::string(10 - label.size(), ' ') + "\"";
}

/// @brief A Tecplot point file as the program writes it: two header lines, then for every grid point its position and the value.
struct TecplotFile {
    std::string variables;                     ///< The first line.
    std::string zone;                          ///< The second line.
    std::vector<std::array<double, 4>> points; ///< x, y, z and the value of every point, in the order of the file.
    std::uintmax_t bytes;                      ///< The size of the file.
};

/// @return The Tecplot file at `path`, read.
TecplotFile tecplotFileAt(const std::filesystem::path& path) {
    TecplotFile file;
    file.bytes = std::filesystem::file_size(path);
    std::ifstream in(path);
    std::getline(in, file.variables);
    std::getline(in, file.zone);
    std::array<double, 4> point;
    while (in >> point[0] >> point[1] >> point[2] >> point[3]) file.points.push_back(point);
    return file;
}

/// @return The largest magnitude among the values, and not the positions, of `file`.
double largestValue(const TecplotFile& file) {
    double largest = 0.0;
    for (const std::array<double, 4>& point : file.points) largest = std::max(largest, std::fabs(point[3]));
    return largest;
}

/**
 * @param a One file.
 * @param b Another.
 * @param tolerance How far a value may be from the other file's, as a fraction of the largest value in either file. The measure is
 * the field's own largest number and not each value's, so that a value which is nearly zero is not held to a standard that rounding
 * cannot meet.
 * @return Whether the two files hold one field: the same header lines, the same positions and values that agree to `tolerance`.
 */
bool sameField(const TecplotFile& a, const TecplotFile& b, double tolerance) {
    if (a.variables != b.variables || a.zone != b.zone || a.points.size() != b.points.size()) return false;
    const double scale = std::max(largestValue(a), largestValue(b));
    for (size_t i = 0; i < a.points.size(); ++i) {
        for (size_t axis = 0; axis < 3; ++axis)
            if (a.points[i][axis] != b.points[i][axis]) return false;
        if (std::fabs(a.points[i][3] - b.points[i][3]) > tolerance * scale) return false;
    }
    return true;
}

/// @brief A snapshot file and the number of its points along x, y and z.
struct PointsOfFile {
    std::string name;
    std::array<size_t, 3> points;
};

/**
 * @param mesh The mesh of a run, generated apart from the file writer.
 * @return For each of the six files, how many points it has along each axis: a cell-centred field has the cell centres with both
 * walls, a velocity component has the cell corners along its own axis and the centres with walls along the others, the electric
 * potential, which StaggeredGrid::potential() places on the corners along x and z, has the corners along those and the centres with
 * walls along y, and the pressure has its cells only.
 */
std::vector<PointsOfFile> pointsOfTheSixFiles(const Mesh<double>& mesh) {
    const auto centres = [&](size_t axis) { return mesh.centres()[axis].size(); };
    const auto nodes = [&](size_t axis) { return mesh.nodes()[axis].size(); };
    return {{"Tmpr.dat", {centres(0), centres(1), centres(2)}},
            {"Vx.dat", {nodes(0), centres(1), centres(2)}},
            {"Vy.dat", {centres(0), nodes(1), centres(2)}},
            {"Vz.dat", {centres(0), centres(1), nodes(2)}},
            {"Pres.dat", {centres(0) - 2, centres(1) - 2, centres(2) - 2}},
            {"Potential.dat", {nodes(0), centres(1), nodes(2)}}};
}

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

/// @return The grid of the tests' runs.
StaggeredGrid testGrid() { return StaggeredGrid(XYZ<int>(kIntervals[0], kIntervals[1], kIntervals[2])); }

/// @return Every array of the checkpoint, with the label it is read under, and then the clock.
std::vector<std::pair<std::string, std::vector<double>>> arraysOfCheckpoint(const std::filesystem::path& path) {
    CheckpointData<double> data = CheckpointIO::readData<double>(path.string(), testGrid());
    std::vector<std::pair<std::string, std::vector<double>>> arrays;
    data.forEachArray([&](const char* label, const HostField<double>& array) { arrays.emplace_back(label, std::vector<double>(array.cells.begin(), array.cells.end())); });
    arrays.emplace_back("clock", std::vector<double>{(double)data.elapsedTime});
    return arrays;
}

/// @return Whether two numbers agree to `tolerance` of the larger magnitude; two zeros agree.
bool agree(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance * std::max(std::fabs(a), std::fabs(b)); }

/**
 * @param a One array.
 * @param b Another array of the same length.
 * @param tolerance How far a cell may be from the other array's cell, as a fraction of the largest magnitude in either array.
 * @return How many cells differ by more than that.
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
 * @brief Expects two runs of six steps to have gone through the same states: the same rows of Serie.dat and the same checkpoint at
 * the end.
 * @param a One run.
 * @param b The other run.
 * @param tolerance How closely the numbers must agree.
 */
void expectTheSameRun(const FinishedRun& a, const FinishedRun& b, double tolerance) {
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
    const auto arraysA = arraysOfCheckpoint(a.checkpoint());
    const auto arraysB = arraysOfCheckpoint(b.checkpoint());
    ASSERT_EQ(arraysA.size(), arraysB.size());
    for (size_t array = 0; array < arraysA.size(); ++array) {
        ASSERT_EQ(arraysA[array].second.size(), arraysB[array].second.size()) << arraysA[array].first;
        const size_t differing = cellsThatDiffer(arraysA[array].second, arraysB[array].second, tolerance);
        EXPECT_EQ(differing, 0u) << differing << " cells of " << arraysA[array].first << " differ at the end of the run";
    }
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// The setting
// ------------------------------------------------------------------------------------------------------------------

/// A run does not write snapshots unless it is asked to: the setting is optional, and 0, its default, asks for none.
TEST(FieldSnapshotsSettingTest, ItIsZeroWhenTheFileLeavesItOutAndTheNumberTheFileGivesOtherwise) {
    const TemporaryFolder folders;
    const std::string folder = folders.inside("run").string();
    EXPECT_EQ(configOf(folder, fromRest(std::nullopt, false, kSixSteps)).snapshotEvery, 0) << "the setting is optional and its default is 0";
    EXPECT_EQ(configOf(folder, fromRest(0, false, kSixSteps)).snapshotEvery, 0);
    EXPECT_EQ(configOf(folder, fromRest(250, false, kSixSteps)).snapshotEvery, 250);
}

/// A negative number of steps makes no sense and is refused by naming the setting and the smallest number it takes.
TEST(FieldSnapshotsSettingTest, ANegativeNumberIsRefusedBySayingWhatTheSettingTakes) {
    const TemporaryFolder folders;
    try {
        configOf(folders.inside("run").string(), fromRest(-1, false, kSixSteps));
        FAIL() << "a negative number of steps was accepted";
    } catch (const std::exception& refusal) {
        EXPECT_TRUE(contains(refusal.what(), "output.write_tecplot_field_snapshots_every_this_many_time_steps")) << refusal.what();
        EXPECT_TRUE(contains(refusal.what(), "at least 0")) << refusal.what();
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Which steps write, and what is written
// ------------------------------------------------------------------------------------------------------------------

/**
 * Six steps with 2 here give snapshots after steps 2, 4 and 6, each in a folder of its own that holds the six files and nothing
 * else. The files that the run writes at its end by another setting are not touched: with that setting off they are the empty
 * files that the original leaves.
 */
TEST(FieldSnapshotsRunTest, EveryStepThatIsAMultipleOfTheSettingMakesAFolderOfTheSixFilesAndNothingElse) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "run", fromRest(2, false, kSixSteps));
    EXPECT_EQ(snapshotFoldersOf(run), (std::vector<std::string>{"snapshot_step_00000002", "snapshot_step_00000004", "snapshot_step_00000006"})) << run.terminal;
    for (const std::string& folder : snapshotFoldersOf(run)) {
        EXPECT_EQ(namesIn(run.folder / folder), sortedNamesOfTheSixFiles()) << folder;
        for (const std::string& file : sortedNamesOfTheSixFiles())
            EXPECT_GT(std::filesystem::file_size(run.folder / folder / file), 0u) << folder << "/" << file;
    }
    for (const std::string& file : sortedNamesOfTheSixFiles())
        EXPECT_EQ(std::filesystem::file_size(run.folder / file), 0u) << file << " beside the folders is the empty file the original leaves when the end-of-run setting is off";
}

/// Zero, and a file that leaves the setting out, make no folder: a run is then what it was before the setting existed.
TEST(FieldSnapshotsRunTest, NoFolderIsMadeWhenTheSettingIsZeroOrLeftOut) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun zero = runOf(folders, "zero", fromRest(0, true, kSixSteps));
    const FinishedRun leftOut = runOf(folders, "left_out", fromRest(std::nullopt, true, kSixSteps));
    for (const FinishedRun* run : {&zero, &leftOut}) {
        EXPECT_TRUE(snapshotFoldersOf(*run).empty());
        EXPECT_FALSE(contains(run->convOut, "Snapshot of the six fields")) << run->convOut;
        EXPECT_GT(std::filesystem::file_size(run->folder / "Tmpr.dat"), 0u) << "the end-of-run files are written as before";
    }
}

/**
 * Only a step whose number is a multiple writes. With 4 the run of six steps writes after step 4 and not after step 6, which is
 * its last and is not a multiple; with 7 it writes nothing, since it ends before the first multiple; with 1 it writes after every
 * step.
 */
TEST(FieldSnapshotsRunTest, OnlyAStepThatIsAMultipleWritesAndTheEndOfARunMakesNoFolderOfItsOwn) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    EXPECT_EQ(snapshotFoldersOf(runOf(folders, "every_fourth", fromRest(4, false, kSixSteps))), (std::vector<std::string>{"snapshot_step_00000004"}));
    EXPECT_TRUE(snapshotFoldersOf(runOf(folders, "every_seventh", fromRest(7, false, kSixSteps))).empty());
    EXPECT_EQ(snapshotFoldersOf(runOf(folders, "every_step", fromRest(1, false, kSixSteps))),
              (std::vector<std::string>{"snapshot_step_00000001", "snapshot_step_00000002", "snapshot_step_00000003", "snapshot_step_00000004",
                                        "snapshot_step_00000005", "snapshot_step_00000006"}));
}

/**
 * Each file says in its first line which field it holds, and the last snapshot of a run, whose last step is one of the snapshots,
 * is the files that the run writes at its end, byte for byte.
 */
TEST(FieldSnapshotsRunTest, EachFileNamesItsFieldAndTheLastSnapshotIsTheEndOfRunFile) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "run", fromRest(2, true, kSixSteps));
    for (const SnapshotFile& file : kSixFiles) {
        SCOPED_TRACE(file.name);
        ASSERT_GT(std::filesystem::file_size(run.folder / file.name), 0u) << "the end-of-run setting is on";
        EXPECT_EQ(textOf(run.folder / "snapshot_step_00000006" / file.name), textOf(run.folder / file.name));
        for (const char* folder : {"snapshot_step_00000002", "snapshot_step_00000004", "snapshot_step_00000006"})
            EXPECT_EQ(tecplotFileAt(run.folder / folder / file.name).variables, firstLineFor(file.label)) << folder;
    }
}

/**
 * A snapshot is the flow after its step. The run that has only that many steps ends there, and the files it writes at its end by
 * the other setting are of the same flow, so they must agree with the snapshot to the digits the files carry. A snapshot written
 * before its step, or after the one following, is of a different flow and does not.
 */
TEST(FieldSnapshotsRunTest, ASnapshotIsTheFlowAfterItsStepAsARunOfThatManyStepsLeavesIt) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun snapshots = runOf(folders, "snapshots", fromRest(2, false, kSixSteps));
    const FinishedRun twoSteps = runOf(folders, "two_steps", fromRest(std::nullopt, true, kTwoSteps));
    const FinishedRun fourSteps = runOf(folders, "four_steps", fromRest(std::nullopt, true, kFourSteps));
    for (const SnapshotFile& file : kSixFiles) {
        SCOPED_TRACE(file.name);
        EXPECT_TRUE(sameField(tecplotFileAt(snapshots.folder / "snapshot_step_00000002" / file.name), tecplotFileAt(twoSteps.folder / file.name), kSameFlow))
            << "the snapshot after step 2 and the files of a run of two steps";
        EXPECT_TRUE(sameField(tecplotFileAt(snapshots.folder / "snapshot_step_00000004" / file.name), tecplotFileAt(fourSteps.folder / file.name), kSameFlow))
            << "the snapshot after step 4 and the files of a run of four steps";
    }
}

/**
 * The flow is changing from step to step, so the snapshots of different steps are not the same flow. The velocity files are the
 * judge: the temperature file carries the conduction profile, which is of order one and does not change, with only a deviation of a
 * few hundredths on it, so its values change by far less than the velocity's do between steps and are left out.
 */
TEST(FieldSnapshotsRunTest, TheSnapshotsOfDifferentStepsHoldDifferentFlows) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "run", fromRest(2, false, kSixSteps));
    for (const std::string& file : {std::string("Vx.dat"), std::string("Vy.dat"), std::string("Vz.dat")}) {
        SCOPED_TRACE(file);
        const TecplotFile second = tecplotFileAt(run.folder / "snapshot_step_00000002" / file);
        const TecplotFile fourth = tecplotFileAt(run.folder / "snapshot_step_00000004" / file);
        const TecplotFile sixth = tecplotFileAt(run.folder / "snapshot_step_00000006" / file);
        EXPECT_FALSE(sameField(second, fourth, kSameFlow));
        EXPECT_FALSE(sameField(fourth, sixth, kSameFlow));
        EXPECT_FALSE(sameField(second, sixth, kSameFlow));
    }
}

/**
 * What the documentation says a snapshot costs. Each file is two header lines and then 54 bytes for every grid point, and the number of
 * points along each axis is what the mesh has: the zone line must say it. The mesh is generated here apart from the writer, and a
 * grid of 100 x 100 x 100 is costed from its mesh, to set the documentation's figure of about 350 MB against it.
 */
TEST(FieldSnapshotsRunTest, EachFileHoldsFiftyFourBytesForEveryGridPointOfItsFieldAsTheDocumentationSays) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const RunSettings settings = fromRest(6, false, kSixSteps);
    const FinishedRun run = runOf(folders, "run", settings);
    const Mesh<double> mesh = Mesh<double>::generate(configOf(run.folder.string(), settings));
    for (const PointsOfFile& expected : pointsOfTheSixFiles(mesh)) {
        SCOPED_TRACE(expected.name);
        const TecplotFile written = tecplotFileAt(run.folder / "snapshot_step_00000006" / expected.name);
        char zone[64];
        std::snprintf(zone, sizeof zone, "ZONE F=POINT, I=%4d, J=%4d, K=%4d", (int)expected.points[0], (int)expected.points[1], (int)expected.points[2]);
        EXPECT_EQ(written.zone, zone);
        EXPECT_EQ(written.points.size(), expected.points[0] * expected.points[1] * expected.points[2]);
        EXPECT_EQ((double)written.bytes, (double)(written.variables.size() + written.zone.size() + 2) + kBytesPerPoint * (double)written.points.size());
    }

    RunSettings hundred = settings;
    hundred.intervals = {100, 100, 100};
    double points = 0.0;
    for (const PointsOfFile& file : pointsOfTheSixFiles(Mesh<double>::generate(configOf(run.folder.string(), hundred))))
        points += (double)file.points[0] * (double)file.points[1] * (double)file.points[2];
    EXPECT_NEAR(points * kBytesPerPoint / 1e6, 350.0, 7.0) << "the documentation says about 350 MB for a snapshot of a 100 x 100 x 100 grid";
}

// ------------------------------------------------------------------------------------------------------------------
// Resuming, folders that exist, failures
// ------------------------------------------------------------------------------------------------------------------

/**
 * A run that resumes continues the numbering of the steps. With 4 here, the first run of six steps writes after step 4. The run
 * that resumes from its checkpoint, into the same folder, takes steps 7 to 12 and writes after steps 8 and 12; counting its own
 * steps from 1 it would write after its fourth, which is step 10, and would have no step 12. The first run's folder is as it was.
 */
TEST(FieldSnapshotsRunTest, ARunThatResumesContinuesTheNumberingAndLeavesTheSnapshotsOfTheRunBeforeIt) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun first = runOf(folders, "series", fromRest(4, false, kSixSteps));
    ASSERT_EQ(snapshotFoldersOf(first), (std::vector<std::string>{"snapshot_step_00000004"}));
    const std::string earlier = textOf(first.folder / "snapshot_step_00000004" / "Tmpr.dat");
    std::filesystem::copy_file(first.checkpoint(), folders.inside("resume_from.cfdc"));

    const FinishedRun second = runOf(folders, "series", resumedFrom(folders.inside("resume_from.cfdc").string(), false, 4, kSixSteps));
    EXPECT_EQ(snapshotFoldersOf(second), (std::vector<std::string>{"snapshot_step_00000004", "snapshot_step_00000008", "snapshot_step_00000012"})) << second.terminal;
    EXPECT_EQ(textOf(second.folder / "snapshot_step_00000004" / "Tmpr.dat"), earlier) << "the folder of the run before is as it was";
    EXPECT_TRUE(contains(second.convOut, "after step 8, Time=0.0008, written to snapshot_step_00000008/")) << second.convOut;
    EXPECT_TRUE(contains(second.convOut, "after step 12, Time=0.0012, written to snapshot_step_00000012/")) << second.convOut;
    EXPECT_FALSE(contains(second.convOut, "after step 4,")) << "the run did not take step 4";
}

/**
 * The count of a resumed run comes from the clock of its checkpoint, which is the time step added again and again and is not exactly
 * a whole number of steps: after 24 steps of 1e-4 it is a little under 0.0024, and the clock divided by the step is
 * 23.999999999999996. The count must round to 24 and not cut off to 23, or the run would number the step after the checkpoint 24
 * and write over the first run's folder of that number, and its snapshot after 8 more steps would be called 32 a step late.
 */
TEST(FieldSnapshotsRunTest, ARunThatResumesWhereTheClockIsJustBelowAWholeNumberOfStepsStillCountsFromThatNumber) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun first = runOf(folders, "series", fromRest(8, false, 2.35e-3));
    ASSERT_EQ(snapshotFoldersOf(first), (std::vector<std::string>{"snapshot_step_00000008", "snapshot_step_00000016", "snapshot_step_00000024"})) << first.terminal;
    const std::string earlier = textOf(first.folder / "snapshot_step_00000024" / "Vx.dat");
    std::filesystem::copy_file(first.checkpoint(), folders.inside("resume_from.cfdc"));

    const FinishedRun second = runOf(folders, "series", resumedFrom(folders.inside("resume_from.cfdc").string(), false, 8, 9.5e-4));
    EXPECT_EQ(snapshotFoldersOf(second),
              (std::vector<std::string>{"snapshot_step_00000008", "snapshot_step_00000016", "snapshot_step_00000024", "snapshot_step_00000032"})) << second.terminal;
    EXPECT_EQ(textOf(second.folder / "snapshot_step_00000024" / "Vx.dat"), earlier) << "step 24 was taken by the run before";
    EXPECT_FALSE(contains(second.convOut, "after step 24,")) << second.convOut;
    EXPECT_TRUE(contains(second.convOut, "after step 32, Time=0.0032, written to snapshot_step_00000032/")) << second.convOut;
}

/**
 * A run that starts its clock again at zero numbers its steps from 1. Handed the folder of the run that it resumes, which the program
 * never does because it gives every run a folder of its own, it resumes the flow of the first run with
 * restart.reset_clock_to_zero_after_reading, and its step 4 writes into the folder of the first run's step 4, which now holds a flow
 * that is six steps further on.
 */
TEST(FieldSnapshotsRunTest, ARunThatStartsItsClockAgainWritesOverTheSnapshotsWithTheSameNumbers) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun first = runOf(folders, "series", fromRest(4, false, kSixSteps));
    const TecplotFile earlier = tecplotFileAt(first.folder / "snapshot_step_00000004" / "Vx.dat");
    std::filesystem::copy_file(first.checkpoint(), folders.inside("resume_from.cfdc"));

    const FinishedRun second = runOf(folders, "series", resumedFrom(folders.inside("resume_from.cfdc").string(), true, 4, kSixSteps));
    EXPECT_EQ(snapshotFoldersOf(second), (std::vector<std::string>{"snapshot_step_00000004"})) << second.terminal;
    EXPECT_FALSE(sameField(tecplotFileAt(second.folder / "snapshot_step_00000004" / "Vx.dat"), earlier, kSameFlow)) << "the folder holds the later flow now";
    EXPECT_TRUE(contains(second.convOut, "after step 4, Time=0.0004, written to snapshot_step_00000004/")) << second.convOut;
}

/// A folder that is there already is written into again: its six files are replaced and anything else in it is left alone.
TEST(FieldSnapshotsRunTest, AFolderThatExistsIsWrittenIntoAgainAndOnlyItsSixFilesAreReplaced) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const std::filesystem::path old = folders.inside("run") / "snapshot_step_00000002";
    std::filesystem::create_directories(old);
    std::ofstream(old / "Tmpr.dat") << "an earlier run's file";
    std::ofstream(old / "notes.txt") << "kept";
    const FinishedRun run = runOf(folders, "run", fromRest(2, false, kSixSteps));
    EXPECT_EQ(tecplotFileAt(run.folder / "snapshot_step_00000002" / "Tmpr.dat").variables, firstLineFor("Tmpr")) << "replaced";
    EXPECT_EQ(textOf(run.folder / "snapshot_step_00000002" / "notes.txt"), "kept");
}

/// A file where a folder should go stops the run, and the message names it, so that the person can find what is in the way.
TEST(FieldSnapshotsRunTest, AFileInTheWayOfAFolderStopsTheRunWithAMessageThatNamesIt) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    std::filesystem::create_directories(folders.inside("run"));
    std::ofstream(folders.inside("run") / "snapshot_step_00000002") << "a file where the folder should be";
    try {
        runOf(folders, "run", fromRest(2, false, kSixSteps));
        FAIL() << "the run went on past a snapshot that it could not write";
    } catch (const std::runtime_error& refusal) {
        EXPECT_TRUE(contains(refusal.what(), "snapshot_step_00000002")) << refusal.what();
    }
}

/**
 * A snapshot that cannot be written completely stops the run, and the message names the file, so that a disk that fills during a long
 * run does not leave files cut off short that pass for whole ones. The failure is made by putting /dev/full, which opens for writing
 * and refuses every byte, where one of the files goes, as a symbolic link.
 */
TEST(FieldSnapshotsRunTest, ASnapshotThatCannotBeWrittenCompletelyStopsTheRunWithAMessageThatNamesTheFile) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    if (!std::filesystem::exists("/dev/full")) GTEST_SKIP() << "needs /dev/full";
    const TemporaryFolder folders;
    const std::filesystem::path folder = folders.inside("run") / "snapshot_step_00000002";
    std::filesystem::create_directories(folder);
    std::filesystem::create_symlink("/dev/full", folder / "Vx.dat");
    try {
        runOf(folders, "run", fromRest(2, false, kSixSteps));
        FAIL() << "the run went on past a snapshot that could not be written";
    } catch (const std::runtime_error& failure) {
        EXPECT_TRUE(contains(failure.what(), "snapshot_step_00000002/Vx.dat")) << failure.what();
        EXPECT_TRUE(contains(failure.what(), "the disk may be full")) << failure.what();
    }
}

// ------------------------------------------------------------------------------------------------------------------
// The log, the run, the precision
// ------------------------------------------------------------------------------------------------------------------

/// The terminal and Conv.out say, for each snapshot, the step, the clock and the folder.
TEST(FieldSnapshotsRunTest, TheLogSaysWhichStepAndTimeEachSnapshotIsOfAndWhereItWent) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "run", fromRest(2, false, kSixSteps));
    for (const std::string& text : {run.convOut, run.terminal}) {
        EXPECT_TRUE(contains(text, "Snapshot of the six fields after step 2, Time=0.0002, written to snapshot_step_00000002/")) << text;
        EXPECT_TRUE(contains(text, "Snapshot of the six fields after step 4, Time=0.0004, written to snapshot_step_00000004/")) << text;
        EXPECT_TRUE(contains(text, "Snapshot of the six fields after step 6, Time=0.0006, written to snapshot_step_00000006/")) << text;
    }
}

/**
 * Writing snapshots takes the fields from the GPUs and does nothing to them, so a run that writes after every step goes through
 * the states of a run that writes none: the same rows of Serie.dat and the same checkpoint at the end.
 */
TEST(FieldSnapshotsRunTest, WritingSnapshotsLeavesTheRunAsItWas) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun without = runOf(folders, "without", fromRest(0, false, kSixSteps));
    const FinishedRun withSnapshots = runOf(folders, "with", fromRest(1, false, kSixSteps));
    ASSERT_EQ(snapshotFoldersOf(withSnapshots).size(), 6u);
    expectTheSameRun(without, withSnapshots, kSameRun);
}

/// A single precision run writes the same folders and the same six files, since the files are text.
TEST(FieldSnapshotsRunTest, ASinglePrecisionRunWritesTheSnapshotsToo) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    RunSettings settings = fromRest(3, true, kSixSteps);
    settings.precision = "single";
    const FinishedRun run = runOf(folders, "run", settings);
    EXPECT_EQ(snapshotFoldersOf(run), (std::vector<std::string>{"snapshot_step_00000003", "snapshot_step_00000006"})) << run.terminal;
    EXPECT_EQ(namesIn(run.folder / "snapshot_step_00000003"), sortedNamesOfTheSixFiles());
    for (const SnapshotFile& file : kSixFiles) {
        SCOPED_TRACE(file.name);
        EXPECT_EQ(textOf(run.folder / "snapshot_step_00000006" / file.name), textOf(run.folder / file.name));
        EXPECT_EQ(tecplotFileAt(run.folder / "snapshot_step_00000006" / file.name).variables, firstLineFor(file.label));
    }
}
