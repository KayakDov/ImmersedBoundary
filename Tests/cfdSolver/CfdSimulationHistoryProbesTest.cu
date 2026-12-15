/**
 * @file CfdSimulationHistoryProbesTest.cu
 * @brief GoogleTest verification of the settings history_probe_extra_positions.x, history_probe_extra_positions.y
 * and history_probe_extra_positions.z: that a run which is given extra probes writes a History file for each, with the
 * values of the probe's own cell, that the probe of History.dat and the rest of the run are left as they were, and that a file which
 * asks for something that cannot be done is refused with a message that says what to change.
 *
 * The rules of the settings, and what the file may not say, need no GPU. The runs need a CUDA device and skip themselves without one.
 *
 * Which cell a probe reads is set against a mesh whose cell centres can be written down by hand. The tests' runs use even grid lines
 * on a cavity of unit sides, with 4 by 5 by 6 intervals, so 5 by 6 by 7 cells, and the centre of cell i of n + 1 cells is (i - 1/2) / (n + 1).
 * The cell that each position falls in is worked out here from those numbers, and not from the program's own rule. What a probe reads
 * there is taken from the checkpoint that the run writes at its end, which holds the fields of the step that History.dat's last line
 * is of, and the checkpoint is read by the program's own reader, which another test checks against the file's layout.
 *
 * Every run starts from fields that a few steps visibly change, as in the snapshot tests: the program's own start is a disturbance of one
 * part in a million, and probes at different cells would then read values that cannot be told apart.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "CfdSimulation.h"
#include "SimulationConfig.h"
#include "SimulationConfigSchema.h"
#include "output/RunLog.h"
#include "setup/CheckpointIO.h"

namespace {

constexpr std::array<int, 3> kIntervals = {4, 5, 6}; ///< Intervals along x, y and z of the tests' grid, all different so that the three axes cannot be mixed up.

constexpr double kSixSteps = 5.5e-4; ///< numerics.total_time of a run of six steps: at the default step of 1e-4 the sixth is the first whose clock is not below it.
constexpr double kTwoSteps = 1.5e-4; ///< numerics.total_time of a run of two steps.

constexpr double kSameNumber = 1e-13; ///< How closely a number printed with 15 significant digits agrees with the number it was printed from.
constexpr double kSameRun = 1e-10;    ///< How closely two runs that go through the same arithmetic must agree.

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

/// @return Whether two numbers agree to `tolerance` of the larger magnitude; two zeros agree.
bool agree(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance * std::max(std::fabs(a), std::fabs(b)); }

/// @brief A folder in the temporary directory that is emptied and removed when the object goes.
class TemporaryFolder {
public:
    TemporaryFolder() : path_(std::filesystem::temp_directory_path() / ("cfd_history_probes_test_" + std::to_string(::getpid()))) {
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

/// @brief The three lists of extra probe positions, each as JSON text between its brackets.
struct ProbeLists {
    std::vector<double> x, y, z;
};

/// @brief What a test asks of a run or of a file.
struct RunSettings {
    std::string precision;      ///< `single` or `double`.
    double aspectRatio;         ///< physics.aspect_ratio.
    double widthRatio;          ///< physics.width_ratio.
    std::string historyProbe;   ///< Whole sections of the history probe settings, each beginning with a comma, or nothing to give none.
    std::string outputEntries;  ///< Further entries of the output section, each beginning with a comma, or nothing.
    double simulatedTime;       ///< numerics.total_time, the time the run adds to its clock.
    int gpuOfVelocityZ;         ///< The GPU that holds the z velocity; every other field is on GPU 0.
};

/// @return A number as text with the 17 significant digits that give the same double back.
std::string exactText(double value) {
    char text[40];
    std::snprintf(text, sizeof text, "%.17g", value);
    return text;
}

/// @return `values` as a JSON list.
std::string listText(const std::vector<double>& values) {
    std::string text = "[";
    for (size_t i = 0; i < values.size(); ++i) text += (i ? ", " : "") + exactText(values[i]);
    return text + "]";
}

/// @return The section history_probe_extra_positions that gives the three lists, beginning with a comma.
std::string extraProbes(const ProbeLists& lists) {
    return ", \"history_probe_extra_positions\": { \"x\": " + listText(lists.x) + ", \"y\": " + listText(lists.y) + ", \"z\": " + listText(lists.z) + " }";
}

/// @return The settings of a run in double precision on a cavity of unit sides, with no history probe setting.
RunSettings unitCavity(double simulatedTime) { return {"double", 1.0, 1.0, "", "", simulatedTime, 0}; }

/// @return The settings of a run on a cavity of unit sides that gives `lists` and nothing else about the probes.
RunSettings withExtraProbes(const ProbeLists& lists, double simulatedTime) {
    RunSettings settings = unitCavity(simulatedTime);
    settings.historyProbe = extraProbes(lists);
    return settings;
}

/// @return The text of a configuration file for the run `settings` asks for. Its grid lines are even.
std::string configText(const RunSettings& settings) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    const std::string velocityZDevice = R"({ "gpu_index_that_holds_and_solves_this_field": )" + std::to_string(settings.gpuOfVelocityZ) + " }";
    return R"({
  "grid_length": { "x": )" + std::to_string(kIntervals[0]) + R"(, "y": )" + std::to_string(kIntervals[1]) +
           R"(, "z": )" + std::to_string(kIntervals[2]) + R"( },
  "physics": { "aspect_ratio": )" + exactText(settings.aspectRatio) + R"(, "width_ratio": )" + exactText(settings.widthRatio) +
           R"(, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
  "mesh": { "apply_tanh_clustering_towards_walls": false },
  "numerics": { "total_time": )" + exactText(settings.simulatedTime) + R"(, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" +
           settings.precision + R"(" },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
  "output": { "write_tecplot_field_snapshots_at_end_of_run": false)" + settings.outputEntries + R"( })" + settings.historyProbe + R"(,
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + velocityZDevice +
           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( }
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

/// @return What loading the file that `settings` describes says is wrong with it, or an empty string if it loads.
std::string problemsOf(const RunSettings& settings) {
    try {
        configOf("unused", settings);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "";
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
 * @param config What the run is asked to do, with its output folder already set to the folder `name`.
 * @return What the run, started the way main starts it, printed and left.
 * @throws whatever the run throws, after the terminal's text has been taken back from the capture.
 */
FinishedRun runConfig(const TemporaryFolder& folders, const std::string& name, const SimulationConfig& config) {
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

/// @return What the run `settings` asks for printed and left, in the folder called `name`.
FinishedRun runOf(const TemporaryFolder& folders, const std::string& name, const RunSettings& settings) {
    return runConfig(folders, name, configOf(folders.inside(name).string(), settings));
}

/// @brief A line of a History file: the clock as the run wrote it, the z velocity and the temperature deviation.
struct HistoryRow {
    std::string time;
    double velocityZ;
    double temperature;
};

/// @return The lines of the History file at `path`.
std::vector<HistoryRow> historyRowsOf(const std::filesystem::path& path) {
    std::vector<HistoryRow> rows;
    std::ifstream in(path);
    HistoryRow row;
    while (in >> row.time >> row.velocityZ >> row.temperature) rows.push_back(row);
    return rows;
}

/// @return The number of lines of the file at `path`; 0 if there is no such file.
size_t linesOf(const std::filesystem::path& path) {
    size_t lines = 0;
    for (const char c : textOf(path)) lines += c == '\n';
    return lines;
}

/// @return Every number in the file at `path`, in order.
std::vector<double> numbersIn(const std::filesystem::path& path) {
    std::vector<double> numbers;
    std::ifstream in(path);
    double number;
    while (in >> number) numbers.push_back(number);
    return numbers;
}

/// @return The names, in order, of the files in `folder` whose name begins with `prefix`.
std::vector<std::string> filesBeginning(const std::filesystem::path& folder, const std::string& prefix) {
    std::vector<std::string> names;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(folder))
        if (entry.path().filename().string().rfind(prefix, 0) == 0) names.push_back(entry.path().filename().string());
    std::sort(names.begin(), names.end());
    return names;
}

/// @return The grid of the tests' runs.
StaggeredGrid testGrid() { return StaggeredGrid(XYZ<int>(kIntervals[0], kIntervals[1], kIntervals[2])); }

/// @brief What the fields of a finished run hold at one cell, as the program's own checkpoint reader gives it.
struct FlowAtCell {
    double velocityZ;
    double temperature;
};

/**
 * @param field A field of the checkpoint.
 * @param cell A cell of it, numbered from 1 along each axis; it must lie inside the field.
 * @return The value there. The array is read at its own index, so a cell outside the field is an error and not a neighbour's number.
 */
template<typename Real>
double valueAt(const HostField<Real>& field, const XYZ<int>& cell) {
    const XYZ<int>& extents = field.extents;
    return (double)field.cells.at((size_t)(cell.x - 1) + (size_t)extents.x * ((size_t)(cell.y - 1) + (size_t)extents.y * (size_t)(cell.z - 1)));
}

/**
 * @param run A finished run in precision `Real`.
 * @param cell A cell of the grid, numbered from 1 along each axis, as the probe's cell is.
 * @return What a probe in that cell reads at the end of the run, which is what the last line of its History file holds: the temperature
 * deviation at the cell, and the z velocity at the face above the cell. The z velocity is stored on the faces between cells, one fewer than
 * there are cells along z, so the top cell has no face above it and the face below it, the highest, is read there.
 */
template<typename Real>
FlowAtCell flowAtTheEnd(const FinishedRun& run, const XYZ<int>& cell) {
    const CheckpointData<Real> data = CheckpointIO::readData<Real>(run.checkpoint().string(), testGrid());
    const HostField<Real>& velocityZ = data.current.velocity[2];
    const XYZ<int> face(cell.x, cell.y, cell.z <= velocityZ.extents.z ? cell.z : velocityZ.extents.z);
    return {valueAt(velocityZ, face), valueAt(data.current.temperature, cell)};
}

/**
 * @param cell The number of a cell along an axis of `intervals` intervals, from 1 to intervals + 1.
 * @param intervals The intervals along the axis.
 * @return The position of that cell's centre on a unit length with even grid lines: the cells are (intervals + 1) equal ones.
 */
double centreOnEvenGrid(int cell, int intervals) { return (cell - 0.5) / (intervals + 1); }

/// @brief The last line of the History file of `file` in `run`, and the checks that it is the line of the final step.
HistoryRow lastRowOf(const FinishedRun& run, const std::string& file) {
    const std::vector<HistoryRow> rows = historyRowsOf(run.folder / file);
    EXPECT_FALSE(rows.empty()) << file << " has no line";
    return rows.empty() ? HistoryRow{"", 0.0, 0.0} : rows.back();
}

/**
 * @brief Expects the last line of a History file to hold what the checkpoint holds at `cell`.
 * @param run A finished run in precision `Real`.
 * @param file The History file.
 * @param cell The cell the probe of that file must be in.
 * @param tolerance How closely the printed numbers must agree with the checkpoint's.
 */
template<typename Real>
void expectFileToHoldTheCell(const FinishedRun& run, const std::string& file, const XYZ<int>& cell, double tolerance) {
    SCOPED_TRACE(file + " at cell (" + std::to_string(cell.x) + ", " + std::to_string(cell.y) + ", " + std::to_string(cell.z) + ")");
    const FlowAtCell expected = flowAtTheEnd<Real>(run, cell);
    const HistoryRow last = lastRowOf(run, file);
    EXPECT_TRUE(agree(last.velocityZ, expected.velocityZ, tolerance)) << "z velocity " << last.velocityZ << " in the file, " << expected.velocityZ << " in the checkpoint";
    EXPECT_TRUE(agree(last.temperature, expected.temperature, tolerance)) << "temperature " << last.temperature << " in the file, " << expected.temperature << " in the checkpoint";
}

/**
 * @param a One checkpoint file, of a double precision run.
 * @param b Another.
 * @param tolerance How far a cell may be from the other's, as a fraction of the larger magnitude of the pair.
 * @return How many cells, over every array of the two checkpoints, differ by more than that; the clock counts as one array.
 */
size_t cellsThatDifferBetween(const std::filesystem::path& a, const std::filesystem::path& b, double tolerance) {
    const CheckpointData<double> first = CheckpointIO::readData<double>(a.string(), testGrid());
    const CheckpointData<double> second = CheckpointIO::readData<double>(b.string(), testGrid());
    std::vector<std::vector<double>> arraysOfFirst, arraysOfSecond;
    first.forEachArray([&](const char*, const HostField<double>& array) { arraysOfFirst.push_back(array.cells); });
    second.forEachArray([&](const char*, const HostField<double>& array) { arraysOfSecond.push_back(array.cells); });
    arraysOfFirst.push_back({(double)first.elapsedTime});
    arraysOfSecond.push_back({(double)second.elapsedTime});
    size_t differing = arraysOfFirst.size() == arraysOfSecond.size() ? 0 : 1;
    for (size_t array = 0; array < std::min(arraysOfFirst.size(), arraysOfSecond.size()); ++array) {
        if (arraysOfFirst[array].size() != arraysOfSecond[array].size()) {
            ++differing;
            continue;
        }
        for (size_t cell = 0; cell < arraysOfFirst[array].size(); ++cell)
            if (!agree(arraysOfFirst[array][cell], arraysOfSecond[array][cell], tolerance)) ++differing;
    }
    return differing;
}

/**
 * @brief Expects two files of numbers to hold the same numbers, to `tolerance`.
 * @param a One file.
 * @param b The other.
 * @param tolerance How closely each number must agree.
 */
void expectSameNumbers(const std::filesystem::path& a, const std::filesystem::path& b, double tolerance) {
    SCOPED_TRACE(a.filename().string() + " against " + b.filename().string());
    const std::vector<double> first = numbersIn(a), second = numbersIn(b);
    ASSERT_FALSE(first.empty());
    ASSERT_EQ(first.size(), second.size());
    for (size_t i = 0; i < first.size(); ++i) EXPECT_TRUE(agree(first[i], second[i], tolerance)) << "number " << i + 1 << ": " << first[i] << " and " << second[i];
}

/// @return The setting of the list of extra probe positions along `axis`, which is "x", "y" or "z"; nullptr if there is none.
const config_schema::Setting* extraProbeList(const std::string& axis) {
    return config_schema::findSetting("history_probe_extra_positions", axis);
}

/// @brief Expects `setting` to be a list of numbers that the file need not give and that is empty unless it does.
void expectAnOptionalListThatIsEmptyByDefault(const config_schema::Setting& setting) {
    EXPECT_EQ(setting.kind, config_schema::ValueKind::RealNumberList);
    EXPECT_EQ(setting.valueOf(SimulationConfig{}), nlohmann::json::array());
    EXPECT_FALSE(setting.isRequired);
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// The settings
// ------------------------------------------------------------------------------------------------------------------

/// A run has no extra probe unless it is asked for one: the three lists are empty when the file leaves them out.
TEST(HistoryProbesSettingTest, TheListsAreEmptyWhenTheFileLeavesThemOut) {
    const SimulationConfig config = configOf("unused", unitCavity(kSixSteps));
    EXPECT_TRUE(config.extraHistoryProbePositions.x.empty());
    EXPECT_TRUE(config.extraHistoryProbePositions.y.empty());
    EXPECT_TRUE(config.extraHistoryProbePositions.z.empty());
    EXPECT_EQ(config.extraHistoryProbeCount(), 0u);
    EXPECT_EQ(SimulationConfig{}.extraHistoryProbeCount(), 0u);
}

/// Entry k of each list is probe k, and the count is the length of the lists that are not empty.
TEST(HistoryProbesSettingTest, TheListsReachTheConfigurationAsTheFileGivesThem) {
    const SimulationConfig config = configOf("unused", withExtraProbes({{0.2, 0.5}, {}, {0.1, 0.9}}, kSixSteps));
    EXPECT_EQ(config.extraHistoryProbePositions.x, (std::vector<double>{0.2, 0.5}));
    EXPECT_TRUE(config.extraHistoryProbePositions.y.empty());
    EXPECT_EQ(config.extraHistoryProbePositions.z, (std::vector<double>{0.1, 0.9}));
    EXPECT_EQ(config.extraHistoryProbeCount(), 2u);
    const SimulationConfig onlyY = configOf("unused", withExtraProbes({{}, {0.3, 0.4, 0.6}, {}}, kSixSteps));
    EXPECT_EQ(onlyY.extraHistoryProbeCount(), 3u) << "a single list is enough, the others being the middle cell";
}

/// The lists that are not empty must be as long as each other, and the message names each of them with its length.
TEST(HistoryProbesSettingTest, ListsOfDifferentLengthsAreRefusedByNamingEachListAndItsLength) {
    const std::string problems = problemsOf(withExtraProbes({{0.2, 0.5}, {}, {0.1}}, kSixSteps));
    EXPECT_TRUE(contains(problems, "must be as long as each other")) << problems;
    EXPECT_TRUE(contains(problems, "history_probe_extra_positions.x has 2 entries")) << problems;
    EXPECT_TRUE(contains(problems, "history_probe_extra_positions.z has 1 entry")) << problems;
    EXPECT_FALSE(contains(problems, "history_probe_extra_positions.y has")) << "an empty list is the middle cell, and is not part of the complaint: " << problems;
    const std::string three = problemsOf(withExtraProbes({{0.2, 0.5}, {0.1, 0.2, 0.3}, {0.1}}, kSixSteps));
    EXPECT_TRUE(contains(three, "history_probe_extra_positions.y has 3 entries")) << three;
}

/**
 * A position must be in the cavity, which spans 0 to the aspect ratio along x, 0 to the width ratio along y and 0 to 1 along z. The cavity here is 2 by 0.5 by 1, and
 * each list has one entry that is out and two that are in, with a number that is out along one axis but in along another among them, so that a check against the
 * length of the wrong axis is caught: 1.5 is in along x and out along y and z, 1.2 is out along y and in along x, and 0.9 is in along z and out along y.
 */
TEST(HistoryProbesSettingTest, APositionOutsideTheCavityIsRefusedByNamingTheListTheEntryAndTheLengthOfTheAxis) {
    RunSettings cavity = withExtraProbes({{0.5, 2.5, 1.5}, {0.2, -0.1, 1.2}, {0.9, 1.5, 0.3}}, kSixSteps);
    cavity.aspectRatio = 2.0;
    cavity.widthRatio = 0.5;
    const std::string problems = problemsOf(cavity);
    EXPECT_TRUE(contains(problems, "history_probe_extra_positions.x has 2.5 as entry 2, outside the cavity, which spans 0 to 2 along x")) << problems;
    EXPECT_TRUE(contains(problems, "history_probe_extra_positions.y has -0.1 as entry 2, outside the cavity, which spans 0 to 0.5 along y")) << problems;
    EXPECT_TRUE(contains(problems, "history_probe_extra_positions.y has 1.2 as entry 3, outside the cavity, which spans 0 to 0.5 along y")) << problems;
    EXPECT_TRUE(contains(problems, "history_probe_extra_positions.z has 1.5 as entry 2, outside the cavity, which spans 0 to 1 along z")) << problems;
    for (const char* inside : {"extra_positions.x has 0.5 as", "extra_positions.x has 1.5 as", "extra_positions.y has 0.2 as",
                               "extra_positions.z has 0.9 as", "extra_positions.z has 0.3 as"})
        EXPECT_FALSE(contains(problems, inside)) << "a position inside the cavity is not a problem: " << problems;
    const std::string above = problemsOf(withExtraProbes({{}, {0.7}, {1.5}}, kSixSteps));
    EXPECT_TRUE(contains(above, "history_probe_extra_positions.z has 1.5 as entry 1, outside the cavity, which spans 0 to 1 along z")) << above;
    EXPECT_FALSE(contains(above, "history_probe_extra_positions.y has 0.7")) << "0.7 is inside a cavity whose width ratio is 1: " << above;
}

/// The walls themselves are inside the cavity: a probe may be given at 0 and at the length of the axis.
TEST(HistoryProbesSettingTest, AnEntryOnAWallIsAccepted) {
    RunSettings walls = withExtraProbes({{0.0, 2.0}, {0.0, 0.5}, {0.0, 1.0}}, kSixSteps);
    walls.aspectRatio = 2.0;
    walls.widthRatio = 0.5;
    EXPECT_EQ(problemsOf(walls), "");
}

/// One hundred extra probes are allowed, because each keeps a file open for the whole run, and one more is not.
TEST(HistoryProbesSettingTest, AtMostAHundredExtraProbesAreAcceptedAndMoreAreRefusedBySayingWhy) {
    std::vector<double> positions(kMaxExtraHistoryProbes, 0.5);
    EXPECT_EQ(problemsOf(withExtraProbes({positions, {}, {}}, kSixSteps)), "");
    positions.push_back(0.5);
    const std::string problems = problemsOf(withExtraProbes({positions, {}, {}}, kSixSteps));
    EXPECT_TRUE(contains(problems, "give 101 extra probes, but at most 100 are allowed")) << problems;
    EXPECT_TRUE(contains(problems, "open files")) << problems;
    EXPECT_EQ(kMaxExtraHistoryProbes, 100u) << "the documentation and this test say 100";
}

/// With History.dat switched off nothing writes the History files either, and a file that still asks for probes is told so.
TEST(HistoryProbesSettingTest, ExtraProbesAreRefusedWhileHistoryDatIsNotWritten) {
    RunSettings off = withExtraProbes({{0.3}, {}, {}}, kSixSteps);
    off.outputEntries = R"(, "write_serie_dat_and_history_dat": false)";
    const std::string problems = problemsOf(off);
    EXPECT_TRUE(contains(problems, "give 1 extra probe, but output.write_serie_dat_and_history_dat is off")) << problems;
    RunSettings noProbes = unitCavity(kSixSteps);
    noProbes.outputEntries = R"(, "write_serie_dat_and_history_dat": false)";
    EXPECT_EQ(problemsOf(noProbes), "") << "with no extra probe, switching History.dat off is as it was";
}

/// A list must hold numbers, and a number alone is not a list; the messages are the ones every list setting gives.
TEST(HistoryProbesSettingTest, AListThatIsNotAListOfNumbersIsRefusedByNamingTheSetting) {
    RunSettings text = unitCavity(kSixSteps);
    text.historyProbe = R"(, "history_probe_extra_positions": { "x": [0.2, "middle"] })";
    const std::string notNumbers = problemsOf(text);
    EXPECT_TRUE(contains(notNumbers, "history_probe_extra_positions.x must hold only numbers, but entry 2 is")) << notNumbers;
    RunSettings alone = unitCavity(kSixSteps);
    alone.historyProbe = R"(, "history_probe_extra_positions": { "z": 0.3 })";
    const std::string notAList = problemsOf(alone);
    EXPECT_TRUE(contains(notAList, "history_probe_extra_positions.z must be a list of numbers")) << notAList;
}

/// Every problem of the lists is reported together, as every problem of a file is.
TEST(HistoryProbesSettingTest, EveryProblemOfTheListsIsReportedTogether) {
    RunSettings bad = withExtraProbes({{0.2, 1.5}, {}, {0.1}}, kSixSteps);
    bad.outputEntries = R"(, "write_serie_dat_and_history_dat": false)";
    const std::string problems = problemsOf(bad);
    EXPECT_TRUE(contains(problems, "must be as long as each other")) << problems;
    EXPECT_TRUE(contains(problems, "has 1.5 as entry 2")) << problems;
    EXPECT_TRUE(contains(problems, "output.write_serie_dat_and_history_dat is off")) << problems;
}

/// The documentation gives the file names and the rule for an empty list in the text of the section, which the manual and the example files print, and the limit that the program enforces in the details of x, which --explain prints.
TEST(HistoryProbesSettingTest, TheDocumentationGivesTheFileNamesTheRuleForAnEmptyListAndTheLimit) {
    const config_schema::SectionInfo* section = config_schema::findSection("history_probe_extra_positions");
    ASSERT_NE(section, nullptr);
    EXPECT_TRUE(contains(section->description, "History_extra_k.dat")) << section->description;
    EXPECT_TRUE(contains(section->description, "An empty list puts every extra probe at the middle cell along its axis")) << section->description;
    for (const char* axis : {"x", "y", "z"}) {
        SCOPED_TRACE(axis);
        ASSERT_NE(extraProbeList(axis), nullptr);
        expectAnOptionalListThatIsEmptyByDefault(*extraProbeList(axis));
    }
    const std::string limit = "At most " + std::to_string(kMaxExtraHistoryProbes) + " extra probes are allowed";
    EXPECT_TRUE(contains(extraProbeList("x")->details, limit)) << extraProbeList("x")->details;
    EXPECT_TRUE(contains(config_schema::renderSettingHelp(*extraProbeList("x")), limit)) << "--explain prints the details";
    EXPECT_EQ(RunLog::extraHistoryFileName(0), "History_extra_1.dat");
    EXPECT_EQ(RunLog::extraHistoryFileName(11), "History_extra_12.dat") << "the name counts from 1, so that entry k of the lists is file k";
}

// ------------------------------------------------------------------------------------------------------------------
// Runs
// ------------------------------------------------------------------------------------------------------------------

/// A run that is given no extra probe is the run it was: no History file but History.dat, and nothing said about probes.
TEST(HistoryProbesRunTest, ARunWithNoExtraProbeWritesNoExtraFileAndSaysNothingAboutProbes) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "run", unitCavity(kSixSteps));
    EXPECT_EQ(filesBeginning(run.folder, "History"), (std::vector<std::string>{"History.dat"}));
    EXPECT_EQ(linesOf(run.folder / "History.dat"), 6u);
    EXPECT_FALSE(contains(run.convOut, "History probes")) << run.convOut;
    EXPECT_FALSE(contains(run.terminal, "History probes")) << run.terminal;
}

/// Each extra probe has a file of its own, numbered from 1 by its place in the lists, with a line for each step and no file beyond them.
TEST(HistoryProbesRunTest, EachExtraProbeWritesAFileOfItsOwnWithALineForEachStep) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "run", withExtraProbes({{0.3, 0.0, 1.0}, {0.7, 0.0, 1.0}, {0.4, 0.0, 1.0}}, kSixSteps));
    EXPECT_EQ(filesBeginning(run.folder, "History"),
              (std::vector<std::string>{"History.dat", "History_extra_1.dat", "History_extra_2.dat", "History_extra_3.dat"}));
    const std::vector<HistoryRow> main = historyRowsOf(run.folder / "History.dat");
    ASSERT_EQ(main.size(), 6u);
    for (const char* file : {"History_extra_1.dat", "History_extra_2.dat", "History_extra_3.dat"}) {
        SCOPED_TRACE(file);
        const std::vector<HistoryRow> rows = historyRowsOf(run.folder / file);
        ASSERT_EQ(rows.size(), 6u);
        EXPECT_EQ(linesOf(run.folder / file), 6u) << "one line to a step, and nothing else in the file";
        for (size_t step = 0; step < rows.size(); ++step) {
            EXPECT_EQ(rows[step].time, main[step].time) << "step " << step + 1 << ": a line begins with the clock, as in History.dat";
            EXPECT_TRUE(std::isfinite(rows[step].velocityZ) && std::isfinite(rows[step].temperature));
        }
    }
}

/**
 * The cells are those of a hand count on even grid lines: along x the centres are 0.1, 0.3, 0.5, 0.7 and 0.9; along y 1/12, 3/12 up to 11/12; along z 1/14,
 * 3/14 up to 13/14. So (0.3, 0.7, 0.4) falls in cell (2, 5, 3); (0, 0, 0) in the first cell along each axis, (1, 1, 1) in the last, which is the top cell
 * along z and has no z velocity face above it. Each file's last line is what the checkpoint of the end of the run holds at that cell.
 */
TEST(HistoryProbesRunTest, EachExtraProbeReadsTheCellNearestItsPositionAsTheCheckpointOfTheEndHoldsIt) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "run", withExtraProbes({{0.3, 0.0, 1.0}, {0.7, 0.0, 1.0}, {0.4, 0.0, 1.0}}, kSixSteps));
    const std::vector<XYZ<int>> cells = {XYZ<int>(2, 5, 3), XYZ<int>(1, 1, 1), XYZ<int>(5, 6, 7)};
    for (size_t probe = 0; probe < cells.size(); ++probe)
        expectFileToHoldTheCell<double>(run, RunLog::extraHistoryFileName(probe), cells[probe], kSameNumber);
    const FlowAtCell first = flowAtTheEnd<double>(run, cells[0]), second = flowAtTheEnd<double>(run, cells[1]), third = flowAtTheEnd<double>(run, cells[2]);
    EXPECT_NE(first.velocityZ, second.velocityZ) << "the probes must read different numbers, or this test cannot tell one cell from another";
    EXPECT_NE(first.velocityZ, third.velocityZ);
    EXPECT_NE(second.velocityZ, third.velocityZ);
    EXPECT_NE(first.temperature, second.temperature);
    EXPECT_NE(first.temperature, third.temperature);
    EXPECT_NE(second.temperature, third.temperature);
}

/**
 * A list that is left empty puts every extra probe at the middle cell along its axis: number (N + 2) / 2, which is 3 along y, where N = 5, and
 * 4 along z, where N = 6. Here y is left empty, so the probes are at (0.5, mid, 0.2) in cell (3, 3, 2) and at (0.9, mid, 0.8) in cell (5, 3, 6).
 * And x left empty with z given puts them in the middle cell along x, which is 3.
 */
TEST(HistoryProbesRunTest, AnEmptyListPutsEveryExtraProbeAtTheMiddleCellAlongItsAxis) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun yEmpty = runOf(folders, "y_empty", withExtraProbes({{0.5, 0.9}, {}, {0.2, 0.8}}, kSixSteps));
    expectFileToHoldTheCell<double>(yEmpty, "History_extra_1.dat", XYZ<int>(3, 3, 2), kSameNumber);
    expectFileToHoldTheCell<double>(yEmpty, "History_extra_2.dat", XYZ<int>(5, 3, 6), kSameNumber);
    const FinishedRun xEmpty = runOf(folders, "x_empty", withExtraProbes({{}, {0.7, 0.1}, {0.2, 0.8}}, kSixSteps));
    expectFileToHoldTheCell<double>(xEmpty, "History_extra_1.dat", XYZ<int>(3, 5, 2), kSameNumber);
    expectFileToHoldTheCell<double>(xEmpty, "History_extra_2.dat", XYZ<int>(3, 1, 6), kSameNumber);
}

/**
 * The probe of History.dat is at x = 0.05 and the middle cell of y and z, so an extra probe given x = 0.05 with the other two lists empty is at the
 * same cell, and its file is the same text.
 */
TEST(HistoryProbesRunTest, AnExtraProbeAtThePlaceOfTheMainProbeWritesTheTextOfHistoryDat) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "run", withExtraProbes({{0.05}, {}, {}}, kSixSteps));
    const std::string main = textOf(run.folder / "History.dat");
    ASSERT_FALSE(main.empty());
    EXPECT_EQ(textOf(run.folder / "History_extra_1.dat"), main);
    expectFileToHoldTheCell<double>(run, "History.dat", XYZ<int>(1, 3, 4), kSameNumber);
}

/// The probe of History.dat and the series are what they were without extra probes, and so is the flow: reading a cell changes nothing.
TEST(HistoryProbesRunTest, ExtraProbesLeaveHistoryDatSerieDatAndTheFlowAsTheyAre) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun without = runOf(folders, "without", unitCavity(kSixSteps));
    const FinishedRun with = runOf(folders, "with", withExtraProbes({{0.3, 0.0, 1.0}, {0.7, 0.0, 1.0}, {0.4, 0.0, 1.0}}, kSixSteps));
    expectSameNumbers(without.folder / "History.dat", with.folder / "History.dat", kSameRun);
    expectSameNumbers(without.folder / "Serie.dat", with.folder / "Serie.dat", kSameRun);
    EXPECT_EQ(cellsThatDifferBetween(without.checkpoint(), with.checkpoint(), kSameRun), 0u);
}

/**
 * The probe of History.dat is read by the same rule as an extra one, and the rule has a case that the original never meets, because the original's probe
 * is always in the middle: the top cell. A probe whose nearest cell is the top one has no z velocity face above it; it reads the face below, the highest
 * one. Here the probe is at z = 1, in the top cell 7 of the 7, and the z velocity is stored on 6 faces.
 */
TEST(HistoryProbesRunTest, TheProbeOfHistoryDatInTheTopCellReadsTheHighestFaceAndNothingBeyondTheArray) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    RunSettings settings = unitCavity(kSixSteps);
    settings.historyProbe = R"(, "history_probe_position": { "z": 1.0 })";
    const FinishedRun run = runOf(folders, "run", settings);
    expectFileToHoldTheCell<double>(run, "History.dat", XYZ<int>(1, 3, 7), kSameNumber);
}

/// The first lines of a run say which cell each probe reads, and where its centre is; the cells are those of the hand count, the centres are of the even grid.
TEST(HistoryProbesRunTest, TheRunSaysWhichCellEachProbeReadsAndWhereItsCentreIs) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun run = runOf(folders, "run", withExtraProbes({{0.3, 1.0}, {0.7, 1.0}, {0.4, 1.0}}, kSixSteps));
    struct Expected {
        std::string file;
        XYZ<int> cell;
    };
    const std::vector<Expected> expected = {{"History.dat", XYZ<int>(1, 3, 4)}, {"History_extra_1.dat", XYZ<int>(2, 5, 3)}, {"History_extra_2.dat", XYZ<int>(5, 6, 7)}};
    for (const std::string& text : {run.convOut, run.terminal}) {
        const size_t header = text.find("History probes, with the cell each reads");
        ASSERT_NE(header, std::string::npos) << text;
        for (const Expected& probe : expected) {
            SCOPED_TRACE(probe.file);
            const size_t line = text.find("    " + probe.file, header);
            ASSERT_NE(line, std::string::npos) << text;
            const size_t afterName = line + 4 + probe.file.size();
            const std::string rest = text.substr(afterName, text.find('\n', line) - afterName);
            int i = 0, j = 0, k = 0;
            double x = 0.0, y = 0.0, z = 0.0;
            ASSERT_EQ(std::sscanf(rest.c_str(), " cell (%d, %d, %d) centre at x=%lf y=%lf z=%lf", &i, &j, &k, &x, &y, &z), 6) << rest;
            EXPECT_EQ(i, probe.cell.x);
            EXPECT_EQ(j, probe.cell.y);
            EXPECT_EQ(k, probe.cell.z);
            EXPECT_NEAR(x, centreOnEvenGrid(probe.cell.x, kIntervals[0]), 1e-7);
            EXPECT_NEAR(y, centreOnEvenGrid(probe.cell.y, kIntervals[1]), 1e-7);
            EXPECT_NEAR(z, centreOnEvenGrid(probe.cell.z, kIntervals[2]), 1e-7);
        }
        EXPECT_FALSE(contains(text, "History_extra_3.dat")) << "only the two probes that were asked for";
    }
}

/// A run that is handed a folder that already holds the files of a run adds its lines to the end of each file, as it does to History.dat, and leaves the lines
/// that were there. The program gives every run a folder of its own, so only code that names a folder twice does this.
TEST(HistoryProbesRunTest, ASecondRunAddsItsLinesToTheEndOfEachFile) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const RunSettings settings = withExtraProbes({{0.3, 0.9}, {}, {0.4, 0.2}}, kSixSteps);
    runOf(folders, "run", settings);
    const std::string firstOfHistory = textOf(folders.inside("run") / "History.dat");
    const std::string firstOfExtra = textOf(folders.inside("run") / "History_extra_2.dat");
    ASSERT_EQ(linesOf(folders.inside("run") / "History_extra_2.dat"), 6u);
    const FinishedRun second = runOf(folders, "run", settings);
    for (const std::string& file : {std::string("History.dat"), std::string("History_extra_1.dat"), std::string("History_extra_2.dat")}) {
        SCOPED_TRACE(file);
        EXPECT_EQ(linesOf(second.folder / file), 12u);
    }
    EXPECT_EQ(textOf(second.folder / "History.dat").substr(0, firstOfHistory.size()), firstOfHistory);
    EXPECT_EQ(textOf(second.folder / "History_extra_2.dat").substr(0, firstOfExtra.size()), firstOfExtra);
}

/// The extra files are written when History.dat is: every this-many-th step when the setting for it says so.
TEST(HistoryProbesRunTest, ThinningHistoryDatThinsTheExtraFilesTheSame) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    RunSettings settings = withExtraProbes({{0.3, 0.9}, {}, {}}, kSixSteps);
    settings.outputEntries = R"(, "write_serie_dat_and_history_dat_every_this_many_time_steps": 2)";
    const FinishedRun run = runOf(folders, "run", settings);
    EXPECT_EQ(linesOf(run.folder / "History.dat"), 3u);
    EXPECT_EQ(linesOf(run.folder / "History_extra_1.dat"), 3u);
    EXPECT_EQ(linesOf(run.folder / "History_extra_2.dat"), 3u);
    const std::vector<HistoryRow> main = historyRowsOf(run.folder / "History.dat");
    const std::vector<HistoryRow> extra = historyRowsOf(run.folder / "History_extra_2.dat");
    ASSERT_EQ(main.size(), extra.size());
    for (size_t line = 0; line < main.size(); ++line) EXPECT_EQ(extra[line].time, main[line].time);
    expectFileToHoldTheCell<double>(run, "History_extra_2.dat", XYZ<int>(5, 3, 4), kSameNumber);
}

/// The most that the program allows, a hundred extra probes, are all written, to files that are all open at once, and no file past the hundredth is made.
TEST(HistoryProbesRunTest, AHundredExtraProbesAreAllWritten) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    std::vector<double> xPositions;
    for (size_t probe = 0; probe < kMaxExtraHistoryProbes; ++probe) xPositions.push_back((probe + 0.5) / kMaxExtraHistoryProbes);
    const FinishedRun run = runOf(folders, "run", withExtraProbes({xPositions, {}, {}}, kTwoSteps));
    EXPECT_EQ(filesBeginning(run.folder, "History_extra_").size(), kMaxExtraHistoryProbes);
    for (size_t probe = 0; probe < kMaxExtraHistoryProbes; ++probe) {
        const std::string file = RunLog::extraHistoryFileName(probe);
        ASSERT_EQ(linesOf(run.folder / file), 2u) << file;
    }
    EXPECT_FALSE(std::filesystem::exists(run.folder / RunLog::extraHistoryFileName(kMaxExtraHistoryProbes)));
    expectFileToHoldTheCell<double>(run, "History_extra_1.dat", XYZ<int>(1, 3, 4), kSameNumber);
    expectFileToHoldTheCell<double>(run, "History_extra_100.dat", XYZ<int>(5, 3, 4), kSameNumber);
}

/// A single precision run reads the same cells and writes the same files, with the numbers of the single precision flow.
TEST(HistoryProbesRunTest, ASinglePrecisionRunWritesTheExtraFilesToo) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    RunSettings settings = withExtraProbes({{0.3, 1.0}, {0.7, 1.0}, {0.4, 1.0}}, kSixSteps);
    settings.precision = "single";
    const FinishedRun run = runOf(folders, "run", settings);
    EXPECT_EQ(filesBeginning(run.folder, "History_extra_"), (std::vector<std::string>{"History_extra_1.dat", "History_extra_2.dat"}));
    expectFileToHoldTheCell<float>(run, "History_extra_1.dat", XYZ<int>(2, 5, 3), kSameNumber);
    expectFileToHoldTheCell<float>(run, "History_extra_2.dat", XYZ<int>(5, 6, 7), kSameNumber);
    expectFileToHoldTheCell<float>(run, "History.dat", XYZ<int>(1, 3, 4), kSameNumber);
}

/**
 * The fields need not be on one GPU. With the z velocity on GPU 1 and the temperature on GPU 0, each probe's two numbers are copied on the GPUs
 * that hold them, and the files are those of a run that has every field on GPU 0.
 */
TEST(HistoryProbesRunTest, ExtraProbesReadTheSameCellsWhenTheZVelocityIsOnAnotherGpu) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two CUDA devices";
    const TemporaryFolder folders;
    const ProbeLists lists = {{0.3, 0.0, 1.0}, {0.7, 0.0, 1.0}, {0.4, 0.0, 1.0}};
    const FinishedRun together = runOf(folders, "together", withExtraProbes(lists, kSixSteps));
    RunSettings apart = withExtraProbes(lists, kSixSteps);
    apart.gpuOfVelocityZ = 1;
    const FinishedRun twoGpus = runOf(folders, "two_gpus", apart);
    const std::vector<XYZ<int>> cells = {XYZ<int>(2, 5, 3), XYZ<int>(1, 1, 1), XYZ<int>(5, 6, 7)};
    for (size_t probe = 0; probe < cells.size(); ++probe) {
        expectFileToHoldTheCell<double>(twoGpus, RunLog::extraHistoryFileName(probe), cells[probe], kSameNumber);
        expectSameNumbers(together.folder / RunLog::extraHistoryFileName(probe), twoGpus.folder / RunLog::extraHistoryFileName(probe), kSameRun);
    }
    expectFileToHoldTheCell<double>(twoGpus, "History.dat", XYZ<int>(1, 3, 4), kSameNumber);
}

/// A configuration made in code, which the loader has not seen, may still ask for probes without a History file to write them to: the run writes none and does not fail.
TEST(HistoryProbesRunTest, ExtraProbesInAConfigurationWithoutHistoryFilesWriteNoFileAndSayNothing) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    SimulationConfig config = configOf(folders.inside("run").string(), unitCavity(kTwoSteps));
    config.writeSerieAndHistory = false;
    config.extraHistoryProbePositions = XYZ<std::vector<double>>({0.3}, {}, {});
    const FinishedRun run = runConfig(folders, "run", config);
    EXPECT_TRUE(filesBeginning(run.folder, "History").empty());
    EXPECT_FALSE(contains(run.convOut, "History probes"));
}

/// A configuration made in code whose lists differ in length is refused by the run, with a message that names the list, before it writes a file.
TEST(HistoryProbesRunTest, ListsOfDifferentLengthsMadeInCodeAreRefusedByTheRunBeforeItWritesAnything) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    SimulationConfig config = configOf(folders.inside("run").string(), unitCavity(kTwoSteps));
    config.extraHistoryProbePositions = XYZ<std::vector<double>>({0.3, 0.6}, {}, {0.5});
    try {
        runConfig(folders, "run", config);
        FAIL() << "the run must refuse lists of two and of one";
    } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(contains(error.what(), "history_probe_extra_positions.z has 1 entry")) << error.what();
        EXPECT_TRUE(contains(error.what(), "the longest of the three lists of extra probe positions has 2")) << error.what();
    }
    EXPECT_FALSE(std::filesystem::exists(folders.inside("run") / "History.dat")) << "nothing is written before the check";
}
