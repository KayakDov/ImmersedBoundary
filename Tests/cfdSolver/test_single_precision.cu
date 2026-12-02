/**
 * @file test_single_precision.cu
 * @brief GoogleTest verification of numerics.floating_point_precision: that a run in single precision is built, runs, says so, writes
 * 32-bit checkpoints and resumes across precisions, and that the three things which keep it right are right.
 *
 * Those three are the gaps between cell centres that the library is given (the library refuses the gaps of a clustered mesh as they
 * come out of 32-bit arithmetic), the clock and the Fourier angles (a 32-bit clock cannot add a small time step to a large time).
 * They are tested without a GPU, against the library's own routine and against numbers worked out in double precision, so that
 * they hold exactly, wherever the tests run.
 *
 * The runs need a CUDA device and skip themselves without one. What they compare between the two precisions is judged by the
 * accuracy that 32-bit numbers can give, which is far coarser than the tests that compare double precision with the original:
 * the Nusselt number to 1e-4 and, because a flow that starts from rest is the small difference of large forces, the kinetic energy to
 * 5e-2. Those bounds are for catching a single precision path that is broken, not for measuring how good it is.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "CfdSimulation.h"
#include "SimulationConfig.h"
#include "output/TimeAverage.h"
#include "poisson/BoundaryConfig.cuh"
#include "setup/CheckpointIO.h"
#include "setup/LibraryAxis.h"
#include "setup/Mesh.h"

namespace {

/// @brief The library's rebuilding of cell widths from the gaps between cell centres, written out again: w[0] = 2 d[0], w[i] = 2 d[i] - w[i-1].
template<typename Real>
std::vector<Real> widthsTheLibraryRebuilds(const std::vector<Real>& gaps) {
    std::vector<Real> widths(gaps.size() - 1);
    widths[0] = 2 * gaps[0];
    for (size_t i = 1; i < widths.size(); ++i) widths[i] = 2 * gaps[i] - widths[i - 1];
    return widths;
}

/// @return The largest, over the cells, of how far `rebuilt` is from `widths` beside the width.
double worstRelativeError(const std::vector<float>& rebuilt, const std::vector<float>& widths) {
    double worst = 0.0;
    for (size_t i = 0; i < widths.size(); ++i) worst = std::max(worst, std::fabs((double)rebuilt[i] - (double)widths[i]) / (double)widths[i]);
    return worst;
}

/// @brief A mesh whose cells are clustered towards the walls with strength `strength`, on `cells` intervals along each axis, in a box that is not a cube.
SimulationConfig clusteredMesh(int cells, double strength) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(cells, cells + 3, cells + 8);
    config.aspectRatio = 2.0;
    config.widthRatio = 0.5;
    config.meshStretchingFactor = strength;
    return config;
}

/// @brief The widths of the cells of a mesh along one axis, and the gaps between their centres.
struct AxisOfMesh {
    std::vector<float> widths, gaps;
    char letter;
};

/// @return The three axes of the single precision mesh of `config`.
std::vector<AxisOfMesh> axesOf(const SimulationConfig& config) {
    const Mesh<float> mesh = Mesh<float>::generate(config);
    return {{mesh.cellWidths().x, mesh.centreGaps().x, 'x'}, {mesh.cellWidths().y, mesh.centreGaps().y, 'y'}, {mesh.cellWidths().z, mesh.centreGaps().z, 'z'}};
}

/// @return The meshes that these tests give the library: mild, moderate and extreme clustering, and a sine bend before the clustering.
std::vector<std::pair<std::string, SimulationConfig>> clusteredMeshes() {
    SimulationConfig bent = clusteredMesh(60, 2.5);
    bent.meshSineDistortionEnabled = true;
    bent.meshSineAmplitude = XYZ<double>(0.05, 0.05, 0.03);
    bent.meshSineWaves = XYZ<int>(1, 2, 3);
    return {{"strength 1 on 200 cells", clusteredMesh(200, 1.0)}, {"strength 3 on 40 cells", clusteredMesh(40, 3.0)},
            {"strength 10 on 6 cells", clusteredMesh(6, 10.0)}, {"sine bend and strength 2.5", bent}};
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// The gaps between cell centres that the library is given
// ------------------------------------------------------------------------------------------------------------------

/**
 * The library takes the n + 1 gaps of a cell-centred axis, builds the widths of the n cells from them, and refuses the axis unless
 * the last width is twice the last gap. The gaps of a clustered mesh in 32-bit arithmetic do not satisfy that, so the gaps are made
 * to. Whatever the clustering, the library accepts what is handed to it, and it is the library's own routine here, not a copy.
 */
TEST(LibraryAxisTest, TheLibraryAcceptsTheGapsOfClusteredMeshesInSinglePrecision) {
    for (const auto& [name, config] : clusteredMeshes())
        for (const AxisOfMesh& axis : axesOf(config)) {
            SCOPED_TRACE(name + ", along " + axis.letter);
            const std::vector<float> gaps = centreGapsForTheLibrary<float>(axis.widths, axis.gaps, axis.letter);
            ASSERT_EQ(gaps.size(), axis.gaps.size());
            EXPECT_NO_THROW(makeFvmWidths<float>(gaps));
        }
}

/**
 * The library's operator uses the widths that it rebuilds, so they are the widths of the mesh to a few roundings of the width and
 * its neighbour, with the errors of the recursion corrected at each cell and not added up along the axis; and the last gap is half the
 * last width it rebuilds, which is what its check asks.
 */
TEST(LibraryAxisTest, TheWidthsTheLibraryRebuildAreTheMeshsToAFewRoundings) {
    const double rounding = std::numeric_limits<float>::epsilon();
    for (const auto& [name, config] : clusteredMeshes())
        for (const AxisOfMesh& axis : axesOf(config)) {
            SCOPED_TRACE(name + ", along " + axis.letter);
            const std::vector<float> gaps = centreGapsForTheLibrary<float>(axis.widths, axis.gaps, axis.letter);
            const std::vector<float> rebuilt = widthsTheLibraryRebuilds(gaps);
            ASSERT_EQ(rebuilt.size(), axis.widths.size());
            EXPECT_EQ(2.0f * gaps.back(), rebuilt.back()) << "the library's check holds to the last bit";
            EXPECT_EQ(rebuilt.front(), axis.widths.front());
            for (size_t i = 1; i < rebuilt.size(); ++i)
                EXPECT_LE(std::fabs((double)rebuilt[i] - (double)axis.widths[i]), 2.0 * rounding * ((double)axis.widths[i] + (double)axis.widths[i - 1])) << "cell " << i;
        }
}

/// The gaps change only by the roundings of the widths around them, so the operator is the mesh's to the accuracy of single precision.
TEST(LibraryAxisTest, TheGapsMoveFromTheMeshsByAFewRoundingsOfTheWidthsAroundThem) {
    const double rounding = std::numeric_limits<float>::epsilon();
    for (const auto& [name, config] : clusteredMeshes())
        for (const AxisOfMesh& axis : axesOf(config)) {
            SCOPED_TRACE(name + ", along " + axis.letter);
            const std::vector<float> gaps = centreGapsForTheLibrary<float>(axis.widths, axis.gaps, axis.letter);
            const size_t cells = axis.widths.size();
            EXPECT_EQ(gaps.front(), axis.gaps.front());
            for (size_t i = 1; i <= cells; ++i) {
                double around = (double)axis.widths[i - 1];
                if (i < cells) around += (double)axis.widths[i];
                if (i >= 2) around += (double)axis.widths[i - 2];
                EXPECT_LE(std::fabs((double)gaps[i] - (double)axis.gaps[i]), 4.0 * rounding * around) << "gap " << i;
            }
        }
}

/**
 * Why the gaps are chosen as they are, and not left as the mesh has them: the library's recursion run on the mesh's own 32-bit gaps
 * loses accuracy in the narrow cells of a strongly clustered mesh, where the rounding noise of the wide cells is large beside them.
 */
TEST(LibraryAxisTest, TheMeshsOwnGapsWouldGiveTheLibraryWorseWidthsOnAStronglyClusteredMesh) {
    const std::vector<AxisOfMesh> axes = axesOf(clusteredMesh(6, 10.0));
    for (const AxisOfMesh& axis : axes)
        EXPECT_LE(worstRelativeError(widthsTheLibraryRebuilds(centreGapsForTheLibrary<float>(axis.widths, axis.gaps, axis.letter)), axis.widths), 1e-6)
            << "along " << axis.letter;
    const AxisOfMesh& x = axes.front();
    const double own = worstRelativeError(widthsTheLibraryRebuilds(x.gaps), x.widths);
    const double handedOver = worstRelativeError(widthsTheLibraryRebuilds(centreGapsForTheLibrary<float>(x.widths, x.gaps, 'x')), x.widths);
    EXPECT_GT(own, 10.0 * handedOver) << "the mesh's own gaps: " << own << ", the gaps handed over: " << handedOver;
}

/// A double precision run is exactly as it was before the option existed: the library gets the mesh's gaps untouched and keeps its own check.
TEST(LibraryAxisTest, InDoublePrecisionTheGapsAreHandedOverAsTheyAre) {
    const Mesh<double> mesh = Mesh<double>::generate(clusteredMesh(40, 3.0));
    EXPECT_EQ(centreGapsForTheLibrary<double>(mesh.cellWidths().y, mesh.centreGaps().y, 'y'), mesh.centreGaps().y);
    EXPECT_NO_THROW(makeFvmWidths<double>(centreGapsForTheLibrary<double>(mesh.cellWidths().x, mesh.centreGaps().x, 'x')));
}

TEST(LibraryAxisTest, AMeshWhoseGapsAreNotOneMoreThanItsWidthsIsRefused) {
    try {
        centreGapsForTheLibrary<float>(std::vector<float>{1, 1, 1}, std::vector<float>{0.5f, 1, 1}, 'z');
        FAIL() << "three cells with three gaps were accepted";
    } catch (const std::invalid_argument& refusal) {
        EXPECT_NE(std::string::npos, std::string(refusal.what()).find("along z an axis of 3 cells has 3 gaps between centres, not 4")) << refusal.what();
    }
}

TEST(LibraryAxisTest, ACellWithoutAPositiveWidthIsRefusedBySayingWhichAxisAndWhichCell) {
    const auto message = [](const std::vector<float>& widths, const std::vector<float>& gaps, char axis) {
        try {
            centreGapsForTheLibrary<float>(widths, gaps, axis);
        } catch (const std::runtime_error& refusal) {
            return std::string(refusal.what());
        }
        return std::string("accepted");
    };
    const std::string negative = message({1, -1, 1}, {0.5f, 0, 0, 0.5f}, 'y');
    EXPECT_NE(std::string::npos, negative.find("along y cell 2 of 3 has no usable width in single precision")) << negative;
    const std::string swallowed = message({1, 1e-9f, 1}, {0.5f, 0.5f, 0.5f, 0.5f}, 'x');
    EXPECT_NE(std::string::npos, swallowed.find("along x cell 2 of 3 has no usable width in single precision")) << swallowed;
}

// ------------------------------------------------------------------------------------------------------------------
// The mesh and the Fourier angles
// ------------------------------------------------------------------------------------------------------------------

/**
 * A mesh is found in double precision and rounded, never found in single precision: the narrow cells of a clustered mesh are
 * differences of positions, and found from 32-bit positions they would keep only a few digits.
 */
TEST(SinglePrecisionMeshTest, EveryNumberOfTheMeshIsTheDoublePrecisionNumberRounded) {
    for (const auto& [name, config] : clusteredMeshes()) {
        SCOPED_TRACE(name);
        const Mesh<double> exact = Mesh<double>::generate(config);
        const Mesh<float> rounded = Mesh<float>::generate(config);
        const auto expectRounded = [](const char* what, const XYZ<std::vector<double>>& exactValues, const XYZ<std::vector<float>>& roundedValues) {
            for (size_t axis = 0; axis < 3; ++axis) {
                ASSERT_EQ(exactValues[axis].size(), roundedValues[axis].size()) << what << " along axis " << axis;
                for (size_t i = 0; i < exactValues[axis].size(); ++i)
                    ASSERT_EQ((float)exactValues[axis][i], roundedValues[axis][i]) << what << " along axis " << axis << ", index " << i;
            }
        };
        expectRounded("cell widths", exact.cellWidths(), rounded.cellWidths());
        expectRounded("centre gaps", exact.centreGaps(), rounded.centreGaps());
        expectRounded("centres", exact.centres(), rounded.centres());
        expectRounded("nodes", exact.nodes(), rounded.nodes());
    }
}

TEST(FourierAngleTest, InDoublePrecisionTheAngleIsTheProductAsItIs) {
    for (double time : {0.0, 0.3, 17.25, 1e5})
        for (double frequency : {1.17114, 3.32, 250.0}) EXPECT_EQ(fourierAngle<double>(frequency, time), frequency * time);
}

/**
 * The cosine of a 32-bit number that is large is wrong in the first digit, since its spacing is then wider than a turn's fraction. So
 * in single precision the angle is found in double precision, reduced to a turn, and only then narrowed.
 */
TEST(FourierAngleTest, InSinglePrecisionTheAngleIsReducedToATurnInDoublePrecisionFirst) {
    const double turn = 2.0 * std::acos(-1.0);
    for (double time : {0.5, 100.0, 12345.678, 1e5, 1e6})
        for (double frequency : {1.17114, 3.32, 250.0}) {
            SCOPED_TRACE("frequency " + std::to_string(frequency) + ", time " + std::to_string(time));
            const float angle = fourierAngle<float>(frequency, time);
            EXPECT_GE(angle, 0.0f);
            EXPECT_LE(angle, (float)turn);
            const double exactCosine = std::cos(frequency * time), exactSine = std::sin(frequency * time);
            EXPECT_NEAR(std::cos(angle), exactCosine, 1e-6);
            EXPECT_NEAR(std::sin(angle), exactSine, 1e-6);
        }
}

// ------------------------------------------------------------------------------------------------------------------
// Runs
// ------------------------------------------------------------------------------------------------------------------

namespace {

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
    TemporaryFolder() : path_(std::filesystem::temp_directory_path() / ("cfd_single_precision_test_" + std::to_string(::getpid()))) {
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~TemporaryFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TemporaryFolder(const TemporaryFolder&) = delete;
    TemporaryFolder& operator=(const TemporaryFolder&) = delete;

    /// @return The path of the folder `name` inside this one, which a run will create.
    std::filesystem::path subfolder(const std::string& name) const { return path_ / name; }

private:
    std::filesystem::path path_;
};

/// @brief What a test asks of a run.
struct RunSettings {
    std::string precision;       ///< `single` or `double`.
    int cells;                   ///< Intervals along each axis.
    double clusteringStrength;   ///< The strength of the tanh clustering of the mesh.
    double timeToAdvance;        ///< numerics.delta_t; a number of time steps of 1e-4 and a half, so that the number of steps is not a matter of rounding.
    std::string restartFile;     ///< The restart file to resume from, or empty for a fresh start.
};

/// @return The text of a configuration file for the run `settings` asks for, with its files in `folder`.
std::string configText(const std::string& folder, const RunSettings& settings) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    const std::string cells = std::to_string(settings.cells);
    const std::string restart = settings.restartFile.empty() ? "" : R"(, "restart": { "resume_from_this_restart_file": ")" + settings.restartFile + R"(" })";
    return R"({
  "grid": { "grid_length_x": )" + cells + R"(, "grid_length_y": )" + cells + R"(, "grid_length_z": )" + cells + R"( },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "biot": 0.0, "prandtl": 0.054, "hartmann": 10.0 },
  "mesh": { "tanh_clustering_strength_for_all_axes": )" + std::to_string(settings.clusteringStrength) + R"( },
  "numerics": { "delta_t": )" + std::to_string(settings.timeToAdvance) + R"(, "stop_early_when_largest_residual_is_below": 0,
                "floating_point_precision": ")" + settings.precision + R"(" },
  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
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
    const SimulationConfig config = SimulationConfig::loadFromText(configText(folders.subfolder(name).string(), settings), "the test");
    FinishedRun run;
    run.folder = folders.subfolder(name);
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

} // namespace

/**
 * A run says which precision it computes in, on the terminal and at the top of Conv.out, and a double precision run, which is what
 * the original does, says nothing of it. Both leave the same files, and the 8-byte Conv.ddd is the same size in both, since it is
 * the original's format. The checkpoint is in the precision of the run.
 */
TEST(SinglePrecisionRunTest, ARunInEitherPrecisionRunsToTheEndSaysWhichItIsAndWritesFilesInThatPrecision) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun single = runOf(folders, "single", {"single", 6, 10.0, 5.5e-4, ""});
    const FinishedRun exact = runOf(folders, "double", {"double", 6, 10.0, 5.5e-4, ""});

    EXPECT_TRUE(contains(single.terminal, "Single precision")) << single.terminal;
    EXPECT_TRUE(contains(single.convOut, "Single precision")) << single.convOut;
    EXPECT_FALSE(contains(exact.terminal, "Single precision")) << exact.terminal;
    EXPECT_FALSE(contains(exact.convOut, "Single precision")) << exact.convOut;
    for (const FinishedRun* run : {&single, &exact}) {
        EXPECT_TRUE(contains(run->terminal, " Initial: Nu=")) << run->terminal;
        EXPECT_TRUE(contains(run->terminal, " Time integration lasted ")) << run->terminal;
        EXPECT_TRUE(contains(run->convOut, "          X mesh\n")) << run->convOut;
        EXPECT_EQ(serieOf(*run).size(), 6u);
    }

    EXPECT_EQ(CheckpointIO::inspect(single.checkpoint().string()).bytesPerNumber, 4);
    EXPECT_EQ(CheckpointIO::inspect(exact.checkpoint().string()).bytesPerNumber, 8);
    EXPECT_LT(std::filesystem::file_size(single.checkpoint()), std::filesystem::file_size(exact.checkpoint()));
    EXPECT_EQ(std::filesystem::file_size(single.folder / "Conv.ddd"), std::filesystem::file_size(exact.folder / "Conv.ddd"));
}

/**
 * The times of Serie.dat are those of the clock, which is in double precision in both runs and adds the same step the same number of
 * times, so they are the same to the last digit; a 32-bit clock would show them off in the 8th digit and worse as time went on.
 */
TEST(SinglePrecisionRunTest, TheClockOfASinglePrecisionRunIsTheClockOfADoublePrecisionRun) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const std::vector<SerieRow> single = serieOf(runOf(folders, "single", {"single", 6, 10.0, 5.5e-4, ""}));
    const std::vector<SerieRow> exact = serieOf(runOf(folders, "double", {"double", 6, 10.0, 5.5e-4, ""}));
    ASSERT_EQ(single.size(), exact.size());
    for (size_t step = 0; step < single.size(); ++step) EXPECT_EQ(single[step].time, exact[step].time) << "step " << step + 1;
}

/**
 * The same case in both precisions gives the same answer to the accuracy of 32-bit numbers. On a mildly clustered mesh, where the
 * narrowest cell is not tiny beside the cavity, that is far better than the bounds here, which are for catching a path that is
 * broken. The Nusselt number is nearly the conduction value and shows the heat equation; the kinetic energy shows the pressure solve,
 * and is the small difference of large forces, so it is held to less.
 */
TEST(SinglePrecisionRunTest, SinglePrecisionAgreesWithDoublePrecisionToTheAccuracyOfSinglePrecisionOnAModerateMesh) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const std::vector<SerieRow> single = serieOf(runOf(folders, "single", {"single", 12, 2.0, 2.05e-3, ""}));
    const std::vector<SerieRow> exact = serieOf(runOf(folders, "double", {"double", 12, 2.0, 2.05e-3, ""}));
    ASSERT_EQ(single.size(), exact.size());
    ASSERT_GE(single.size(), 20u);
    for (size_t step = 0; step < single.size(); ++step) {
        SCOPED_TRACE("step " + std::to_string(step + 1));
        ASSERT_TRUE(std::isfinite(single[step].kineticEnergy));
        ASSERT_TRUE(std::isfinite(single[step].nusselt));
        EXPECT_NEAR(single[step].nusselt, exact[step].nusselt, 1e-4 * std::fabs(exact[step].nusselt));
        EXPECT_NEAR(single[step].kineticEnergy, exact[step].kineticEnergy, 5e-2 * std::fabs(exact[step].kineticEnergy));
    }
}

/**
 * The strongest clustering that the original's settings reach, on a few cells, runs in single precision: the library accepts its
 * 32-bit gaps and the run does not produce a number that is not a number.
 */
TEST(SinglePrecisionRunTest, AStronglyClusteredMeshRunsInSinglePrecisionAndStaysFinite) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const std::vector<SerieRow> single = serieOf(runOf(folders, "single", {"single", 6, 10.0, 5.5e-4, ""}));
    ASSERT_EQ(single.size(), 6u);
    for (const SerieRow& row : single) {
        EXPECT_TRUE(std::isfinite(row.kineticEnergy));
        EXPECT_TRUE(std::isfinite(row.nusselt));
    }
}

/**
 * A checkpoint resumes in either precision. A single precision checkpoint holds its clock in 32 bits, so the clock the double
 * precision run starts from is the rounded one, and the first step ends one time step after it.
 */
TEST(SinglePrecisionRunTest, ASinglePrecisionCheckpointResumesInDoublePrecisionAndTheReverse) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const TemporaryFolder folders;
    const FinishedRun single = runOf(folders, "single", {"single", 6, 10.0, 5.5e-4, ""});
    const FinishedRun exact = runOf(folders, "double", {"double", 6, 10.0, 5.5e-4, ""});

    const FinishedRun doubleFromSingle = runOf(folders, "double_from_single", {"double", 6, 10.0, 2.5e-4, single.checkpoint().string()});
    const FinishedRun singleFromDouble = runOf(folders, "single_from_double", {"single", 6, 10.0, 2.5e-4, exact.checkpoint().string()});

    for (const FinishedRun* run : {&doubleFromSingle, &singleFromDouble}) {
        const std::vector<SerieRow> serie = serieOf(*run);
        ASSERT_EQ(serie.size(), 3u) << run->terminal;
        EXPECT_NEAR(std::stod(serie.front().time), 7e-4, 1e-9) << "the first step ends one step after the 6e-4 that the first run reached";
        EXPECT_NEAR(std::stod(serie.back().time), 9e-4, 1e-9);
    }
    EXPECT_EQ(CheckpointIO::inspect(doubleFromSingle.checkpoint().string()).bytesPerNumber, 8);
    EXPECT_EQ(CheckpointIO::inspect(singleFromDouble.checkpoint().string()).bytesPerNumber, 4);
}
