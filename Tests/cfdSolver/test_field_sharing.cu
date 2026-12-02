/**
 * @file test_field_sharing.cu
 * @brief GoogleTest verification of gpu.how_gpus_share_fields: the setting, the pool of copies that lets a GPU read a field that another GPU
 * holds, the memory that the estimate counts for the copies, and runs whose results do not depend on whether the GPUs read each other directly.
 *
 * The tests that need two GPUs skip themselves without them. Where the GPUs cannot read each other's memory, which the emulator imitates when
 * EMU_NO_PEER is set, the "direct" tests that need peer access skip themselves too.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "CfdSimulation.h"
#include "CfdTestHelpers.h"
#include "MachineResources.h"
#include "ResourceEstimate.h"
#include "SimulationConfig.h"
#include "SimulationConfigSchema.h"
#include "TimeStepper.h"
#include "fields/RemoteCopies.h"
#include "physics/Coefficients.h"
#include "setup/DeviceMesh.h"
#include "setup/GpuSolverSetup.h"
#include "setup/Mesh.h"

namespace {

using resource_estimate::Estimate;
using resource_estimate::GpuUse;
using resource_estimate::MachineResources;

/// @brief A folder in the temporary directory that is emptied and removed when the object goes.
class TemporaryFolder {
public:
    TemporaryFolder() : path_(std::filesystem::temp_directory_path() / ("cfd_field_sharing_test_" + std::to_string(::getpid()))) {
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

/// @return The number of CUDA devices; 0 if the query fails.
int deviceCount() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

/// @return Whether GPU 0 and GPU 1 can read each other's memory.
bool gpusReadEachOther() { return deviceCount() >= 2 && resource_estimate::gpusCanReadEachOther({0, 1}); }

/// @return The text of a file that gives what every file must give, with `more` after it: further entries, each beginning with a comma.
std::string requiredText(const std::string& more) {
    const std::string neumann = R"({ "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })";
    return R"({ "grid": { "grid_length_x": 8, "grid_length_y": 9, "grid_length_z": 10 },
        "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "biot": 0.0, "prandtl": 0.054, "hartmann": 10.0 },
        "numerics": { "delta_t": 0.002, "stop_early_when_largest_residual_is_below": 0 },
        "temperature": )" + neumann + R"(, "electric_potential": )" + neumann + more + " }";
}

/// @return The text with every run of white space replaced by one space, so that a phrase that the report wrapped can be found.
std::string unwrapped(const std::string& text) {
    std::istringstream words(text);
    std::string word, joined;
    while (words >> word) joined += (joined.empty() ? "" : " ") + word;
    return joined;
}

/// @return The text of a file.
std::string textOf(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/// @return A configuration of a small grid with the default split of the fields over two GPUs, and the way the GPUs share fields that `sharing` says.
SimulationConfig splitConfig(FieldSharing sharing) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(10, 12, 14);
    config.aspectRatio = 2.5;
    config.widthRatio = 0.4;
    config.grashof = 1000.0;
    config.hartmann = 10.0;
    config.timeStep = 1e-4;
    config.fieldSharing = sharing;
    return config;
}

/// @brief A run's mesh, fields and device meshes, built as CfdSimulation builds them.
template<typename Real>
struct Rig {
    explicit Rig(SimulationConfig configuration)
        : config(std::move(configuration)), coefficients(config), mesh(Mesh<Real>::generate(config)), meshes(mesh, config),
          fields(GpuSolverBuilder::build<Real>(config, coefficients, mesh)) {}

    SimulationConfig config;
    Coefficients<Real> coefficients;
    Mesh<Real> mesh;
    DeviceMeshes<Real> meshes;
    FlowFields<Real> fields;
};

/// @return The bytes of free memory on a GPU.
uint64_t freeBytesOf(int device) {
    EXPECT_EQ(cudaSetDevice(device), cudaSuccess);
    size_t free = 0, total = 0;
    EXPECT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
    return free;
}

/// @return Cells 1, 2, 3, ... of a field of `count` cells, shifted by `offset`, so that two fields differ.
std::vector<double> countingCells(size_t count, double offset) {
    std::vector<double> cells(count);
    for (size_t i = 0; i < count; ++i) cells[i] = offset + (double)i;
    return cells;
}

/// @return The cells of a view that is on a GPU, as the GPU holds them.
std::vector<double> cellsOf(const FieldView<double>& view, Handle& reader) {
    std::vector<double> cells(view.size());
    EXPECT_EQ(cudaSetDevice((int)reader.gpuIndex().index()), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(cells.data(), view.data(), cells.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    return cells;
}

/// @brief Two GPUs' worth of streams, and a field on each with known cells.
struct TwoFields {
    TwoFields()
        : on0(GpuIndex(0)), on1(GpuIndex(1)), extents(4, 5, 6), first(GpuField<double>::allocate(extents, on0)), second(GpuField<double>::allocate(extents, on1)) {
        first.upload(countingCells(120, 1.0), on0);
        second.upload(countingCells(120, 1000.0), on1);
        on0.synch();
        on1.synch();
    }

    Handle on0, on1;
    XYZ<int> extents;
    GpuField<double> first, second;
};

} // namespace

/// Each way of sharing decides about copies from what the machine says, and "copy" copies even where the GPUs can read each other.
TEST(FieldSharingTest, TheWayThatIsChosenAndWhatTheMachineAllowsDecideWhetherFieldsAreCopied) {
    EXPECT_TRUE(copiesFields(FieldSharing::Copy, true));
    EXPECT_TRUE(copiesFields(FieldSharing::Copy, false));
    EXPECT_FALSE(copiesFields(FieldSharing::Direct, true));
    EXPECT_FALSE(copiesFields(FieldSharing::Direct, false)) << "direct reading is attempted, and the run says why it cannot";
    EXPECT_FALSE(copiesFields(FieldSharing::Automatic, true));
    EXPECT_TRUE(copiesFields(FieldSharing::Automatic, false));
}

/// The file names the three ways, and its other spellings, and a file that does not name it shares automatically.
TEST(FieldSharingTest, TheSettingTakesEachWayByNameAndDefaultsToAutomatic) {
    EXPECT_EQ(SimulationConfig{}.fieldSharing, FieldSharing::Automatic);
    const auto sharingOf = [](const std::string& word) {
        return SimulationConfig::loadFromText(requiredText(R"(, "gpu": { "how_gpus_share_fields": ")" + word + R"(" })"), "the test").fieldSharing;
    };
    EXPECT_EQ(sharingOf("automatic"), FieldSharing::Automatic);
    EXPECT_EQ(sharingOf("auto"), FieldSharing::Automatic);
    EXPECT_EQ(sharingOf("direct"), FieldSharing::Direct);
    EXPECT_EQ(sharingOf("copy"), FieldSharing::Copy);
    EXPECT_EQ(sharingOf("staged"), FieldSharing::Copy);
    EXPECT_EQ(SimulationConfig::loadFromText(requiredText(""), "the test").fieldSharing, FieldSharing::Automatic);
}

/// A word that is not one of the ways is refused with a message that names the setting and what it allows.
TEST(FieldSharingTest, AnUnknownWayIsRefusedByNamingTheSettingAndTheChoices) {
    try {
        SimulationConfig::loadFromText(requiredText(R"(, "gpu": { "how_gpus_share_fields": "teleport" })"), "the test");
        FAIL() << "teleport is not a way";
    } catch (const std::exception& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("how_gpus_share_fields"), std::string::npos) << message;
        EXPECT_NE(message.find("copy"), std::string::npos) << message;
    }
}

/// A field on the reader's own GPU is read where it is, and so is every field when copies are not asked for.
TEST(RemoteCopiesTest, ANearFieldAndEveryFieldWithoutCopiesAreReadWhereTheyAre) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    RemoteCopies<double> copying(true, 120), notCopying(false, 120);
    EXPECT_EQ(copying.readableOn(fields.on0, fields.first.view()).data(), fields.first.view().data());
    EXPECT_EQ(notCopying.readableOn(fields.on0, fields.second.view()).data(), fields.second.view().data());
    EXPECT_FALSE(notCopying.copying());
    EXPECT_TRUE(copying.copying());
}

/// A field of another GPU is read from a copy on the reader's GPU that holds the same numbers, in either direction.
TEST(RemoteCopiesTest, AFarFieldIsReadFromACopyOnTheReadersGpuWithTheSameNumbers) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    RemoteCopies<double> copies(true, 120);
    const FieldView<double> onZero = copies.readableOn(fields.on0, fields.second.view());
    EXPECT_NE(onZero.data(), fields.second.view().data());
    EXPECT_EQ(onZero.extents().x, 4);
    EXPECT_EQ(cellsOf(onZero, fields.on0), countingCells(120, 1000.0));
    const FieldView<double> onOne = copies.readableOn(fields.on1, fields.first.view());
    EXPECT_EQ(cellsOf(onOne, fields.on1), countingCells(120, 1.0));
}

/// Asking twice for the same field answers with the same copy and takes no second one.
TEST(RemoteCopiesTest, AskingTwiceForOneFieldGivesTheCopyThatIsAlreadyThere) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    RemoteCopies<double> copies(true, 120);
    const double* once = copies.readableOn(fields.on0, fields.second.view()).data();
    EXPECT_EQ(copies.readableOn(fields.on0, fields.second.view()).data(), once);
}

/// After a release the memory is used again for the next field, and the new field's numbers are in it.
TEST(RemoteCopiesTest, ReleasingLetsTheNextFieldReuseTheMemoryAndTheNumbersAreTheNewFields) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    GpuField<double> third = GpuField<double>::allocate(fields.extents, fields.on1);
    third.upload(countingCells(120, 5000.0), fields.on1);
    fields.on1.synch();
    RemoteCopies<double> copies(true, 120);
    const double* first = copies.readableOn(fields.on0, fields.second.view()).data();
    const double* other = copies.readableOn(fields.on0, third.view()).data();
    EXPECT_NE(first, other) << "two fields in use at once need two places";
    copies.release();
    const FieldView<double> again = copies.readableOn(fields.on0, third.view());
    EXPECT_EQ(again.data(), first);
    EXPECT_EQ(cellsOf(again, fields.on0), countingCells(120, 5000.0));
}

/// A field that changes between two releases is copied again, so a copy is never stale.
TEST(RemoteCopiesTest, AFieldThatChangedAfterAReleaseIsCopiedAgain) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    RemoteCopies<double> copies(true, 120);
    EXPECT_EQ(cellsOf(copies.readableOn(fields.on0, fields.second.view()), fields.on0), countingCells(120, 1000.0));
    fields.second.upload(countingCells(120, 7.0), fields.on1);
    fields.on1.synch();
    copies.release();
    EXPECT_EQ(cellsOf(copies.readableOn(fields.on0, fields.second.view()), fields.on0), countingCells(120, 7.0));
}

/// @return The folder of a finished run of a small case that `sharing` says how to run, with every field on GPU 0 if `onOneGpu` and split as by default otherwise.
std::filesystem::path finishedRun(const TemporaryFolder& folders, const std::string& name, FieldSharing sharing, bool onOneGpu) {
    SimulationConfig config = SimulationConfig::loadFromText(requiredText(R"(, "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05,
        "initial_x_velocity_everywhere": 0.02, "initial_y_velocity_everywhere": -0.03, "initial_z_velocity_everywhere": 0.04, "initial_pressure_everywhere": 0.0 })"), "the test");
    config.outputDirectory = folders.inside(name).string();
    config.fieldSharing = sharing;
    if (onOneGpu)
        for (FieldGpuConfig* field : {&config.gpuTemperature, &config.gpuVelocity.x, &config.gpuVelocity.y, &config.gpuVelocity.z, &config.gpuPressure, &config.gpuPotential})
            field->device = 0;
    testing::internal::CaptureStdout();
    runSimulation(config);
    testing::internal::GetCapturedStdout();
    return folders.inside(name);
}

/// A run split over two GPUs gives the same files whether the GPUs read each other directly or copy, down to the last byte.
TEST(FieldSharingRunTest, ACopyingRunWritesTheFilesOfADirectRun) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    if (!gpusReadEachOther()) GTEST_SKIP() << "the GPUs cannot read each other, so there is no direct run to compare with";
    const TemporaryFolder folders;
    const std::filesystem::path direct = finishedRun(folders, "direct", FieldSharing::Direct, false), copied = finishedRun(folders, "copied", FieldSharing::Copy, false);
    for (const char* file : {"Serie.dat", "History.dat", "checkpoint.cfdc"}) {
        SCOPED_TRACE(file);
        ASSERT_FALSE(textOf(direct / file).empty());
        EXPECT_EQ(textOf(copied / file), textOf(direct / file));
    }
}

/// On any machine with two GPUs, a split run that copies leaves the flow of a run that has every field on one GPU and needs no copies.
TEST(FieldSharingRunTest, ASplitRunThatCopiesLeavesTheFlowOfARunOnOneGpu) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    const TemporaryFolder folders;
    const std::filesystem::path together = finishedRun(folders, "together", FieldSharing::Direct, true), copied = finishedRun(folders, "copied", FieldSharing::Copy, false);
    ASSERT_FALSE(textOf(together / "checkpoint.cfdc").empty());
    EXPECT_EQ(textOf(copied / "checkpoint.cfdc"), textOf(together / "checkpoint.cfdc"));
}

/// A run with the GPUs asked to read each other directly says why it stops where they cannot, and names the setting that fixes it.
TEST(FieldSharingRunTest, DirectReadingWhereTheGpusCannotReadEachOtherStopsWithAMessageThatNamesTheFix) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    if (gpusReadEachOther()) GTEST_SKIP() << "these GPUs can read each other, so direct reading works";
    EXPECT_THROW(Rig<double>(splitConfig(FieldSharing::Direct)), std::exception);
    try {
        Rig<double> rig(splitConfig(FieldSharing::Direct));
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("gpu.how_gpus_share_fields"), std::string::npos) << error.what();
    }
}

/// Where the GPUs cannot read each other, "automatic" copies and the step runs; this is the case that "automatic" exists for.
TEST(FieldSharingRunTest, AutomaticStepsRunWhereTheGpusCannotReadEachOther) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    Rig<double> rig(splitConfig(FieldSharing::Automatic));
    EXPECT_EQ(rig.fields.remote.copying(), !gpusReadEachOther());
    TimeStepper<double> stepper(rig.config, rig.coefficients, rig.meshes, rig.fields);
    EXPECT_NO_THROW(stepper.advance());
}

/// Copying every time step leaves the flow as a direct step does, when both run from the same flow.
TEST(FieldSharingRunTest, StepsThatCopyLeaveTheSameFlowAsStepsThatDoNot) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    if (!gpusReadEachOther()) GTEST_SKIP() << "the GPUs cannot read each other, so there is no direct step to compare with";
    Rig<double> direct(splitConfig(FieldSharing::Direct)), copied(splitConfig(FieldSharing::Copy));
    TimeStepper<double> directStepper(direct.config, direct.coefficients, direct.meshes, direct.fields);
    TimeStepper<double> copiedStepper(copied.config, copied.coefficients, copied.meshes, copied.fields);
    for (int step = 0; step < 3; ++step) {
        const Residuals<double> a = directStepper.advance(), b = copiedStepper.advance();
        EXPECT_EQ(a.temperature, b.temperature);
        EXPECT_EQ(a.velocity.x, b.velocity.x);
    }
    EXPECT_EQ(direct.fields.downloadCurrent().temperature.cells, copied.fields.downloadCurrent().temperature.cells);
}

/// The estimate counts, for each GPU, as many copies as it holds at the busiest moment of a step, each as large as the largest field.
TEST(FieldSharingEstimateTest, TheDefaultSplitNeedsThreeCopiesOnEachGpu) {
    const Estimate estimate = resource_estimate::estimate(splitConfig(FieldSharing::Copy));
    ASSERT_EQ(estimate.gpus.size(), 2u);
    const StaggeredGrid grid(splitConfig(FieldSharing::Copy));
    uint64_t largest = (uint64_t)grid.cellCentred().x * grid.cellCentred().y * grid.cellCentred().z;
    for (size_t axis = 0; axis < 3; ++axis) {
        const XYZ<int> e = grid.velocity(axis);
        largest = std::max<uint64_t>(largest, (uint64_t)e.x * e.y * e.z);
    }
    const XYZ<int> p = grid.potential();
    largest = std::max<uint64_t>(largest, (uint64_t)p.x * p.y * p.z);
    EXPECT_EQ(estimate.gpus[0].copyBytes, 3 * largest * sizeof(double)) << "GPU 0 reads the y velocity, the z velocity and the potential in the first part of a step";
    EXPECT_EQ(estimate.gpus[1].copyBytes, 3 * largest * sizeof(double)) << "GPU 1 reads the x velocity, the pressure and the temperature in the first part of a step";
}

/// Everything on one GPU needs no copies, whatever the setting.
TEST(FieldSharingEstimateTest, FieldsOnOneGpuNeedNoCopies) {
    SimulationConfig config = splitConfig(FieldSharing::Copy);
    for (FieldGpuConfig* field : {&config.gpuTemperature, &config.gpuVelocity.x, &config.gpuVelocity.y, &config.gpuVelocity.z, &config.gpuPressure, &config.gpuPotential})
        field->device = 0;
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 1u);
    EXPECT_EQ(estimate.gpus[0].copyBytes, 0u);
    EXPECT_EQ(estimate.gpus[0].totalWithCopies(), estimate.gpus[0].total());
}

/// The text of --check-config counts copies when they are asked for or the machine needs them, and leaves its text as it was otherwise.
TEST(FieldSharingEstimateTest, TheReportCountsCopiesExactlyWhenTheRunMakesThem) {
    const auto reportOf = [](FieldSharing sharing, std::optional<bool> machineReads) {
        MachineResources machine{2, {}, std::nullopt, "", std::nullopt, machineReads};
        return unwrapped(resource_estimate::render(resource_estimate::estimate(splitConfig(sharing)), machine));
    };
    const std::string phrase = "copies of the other GPUs' fields";
    EXPECT_EQ(reportOf(FieldSharing::Direct, false).find(phrase), std::string::npos);
    EXPECT_EQ(reportOf(FieldSharing::Automatic, true).find(phrase), std::string::npos);
    EXPECT_EQ(reportOf(FieldSharing::Automatic, std::nullopt).find(phrase), std::string::npos) << "unknown counts as able to read";
    EXPECT_NE(reportOf(FieldSharing::Automatic, false).find(phrase), std::string::npos);
    EXPECT_NE(reportOf(FieldSharing::Copy, true).find(phrase), std::string::npos);
    EXPECT_EQ(reportOf(FieldSharing::Direct, true), reportOf(FieldSharing::Automatic, true)) << "the text of a run without copies does not depend on how it was asked for";
}

/// The GPUs of a split run lose about the memory that the estimate counts for the copies once a step has made them.
TEST(FieldSharingEstimateTest, TheCopiesTakeTheMemoryTheEstimateCounts) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    SimulationConfig config = splitConfig(FieldSharing::Copy);
    config.gridIntervals = XYZ<int>(48, 48, 48);
    const Estimate estimate = resource_estimate::estimate(config);
    Rig<double> rig(config);
    const uint64_t before0 = freeBytesOf(0), before1 = freeBytesOf(1);
    TimeStepper<double> stepper(rig.config, rig.coefficients, rig.meshes, rig.fields);
    stepper.advance();
    stepper.advance();
    const uint64_t taken0 = before0 - freeBytesOf(0), taken1 = before1 - freeBytesOf(1);
    constexpr uint64_t slack = 64ull << 20;
    EXPECT_GE((double)taken0, 0.9 * (double)estimate.gpus[0].copyBytes);
    EXPECT_LE(taken0, estimate.gpus[0].copyBytes + slack);
    EXPECT_GE((double)taken1, 0.9 * (double)estimate.gpus[1].copyBytes);
    EXPECT_LE(taken1, estimate.gpus[1].copyBytes + slack);
}
