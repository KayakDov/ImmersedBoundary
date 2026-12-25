/**
 * @file RemoteCopiesTest.cu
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

#include "BuiltRun.h"
#include "CfdSimulation.h"
#include "CfdTestHelpers.h"
#include "resources/MachineResources.h"
#include "resources/ResourceEstimate.h"
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "TimeStepper.h"
#include "fields/RemoteCopies.h"
#include "physics/Coefficients.h"
#include "setup/DeviceMesh.h"
#include "setup/GpuSolverSetup.h"
#include "setup/Mesh.h"
#include "common/FileText.h"
#include "common/TextChecks.h"
#include "CfdTestCudaHelpers.cuh"
#include "common/TemporaryFolder.h"
#include "common/CapturedStreams.h"
#include "ConfigInFolder.h"

namespace {

using cfd_configs::configInFolder;
using cfdtest::freeBytesOf;
using resource_estimate::Estimate;
using resource_estimate::GpuUse;
using resource_estimate::MachineResources;
using resource_estimate::countGpus;
using test_files::TemporaryFolder;
using test_files::textOf;
using test_streams::printedBy;
using test_text::flat;

/// What the names of the folders that the tests of this file make start with.
constexpr const char* kFolderName = "cfd_field_sharing_test_";

/// @return Whether GPU 0 and GPU 1 can read each other's memory.
bool gpusReadEachOther() { return countGpus() >= 2 && resource_estimate::gpusCanReadEachOther({0, 1}); }

/// @return The text of a file that gives what every file must give, with `more` after it: further entries, each beginning with a comma.
std::string requiredText(const std::string& more) {
    const std::string neumann = R"({ "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })";
    return R"({ "grid_length": { "x": 8, "y": 9, "z": 10 },
        "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
        "numerics": { "total_time": 0.002, "stop_early_when_largest_residual_is_below": 0 },
        "temperature_boundary": )" + neumann + R"(, "electric_potential_boundary": )" + neumann + more + " }";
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

/// @return Cells 1, 2, 3, ... of a field of `count` cells, shifted by `offset`, so that two fields differ.
std::vector<double> countingCells(size_t count, double offset) {
    std::vector<double> cells(count);
    for (size_t i = 0; i < count; ++i) cells[i] = offset + (double)i;
    return cells;
}

/// @return The cells of a view that is on a GPU, as the GPU holds them; the thread stays on the GPU it was using.
std::vector<double> cellsOf(const FieldView<double>& view, Handle& reader) {
    std::vector<double> cells(view.size());
    GpuIndex::switchDevice(reader.gpuIndex(), [&] {
        EXPECT_EQ(cudaMemcpy(cells.data(), view.data(), cells.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    });
    return cells;
}

/// @brief Two GPUs' worth of streams, and a field on each with known cells.
struct TwoFields {
    /// @brief Makes a field of known cells on each of the first two GPUs, and waits until the cells are there.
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

/// The file names the three ways, and a file that does not name it shares automatically.
TEST(FieldSharingTest, TheSettingTakesEachWayByNameAndDefaultsToAutomatic) {
    EXPECT_EQ(SimulationConfig{}.fieldSharing, FieldSharing::Automatic);
    const auto sharingOf = [](const std::string& word) {
        return SimulationConfig::loadFromText(requiredText(R"(, "gpu": { "how_gpus_share_fields": ")" + word + R"(" })"), "the test").fieldSharing;
    };
    EXPECT_EQ(sharingOf("automatic"), FieldSharing::Automatic);
    EXPECT_EQ(sharingOf("direct"), FieldSharing::Direct);
    EXPECT_EQ(sharingOf("copy"), FieldSharing::Copy);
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
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    RemoteCopies<double> copying(true), notCopying(false);
    EXPECT_EQ(copying.readableOn(fields.on0, fields.first).data(), fields.first.view().data());
    EXPECT_EQ(notCopying.readableOn(fields.on0, fields.second).data(), fields.second.view().data());
    EXPECT_FALSE(notCopying.copying());
    EXPECT_TRUE(copying.copying());
}

/// A field of another GPU is read from a copy on the reader's GPU that holds the same numbers, in either direction.
TEST(RemoteCopiesTest, AFarFieldIsReadFromACopyOnTheReadersGpuWithTheSameNumbers) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    RemoteCopies<double> copies(true);
    const FieldView<double> onZero = copies.readableOn(fields.on0, fields.second);
    EXPECT_NE(onZero.data(), fields.second.view().data());
    EXPECT_EQ(onZero.extents().x, 4);
    EXPECT_EQ(cellsOf(onZero, fields.on0), countingCells(120, 1000.0));
    const FieldView<double> onOne = copies.readableOn(fields.on1, fields.first);
    EXPECT_EQ(cellsOf(onOne, fields.on1), countingCells(120, 1.0));
}

/// Asking twice for the same field answers with the same copy and takes no second one.
TEST(RemoteCopiesTest, AskingTwiceForOneFieldGivesTheCopyThatIsAlreadyThere) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    RemoteCopies<double> copies(true);
    const double* once = copies.readableOn(fields.on0, fields.second).data();
    EXPECT_EQ(copies.readableOn(fields.on0, fields.second).data(), once);
}

/// After a release the memory is used again for the next field, and the new field's numbers are in it.
TEST(RemoteCopiesTest, ReleasingLetsTheNextFieldReuseTheMemoryAndTheNumbersAreTheNewFields) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    GpuField<double> third = GpuField<double>::allocate(fields.extents, fields.on1);
    third.upload(countingCells(120, 5000.0), fields.on1);
    fields.on1.synch();
    RemoteCopies<double> copies(true);
    const double* first = copies.readableOn(fields.on0, fields.second).data();
    const double* other = copies.readableOn(fields.on0, third).data();
    EXPECT_NE(first, other) << "two fields in use at once need two places";
    copies.release();
    const FieldView<double> again = copies.readableOn(fields.on0, third);
    EXPECT_EQ(again.data(), first);
    EXPECT_EQ(cellsOf(again, fields.on0), countingCells(120, 5000.0));
}

/// A field that changes between two releases is copied again, so a copy is never stale.
TEST(RemoteCopiesTest, AFieldThatChangedAfterAReleaseIsCopiedAgain) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    TwoFields fields;
    RemoteCopies<double> copies(true);
    EXPECT_EQ(cellsOf(copies.readableOn(fields.on0, fields.second), fields.on0), countingCells(120, 1000.0));
    fields.second.upload(countingCells(120, 7.0), fields.on1);
    fields.on1.synch();
    copies.release();
    EXPECT_EQ(cellsOf(copies.readableOn(fields.on0, fields.second), fields.on0), countingCells(120, 7.0));
}

/// @return The folder of a finished run of a small case that `sharing` says how to run, with every field on GPU 0 if `onOneGpu` and split as by default otherwise.
std::filesystem::path finishedRun(const TemporaryFolder& folders, const std::string& name, FieldSharing sharing, bool onOneGpu) {
    SimulationConfig config = configInFolder(folders.inside(name).string(), requiredText(R"(, "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
        "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 })"));
    config.fieldSharing = sharing;
    if (onOneGpu)
        for (FieldGpuConfig* field : {&config.gpuTemperature, &config.gpuVelocity.x, &config.gpuVelocity.y, &config.gpuVelocity.z, &config.gpuPressure, &config.gpuPotential})
            field->device = 0;
    printedBy([&] { runSimulation(config); });
    return folders.inside(name);
}

/// A run split over two GPUs gives the same files whether the GPUs read each other directly or copy, down to the last byte.
TEST(FieldSharingRunTest, ACopyingRunWritesTheFilesOfADirectRun) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    if (!gpusReadEachOther()) GTEST_SKIP() << "the GPUs cannot read each other, so there is no direct run to compare with";
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path direct = finishedRun(folders, "direct", FieldSharing::Direct, false), copied = finishedRun(folders, "copied", FieldSharing::Copy, false);
    for (const char* file : {"Serie.dat", "History.dat", "checkpoint.cfdc"}) {
        SCOPED_TRACE(file);
        ASSERT_FALSE(textOf(direct / file).empty());
        EXPECT_EQ(textOf(copied / file), textOf(direct / file));
    }
}

/// On any machine with two GPUs, a split run that copies leaves the flow of a run that has every field on one GPU and needs no copies.
TEST(FieldSharingRunTest, ASplitRunThatCopiesLeavesTheFlowOfARunOnOneGpu) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path together = finishedRun(folders, "together", FieldSharing::Direct, true), copied = finishedRun(folders, "copied", FieldSharing::Copy, false);
    ASSERT_FALSE(textOf(together / "checkpoint.cfdc").empty());
    EXPECT_EQ(textOf(copied / "checkpoint.cfdc"), textOf(together / "checkpoint.cfdc"));
}

/// A run with the GPUs asked to read each other directly says why it stops where they cannot, and names the setting that fixes it.
TEST(FieldSharingRunTest, DirectReadingWhereTheGpusCannotReadEachOtherStopsWithAMessageThatNamesTheFix) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    if (gpusReadEachOther()) GTEST_SKIP() << "these GPUs can read each other, so direct reading works";
    EXPECT_THROW(cfdtest::BuiltRun<double>(splitConfig(FieldSharing::Direct)), std::exception);
    try {
        cfdtest::BuiltRun<double> rig(splitConfig(FieldSharing::Direct));
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("gpu.how_gpus_share_fields"), std::string::npos) << error.what();
    }
}

/// Where the GPUs cannot read each other, "automatic" copies and the step runs; this is the case that "automatic" exists for.
TEST(FieldSharingRunTest, AutomaticStepsRunWhereTheGpusCannotReadEachOther) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    cfdtest::BuiltRun<double> rig(splitConfig(FieldSharing::Automatic));
    EXPECT_EQ(rig.fields.remote.copying(), !gpusReadEachOther());
    TimeStepper<double> stepper(rig.config, rig.coefficients, rig.meshes, rig.fields);
    EXPECT_NO_THROW(stepper.advance(true));
}

/// Copying every time step leaves the flow as a direct step does, when both run from the same flow.
TEST(FieldSharingRunTest, StepsThatCopyLeaveTheSameFlowAsStepsThatDoNot) {
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    if (!gpusReadEachOther()) GTEST_SKIP() << "the GPUs cannot read each other, so there is no direct step to compare with";
    cfdtest::BuiltRun<double> direct(splitConfig(FieldSharing::Direct)), copied(splitConfig(FieldSharing::Copy));
    TimeStepper<double> directStepper(direct.config, direct.coefficients, direct.meshes, direct.fields);
    TimeStepper<double> copiedStepper(copied.config, copied.coefficients, copied.meshes, copied.fields);
    for (int step = 0; step < 3; ++step) {
        const Residuals<double> a = directStepper.advance(true).value(), b = copiedStepper.advance(true).value();
        EXPECT_EQ(a.temperature, b.temperature);
        EXPECT_EQ(a.velocity.x, b.velocity.x);
    }
    EXPECT_EQ(direct.fields.downloadCurrent().temperature.cells, copied.fields.downloadCurrent().temperature.cells);
}

/// @return The cells of a field with these extents.
uint64_t cellsOf(const XYZ<int>& extents) { return (uint64_t)extents.x * (uint64_t)extents.y * (uint64_t)extents.z; }

/// The estimate counts, for each GPU, a copy of every field of the other GPU that its kernels read, each as large as the field it copies.
TEST(FieldSharingEstimateTest, TheDefaultSplitNeedsACopyOfEachFieldTheOtherGpuHolds) {
    const SimulationConfig config = splitConfig(FieldSharing::Copy);
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 2u);
    const StaggeredGrid grid(config);
    const uint64_t vx = cellsOf(grid.velocity(0)), vy = cellsOf(grid.velocity(1)), vz = cellsOf(grid.velocity(2));
    const uint64_t centred = cellsOf(grid.cellCentred());
    EXPECT_EQ(estimate.gpus[0].copyBytes, (vy + 2 * centred) * sizeof(double)) << "GPU 0 reads the y velocity, the pressure and the temperature";
    EXPECT_EQ(estimate.gpus[1].copyBytes, (vx + vz) * sizeof(double)) << "GPU 1 reads the x and z velocity";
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

/// The report of a file that says to check it counts copies when they are asked for or the machine needs them, and leaves its text as it was otherwise.
TEST(FieldSharingEstimateTest, TheReportCountsCopiesExactlyWhenTheRunMakesThem) {
    const auto reportOf = [](FieldSharing sharing, std::optional<bool> machineReads) {
        MachineResources machine{2, {}, std::nullopt, "", std::nullopt, machineReads};
        return flat(resource_estimate::render(resource_estimate::estimate(splitConfig(sharing)), machine));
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
    if (countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    SimulationConfig config = splitConfig(FieldSharing::Copy);
    config.gridIntervals = XYZ<int>(48, 48, 48);
    const Estimate estimate = resource_estimate::estimate(config);
    cfdtest::BuiltRun<double> rig(config);
    const uint64_t before0 = freeBytesOf(0), before1 = freeBytesOf(1);
    TimeStepper<double> stepper(rig.config, rig.coefficients, rig.meshes, rig.fields);
    stepper.advance(true);
    stepper.advance(true);
    const uint64_t taken0 = before0 - freeBytesOf(0), taken1 = before1 - freeBytesOf(1);
    constexpr uint64_t slack = 64ull << 20;
    EXPECT_GE((double)taken0, 0.9 * (double)estimate.gpus[0].copyBytes);
    EXPECT_LE(taken0, estimate.gpus[0].copyBytes + slack);
    EXPECT_GE((double)taken1, 0.9 * (double)estimate.gpus[1].copyBytes);
    EXPECT_LE(taken1, estimate.gpus[1].copyBytes + slack);
}
