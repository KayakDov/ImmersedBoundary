/**
 * @file test_resource_estimate.cpp
 * @brief GoogleTest verification of what `cfdSolver --check-config` says a run will need (ResourceEstimate.h) and of how
 * `cfdSolver --measure-speed` reports a rehearsal (SpeedMeasurement.h): the arithmetic of GPU memory, computer memory, disk space and
 * time steps, and the words of the report that put those figures beside what the computer has.
 *
 * Nothing here needs a GPU. Every expected figure is worked out by hand from the layout of the arrays and of the files, as the comments say,
 * and not by calling the function that is under test. That the figures are what a real run allocates and writes is the business of
 * test_resource_estimate_runs.cu, which runs the program.
 *
 * The figures of the first grid, 4 by 4 by 4 intervals, so 5 by 5 by 5 cells at the centres:
 *  - temperature and pressure: 125 cells each; the x, y and z velocities: 100 cells each (one fewer along their own axis); the potential: 4 x 5 x 4 = 80 cells.
 *  - the program's arrays: the temperature and each velocity component hold 3 (the solution, the right-hand side and the second time level), the
 *    pressure holds 3 (the solution, the right-hand side and the pressure correction) and the potential holds 2: 3 x 125 + 3 x 3 x 100 + 3 x 125 + 2 x 80 = 1810 cells.
 *  - a solver keeps, along each axis of length n, an n by (2n + 1) array: the eigenvectors, their inverse and the eigenvalues. For the cells at the
 *    centres that is 3 x 5 x 11 = 165, for a velocity 4 x 9 + 2 x 5 x 11 = 146, and for the potential 2 x 4 x 9 + 5 x 11 = 127; over the six fields 895 cells.
 *  - the mesh: along x the cell widths (n + 1 = 5), the gaps between centres (n + 2 = 6) and the conduction profile (n + 3 = 7), and along y and z the same
 *    without the profile: 18 + 11 + 11 = 40 cells.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "ConfigCommands.h"
#include "ResourceEstimate.h"
#include "SimulationConfig.h"
#include "SimulationConfigSchema.h"
#include "SpeedMeasurement.h"
#include "fields/StaggeredGrid.h"
#include "output/RunLog.h"
#include "output/Tecplot.h"
#include "setup/AverageFlow.h"
#include "setup/CheckpointIO.h"
#include "setup/ConvDdd.h"

using namespace resource_estimate;

namespace {

/// @return Whether `text` contains `part`.
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

/// @return `text` with every run of spaces and line breaks made into one space, so that a phrase can be looked for where the report broke a line in it.
std::string flat(const std::string& text) {
    std::istringstream words(text);
    std::string word, joined;
    while (words >> word) joined += (joined.empty() ? "" : " ") + word;
    return joined;
}

/// @return Whether the report `text` says `part`, wherever it broke its lines.
bool says(const std::string& text, const std::string& part) { return contains(flat(text), flat(part)); }

/// @return The lines of `text`, without their line breaks.
std::vector<std::string> linesOf(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

/// @return A configuration for a grid of these intervals with every field on GPU 0, and everything else as the program has it unless a test changes it.
SimulationConfig configOf(const XYZ<int>& intervals) {
    SimulationConfig config;
    config.gridIntervals = intervals;
    config.gpuTemperature = FieldGpuConfig{0, true};
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{0, true}, FieldGpuConfig{0, true}, FieldGpuConfig{0, true});
    config.gpuPressure = FieldGpuConfig{0, false};
    config.gpuPotential = FieldGpuConfig{0, false};
    return config;
}

/// @return The row of the estimate's files whose name begins with `beginning`; the test fails if there is none, or more than one.
const FileUse& fileRow(const Estimate& estimate, const std::string& beginning) {
    static const FileUse none{"", "", 0, 0, true};
    const FileUse* found = nullptr;
    for (const FileUse& file : estimate.files) {
        if (file.name.rfind(beginning, 0) != 0) continue;
        EXPECT_EQ(found, nullptr) << "two rows begin with " << beginning;
        found = &file;
    }
    EXPECT_NE(found, nullptr) << "no row begins with " << beginning;
    return found ? *found : none;
}

/// @return Whether the estimate has a row of files whose name begins with `beginning`.
bool hasFileRow(const Estimate& estimate, const std::string& beginning) {
    return std::any_of(estimate.files.begin(), estimate.files.end(), [&](const FileUse& file) { return file.name.rfind(beginning, 0) == 0; });
}

/// @return The GPU's entry; the test fails if the estimate has none for it.
const GpuUse& gpuRow(const Estimate& estimate, int device) {
    static const GpuUse none{-1, {}, 0, 0, 0, 0};
    for (const GpuUse& gpu : estimate.gpus)
        if (gpu.device == device) return gpu;
    ADD_FAILURE() << "no entry for GPU " << device;
    return none;
}

/// @return What a computer with `gpus` and the given host memory and disk space has.
MachineResources machineWith(int gpuCount, const std::vector<GpuMemory>& gpus, std::optional<uint64_t> hostAvailable, std::optional<uint64_t> diskFree) {
    return {gpuCount, gpus, hostAvailable, "/data/runs", diskFree};
}

constexpr uint64_t kPlentiful = 1ull << 40; ///< A terabyte, more than any test asks for.

/// @return A computer with one GPU of the given free memory, and plenty of everything else.
MachineResources oneGpu(uint64_t freeBytes) { return machineWith(1, {{0, "Test GPU", freeBytes, freeBytes + (1ull << 30)}}, kPlentiful, kPlentiful); }

/**
 * @brief Expects every setting named in `text` to exist.
 *
 * A word is taken as the name of a setting when it joins a section's name to a setting's name with a dot, as `numerics.delta_t` does, or when it has the
 * long snake-case shape that the settings have; the first kind must be a setting's path or a section's, and the second a setting's name.
 */
void expectSettingNamesToExist(const std::string& text) {
    std::set<std::string> paths, names, sections, firstParts;
    for (const config_schema::Setting& setting : config_schema::allSettings()) {
        paths.insert(setting.path());
        names.insert(setting.name);
    }
    for (const config_schema::SectionInfo& section : config_schema::allSections()) {
        sections.insert(section.path);
        firstParts.insert(section.path.substr(0, section.path.find('.')));
    }
    const std::regex dotted("\\b([a-z][a-z_]*(?:\\.[a-z][a-z_]*)+)\\b");
    for (std::sregex_iterator it(text.begin(), text.end(), dotted), end; it != end; ++it) {
        const std::string token = (*it)[1];
        if (!firstParts.count(token.substr(0, token.find('.')))) continue;
        EXPECT_TRUE(paths.count(token) || sections.count(token)) << token << " is not a setting or a section";
    }
    const std::regex longName("\\b[a-z][a-z0-9]*(?:_[a-z0-9]+){2,}\\b");
    for (std::sregex_iterator it(text.begin(), text.end(), longName), end; it != end; ++it)
        EXPECT_TRUE(names.count((*it)[0])) << (*it)[0] << " is not the name of a setting";
}

/// @brief Expects no line of `text` to be longer than a terminal that is 100 columns wide.
void expectLinesToFit(const std::string& text) {
    for (const std::string& line : linesOf(text)) EXPECT_LE(line.size(), 100u) << line;
}

} // namespace

TEST(ResourceEstimateTest, HumanBytesWritesBinaryUnitsWithThreeSignificantDigits) {
    EXPECT_EQ(humanBytes(0), "0 B");
    EXPECT_EQ(humanBytes(1), "1 B");
    EXPECT_EQ(humanBytes(1023), "1023 B");
    EXPECT_EQ(humanBytes(1024), "1.00 KiB");
    EXPECT_EQ(humanBytes(1536), "1.50 KiB");
    EXPECT_EQ(humanBytes(10 * 1024), "10.0 KiB");
    EXPECT_EQ(humanBytes(100 * 1024), "100 KiB");
    EXPECT_EQ(humanBytes(1024 * 1024), "1.00 MiB");
    EXPECT_EQ(humanBytes(70ull * 1024 * 1024 + 300 * 1024), "70.3 MiB");
    EXPECT_EQ(humanBytes(5ull * 1024 * 1024 * 1024), "5.00 GiB");
    EXPECT_EQ(humanBytes(3ull << 40), "3.00 TiB");
    EXPECT_EQ(humanBytes(1ull << 50), "1.00 PiB");
}

TEST(ResourceEstimateTest, HumanBytesWritesTenAndAHundredWithTheDigitsOfTheirOwnWidth) {
    EXPECT_EQ(humanBytes(10234), "9.99 KiB") << "9.994 KiB has two decimals";
    EXPECT_EQ(humanBytes(10235), "10.0 KiB") << "9.995 KiB would be 10.00 with two decimals, which is four digits";
    EXPECT_EQ(humanBytes(102348), "99.9 KiB") << "99.949 KiB has one decimal";
    EXPECT_EQ(humanBytes(102349), "100 KiB") << "99.950 KiB would be 100.0 with one decimal, which is four digits";
}

TEST(ResourceEstimateTest, HumanBytesStepsUpToTheNextUnitInsteadOfWritingFourDigits) {
    EXPECT_EQ(humanBytes(1024 * 1024 - 1), "1.00 MiB") << "1023.999 KiB would read as 1024 KiB";
    EXPECT_EQ(humanBytes(1024 * 1023 + 512), "1.00 MiB") << "1023.5 KiB rounds to 1024";
    EXPECT_EQ(humanBytes(1024 * 1023 + 511), "1023 KiB");
    EXPECT_EQ(humanBytes(std::numeric_limits<uint64_t>::max()), "16384 PiB") << "there is no larger unit to step up to";
}

TEST(ResourceEstimateTest, HumanDurationChoosesTheUnitAPersonReads) {
    EXPECT_EQ(humanDuration(0.0), "0.00 ms");
    EXPECT_EQ(humanDuration(0.000512), "0.51 ms");
    EXPECT_EQ(humanDuration(0.00512), "5.12 ms");
    EXPECT_EQ(humanDuration(0.0512), "51.2 ms");
    EXPECT_EQ(humanDuration(0.512), "512 ms");
    EXPECT_EQ(humanDuration(0.09994), "99.9 ms") << "99.94 ms has one decimal";
    EXPECT_EQ(humanDuration(0.09996), "100 ms") << "99.96 ms would be 100.0 with one decimal, which is four digits";
    EXPECT_EQ(humanDuration(9.994), "9.99 s");
    EXPECT_EQ(humanDuration(9.996), "10.0 s") << "10.00 s would be four digits";
    EXPECT_EQ(humanDuration(0.9996), "1.00 s") << "999.6 ms would read as 1000 ms";
    EXPECT_EQ(humanDuration(1.84), "1.84 s");
    EXPECT_EQ(humanDuration(51.2), "51.2 s");
    EXPECT_EQ(humanDuration(59.96), "1.00 min") << "59.96 s would read as 60.0 s";
    EXPECT_EQ(humanDuration(270.0), "4.50 min");
    EXPECT_EQ(humanDuration(3.2 * 3600.0), "3.20 h");
    EXPECT_EQ(humanDuration(86400.0), "1.00 days") << "23.95 hours and more are written in days";
    EXPECT_EQ(humanDuration(2.1 * 86400.0), "2.10 days");
    EXPECT_EQ(humanDuration(400.0 * 86400.0), "400 days");
}

TEST(ResourceEstimateTest, StepsAreCountedAsTheRunCountsThemNotAsAQuotient) {
    EXPECT_EQ(stepsOfARun(0.1, 1e-4), 1000);
    EXPECT_EQ(stepsOfARun(5.5e-4, 1e-4), 6) << "the sixth step is the first whose clock is not below the end time";
    EXPECT_EQ(stepsOfARun(1.5e-4, 1e-4), 2);
    EXPECT_EQ(stepsOfARun(1.0, 0.25), 4);
    EXPECT_EQ(stepsOfARun(1.0, 0.5), 2);
    EXPECT_EQ(stepsOfARun(0.3, 0.1), 3) << "0.1 + 0.1 + 0.1 is 0.30000000000000004, which is not below 0.3";
    EXPECT_EQ(stepsOfARun(0.3, 1e-4), 3001) << "3000 additions of 1e-4 give a clock just below 0.3, so the run takes a 3001st step; the quotient 0.3 / 1e-4 is 2999.9999999999995, "
                                               "and a run of some thousands of steps is stepped through to be counted, not counted by its quotient";
    EXPECT_EQ(stepsOfARun(0.0025, 1e-4), 26) << "25 additions of 1e-4 give 0.0024999999999999996, which is below 0.0025, so the run takes a 26th step; the quotient 0.0025 / 1e-4 is 25";
}

TEST(ResourceEstimateTest, ARunTakesAtLeastOneStepWhateverItsDuration) {
    EXPECT_EQ(stepsOfARun(0.0, 1e-4), 1) << "the run steps, then looks at the clock";
    EXPECT_EQ(stepsOfARun(1e-4, 1e-4), 1);
    EXPECT_EQ(stepsOfARun(1e-9, 1e-4), 1);
}

TEST(ResourceEstimateTest, AVeryLongRunIsCountedByItsQuotient) {
    const long long steps = stepsOfARun(1e9, 1e-4);
    EXPECT_NEAR((double)steps, 1e13, 1e13 * 1e-9) << "ten trillion steps are not stepped through to be counted";
}

TEST(ResourceEstimateTest, TheStepLimitCapsTheCountWhenTheRunEnforcesIt) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.steps, 1000);
    EXPECT_FALSE(estimate.stopsAtStepLimit);

    config.maxIterations = 50;
    estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.steps, 1000) << "a limit that the run does not enforce stops nothing, as in the original";
    EXPECT_FALSE(estimate.stopsAtStepLimit);

    config.enforceMaxIterations = true;
    estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.steps, 50);
    EXPECT_TRUE(estimate.stopsAtStepLimit);

    config.maxIterations = 5000;
    estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.steps, 1000) << "a limit above the number of steps changes nothing";
    EXPECT_FALSE(estimate.stopsAtStepLimit);
}

TEST(ResourceEstimateTest, GpuMemoryOfASmallGridIsTheSumOfItsArrays) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 1u);
    const GpuUse& gpu = estimate.gpus[0];
    EXPECT_EQ(gpu.device, 0);
    EXPECT_EQ(gpu.holds, (std::vector<std::string>{"gpu.temperature", "gpu.velocity_x", "gpu.velocity_y", "gpu.velocity_z", "gpu.pressure", "gpu.electric_potential"}));
    EXPECT_EQ(gpu.fieldBytes, 1810u * 8u);
    EXPECT_EQ(gpu.solverBytes, 895u * 8u);
    EXPECT_EQ(gpu.meshBytes, 40u * 8u);
    EXPECT_EQ(gpu.averageBytes, 0u);
    EXPECT_EQ(gpu.total(), 21960u);
}

TEST(ResourceEstimateTest, SinglePrecisionHalvesEveryFigureOfGpuMemory) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.precision = Precision::Single;
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 1u);
    EXPECT_EQ(estimate.precision, Precision::Single);
    EXPECT_EQ(estimate.gpus[0].fieldBytes, 1810u * 4u);
    EXPECT_EQ(estimate.gpus[0].solverBytes, 895u * 4u);
    EXPECT_EQ(estimate.gpus[0].meshBytes, 40u * 4u);
    EXPECT_EQ(estimate.gpus[0].total(), 10980u);
}

/// A grid of 3 by 4 by 5 intervals tells the axes apart. Cells at the centres: 4 x 5 x 6 = 120. Velocity: x 3 x 5 x 6 = 90, y 4 x 4 x 6 = 96, z 4 x 5 x 5 = 100.
/// Potential 3 x 5 x 5 = 75. Arrays: 3 x 120 + 3 x (90 + 96 + 100) + 3 x 120 + 2 x 75 = 1728. Solver cells, by field: 169, 154, 150, 146, 169, 131 = 919.
/// Mesh: 6 + 9 + 11 + 13 = 39 cells.
TEST(ResourceEstimateTest, AGridWhoseAxesDifferGivesTheFiguresOfItsOwnAxes) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(3, 4, 5)));
    ASSERT_EQ(estimate.gpus.size(), 1u);
    EXPECT_EQ(estimate.gpus[0].fieldBytes, 1728u * 8u);
    EXPECT_EQ(estimate.gpus[0].solverBytes, 919u * 8u);
    EXPECT_EQ(estimate.gpus[0].meshBytes, 39u * 8u);
    EXPECT_EQ(estimate.gpus[0].total(), 21488u);
}

/// With the temperature and the pressure on GPU 0, the x and y velocities on GPU 1, and the z velocity and the potential on GPU 2, each GPU holds its own
/// fields and its own copy of the mesh: GPU 0 (375 + 375) x 8 = 6000, 2640 and 320 bytes; GPU 1 (300 + 300) x 8 = 4800, 2336 and 320; GPU 2 (300 + 160) x 8 = 3680, 2184 and 320.
TEST(ResourceEstimateTest, FieldsOnDifferentGpusAreCountedOnTheirOwnGpuAndEachGpuHasItsOwnMesh) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{1, true}, FieldGpuConfig{2, true});
    config.gpuPotential = FieldGpuConfig{2, false};
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 3u);
    EXPECT_EQ(estimate.gpus[0].device, 0);
    EXPECT_EQ(estimate.gpus[1].device, 1);
    EXPECT_EQ(estimate.gpus[2].device, 2);
    EXPECT_EQ(gpuRow(estimate, 0).holds, (std::vector<std::string>{"gpu.temperature", "gpu.pressure"}));
    EXPECT_EQ(gpuRow(estimate, 1).holds, (std::vector<std::string>{"gpu.velocity_x", "gpu.velocity_y"}));
    EXPECT_EQ(gpuRow(estimate, 2).holds, (std::vector<std::string>{"gpu.velocity_z", "gpu.electric_potential"}));
    EXPECT_EQ(gpuRow(estimate, 0).fieldBytes, 6000u);
    EXPECT_EQ(gpuRow(estimate, 0).solverBytes, 2640u);
    EXPECT_EQ(gpuRow(estimate, 0).meshBytes, 320u);
    EXPECT_EQ(gpuRow(estimate, 1).fieldBytes, 4800u);
    EXPECT_EQ(gpuRow(estimate, 1).solverBytes, 2336u);
    EXPECT_EQ(gpuRow(estimate, 1).meshBytes, 320u);
    EXPECT_EQ(gpuRow(estimate, 2).fieldBytes, 3680u);
    EXPECT_EQ(gpuRow(estimate, 2).solverBytes, 2184u);
    EXPECT_EQ(gpuRow(estimate, 2).meshBytes, 320u);
}

TEST(ResourceEstimateTest, GpusAreListedByIndexWhateverOrderTheFieldsNameThem) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.gpuTemperature = FieldGpuConfig{3, true};
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{0, true}, FieldGpuConfig{2, true});
    config.gpuPressure = FieldGpuConfig{2, false};
    config.gpuPotential = FieldGpuConfig{1, false};
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 4u);
    for (size_t i = 0; i < 4; ++i) EXPECT_EQ(estimate.gpus[i].device, (int)i);
}

/// Time averaging keeps, beside each field that it averages, an accumulator of that field's size: one for each velocity component on that component's GPU, and for
/// the temperature, one for its average and two for each frequency (a cosine and a sine), and one for the pressure. With two frequencies and the GPUs of the test above:
/// GPU 0 (1 + 4) x 125 x 8 + 125 x 8 = 6000, GPU 1 2 x 100 x 8 = 1600, GPU 2 100 x 8 = 800.
TEST(ResourceEstimateTest, TimeAveragingAddsAnAccumulatorBesideEachAveragedFieldOnItsGpu) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{1, true}, FieldGpuConfig{2, true});
    config.gpuPotential = FieldGpuConfig{2, false};
    config.timeAveragingEnabled = true;
    config.fourierFrequencies = {1.17114, 3.32};
    Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(gpuRow(estimate, 0).averageBytes, 6000u);
    EXPECT_EQ(gpuRow(estimate, 1).averageBytes, 1600u);
    EXPECT_EQ(gpuRow(estimate, 2).averageBytes, 800u);
    EXPECT_EQ(gpuRow(estimate, 0).total(), 8960u + 6000u);

    config.gpuPressure = FieldGpuConfig{1, false};
    estimate = resource_estimate::estimate(config);
    EXPECT_EQ(gpuRow(estimate, 0).averageBytes, 5000u) << "the temperature and its four Fourier arrays stay with the temperature";
    EXPECT_EQ(gpuRow(estimate, 1).averageBytes, 1600u + 1000u) << "the pressure's array is on the pressure's GPU, beside the two velocities that are there";
    EXPECT_EQ(gpuRow(estimate, 2).averageBytes, 800u);
    config.gpuPressure = FieldGpuConfig{0, false};

    config.fourierFrequencies.clear();
    estimate = resource_estimate::estimate(config);
    EXPECT_EQ(gpuRow(estimate, 0).averageBytes, 2000u) << "without frequencies: one temperature array and one pressure array";

    config.timeAveragingEnabled = false;
    estimate = resource_estimate::estimate(config);
    for (const GpuUse& gpu : estimate.gpus) EXPECT_EQ(gpu.averageBytes, 0u);
}

/// The arrays that a checkpoint brings down from the GPUs: 3 x 125 + 2 x 300 = 975 numbers; Conv.ddd forms one more array with its wall layers, 7 x 7 x 7 = 343 numbers
/// of 8 bytes. Ending a time average holds six arrays with wall layers, or more with more frequencies: 2 + 4 for each of them.
TEST(ResourceEstimateTest, ComputerMemoryIsWhatTheMostDemandingMomentHolds) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    EXPECT_EQ(resource_estimate::estimate(config).hostBytes, 975u * 8u + 343u * 8u);

    config.alsoWriteConvDdd = false;
    EXPECT_EQ(resource_estimate::estimate(config).hostBytes, 975u * 8u);

    config.alsoWriteConvDdd = true;
    config.precision = Precision::Single;
    EXPECT_EQ(resource_estimate::estimate(config).hostBytes, 975u * 4u + 343u * 8u) << "Conv.ddd is in 8-byte numbers whatever the precision of the run";

    config.precision = Precision::Double;
    config.timeAveragingEnabled = true;
    config.fourierFrequencies = {1.0};
    EXPECT_EQ(resource_estimate::estimate(config).hostBytes, 6u * 343u * 8u);
    config.fourierFrequencies = {1.0, 2.0, 3.0};
    EXPECT_EQ(resource_estimate::estimate(config).hostBytes, 14u * 343u * 8u);
}

/// For a grid of 3 by 4 by 5 intervals: the checkpoint is 16 bytes of header and 933 numbers, the clock and the arrays; Conv.ddd's 10 records have 2 x 1198 + 121 = 2517
/// numbers (the four arrays with wall layers, 280 + 288 + 294 + 336, twice, the pressure, 120, and the clock) and 10 pairs of markers of 4 bytes.
TEST(ResourceEstimateTest, TheFixedSizeFilesHaveTheLengthsTheirLayoutsGive) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(3, 4, 5)));
    const FileUse& checkpoint = fileRow(estimate, "checkpoint.cfdc");
    EXPECT_EQ(checkpoint.bytesOfOne, 16u + 933u * 8u);
    EXPECT_EQ(checkpoint.howMany, 1u);
    EXPECT_TRUE(checkpoint.isExact);
    const FileUse& convDdd = fileRow(estimate, "Conv.ddd");
    EXPECT_EQ(convDdd.bytesOfOne, 2517u * 8u + 10u * 8u);
    EXPECT_TRUE(convDdd.isExact);
    EXPECT_EQ(estimate.replacementBytes, 2517u * 8u + 80u) << "the longer of the checkpoint and Conv.ddd, which are written beside their old copies";

    SimulationConfig single = configOf(XYZ<int>(3, 4, 5));
    single.precision = Precision::Single;
    const Estimate smaller = resource_estimate::estimate(single);
    EXPECT_EQ(fileRow(smaller, "checkpoint.cfdc").bytesOfOne, 16u + 933u * 4u);
    EXPECT_EQ(fileRow(smaller, "Conv.ddd").bytesOfOne, 2517u * 8u + 80u) << "Conv.ddd does not shrink";
}

/// A Tecplot file of a field has a header of 38 bytes, a line of 37 that says how many points there are, and 54 bytes for each point: its three coordinates in 12 columns, a
/// line break, its value in 12 columns and another line break. A 2 by 2 by 2 file is 38 + 37 + 8 x 54 = 507 bytes.
TEST(ResourceEstimateTest, ATecplotFileIsItsHeaderItsZoneLineAndFiftyFourBytesAPoint) {
    EXPECT_EQ(Tecplot::scalarFileBytes(XYZ<size_t>(2, 2, 2), "Vx"), 507u);
    EXPECT_EQ(Tecplot::scalarFileBytes(XYZ<size_t>(6, 7, 8), "Tmpr"), 75u + 54u * 336u);
    EXPECT_EQ(Tecplot::scalarFileBytes(XYZ<size_t>(1, 1, 1), "Potential"), 75u + 54u);
}

/// A point of an amplitudes file has its three coordinates, a sine and a cosine for each frequency, and the average: 4 + 2 f numbers, each of 12 characters and a space, with
/// a line break after every twelfth number and after the last.
TEST(ResourceEstimateTest, AnAmplitudesFileBreaksTheLineOfAPointAfterEveryTwelveNumbers) {
    auto bytesOfAPoint = [](int frequencies) {
        return (Tecplot::amplitudesFileBytes(XYZ<size_t>(2, 2, 2), frequencies) - Tecplot::amplitudesFileBytes(XYZ<size_t>(1, 1, 1), frequencies)) / 7;
    };
    EXPECT_EQ(bytesOfAPoint(0), 4u * 13u + 1u);
    EXPECT_EQ(bytesOfAPoint(1), 6u * 13u + 1u);
    EXPECT_EQ(bytesOfAPoint(2), 8u * 13u + 1u);
    EXPECT_EQ(bytesOfAPoint(4), 12u * 13u + 1u) << "twelve numbers fill one line";
    EXPECT_EQ(bytesOfAPoint(5), 14u * 13u + 2u) << "the thirteenth number starts a second line";
    EXPECT_EQ(bytesOfAPoint(10), 24u * 13u + 2u) << "two full lines";
    EXPECT_EQ(bytesOfAPoint(11), 26u * 13u + 3u) << "the twenty-fifth starts a third";
}

/// With five frequencies the names line is 24 characters of coordinates, five sines of 13, the average of 13, five cosines of 13 and a line break, 168; the zone line is 37; a
/// point has 14 numbers of 13 characters and two line breaks, 184, and the grid has 8 points: 168 + 37 + 8 x 184.
TEST(ResourceEstimateTest, AnAmplitudesFileOfFiveFrequenciesIsItsNamesItsZoneLineAndAPointForEachOfItsPoints) {
    EXPECT_EQ(Tecplot::amplitudesFileBytes(XYZ<size_t>(2, 2, 2), 5), 168u + 37u + 8u * 184u);
    EXPECT_EQ(Tecplot::amplitudesFileBytes(XYZ<size_t>(2, 2, 2), 2), 90u + 37u + 8u * 105u) << "with two frequencies each point is one line";
}

TEST(ResourceEstimateTest, OnlyTheFilesThatGrowWithWhatTheRunDoesAreBoundsAndTheRestAreExact) {
    SimulationConfig config = configOf(XYZ<int>(3, 4, 5));
    config.snapshotEvery = 500;
    config.writeFieldSnapshots = true;
    config.timeAveragingEnabled = true;
    config.fourierFrequencies = {1.0};
    config.writePressureAverage = true;
    config.writeSteadyStateDdd = true;
    config.writeCpuTime = true;
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_GE(estimate.files.size(), 13u);
    for (const FileUse& file : estimate.files) {
        const bool growsWithTheRun = file.name.rfind("Serie.dat", 0) == 0 || file.name == "Cpu.dat" || file.name == "Conv.out";
        EXPECT_EQ(file.isExact, !growsWithTheRun) << file.name;
    }
}

/// The six field files of a 3 by 4 by 5 grid: points with their wall layers 336 + 280 + 288 + 294 + 245, and the pressure's 120 without; 1563 points and six pairs of lines.
TEST(ResourceEstimateTest, TheSixFieldFilesOfAGridAreSixTecplotFiles) {
    SimulationConfig config = configOf(XYZ<int>(3, 4, 5));
    config.writeFieldSnapshots = true;
    const Estimate estimate = resource_estimate::estimate(config);
    const FileUse& six = fileRow(estimate, "Tmpr.dat, Vx.dat");
    EXPECT_EQ(six.bytesOfOne, 6u * 75u + 54u * 1563u);
    EXPECT_EQ(six.howMany, 1u);
    EXPECT_TRUE(six.isExact);
}

TEST(ResourceEstimateTest, SnapshotsDuringTheRunAreOneFolderOfSixFilesForEachMultipleOfTheInterval) {
    SimulationConfig config = configOf(XYZ<int>(3, 4, 5));
    config.snapshotEvery = 250;
    Estimate estimate = resource_estimate::estimate(config);
    const FileUse& folders = fileRow(estimate, "snapshot_step_");
    EXPECT_EQ(folders.howMany, 4u) << "after steps 250, 500, 750 and 1000";
    EXPECT_EQ(folders.bytesOfOne, 6u * 75u + 54u * 1563u);
    EXPECT_TRUE(folders.isExact);

    config.snapshotEvery = 300;
    EXPECT_EQ(fileRow(resource_estimate::estimate(config), "snapshot_step_").howMany, 3u) << "after steps 300, 600 and 900";

    config.snapshotEvery = 1;
    EXPECT_EQ(fileRow(resource_estimate::estimate(config), "snapshot_step_").howMany, 1000u) << "after every step, which is the most there can be";

    config.snapshotEvery = 1000;
    EXPECT_EQ(fileRow(resource_estimate::estimate(config), "snapshot_step_").howMany, 1u) << "after the last step only";

    config.snapshotEvery = 1001;
    EXPECT_FALSE(hasFileRow(resource_estimate::estimate(config), "snapshot_step_")) << "no step is a multiple of it";

    config.snapshotEvery = 0;
    EXPECT_FALSE(hasFileRow(resource_estimate::estimate(config), "snapshot_step_"));
}

/// A run writes the checkpoint after every multiple of the interval, and once more when it ends, even if its last step was one of those.
TEST(ResourceEstimateTest, TheCheckpointNoteCountsTheWritesOfARun) {
    SimulationConfig config = configOf(XYZ<int>(3, 4, 5));
    config.runDuration = 0.001;
    config.timeStep = 0.0001;
    ASSERT_EQ(resource_estimate::estimate(config).steps, 10);
    config.checkpointEvery = 3;
    EXPECT_EQ(fileRow(resource_estimate::estimate(config), "checkpoint.cfdc").note, "written 4 times, each over the one before") << "after steps 3, 6 and 9, and at the end";
    config.checkpointEvery = 5;
    EXPECT_EQ(fileRow(resource_estimate::estimate(config), "checkpoint.cfdc").note, "written 3 times, each over the one before") << "after steps 5 and 10, and again at the end";
    config.checkpointEvery = 11;
    EXPECT_EQ(fileRow(resource_estimate::estimate(config), "checkpoint.cfdc").note, "written 1 time, over the one before") << "only at the end";
}

TEST(ResourceEstimateTest, EachOptionalFileAppearsOnlyWhenItsSettingsAskForIt) {
    SimulationConfig config = configOf(XYZ<int>(3, 4, 5));
    Estimate estimate = resource_estimate::estimate(config);
    EXPECT_TRUE(hasFileRow(estimate, "checkpoint.cfdc"));
    EXPECT_TRUE(hasFileRow(estimate, "Conv.ddd"));
    EXPECT_TRUE(hasFileRow(estimate, "Psi_Yaverage.dat"));
    EXPECT_TRUE(hasFileRow(estimate, "Serie.dat"));
    EXPECT_TRUE(hasFileRow(estimate, "Conv.out"));
    for (const char* absent : {"snapshot_step_", "Tmpr.dat, Vx.dat", "Vx_av.dat", "Amplitudes.dat", "Average_velocity.ddd", "Pres_av.dat", "SteadyState.ddd", "Cpu.dat"})
        EXPECT_FALSE(hasFileRow(estimate, absent)) << absent;

    config.alsoWriteConvDdd = false;
    config.writeSerieAndHistory = false;
    estimate = resource_estimate::estimate(config);
    EXPECT_FALSE(hasFileRow(estimate, "Conv.ddd"));
    EXPECT_FALSE(hasFileRow(estimate, "Serie.dat"));
    EXPECT_EQ(estimate.replacementBytes, 16u + 933u * 8u) << "without Conv.ddd only the checkpoint is replaced";

    config.timeAveragingEnabled = true;
    estimate = resource_estimate::estimate(config);
    EXPECT_TRUE(hasFileRow(estimate, "Vx_av.dat"));
    EXPECT_TRUE(hasFileRow(estimate, "Amplitudes.dat"));
    EXPECT_TRUE(hasFileRow(estimate, "Average_velocity.ddd"));
    EXPECT_FALSE(hasFileRow(estimate, "Pres_av.dat")) << "the pressure average is a setting of its own";
    config.writePressureAverage = true;
    EXPECT_TRUE(hasFileRow(resource_estimate::estimate(config), "Pres_av.dat"));
    config.timeAveragingEnabled = false;
    EXPECT_FALSE(hasFileRow(resource_estimate::estimate(config), "Pres_av.dat")) << "there is no pressure average without time averaging";

    config.writeSteadyStateDdd = true;
    config.writeCpuTime = true;
    config.writeFieldSnapshots = true;
    estimate = resource_estimate::estimate(config);
    EXPECT_TRUE(hasFileRow(estimate, "SteadyState.ddd"));
    EXPECT_TRUE(hasFileRow(estimate, "Cpu.dat"));
    EXPECT_TRUE(hasFileRow(estimate, "Tmpr.dat, Vx.dat"));
}

TEST(ResourceEstimateTest, TheLinesOfSerieAndHistoryAreCountedFromTheSteps) {
    SimulationConfig config = configOf(XYZ<int>(3, 4, 5));
    Estimate estimate = resource_estimate::estimate(config);
    const FileUse& serie = fileRow(estimate, "Serie.dat");
    EXPECT_EQ(serie.howMany, 2u) << "Serie.dat and History.dat";
    EXPECT_EQ(serie.bytesOfOne, 1000u * RunLog::kLargestSerieLineBytes) << "a line at every step";
    EXPECT_FALSE(serie.isExact) << "the numbers are written as long as they need to be";

    config.serieEvery = 4;
    EXPECT_EQ(fileRow(resource_estimate::estimate(config), "Serie.dat").bytesOfOne, 250u * RunLog::kLargestSerieLineBytes);

    config.extraHistoryProbePositions = XYZ<std::vector<double>>(std::vector<double>{0.2, 0.4, 0.6}, std::vector<double>{}, std::vector<double>{});
    estimate = resource_estimate::estimate(config);
    EXPECT_EQ(fileRow(estimate, "Serie.dat").howMany, 5u) << "Serie.dat, History.dat and a History file for each of three extra probes";
    EXPECT_TRUE(contains(fileRow(estimate, "Serie.dat").name, "History_extra_1.dat"));
}

TEST(ResourceEstimateTest, ConvOutGrowsWithTheProgressReportsTheSnapshotsAndTheMeshTables) {
    SimulationConfig config = configOf(XYZ<int>(3, 4, 5));
    config.printMeshTables = false;
    config.printEvery = 1000;
    const uint64_t quiet = fileRow(resource_estimate::estimate(config), "Conv.out").bytesOfOne;
    EXPECT_FALSE(fileRow(resource_estimate::estimate(config), "Conv.out").isExact);

    config.printEvery = 10;
    const uint64_t talkative = fileRow(resource_estimate::estimate(config), "Conv.out").bytesOfOne;
    EXPECT_GT(talkative, quiet + 99u * 100u) << "100 reports instead of one, each of several dozen bytes";

    config.printEvery = 1000;
    config.printMeshTables = true;
    const uint64_t withTables = fileRow(resource_estimate::estimate(config), "Conv.out").bytesOfOne;
    EXPECT_GT(withTables, quiet + (3u + 4u + 5u) * 40u) << "a line for each grid line of each axis";

    config.snapshotEvery = 10;
    EXPECT_GT(fileRow(resource_estimate::estimate(config), "Conv.out").bytesOfOne, withTables + 99u * 50u) << "a line for each of 100 snapshots";
}

TEST(ResourceEstimateTest, TheTotalOfTheFilesIsTheSumOfTheRowsAndTheDiskNeedsTheCheckpointBesideItsOldCopy) {
    SimulationConfig config = configOf(XYZ<int>(3, 4, 5));
    config.snapshotEvery = 500;
    const Estimate estimate = resource_estimate::estimate(config);
    uint64_t sum = 0;
    for (const FileUse& file : estimate.files) sum += file.bytesOfOne * file.howMany;
    EXPECT_EQ(estimate.filesBytes(), sum);
    EXPECT_EQ(estimate.diskBytes(), sum + estimate.replacementBytes);
    EXPECT_EQ(estimate.outputDirectory, config.outputDirectory);
}

TEST(ResourceEstimateTest, TheReportNamesTheGridThePrecisionAndTheFieldsOfEachGpu) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const std::string text = render(estimate, oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "GPU memory, in double precision on a grid of 4 x 4 x 4 intervals:")) << text;
    EXPECT_TRUE(says(text, "GPU 0: 21.4 KiB (fields 14.1 KiB, solver matrices 6.99 KiB, mesh 320 B)")) << text;
    EXPECT_TRUE(says(text, "holding gpu.temperature, gpu.velocity_x, gpu.velocity_y, gpu.velocity_z, gpu.pressure, gpu.electric_potential.")) << text;
    EXPECT_TRUE(says(text, "Time steps: at most 1000 (numerics.delta_t 0.1 divided by numerics.time_step_size 0.0001)")) << text;
}

TEST(ResourceEstimateTest, TheReportWritesTheDurationAndTheTimeStepWithFourSignificantDigits) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.runDuration = 0.123456;
    config.timeStep = 0.0001234567;
    const Estimate estimate = resource_estimate::estimate(config);
    const std::string text = render(estimate, oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "Time steps: at most " + std::to_string(estimate.steps) + " (numerics.delta_t 0.1235 divided by numerics.time_step_size 0.0001235)")) << text;
}

TEST(ResourceEstimateTest, TheReportSaysWhetherTheGpuHasRoomAtTheBoundaries) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const uint64_t needed = estimate.gpus[0].total();
    ASSERT_EQ(needed, 21960u);

    std::string text = render(estimate, oneGpu(needed - 1));
    EXPECT_TRUE(says(text, "the run does NOT fit.")) << "one byte short";
    EXPECT_TRUE(says(text, "use a coarser grid")) << text;

    text = render(estimate, oneGpu(needed));
    EXPECT_TRUE(says(text, "it fits, but with less than a tenth to spare")) << "exactly enough";
    EXPECT_FALSE(says(text, "NOT fit"));

    text = render(estimate, oneGpu(24399));
    EXPECT_TRUE(says(text, "less than a tenth to spare")) << "needed is more than nine tenths of 24399";

    text = render(estimate, oneGpu(24400));
    EXPECT_TRUE(says(text, "it fits.")) << "needed is exactly nine tenths of 24400";
    EXPECT_FALSE(says(text, "less than a tenth"));
    EXPECT_FALSE(says(text, "NOT"));

    text = render(estimate, oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "This computer's GPU 0 (Test GPU) has 1.00 TiB free of 1.00 TiB: it fits.")) << text;
}

TEST(ResourceEstimateTest, TheAdviceForAGpuThatIsTooSmallOffersSinglePrecisionOnlyToARunThatIsInDouble) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    std::string text = render(resource_estimate::estimate(config), oneGpu(100));
    EXPECT_TRUE(says(text, "numerics.floating_point_precision to single")) << text;
    EXPECT_TRUE(says(text, "gpu_index_that_holds_and_solves_this_field")) << text;

    config.precision = Precision::Single;
    text = render(resource_estimate::estimate(config), oneGpu(100));
    EXPECT_TRUE(says(text, "the run does NOT fit.")) << text;
    EXPECT_FALSE(says(text, "to single")) << "it already is";
}

TEST(ResourceEstimateTest, EachGpuIsCheckedAgainstItsOwnFreeMemory) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{1, true}, FieldGpuConfig{1, true});
    const Estimate estimate = resource_estimate::estimate(config);
    const MachineResources machine = machineWith(2, {{0, "Big", kPlentiful, kPlentiful}, {1, "Small", 100, 1000}}, kPlentiful, kPlentiful);
    const std::string text = render(estimate, machine);
    EXPECT_TRUE(says(text, "This computer's GPU 0 (Big) has")) << text;
    EXPECT_TRUE(says(text, "This computer's GPU 1 (Small) has 100 B free of 1000 B: the run does NOT fit.")) << text;
    EXPECT_TRUE(says(text, "GPU 0: ")) << text;
    EXPECT_TRUE(says(text, "GPU 1: ")) << text;
}

TEST(ResourceEstimateTest, AGpuThatThisComputerLacksCannotBeCheckedHere) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{1, true}, FieldGpuConfig{1, true});
    const std::string text = render(resource_estimate::estimate(config), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "This computer has 1 GPU, so GPU 1 cannot be checked here.")) << text;
    EXPECT_TRUE(says(text, "This computer's GPU 0 (Test GPU) has")) << text;
}

TEST(ResourceEstimateTest, AComputerWithoutAGpuIsToldSoAndNothingIsCheckedAgainstIt) {
    const std::string text = render(resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4))), machineWith(0, {}, kPlentiful, kPlentiful));
    EXPECT_TRUE(says(text, "No CUDA GPU was found on this computer")) << text;
    EXPECT_FALSE(says(text, "This computer's GPU")) << text;
    EXPECT_FALSE(says(text, "cannot be checked here")) << text;
    EXPECT_TRUE(says(text, "GPU 0: ")) << "what the run needs is still said";
}

TEST(ResourceEstimateTest, TheReportSaysWhatIsNotCounted) {
    const std::string text = render(resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4))), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "Not counted: the memory that CUDA and its libraries keep on each GPU for themselves")) << text;
    EXPECT_TRUE(says(text, "Not counted: reading a restart file or an initial-fields file")) << text;
}

TEST(ResourceEstimateTest, ComputerMemoryAndDiskSpaceAreComparedWithWhatThisComputerHas) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    ASSERT_GT(estimate.hostBytes, 0u);
    ASSERT_GT(estimate.diskBytes(), 0u);

    std::string text = render(estimate, machineWith(1, {{0, "G", kPlentiful, kPlentiful}}, kPlentiful, kPlentiful));
    EXPECT_TRUE(says(text, "This computer has 1.00 TiB available: enough.")) << text;
    EXPECT_TRUE(says(text, "The disk of /data/runs has 1.00 TiB free: enough.")) << text;
    EXPECT_FALSE(says(text, "NOT enough"));

    text = render(estimate, machineWith(1, {{0, "G", kPlentiful, kPlentiful}}, estimate.hostBytes - 1, estimate.diskBytes() - 1));
    EXPECT_TRUE(says(text, "available: that is NOT enough.")) << "one byte short of the computer memory";
    EXPECT_TRUE(says(text, "free: that is NOT enough.")) << "one byte short of the disk space";

    text = render(estimate, machineWith(1, {{0, "G", kPlentiful, kPlentiful}}, estimate.hostBytes, estimate.diskBytes()));
    EXPECT_FALSE(says(text, "NOT enough")) << "exactly enough is enough";

    text = render(estimate, machineWith(1, {{0, "G", kPlentiful, kPlentiful}}, std::nullopt, std::nullopt));
    EXPECT_FALSE(says(text, "available:")) << "a computer that does not say how much memory it has is not compared with";
    EXPECT_FALSE(says(text, "free:")) << "nor one that does not say how much disk it has";
    EXPECT_TRUE(says(text, "must be free.")) << "what the run needs is said all the same";
}

TEST(ResourceEstimateTest, TheReportListsEveryFileWithItsSizeAndMarksTheOnesThatAreOnlyBounds) {
    SimulationConfig config = configOf(XYZ<int>(3, 4, 5));
    config.snapshotEvery = 500;
    const Estimate estimate = resource_estimate::estimate(config);
    const std::string text = render(estimate, oneGpu(kPlentiful));
    for (const FileUse& file : estimate.files) {
        const std::string size = (file.isExact ? "" : "up to ") + humanBytes(file.total());
        EXPECT_TRUE(says(text, size + " " + file.name.substr(0, 20))) << file.name << " should be listed with " << size << "\n" << text;
    }
    EXPECT_TRUE(says(text, "2 folders of ")) << "the snapshots are counted in folders";

    const FileUse& checkpoint = fileRow(estimate, "checkpoint.cfdc");
    EXPECT_TRUE(says(text, "checkpoint.cfdc (" + checkpoint.note + ")")) << "one file is not said to be one of several\n" << text;
    EXPECT_TRUE(says(text, "Conv.out (" + fileRow(estimate, "Conv.out").note + ")")) << text;
    EXPECT_FALSE(says(text, "1 files of")) << text;
    EXPECT_FALSE(says(text, "1 folders of")) << text;
    const FileUse& serie = fileRow(estimate, "Serie.dat");
    EXPECT_TRUE(says(text, "2 files of up to " + humanBytes(serie.bytesOfOne) + "; " + serie.note)) << "files whose lengths have only a bound say so\n" << text;
    const FileUse& folders = fileRow(estimate, "snapshot_step_");
    EXPECT_TRUE(says(text, "2 folders of " + humanBytes(folders.bytesOfOne) + "; " + folders.note)) << "folders of a length that is known do not say up to\n" << text;
    EXPECT_FALSE(says(text, "folders of up to")) << text;
    EXPECT_TRUE(says(text, "At the end of the run the files take " + humanBytes(estimate.filesBytes()))) << text;
    EXPECT_TRUE(says(text, humanBytes(estimate.diskBytes()) + " must be free.")) << text;
}

TEST(ResourceEstimateTest, NoLineOfTheReportIsWiderThanAHundredColumns) {
    SimulationConfig config = configOf(XYZ<int>(30, 40, 50));
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{2, true}, FieldGpuConfig{3, true});
    config.gpuPotential = FieldGpuConfig{10, false};
    config.timeAveragingEnabled = true;
    config.writeSteadyStateDdd = true;
    config.writeFieldSnapshots = true;
    config.snapshotEvery = 100;
    config.writeCpuTime = true;
    config.writePressureAverage = true;
    config.outputDirectory = "/home/someone/simulations/cavity/with/a/rather/long/path/to/the/output/folder";
    const MachineResources machine = machineWith(4, {{0, "A GPU with a long name that goes on, GeForce Ultra 9000", 100, 200}, {1, "B", 1ull << 33, 1ull << 34}}, 1000, 1000);
    expectLinesToFit(render(resource_estimate::estimate(config), machine));
    expectLinesToFit(render(resource_estimate::estimate(config), machineWith(0, {}, std::nullopt, std::nullopt)));
}

TEST(ResourceEstimateTest, EverySettingTheReportNamesIsARealSetting) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.enforceMaxIterations = true;
    config.maxIterations = 20;
    for (const Precision precision : {Precision::Double, Precision::Single}) {
        config.precision = precision;
        const Estimate estimate = resource_estimate::estimate(config);
        expectSettingNamesToExist(render(estimate, oneGpu(100)));
        expectSettingNamesToExist(render(estimate, oneGpu(kPlentiful)));
        expectSettingNamesToExist(render(estimate, machineWith(0, {}, std::nullopt, std::nullopt)));
    }
    config.enforceMaxIterations = false;
    expectSettingNamesToExist(render(resource_estimate::estimate(config), oneGpu(kPlentiful)));
}

TEST(ResourceEstimateTest, TheReportSaysWhereTheStepLimitCameFrom) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    std::string text = render(resource_estimate::estimate(config), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "fewer if every residual falls below numerics.stop_early_when_largest_residual_is_below first")) << text;
    config.enforceMaxIterations = true;
    config.maxIterations = 20;
    text = render(resource_estimate::estimate(config), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "Time steps: at most 20")) << text;
    EXPECT_TRUE(says(text, "the limit that numerics.maximum_number_of_time_steps sets")) << text;
    EXPECT_TRUE(says(text, "cfdSolver --measure-speed <file>")) << "it says how to find out how long they take";
}

TEST(ResourceEstimateTest, AGpuThatTheComputerLacksIsNamedWithTheFieldsThatAreOnIt) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{2, true}, FieldGpuConfig{2, true});
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(lackingGpusMessage(estimate, 3), "") << "GPUs 0, 1 and 2 are all there";
    EXPECT_EQ(lackingGpusMessage(estimate, 4), "");

    EXPECT_EQ(lackingGpusMessage(estimate, 2),
              "The configuration puts fields on GPU 2 (gpu.velocity_y, gpu.velocity_z), and this computer has 2 GPUs, numbered 0 to 1. "
              "Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has.");
    EXPECT_TRUE(says(lackingGpusMessage(estimate, 1), "GPU 1 (gpu.velocity_x) and GPU 2 (gpu.velocity_y, gpu.velocity_z), and this computer has 1 GPU, numbered 0."));
    EXPECT_TRUE(says(lackingGpusMessage(estimate, 0), "GPU 0 (gpu.temperature, gpu.pressure, gpu.electric_potential), GPU 1 (gpu.velocity_x) and GPU 2 (gpu.velocity_y, gpu.velocity_z), "
                                                    "and this computer has no CUDA GPU."));
    expectSettingNamesToExist(lackingGpusMessage(estimate, 0));
    expectSettingNamesToExist(lackingGpusMessage(estimate, 1));
}

/// What the rehearsal of the report's tests measured: setting up took 1.84 s, 10 steps were timed after 3 warm-up steps and took 51.2 ms on average.
SpeedMeasurement sampleMeasurement() {
    SpeedMeasurement measurement;
    measurement.setupSeconds = 1.84;
    measurement.warmUpSteps = 3;
    measurement.timedSteps = 10;
    measurement.secondsPerStep = 0.0512;
    measurement.fastestStepSeconds = 0.0498;
    measurement.slowestStepSeconds = 0.0561;
    return measurement;
}

TEST(SpeedReportTest, TheProjectionIsTheStepsTimesTheMeanStepPlusTheSettingUp) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "Setting up: 1.84 s")) << text;
    EXPECT_TRUE(says(text, "Stepping: 51.2 ms a step in double precision, the mean of 10 steps timed after 3 warm-up steps")) << text;
    EXPECT_TRUE(says(text, "the fastest took 49.8 ms")) << text;
    EXPECT_TRUE(says(text, "the slowest 56.1 ms")) << text;
    EXPECT_TRUE(says(text, "The run: at most 1000 steps, so about 51.2 s of stepping and 1.84 s of setting up, 53.0 s in all.")) << text;
    EXPECT_TRUE(says(text, "It takes fewer steps if every residual falls below numerics.stop_early_when_largest_residual_is_below first.")) << text;
}

TEST(SpeedReportTest, TheReportSaysWhichPrecisionWasTimed) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    SpeedMeasurement measurement = sampleMeasurement();
    measurement.precision = Precision::Single;
    std::string text = renderSpeed(measurement, resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "Stepping: 51.2 ms a step in single precision, the mean of 10 steps")) << text;
    measurement.precision = Precision::Double;
    text = renderSpeed(measurement, resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "Stepping: 51.2 ms a step in double precision, the mean of 10 steps")) << text;
}

TEST(SpeedReportTest, ARunThatEndsAtTheStepLimitSaysSo) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.enforceMaxIterations = true;
    config.maxIterations = 200;
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The run: at most 200 steps, so about 10.2 s of stepping")) << text;
    EXPECT_TRUE(says(text, "That is the limit that numerics.maximum_number_of_time_steps sets")) << text;
}

TEST(SpeedReportTest, LongRunsAreWrittenInTheUnitAPersonThinksIn) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.runDuration = 100.0;
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The run: at most 1000000 steps, so about 14.2 h of stepping")) << text;
}

TEST(SpeedReportTest, WhatTheTimedStepsLeaveOutIsSaid) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.checkpointEvery = 250;
    std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "Not included, and added to this: writing the files (a checkpoint every 250 steps")) << text;
    EXPECT_FALSE(says(text, "conservation check")) << "a run that makes none is not told about them";

    config.runConservationChecks = true;
    config.conservationCheckEvery = 40;
    text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The conservation check, which a run makes every 40 steps (diagnostics.conservation_check_every_this_many_time_steps)")) << text;
    EXPECT_TRUE(says(text, "takes longer than an ordinary step and is not in the timing.")) << text;
}

TEST(SpeedReportTest, NoLineIsWiderThanAHundredColumnsAndEverySettingNamedIsReal) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.runConservationChecks = true;
    config.enforceMaxIterations = true;
    config.maxIterations = 200;
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    expectLinesToFit(text);
    expectSettingNamesToExist(text);
    config.enforceMaxIterations = false;
    expectSettingNamesToExist(renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config));
}

/// The plan of the command times at least three steps and at most twenty, and goes on past three while the timed steps have taken less than ten seconds.
TEST(TimedStepsRuleTest, TimingGoesOnUntilTheFewestStepsAreTimedAndTheSecondsAreSpentButNeverPastTheMost) {
    const SpeedPlan plan{3, 3, 20, 10.0};
    EXPECT_TRUE(anotherStepIsToBeTimed(plan, 0, 0.0)) << "nothing has been timed";
    EXPECT_TRUE(anotherStepIsToBeTimed(plan, 2, 50.0)) << "fewer than the fewest are timed, however long they took";
    EXPECT_TRUE(anotherStepIsToBeTimed(plan, 3, 9.99)) << "the seconds are not yet spent";
    EXPECT_FALSE(anotherStepIsToBeTimed(plan, 3, 10.0)) << "the seconds are spent to the last";
    EXPECT_FALSE(anotherStepIsToBeTimed(plan, 7, 10.5));
    EXPECT_TRUE(anotherStepIsToBeTimed(plan, 19, 0.001)) << "one more is allowed";
    EXPECT_FALSE(anotherStepIsToBeTimed(plan, 20, 0.001)) << "the most are timed, however short a time they took";
    EXPECT_FALSE(anotherStepIsToBeTimed(plan, 21, 0.0));

    EXPECT_TRUE(anotherStepIsToBeTimed({0, 1, 1, 0.0}, 0, 0.0)) << "a plan of one step times one";
    EXPECT_FALSE(anotherStepIsToBeTimed({0, 1, 1, 0.0}, 1, 0.0));
    EXPECT_FALSE(anotherStepIsToBeTimed({0, 3, 20, 0.0}, 3, 0.0)) << "with no seconds to spend only the fewest are timed";
    EXPECT_TRUE(anotherStepIsToBeTimed({0, 3, 20, 0.0}, 2, 0.0));
}

TEST(UsageTextTest, TheUsageSaysWhatTheCheckAndTheRehearsalDo) {
    const std::string usage = config_schema::usageText();
    EXPECT_TRUE(says(usage, "cfdSolver --check-config <config.json> Checks the file, prints every setting's effective value and what the run will need")) << usage;
    EXPECT_TRUE(says(usage, "(GPU memory, disk space, time steps), and compares that with this computer; runs nothing.")) << usage;
    EXPECT_TRUE(says(usage, "cfdSolver --measure-speed <config.json> Takes a few steps on this computer, times them and says how long the run takes; writes nothing.")) << usage;
}
