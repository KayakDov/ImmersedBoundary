/**
 * @file ResourceEstimateTest.cpp
 * @brief GoogleTest verification of what a file that says to check it (program.what_to_do_with_this_file) says a run will need (ResourceEstimate.h) and of how
 * a file that says "check_settings" reports a rehearsal (SpeedMeasurement.h): the arithmetic of GPU memory, computer memory, disk space and
 * time steps, and the words of the report that put those figures beside what the computer has.
 *
 * Nothing here needs a GPU. Every expected figure is worked out by hand from the layout of the arrays and of the files, as the comments say,
 * and not by calling the function that is under test. That the figures are what a real run allocates and writes is the business of
 * ResourceEstimateRunsTest.cu, which runs the program.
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
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "RangedConfigs.h"
#include "resources/ResourceTestConfigs.h"
#include "config/ConfigCommands.h"
#include "resources/ResourceEstimate.h"
#include "lyapunov/LyapunovProgressFile.h"
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "resources/SpeedMeasurement.h"
#include "fields/StaggeredGrid.h"
#include "output/RunLog.h"
#include "output/Tecplot.h"
#include "setup/AverageFlow.h"
#include "setup/CheckpointIO.h"
#include "setup/ConvDdd.h"
#include "common/TextChecks.h"

using namespace resource_estimate;

namespace {

using test_text::contains;
using test_text::flat;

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

using resource_test::configOf;

/// @return The configuration of the first grid with the settings of a measurement of the Lyapunov exponents: 2 exponents, 3 intervals of 5 steps each, which is a total time of 15 steps, and 7 steps of warm-up.
SimulationConfig measurementOfTwoExponents() {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.lyapunov = LyapunovSettings{2, 5, 1e-6, 7};
    config.runDuration = 15 * config.timeStep;
    return config;
}

/// @return The measurement of two exponents that ends before its 3 intervals if the latest 2 estimates, kept every interval, differ by less than 0.001.
SimulationConfig measurementThatMayEndEarly() {
    SimulationConfig config = measurementOfTwoExponents();
    config.epsConvergence = 1e-3;
    config.lyapunov.settleEveryIntervals = 1;
    config.lyapunov.settleEstimatesCompared = 2;
    return config;
}

/// @return The measurement of two exponents that takes 4 of its 7 warm-up steps in single precision.
SimulationConfig measurementWithFourStepsInSinglePrecision() {
    SimulationConfig config = measurementOfTwoExponents();
    config.lyapunov.singlePrecisionWarmupSteps = 4;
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
 * A word is taken as the name of a setting when it joins a section's name to a setting's name with a dot, as `numerics.total_time` does, or when it has the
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

TEST(ResourceEstimateTest, GpuMemoryOfASmallGridIsTheSumOfItsArrays) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 1u);
    const GpuUse& gpu = estimate.gpus[0];
    EXPECT_EQ(gpu.device, 0);
    EXPECT_EQ(gpu.holds, (std::vector<std::string>{"gpu.temperature", "gpu.velocity.x", "gpu.velocity.y", "gpu.velocity.z", "gpu.pressure", "gpu.electric_potential"}));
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
    EXPECT_EQ(gpuRow(estimate, 1).holds, (std::vector<std::string>{"gpu.velocity.x", "gpu.velocity.y"}));
    EXPECT_EQ(gpuRow(estimate, 2).holds, (std::vector<std::string>{"gpu.velocity.z", "gpu.electric_potential"}));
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
}

TEST(ResourceEstimateTest, TheEstimateCountsTheRunsTheFileAsksForAndEachRunHasAFolderOfItsOwn) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    const Estimate one = resource_estimate::estimate(config);
    config.numberOfRuns = 3;
    const Estimate three = resource_estimate::estimate(config);
    EXPECT_EQ(one.runs, 1);
    EXPECT_EQ(three.runs, 3);
    EXPECT_EQ(three.filesBytes(), one.filesBytes()) << "the files of one run are the same";
    EXPECT_EQ(three.allFilesBytes(), 3 * one.filesBytes());
    EXPECT_EQ(three.diskBytes(), 3 * one.filesBytes() + one.replacementBytes) << "a checkpoint is replaced in one run at a time";
    EXPECT_EQ(one.allFilesBytes(), one.filesBytes());
    EXPECT_EQ(three.gpus[0].total(), one.gpus[0].total()) << "the runs follow one another, so the memory is that of one";
    EXPECT_EQ(three.hostBytes, one.hostBytes);
}

TEST(ResourceEstimateTest, TheReportSaysHowManyStepsAndHowMuchDiskSeveralRunsTakeInAll) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.numberOfRuns = 4;
    const Estimate estimate = resource_estimate::estimate(config);
    const std::string text = render(estimate, oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "Time steps: at most 1000 (numerics.total_time 0.1 divided by numerics.time_step_size 0.0001)")) << text;
    EXPECT_TRUE(says(text, "The file asks for 4 runs, one after the other (program.what_to_do_with_this_file), so the program takes up to 4000 in all.")) << text;
    EXPECT_TRUE(says(text, "At the end of each run the files take " + humanBytes(estimate.filesBytes()) + ", and those of the 4 runs, which have a folder each, take " +
                               humanBytes(estimate.allFilesBytes()) + ".")) << text;
    EXPECT_TRUE(says(text, humanBytes(estimate.diskBytes()) + " must be free.")) << text;
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

TEST(ResourceEstimateTest, TheReportOfSeveralRunsSaysWhetherTheDiskHasRoomForAllOfThem) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.numberOfRuns = 4;
    const Estimate estimate = resource_estimate::estimate(config);
    const MachineResources roomForOne = machineWith(1, {{0, "G", kPlentiful, kPlentiful}}, kPlentiful, resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4))).diskBytes());
    EXPECT_TRUE(says(render(estimate, roomForOne), "that is NOT enough.")) << "room for one run is not room for four";
    EXPECT_TRUE(says(render(estimate, machineWith(1, {{0, "G", kPlentiful, kPlentiful}}, kPlentiful, estimate.diskBytes())), "has " + humanBytes(estimate.diskBytes()) + " free: enough."));
}

TEST(ResourceEstimateTest, TheReportOfOneRunSaysNothingOfRuns) {
    const std::string text = render(resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4))), oneGpu(kPlentiful));
    EXPECT_FALSE(says(text, "The file asks for")) << text;
    EXPECT_FALSE(says(text, "which have a folder each")) << text;
    EXPECT_TRUE(says(text, "At the end of the run the files take ")) << text;
}

// ------------------------------------------------------------------------------------------------------------------
// A file that gives the settings of lyapunov_exponents measures the exponents in place of a run
// ------------------------------------------------------------------------------------------------------------------

/// A measurement of 2 exponents takes the 7 steps of the warm-up, and then 2 + 1 paths, the flow and a perturbed copy of it for each exponent, for 3 intervals of 5 steps: 7 + 3 x 3 x 5 = 52.
TEST(ResourceEstimateTest, AMeasurementTakesTheStepsOfItsWarmUpAndOfEveryPathInEveryInterval) {
    const Estimate estimate = resource_estimate::estimate(measurementOfTwoExponents());
    ASSERT_TRUE(estimate.measurement.has_value());
    EXPECT_EQ(estimate.steps, 52);
    EXPECT_EQ(estimate.measurement->numExponents, 2u);
    EXPECT_EQ(estimate.measurement->solverSteps(), 52u);
}

/// A state is the 975 numbers of the nine arrays of a checkpoint of the first grid. A measurement of 2 exponents keeps the state that it starts from and the 5 columns of the workspace
/// of LyapunovExponent, 2 x 2 + 1 = 5, which is 6 states, on the GPU that holds the fields, beside everything that a run holds there.
TEST(ResourceEstimateTest, AMeasurementHoldsTheStatesOfItsPathsOnTheGpuOfTheFields) {
    const Estimate estimate = resource_estimate::estimate(measurementOfTwoExponents());
    EXPECT_EQ(estimate.stateBytes, 975u * 8u);
    ASSERT_EQ(estimate.gpus.size(), 1u);
    EXPECT_EQ(estimate.gpus[0].measurementBytes, 6u * 975u * 8u);
    EXPECT_EQ(estimate.gpus[0].total(), 21960u + 6u * 975u * 8u);
}

/// Each exponent asked for holds two states more.
TEST(ResourceEstimateTest, EachExponentOfAMeasurementHoldsTwoStatesMore) {
    SimulationConfig config = measurementOfTwoExponents();
    config.lyapunov.numExponents = 5;
    EXPECT_EQ(resource_estimate::estimate(config).gpus[0].measurementBytes, 12u * 975u * 8u);
    config.lyapunov.numExponents = 1;
    EXPECT_EQ(resource_estimate::estimate(config).gpus[0].measurementBytes, 4u * 975u * 8u);
}

/// The states are in the numbers of the run, and on the GPU that holds the fields whichever GPU that is.
TEST(ResourceEstimateTest, TheStatesOfAMeasurementAreInThePrecisionOfTheRunAndOnTheGpuThatHoldsTheFields) {
    SimulationConfig config = measurementOfTwoExponents();
    config.precision = Precision::Single;
    config.gpuTemperature = FieldGpuConfig{1, true};
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{1, true}, FieldGpuConfig{1, true});
    config.gpuPressure = FieldGpuConfig{1, false};
    config.gpuPotential = FieldGpuConfig{1, false};
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.gpus.size(), 1u);
    EXPECT_EQ(estimate.gpus[0].device, 1);
    EXPECT_EQ(estimate.stateBytes, 975u * 4u);
    EXPECT_EQ(gpuRow(estimate, 1).measurementBytes, 6u * 975u * 4u);
}

/// A measurement writes no file, so it has no files, no second copy of a checkpoint, no checkpoint's worth of computer memory and no disk.
TEST(ResourceEstimateTest, AMeasurementWritesNothingAndNeedsNoDiskOrComputerMemory) {
    const Estimate estimate = resource_estimate::estimate(measurementOfTwoExponents());
    EXPECT_TRUE(estimate.files.empty());
    EXPECT_EQ(estimate.hostBytes, 0u);
    EXPECT_EQ(estimate.replacementBytes, 0u);
    EXPECT_EQ(estimate.diskBytes(), 0u);
}

/// A run, which gives no setting of the section, holds no states of a measurement and says nothing of one.
TEST(ResourceEstimateTest, ARunHoldsNoStatesOfAMeasurement) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    EXPECT_FALSE(estimate.measurement.has_value());
    EXPECT_EQ(estimate.stateBytes, 0u);
    EXPECT_EQ(estimate.gpus[0].measurementBytes, 0u);
    EXPECT_FALSE(says(render(estimate, oneGpu(kPlentiful)), "measurement")) << "a report of a run does not mention one";
}

/// The report of a measurement says what it is of, how many steps it takes and where that number comes from, and the time that the exponents are averaged over: 3 x 5 steps of 1e-4.
TEST(ResourceEstimateTest, TheReportOfAMeasurementSaysHowManyStepsItTakesAndWhereTheNumberComesFrom) {
    const std::string text = render(resource_estimate::estimate(measurementOfTwoExponents()), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "What this measurement of the Lyapunov exponents will need, worked out from the settings alone (nothing was run):")) << text;
    EXPECT_TRUE(says(text, "Time steps: 52 steps of the solver, which are 7 of warm-up (lyapunov_exponents.warm_up_time_steps_before_measuring) and then 2 + 1 paths (the flow, and a "
                           "perturbed copy of it for each of lyapunov_exponents.number_of_exponents_to_find) times 3 intervals times 5 steps.")) << text;
    EXPECT_TRUE(says(text, "The exponents are averaged over the simulated time of the intervals, 0.0015.")) << text;
    EXPECT_FALSE(says(text, "numerics.total_time")) << "a measurement is not as long as a run";
    EXPECT_FALSE(says(text, "at most")) << "a measurement takes the steps that it says, and no fewer";
}

/// A measurement that may end early takes at most the steps, the intervals and the time that its report says, and the report says when it ends sooner.
TEST(ResourceEstimateTest, AMeasurementThatMayEndEarlyTakesAtMostTheStepsAndTheTimeItsReportSays) {
    const std::string text = render(resource_estimate::estimate(measurementThatMayEndEarly()), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "Time steps: at most 52 steps of the solver, which are 7 of warm-up (lyapunov_exponents.warm_up_time_steps_before_measuring) and then 2 + 1 paths (the flow, and a "
                           "perturbed copy of it for each of lyapunov_exponents.number_of_exponents_to_find) times at most 3 intervals times 5 steps. It ends sooner if the latest 2 estimates of "
                           "every exponent, kept every interval, differ by less than 0.001.")) << text;
    EXPECT_TRUE(says(text, "The exponents are averaged over the simulated time of the intervals, at most 0.0015.")) << text;
}

/// Several measurements that may end early take up to the steps of one as many times, and the report says up to, not exactly.
TEST(ResourceEstimateTest, SeveralMeasurementsThatMayEndEarlyTakeUpToTheStepsOfOneAsManyTimes) {
    SimulationConfig config = measurementThatMayEndEarly();
    config.numberOfRuns = 3;
    const std::string text = render(resource_estimate::estimate(config), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "The file asks for 3 runs, one after the other (program.what_to_do_with_this_file), so the program takes up to 156 in all.")) << text;
}

/// The GPU's sentence names the states of the measurement, beside the fields, the matrices and the mesh.
TEST(ResourceEstimateTest, TheReportOfAMeasurementNamesTheStatesItHoldsOnTheGpu) {
    const Estimate estimate = resource_estimate::estimate(measurementOfTwoExponents());
    const std::string text = render(estimate, oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "(fields 14.1 KiB, solver matrices 6.99 KiB, mesh 320 B, the states of the measurement " + humanBytes(6u * 975u * 8u) + ")")) << text;
}

/// A measurement has no files and no checkpoint, and its report says so in place of the lists of files and of computer memory that a run's report has.
TEST(ResourceEstimateTest, TheReportOfAMeasurementSaysItWritesNoFileAndTakesNoDisk) {
    const std::string text = render(resource_estimate::estimate(measurementOfTwoExponents()), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "Computer memory: nothing is counted, because a measurement writes no checkpoint")) << text;
    EXPECT_TRUE(says(text, "Disk space: none. A measurement of the Lyapunov exponents that writes no progress file writes no file and makes no folder.")) << text;
    EXPECT_FALSE(says(text, "must be free")) << text;
    EXPECT_FALSE(says(text, "checkpoint.cfdc")) << text;
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

/// A measurement that takes some of its warm-up in single precision says how many, by which setting, and that the rest and the measurement are in double precision; one that takes none says nothing of it.
TEST(ResourceEstimateTest, TheReportOfAMeasurementSaysHowManyWarmUpStepsAreTakenInSinglePrecision) {
    const std::string text = render(resource_estimate::estimate(measurementWithFourStepsInSinglePrecision()), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "times 3 intervals times 5 steps. The first 4 of the warm-up steps are taken in single precision (lyapunov_exponents.warm_up_time_steps_taken_in_single_precision), "
                           "which takes less time for each, and the other 3 and the measurement in double precision.")) << text;
    EXPECT_FALSE(says(render(resource_estimate::estimate(measurementOfTwoExponents()), oneGpu(kPlentiful)), "single precision"));
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

/// The flow that the steps in single precision hand over is in the computer in both precisions at once, 975 numbers of 4 and of 8 bytes, and the report says what that takes.
TEST(ResourceEstimateTest, TheReportOfAMeasurementSaysWhatTheHandOverFromSinglePrecisionTakesOfTheComputersMemory) {
    const std::string text = render(resource_estimate::estimate(measurementWithFourStepsInSinglePrecision()), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "Not counted: when the steps in single precision end, the flow is in the computer in single precision and in double precision at once, which takes " + humanBytes(975u * 12u) + ".")) << text;
    EXPECT_FALSE(says(render(resource_estimate::estimate(measurementOfTwoExponents()), oneGpu(kPlentiful)), "in single precision and in double precision at once"));
}

/// A measurement that writes its progress has the one file, Lyapunov.dat, of at most the length that LyapunovProgressFile says, and no second copy of a checkpoint.
TEST(ResourceEstimateTest, AMeasurementThatWritesItsProgressHasTheOneFileAndNeedsThatMuchDisk) {
    SimulationConfig config = measurementOfTwoExponents();
    config.lyapunovProgressEvery = 2;
    const Estimate estimate = resource_estimate::estimate(config);
    ASSERT_EQ(estimate.files.size(), 1u);
    EXPECT_EQ(estimate.files[0].name, "Lyapunov.dat");
    EXPECT_EQ(estimate.files[0].bytesOfOne, lyapunov_progress::largestFileBytes(*estimate.measurement, 2));
    EXPECT_EQ(estimate.files[0].howMany, 1u);
    EXPECT_FALSE(estimate.files[0].isExact) << "the length is a ceiling";
    EXPECT_EQ(estimate.replacementBytes, 0u);
    EXPECT_EQ(estimate.diskBytes(), estimate.files[0].bytesOfOne);
}

/// The report of such a measurement lists the file and the disk that it takes, says whether the disk has room, and says nothing of a checkpoint.
TEST(ResourceEstimateTest, TheReportOfAMeasurementThatWritesItsProgressListsTheFileAndTheDisk) {
    SimulationConfig config = measurementOfTwoExponents();
    config.lyapunovProgressEvery = 2;
    const Estimate estimate = resource_estimate::estimate(config);
    const std::string text = render(estimate, oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "Disk space for the progress of each measurement, in a new folder, output_<i>, in the folder the program is run from:")) << text;
    EXPECT_TRUE(says(text, "Lyapunov.dat (the progress of the measurement: at most " + std::to_string(lyapunov_progress::linesOfTheFile(*estimate.measurement, 2)) + " lines, one every 2 intervals)")) << text;
    EXPECT_TRUE(says(text, "At the end of the measurement the files take " + humanBytes(estimate.filesBytes()) + ".")) << text;
    EXPECT_TRUE(says(text, "The disk of /data/runs has")) << text;
    EXPECT_FALSE(says(text, "checkpoint.cfdc")) << text;
    EXPECT_FALSE(says(text, "A checkpoint is written beside the one it replaces")) << text;
    EXPECT_FALSE(says(text, "writes no file")) << text;
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

/// Several measurements that write their progress have a folder each, and the report says what all of them take.
TEST(ResourceEstimateTest, SeveralMeasurementsThatWriteTheirProgressHaveAFolderEach) {
    SimulationConfig config = measurementOfTwoExponents();
    config.lyapunovProgressEvery = 2;
    config.numberOfRuns = 3;
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.allFilesBytes(), 3 * estimate.filesBytes());
    EXPECT_TRUE(says(render(estimate, oneGpu(kPlentiful)), "At the end of each measurement the files take " + humanBytes(estimate.filesBytes()) + ", and those of the 3 measurements, which have a folder each, take " +
                                                       humanBytes(estimate.allFilesBytes()) + ".")) << render(estimate, oneGpu(kPlentiful));
}

/// A run that has no progress to write is not given the setting's file, whatever the setting holds, because the setting is meant for a measurement.
TEST(ResourceEstimateTest, ARunHasNoProgressFile) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.lyapunovProgressEvery = 2;
    for (const FileUse& file : resource_estimate::estimate(config).files) EXPECT_NE(file.name, "Lyapunov.dat");
}

/// The measurements follow one another as runs do, so several take the steps of one as many times, and a measurement takes exactly the steps that it says.
TEST(ResourceEstimateTest, SeveralMeasurementsTakeTheStepsOfOneAsManyTimes) {
    SimulationConfig config = measurementOfTwoExponents();
    config.numberOfRuns = 3;
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.runs, 3);
    EXPECT_EQ(estimate.gpus[0].measurementBytes, 6u * 975u * 8u) << "they follow one another, so the memory is that of one";
    const std::string text = render(estimate, oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "The file asks for 3 runs, one after the other (program.what_to_do_with_this_file), so the program takes 156 in all.")) << text;
}

/// A GPU that has less room than the fields and the states need is told that the measurement does not fit, and the advice names what holds states: fewer exponents, and every field on one GPU.
TEST(ResourceEstimateTest, AGpuThatHasNoRoomForTheStatesIsToldThatTheMeasurementDoesNotFit) {
    const Estimate estimate = resource_estimate::estimate(measurementOfTwoExponents());
    const uint64_t needed = estimate.gpus[0].total();
    const std::string text = render(estimate, oneGpu(needed - 1));
    EXPECT_TRUE(says(text, "the measurement does NOT fit.")) << text;
    EXPECT_TRUE(says(text, "or ask for fewer exponents with lyapunov_exponents.number_of_exponents_to_find, each of which holds two states")) << text;
    EXPECT_TRUE(says(text, "put every field on one GPU with room, by giving each gpu_index_that_holds_and_solves_this_field setting of the gpu sections the same value")) << text;
    EXPECT_TRUE(says(render(estimate, oneGpu(needed)), "it fits, but with less than a tenth to spare")) << "exactly enough, the states counted";
    EXPECT_TRUE(says(render(estimate, machineWith(0, {}, kPlentiful, kPlentiful)), "so whether the measurement fits was not checked")) << "no GPU to check against";
}

// ------------------------------------------------------------------------------------------------------------------
// A measurement that several engines share
// ------------------------------------------------------------------------------------------------------------------

namespace {

/// @return The measurement of two exponents, whose 3 paths are shared between an engine on each of `gpus`, in the order of the list.
SimulationConfig measurementSharedBetweenEnginesOn(const std::vector<int>& gpus) {
    SimulationConfig config = measurementOfTwoExponents();
    config.lyapunov.gpuOfEachEngine = gpus;
    return config;
}

/// @return A computer with two GPUs, the first with plenty of free memory and the second with `freeBytes`, and plenty of everything else.
MachineResources twoGpus(uint64_t freeBytesOfTheSecond) {
    return machineWith(2, {{0, "Test GPU 0", kPlentiful, kPlentiful}, {1, "Test GPU 1", freeBytesOfTheSecond, freeBytesOfTheSecond + (1ull << 30)}}, kPlentiful, kPlentiful);
}

} // namespace

/// Each engine is a complete solver with every field on its GPU, so an engine on GPU 1 holds all that a solver on GPU 0 holds, and where the configuration puts its fields is not used.
TEST(ResourceEstimateTest, EachEngineOfAMeasurementHoldsEveryFieldOnItsOwnGpu) {
    const Estimate one = resource_estimate::estimate(measurementOfTwoExponents());
    const Estimate shared = resource_estimate::estimate(measurementSharedBetweenEnginesOn({0, 1}));
    ASSERT_EQ(shared.gpus.size(), 2u);
    for (int device : {0, 1}) {
        EXPECT_EQ(gpuRow(shared, device).fieldBytes, one.gpus[0].fieldBytes) << "GPU " << device;
        EXPECT_EQ(gpuRow(shared, device).solverBytes, one.gpus[0].solverBytes) << "GPU " << device;
        EXPECT_EQ(gpuRow(shared, device).meshBytes, one.gpus[0].meshBytes) << "GPU " << device;
        EXPECT_EQ(gpuRow(shared, device).copyBytes, 0u) << "an engine reads no other GPU's fields";
    }
    EXPECT_EQ(gpuRow(shared, 0).holds, (std::vector<std::string>{"engine 1"}));
    EXPECT_EQ(gpuRow(shared, 1).holds, (std::vector<std::string>{"engine 2"}));
    EXPECT_EQ(shared.engineGpus, (std::vector<int>{0, 1}));
    EXPECT_EQ(shared.engines(), 2u);
    EXPECT_EQ(one.engines(), 1u);
}

/// The first engine's GPU holds the states of the paths, which are the starting point and the workspace of the measurement, 6 of them for 2 exponents, and every other engine one state, to step a path in.
TEST(ResourceEstimateTest, TheFirstEnginesGpuHoldsTheStatesOfThePathsAndEveryOtherEngineOneState) {
    const Estimate shared = resource_estimate::estimate(measurementSharedBetweenEnginesOn({1, 0, 2}));
    EXPECT_EQ(gpuRow(shared, 1).measurementBytes, 6u * 975u * 8u);
    EXPECT_EQ(gpuRow(shared, 0).measurementBytes, 975u * 8u);
    EXPECT_EQ(gpuRow(shared, 2).measurementBytes, 975u * 8u);
    EXPECT_EQ(shared.gpus.front().device, 0) << "the GPUs are listed by index, whichever engine is on them";
}

/// Engines on one GPU add up there: two solvers hold twice what one holds, and the second engine's state is added to the states of the paths.
TEST(ResourceEstimateTest, EnginesOnOneGpuAddUpThere) {
    const Estimate one = resource_estimate::estimate(measurementOfTwoExponents());
    const Estimate shared = resource_estimate::estimate(measurementSharedBetweenEnginesOn({0, 0}));
    ASSERT_EQ(shared.gpus.size(), 1u);
    EXPECT_EQ(shared.gpus[0].fieldBytes, 2 * one.gpus[0].fieldBytes);
    EXPECT_EQ(shared.gpus[0].solverBytes, 2 * one.gpus[0].solverBytes);
    EXPECT_EQ(shared.gpus[0].meshBytes, 2 * one.gpus[0].meshBytes);
    EXPECT_EQ(shared.gpus[0].measurementBytes, 7u * 975u * 8u);
    EXPECT_EQ(shared.gpus[0].holds, (std::vector<std::string>{"engine 1", "engine 2"}));
}

/// One engine in the list is a solver on the GPU that it names, with all the states of the measurement there.
TEST(ResourceEstimateTest, OneEngineInTheListIsOneSolverOnThatGpu) {
    const Estimate shared = resource_estimate::estimate(measurementSharedBetweenEnginesOn({1}));
    ASSERT_EQ(shared.gpus.size(), 1u);
    EXPECT_EQ(shared.gpus[0].device, 1);
    EXPECT_EQ(shared.gpus[0].measurementBytes, 6u * 975u * 8u);
    EXPECT_EQ(shared.steps, 52);
}

/// The steps of a measurement that engines share are the busiest engine's, which is how long it takes in steps: 7 of warm-up and 2 of the 3 paths for 3 intervals of 5 steps, 37 of the 52 in all.
TEST(ResourceEstimateTest, TheStepsOfASharedMeasurementAreThoseOfTheBusiestEngine) {
    const Estimate shared = resource_estimate::estimate(measurementSharedBetweenEnginesOn({0, 1}));
    EXPECT_EQ(shared.steps, 37);
    EXPECT_EQ(shared.measurement->solverSteps(), 52u) << "the solvers take as many steps in all as one would";
    EXPECT_EQ(resource_estimate::estimate(measurementSharedBetweenEnginesOn({0, 1, 2})).steps, 22);
}

/// The list of engines is for a measurement: a file that does not measure has no engines, whatever its settings hold.
TEST(ResourceEstimateTest, ARunHasNoEngines) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.lyapunov.gpuOfEachEngine = std::vector<int>{0, 1};
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_TRUE(estimate.engineGpus.empty());
    EXPECT_EQ(estimate.gpus.size(), 1u);
}

/// The report says that the engines share the paths, how many the busiest has and how long that makes the measurement, and where the engines are.
TEST(ResourceEstimateTest, TheReportOfASharedMeasurementSaysHowTheEnginesShareThePaths) {
    const std::string text = render(resource_estimate::estimate(measurementSharedBetweenEnginesOn({0, 1})), twoGpus(kPlentiful));
    EXPECT_TRUE(says(text, "Time steps: 52 steps of the solver in all, which are 7 of warm-up (lyapunov_exponents.warm_up_time_steps_before_measuring) and then 2 + 1 paths")) << text;
    EXPECT_TRUE(says(text, "They are shared between 2 engines, a complete solver on each GPU that program.use_gpus lists, which step at the same time: "
                           "the busiest has 2 of the 3 paths of every interval, so the measurement takes as long as 37 steps in a row.")) << text;
    EXPECT_TRUE(says(text, "holding engine 1.")) << text;
    EXPECT_TRUE(says(text, "holding engine 2.")) << text;
    EXPECT_FALSE(says(text, "copies of the other GPUs' fields")) << "an engine has every field of its own";
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

/// Three paths do not divide evenly between two engines, so one waits, and the report says so; four paths do, and it does not.
TEST(ResourceEstimateTest, TheReportSaysWhenThePathsDoNotDivideEvenlyBetweenTheEngines) {
    SimulationConfig config = measurementSharedBetweenEnginesOn({0, 1});
    std::string text = render(resource_estimate::estimate(config), twoGpus(kPlentiful));
    EXPECT_TRUE(says(text, "3 paths do not divide evenly between 2 engines, so an engine with fewer waits for the busiest at the end of every interval")) << text;
    config.lyapunov.numExponents = 3;
    text = render(resource_estimate::estimate(config), twoGpus(kPlentiful));
    EXPECT_FALSE(says(text, "do not divide evenly")) << text;
    EXPECT_TRUE(says(text, "the busiest has 2 of the 4 paths of every interval")) << text;
}

/// A measurement with one solver says nothing of engines, as it did.
TEST(ResourceEstimateTest, TheReportOfAMeasurementWithOneSolverSaysNothingOfEngines) {
    const std::string text = render(resource_estimate::estimate(measurementOfTwoExponents()), oneGpu(kPlentiful));
    EXPECT_FALSE(says(text, "engine")) << text;
    EXPECT_TRUE(says(text, "Time steps: 52 steps of the solver, which are 7 of warm-up")) << text;
}

/// A GPU that has no room for the engines on it is told that the measurement does not fit, and the advice is to list GPUs with room, not to move fields.
TEST(ResourceEstimateTest, AnEnginesGpuThatHasNoRoomIsToldToListGpusWithRoom) {
    const Estimate shared = resource_estimate::estimate(measurementSharedBetweenEnginesOn({0, 1}));
    const std::string text = render(shared, twoGpus(gpuRow(shared, 1).total() - 1));
    EXPECT_TRUE(says(text, "This computer's GPU 1 (Test GPU 1) has")) << text;
    EXPECT_TRUE(says(text, "the measurement does NOT fit. To make it fit: use a coarser grid, or list GPUs with room in program.use_gpus, which puts a complete solver on each")) << text;
    EXPECT_FALSE(says(text, "gpu_index_that_holds_and_solves_this_field")) << "the fields' places are not used by a measurement with engines";
}

/// A GPU that an engine is on and this computer lacks is named with the engine, and the message says to change the list of engines, not the places of the fields.
TEST(ResourceEstimateTest, AnEngineOnAGpuThisComputerLacksIsNamedWithTheSettingToChange) {
    const Estimate shared = resource_estimate::estimate(measurementSharedBetweenEnginesOn({0, 3}));
    EXPECT_EQ(lackingGpusMessage(shared, 2), "The configuration puts engines on GPU 3 (engine 2), and this computer has 2 GPUs, numbered 0 to 1. "
                                             "Set program.use_gpus to GPUs that this computer has.");
    EXPECT_EQ(lackingGpusMessage(shared, 4), "");
    EXPECT_TRUE(says(lackingGpusMessage(shared, 0), "GPU 0 (engine 1) and GPU 3 (engine 2), and this computer has no CUDA GPU.")) << "the lacking GPUs are named in order";
    expectSettingNamesToExist(lackingGpusMessage(shared, 2));
}

// ------------------------------------------------------------------------------------------------------------------
// Runs at the points of ranges, and runs that go at the same time on several GPUs
// ------------------------------------------------------------------------------------------------------------------

namespace {

/// @return The first grid's file, which asks for `runs` runs at each point, that go at the same time on the GPUs of `gpus`, one run on each.
SimulationConfig runsAtTheSameTimeOn(int runs, const std::vector<int>& gpus) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.numberOfRuns = runs;
    config.gpuOfEachRunAtTheSameTime = gpus;
    return config;
}

/// @return The first grid's file, which asks for `starts` runs at each of the 6 points of grashof 1000 and 2000 with hartmann 100, 200 and 300.
SimulationConfig runsOverRanges(int starts) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.numberOfRuns = starts;
    return cfd_configs::loopedOverRanges(config, 2, 3);
}

} // namespace

/// Every point of the ranges has the runs that the file asks for at each, and each run has a folder of its own: 3 runs at each of 6 points are 18 runs, each with the files of one.
TEST(ResourceEstimateTest, TheEstimateCountsTheRunsAtEveryPointOfTheRanges) {
    const Estimate one = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const Estimate over = resource_estimate::estimate(runsOverRanges(3));
    EXPECT_EQ(over.runs, 18);
    EXPECT_EQ(over.sweepPoints, 6u);
    EXPECT_EQ(over.runsAtEachPoint, 3);
    EXPECT_EQ(over.allFilesBytes(), 18 * one.filesBytes());
    EXPECT_EQ(over.diskBytes(), 18 * one.filesBytes() + one.replacementBytes);
    EXPECT_EQ(over.gpus[0].total(), one.gpus[0].total()) << "the runs follow one another, so the memory is that of one";
    EXPECT_EQ(one.sweepPoints, 1u);
}

/// The report says how the runs divide between the points, and that they go one after the other, and takes the steps of every run.
TEST(ResourceEstimateTest, TheReportOfARunOverRangesSaysHowManyRunsThereAreAtEachPointAndHowManyStepsTheyTakeInAll) {
    const std::string text = render(resource_estimate::estimate(runsOverRanges(3)), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "The file asks for 18 runs, 3 at each of the 6 points of the ranges, one after the other (program.what_to_do_with_this_file), so the program takes up to 18000 in all.")) << text;
    EXPECT_TRUE(says(text, "those of the 18 runs, which have a folder each")) << text;
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

/// One run at each point is a run for each point, and the report says so in place of saying how many there are at each.
TEST(ResourceEstimateTest, OneRunAtEachPointOfTheRangesIsARunForEachPoint) {
    const Estimate over = resource_estimate::estimate(runsOverRanges(1));
    EXPECT_EQ(over.runs, 6);
    EXPECT_EQ(describeTheRuns(over), "6 runs, one at each of the 6 points of the ranges, one after the other (program.what_to_do_with_this_file)");
    EXPECT_EQ(describeTheRuns(resource_estimate::estimate(runsOverRanges(3))), "18 runs, 3 at each of the 6 points of the ranges, one after the other (program.what_to_do_with_this_file)");
}

/// Runs that go one after the other have no GPU of their own and are one worker, and take the steps of all of them in a row.
TEST(ResourceEstimateTest, RunsThatGoOneAfterTheOtherHaveNoRunGpusAndOneWorker) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.numberOfRuns = 4;
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_TRUE(estimate.runGpus.empty());
    EXPECT_EQ(estimate.workers(), 1u);
    EXPECT_EQ(estimate.mostWorkersOnAGpu(), 1u);
    EXPECT_EQ(estimate.runsInARow(), 4u);
    EXPECT_EQ(estimate.replacementBytesAtOnce(), estimate.replacementBytes);
}

/// Each run that goes at the same time is a complete solver with every field on the GPU of its worker, and needs no copy of another GPU's fields.
TEST(ResourceEstimateTest, RunsThatGoAtTheSameTimeEachHoldACompleteSolverOnTheirOwnGpu) {
    const Estimate one = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const Estimate together = resource_estimate::estimate(runsAtTheSameTimeOn(4, {0, 1}));
    ASSERT_EQ(together.gpus.size(), 2u);
    for (const int device : {0, 1}) {
        EXPECT_EQ(gpuRow(together, device).fieldBytes, one.gpus[0].fieldBytes) << "GPU " << device;
        EXPECT_EQ(gpuRow(together, device).solverBytes, one.gpus[0].solverBytes) << "GPU " << device;
        EXPECT_EQ(gpuRow(together, device).meshBytes, one.gpus[0].meshBytes) << "GPU " << device;
        EXPECT_EQ(gpuRow(together, device).copyBytes, 0u) << "a run reads no other GPU's fields";
    }
    EXPECT_EQ(gpuRow(together, 0).holds, (std::vector<std::string>{"run worker 1"}));
    EXPECT_EQ(gpuRow(together, 1).holds, (std::vector<std::string>{"run worker 2"}));
    EXPECT_EQ(together.runGpus, (std::vector<int>{0, 1}));
    EXPECT_EQ(together.workers(), 2u);
}

/// The places of the fields in the file are not used by runs that go at the same time: each run has every field on its own GPU, whatever the file says of the fields.
TEST(ResourceEstimateTest, ThePlacesOfTheFieldsAreNotUsedByRunsThatGoAtTheSameTime) {
    SimulationConfig config = runsAtTheSameTimeOn(4, {0, 1});
    config.gpuVelocity.x = FieldGpuConfig{1, true};
    config.gpuPressure = FieldGpuConfig{1, false};
    const Estimate together = resource_estimate::estimate(config);
    const Estimate plain = resource_estimate::estimate(runsAtTheSameTimeOn(4, {0, 1}));
    for (const int device : {0, 1}) EXPECT_EQ(gpuRow(together, device).total(), gpuRow(plain, device).total()) << "GPU " << device;
}

/// Runs on one GPU add up there: two solvers hold twice what one holds.
TEST(ResourceEstimateTest, RunsThatGoAtTheSameTimeOnOneGpuAddUpThere) {
    const Estimate one = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const Estimate together = resource_estimate::estimate(runsAtTheSameTimeOn(4, {0, 0}));
    ASSERT_EQ(together.gpus.size(), 1u);
    EXPECT_EQ(together.gpus[0].fieldBytes, 2 * one.gpus[0].fieldBytes);
    EXPECT_EQ(together.gpus[0].solverBytes, 2 * one.gpus[0].solverBytes);
    EXPECT_EQ(together.gpus[0].meshBytes, 2 * one.gpus[0].meshBytes);
    EXPECT_EQ(together.gpus[0].holds, (std::vector<std::string>{"run worker 1", "run worker 2"}));
}

/// One run at a time in the list is one solver on the GPU that it names, and is no run at the same time as another.
TEST(ResourceEstimateTest, OneGpuInTheListOfRunsIsOneSolverOnThatGpuAndOneWorker) {
    const Estimate together = resource_estimate::estimate(runsAtTheSameTimeOn(3, {1}));
    ASSERT_EQ(together.gpus.size(), 1u);
    EXPECT_EQ(together.gpus[0].device, 1);
    EXPECT_EQ(together.workers(), 1u);
    EXPECT_EQ(together.runsInARow(), 3u);
}

/// What the busiest GPU takes in a row: the runs divided between the workers, rounded up, times the workers that share the busiest GPU, which each make a run as slowly as the others there let it.
TEST(ResourceEstimateTest, TheStepsOfRunsThatGoAtTheSameTimeAreThoseOfTheBusiestGpu) {
    EXPECT_EQ(resource_estimate::estimate(runsAtTheSameTimeOn(5, {0, 1})).runsInARow(), 3u) << "ceil(5 / 2) runs on each GPU";
    EXPECT_EQ(resource_estimate::estimate(runsAtTheSameTimeOn(4, {0, 1})).runsInARow(), 2u);
    EXPECT_EQ(resource_estimate::estimate(runsAtTheSameTimeOn(5, {0, 0})).runsInARow(), 6u) << "ceil(5 / 2) = 3 runs for each of 2 workers that share a GPU";
    EXPECT_EQ(resource_estimate::estimate(runsAtTheSameTimeOn(5, {0, 1, 0})).runsInARow(), 4u) << "ceil(5 / 3) = 2 runs for each of 2 workers that share GPU 0";
    EXPECT_EQ(resource_estimate::estimate(runsAtTheSameTimeOn(2, {0, 1, 2, 3})).runsInARow(), 1u) << "no more workers are used than there are runs, and the rest wait for none";
}

/// The memory of the computer and the disk that replaces the checkpoints are those of every run that goes at the same time, which may all write a checkpoint at once.
TEST(ResourceEstimateTest, RunsThatGoAtTheSameTimeNeedTheComputerMemoryAndTheReplacingDiskOfEachOfThem) {
    const Estimate one = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const Estimate together = resource_estimate::estimate(runsAtTheSameTimeOn(4, {0, 1}));
    EXPECT_EQ(together.hostBytes, 2 * one.hostBytes);
    EXPECT_EQ(together.replacementBytesAtOnce(), 2 * one.replacementBytes);
    EXPECT_EQ(together.diskBytes(), 4 * one.filesBytes() + 2 * one.replacementBytes);
}

/// The report of runs at the same time says how they go, whose steps it counts, which GPU holds which run, and that the computer's memory is for all of them.
TEST(ResourceEstimateTest, TheReportOfRunsAtTheSameTimeSaysHowTheyGoAndWhichGpusHoldThem) {
    const std::string text = render(resource_estimate::estimate(runsAtTheSameTimeOn(5, {0, 1})), twoGpus(kPlentiful));
    EXPECT_TRUE(says(text, "The file asks for 5 runs, 2 at a time, on GPUs 0 and 1 (program.what_to_do_with_this_file and program.use_gpus), so the busiest GPU takes up to 3000 in all.")) << text;
    EXPECT_TRUE(says(text, "holding run worker 1.")) << text;
    EXPECT_TRUE(says(text, "holding run worker 2.")) << text;
    EXPECT_TRUE(says(text, "That is for the 2 runs that go at the same time, which may all write a checkpoint at once.")) << text;
    EXPECT_FALSE(says(text, "copies of the other GPUs' fields")) << "a run has every field of its own";
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

/// Runs at the same time at the points of ranges are counted over all of the points, and the report says both.
TEST(ResourceEstimateTest, TheReportOfRunsOverRangesAtTheSameTimeSaysBoth) {
    SimulationConfig config = runsOverRanges(3);
    config.gpuOfEachRunAtTheSameTime = std::vector<int>{0, 1};
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(estimate.runsInARow(), 9u);
    const std::string text = render(estimate, twoGpus(kPlentiful));
    EXPECT_TRUE(says(text, "The file asks for 18 runs, 3 at each of the 6 points of the ranges, 2 at a time, on GPUs 0 and 1 (program.what_to_do_with_this_file and program.use_gpus), "
                           "so the busiest GPU takes up to 9000 in all.")) << text;
}

/// A report of runs one after the other, and of the single run of a file, says nothing of GPUs for runs or of memory for runs at the same time.
TEST(ResourceEstimateTest, TheReportOfRunsOneAfterTheOtherSaysNothingOfRunsAtTheSameTime) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.numberOfRuns = 4;
    const std::string text = render(resource_estimate::estimate(config), oneGpu(kPlentiful));
    EXPECT_FALSE(says(text, "run worker")) << text;
    EXPECT_FALSE(says(text, "go at the same time")) << text;
    EXPECT_FALSE(says(text, "program.use_gpus")) << text;
}

/// A GPU that has no room for the run on it is told that the run does not fit, and the advice is to list GPUs with room, not to move fields.
TEST(ResourceEstimateTest, ARunWorkersGpuThatHasNoRoomIsToldToListGpusWithRoom) {
    const Estimate together = resource_estimate::estimate(runsAtTheSameTimeOn(4, {0, 1}));
    const std::string text = render(together, twoGpus(gpuRow(together, 1).total() - 1));
    EXPECT_TRUE(says(text, "This computer's GPU 1 (Test GPU 1) has")) << text;
    EXPECT_TRUE(says(text, "the run does NOT fit. To make it fit: use a coarser grid, or list GPUs with room in program.use_gpus, which makes a complete run on each, "
                           "and list a GPU only as often as it has room for runs")) << text;
    EXPECT_FALSE(says(text, "gpu_index_that_holds_and_solves_this_field")) << "the fields' places are not used by runs at the same time";
}

/// A GPU that a run is on and this computer lacks is named with its worker, and the message says to change the list of runs, not the places of the fields.
TEST(ResourceEstimateTest, ARunOnAGpuThisComputerLacksIsNamedWithTheSettingToChange) {
    const Estimate together = resource_estimate::estimate(runsAtTheSameTimeOn(4, {0, 3}));
    EXPECT_EQ(lackingGpusMessage(together, 2), "The configuration puts runs on GPU 3 (run worker 2), and this computer has 2 GPUs, numbered 0 to 1. "
                                               "Set program.use_gpus to GPUs that this computer has.");
    EXPECT_EQ(lackingGpusMessage(together, 4), "");
    EXPECT_TRUE(says(lackingGpusMessage(together, 0), "GPU 0 (run worker 1) and GPU 3 (run worker 2), and this computer has no CUDA GPU.")) << "the lacking GPUs are named in order";
    expectSettingNamesToExist(lackingGpusMessage(together, 2));
}

/// A measurement of the Lyapunov exponents made by each run that goes at the same time keeps all of its states on the GPU of that run, 6 of them for 2 exponents.
TEST(ResourceEstimateTest, EachRunAtTheSameTimeThatMeasuresHoldsAllTheStatesOfItsMeasurement) {
    SimulationConfig config = measurementOfTwoExponents();
    config.numberOfRuns = 4;
    config.gpuOfEachRunAtTheSameTime = std::vector<int>{0, 1};
    const Estimate together = resource_estimate::estimate(config);
    EXPECT_EQ(gpuRow(together, 0).measurementBytes, 6u * 975u * 8u);
    EXPECT_EQ(gpuRow(together, 1).measurementBytes, 6u * 975u * 8u);
    config.gpuOfEachRunAtTheSameTime = std::vector<int>{0, 0};
    EXPECT_EQ(gpuRow(resource_estimate::estimate(config), 0).measurementBytes, 12u * 975u * 8u) << "two measurements on one GPU keep twice the states there";
}

/// The steps of runs that measure at the same time are those of the busiest GPU: the 52 steps of a measurement, 2 of the 4 runs in a row.
TEST(ResourceEstimateTest, TheStepsOfMeasurementsThatGoAtTheSameTimeAreThoseOfTheBusiestGpu) {
    SimulationConfig config = measurementOfTwoExponents();
    config.numberOfRuns = 4;
    config.gpuOfEachRunAtTheSameTime = std::vector<int>{0, 1};
    const Estimate together = resource_estimate::estimate(config);
    EXPECT_EQ(together.steps, 52);
    const std::string text = render(together, twoGpus(kPlentiful));
    EXPECT_TRUE(says(text, "The file asks for 4 runs, 2 at a time, on GPUs 0 and 1 (program.what_to_do_with_this_file and program.use_gpus), so the busiest GPU takes 104 in all.")) << text;
}

TEST(ResourceEstimateTest, TheReportNamesTheGridThePrecisionAndTheFieldsOfEachGpu) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const std::string text = render(estimate, oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "GPU memory, in double precision on a grid of 4 x 4 x 4 intervals:")) << text;
    EXPECT_TRUE(says(text, "GPU 0: 21.4 KiB (fields 14.1 KiB, solver matrices 6.99 KiB, mesh 320 B)")) << text;
    EXPECT_TRUE(says(text, "holding gpu.temperature, gpu.velocity.x, gpu.velocity.y, gpu.velocity.z, gpu.pressure, gpu.electric_potential.")) << text;
    EXPECT_TRUE(says(text, "Time steps: at most 1000 (numerics.total_time 0.1 divided by numerics.time_step_size 0.0001)")) << text;
}

TEST(ResourceEstimateTest, TheReportWritesTheDurationAndTheTimeStepWithFourSignificantDigits) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.runDuration = 0.123456;
    config.timeStep = 0.0001234567;
    const Estimate estimate = resource_estimate::estimate(config);
    const std::string text = render(estimate, oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "Time steps: at most " + std::to_string(estimate.steps) + " (numerics.total_time 0.1235 divided by numerics.time_step_size 0.0001235)")) << text;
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
    const MachineResources machine = machineWith(4, {{0, "A GPU with a long name that goes on, GeForce Ultra 9000", 100, 200}, {1, "B", 1ull << 33, 1ull << 34}}, 1000, 1000);
    expectLinesToFit(render(resource_estimate::estimate(config), machine));
    expectLinesToFit(render(resource_estimate::estimate(config), machineWith(0, {}, std::nullopt, std::nullopt)));
}

TEST(ResourceEstimateTest, EverySettingTheReportNamesIsARealSetting) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    for (const Precision precision : {Precision::Double, Precision::Single}) {
        config.precision = precision;
        const Estimate estimate = resource_estimate::estimate(config);
        expectSettingNamesToExist(render(estimate, oneGpu(100)));
        expectSettingNamesToExist(render(estimate, oneGpu(kPlentiful)));
        expectSettingNamesToExist(render(estimate, machineWith(0, {}, std::nullopt, std::nullopt)));
    }
}

TEST(ResourceEstimateTest, TheReportSaysThatAnEarlyStopMeansFewerSteps) {
    const SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    const std::string text = render(resource_estimate::estimate(config), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "fewer if every residual falls below numerics.stop_early_when_largest_residual_is_below first")) << text;
    EXPECT_FALSE(says(text, "measure_speed")) << "check_settings times the steps after the report, so the report need not say how to";
}

TEST(ResourceEstimateTest, AGpuThatTheComputerLacksIsNamedWithTheFieldsThatAreOnIt) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{2, true}, FieldGpuConfig{2, true});
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_EQ(lackingGpusMessage(estimate, 3), "") << "GPUs 0, 1 and 2 are all there";
    EXPECT_EQ(lackingGpusMessage(estimate, 4), "");

    EXPECT_EQ(lackingGpusMessage(estimate, 2),
              "The configuration puts fields on GPU 2 (gpu.velocity.y, gpu.velocity.z), and this computer has 2 GPUs, numbered 0 to 1. "
              "Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has.");
    EXPECT_TRUE(says(lackingGpusMessage(estimate, 1), "GPU 1 (gpu.velocity.x) and GPU 2 (gpu.velocity.y, gpu.velocity.z), and this computer has 1 GPU, numbered 0."));
    EXPECT_TRUE(says(lackingGpusMessage(estimate, 0), "GPU 0 (gpu.temperature, gpu.pressure, gpu.electric_potential), GPU 1 (gpu.velocity.x) and GPU 2 (gpu.velocity.y, gpu.velocity.z), "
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

TEST(SpeedReportTest, SeveralRunsTakeTheTimeOfOneRunAsManyTimes) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.numberOfRuns = 3;
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The run: at most 1000 steps, so about 51.2 s of stepping and 1.84 s of setting up, 53.0 s in all.")) << text;
    EXPECT_TRUE(says(text, "The file asks for 3 runs, one after the other (program.what_to_do_with_this_file), so about 2.65 min in all.")) << text;
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

TEST(SpeedReportTest, ARunThatIsTheOnlyOneIsNotSaidToBeOneOfSeveral) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    EXPECT_FALSE(says(renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config), "The file asks for"));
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

TEST(SpeedReportTest, TheRunLineMultipliesTheTimeOfAStepByTheNumberOfStepsAndSaysAnEarlyStopTakesFewer) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.runDuration = 199.5 * config.timeStep;
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The run: at most 200 steps, so about 10.2 s of stepping")) << text;
    EXPECT_TRUE(says(text, "It takes fewer steps if every residual falls below numerics.stop_early_when_largest_residual_is_below first")) << text;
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
    EXPECT_TRUE(says(text, "The conservation check, which a run makes every 40 steps (output.print_conservation_checks_to_terminal_every_this_many_time_steps)")) << text;
    EXPECT_TRUE(says(text, "takes longer than an ordinary step and is not in the timing.")) << text;
}

TEST(SpeedReportTest, NoLineIsWiderThanAHundredColumnsAndEverySettingNamedIsReal) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.runConservationChecks = true;
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    expectLinesToFit(text);
    expectSettingNamesToExist(text);
}

/// A measurement of the Lyapunov exponents is projected from the timed steps as a run is: its 52 steps are 7 of warm-up and 3 paths of 3 intervals of 5 steps, and each step takes 51.2 ms.
TEST(SpeedReportTest, AMeasurementIsProjectedFromTheStepsOfItsWarmUpAndOfItsPaths) {
    const SimulationConfig config = measurementOfTwoExponents();
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "How long this measurement of the Lyapunov exponents takes on this computer, from a rehearsal of a few steps (nothing was written):")) << text;
    EXPECT_TRUE(says(text, "Setting up: 1.84 s, for building the mesh, the fields and the solvers and setting the starting flow. A measurement does that once.")) << text;
    EXPECT_TRUE(says(text, "Stepping: 51.2 ms a step in double precision, the mean of 10 steps timed after 3 warm-up steps")) << text;
    EXPECT_TRUE(says(text, "The measurement: 52 steps, which are 7 of warm-up and then 3 paths times 3 intervals times 5 steps, so about 2.66 s of stepping and 1.84 s of setting up, "
                           "4.50 s in all.")) << text;
    EXPECT_FALSE(says(text, "numerics.stop_early_when_largest_residual_is_below")) << "a measurement does not stop early";
    EXPECT_FALSE(says(text, "The run:")) << text;
}

/// A measurement that may end early is projected for the steps that it takes at most, and the paragraph says so, and when it ends sooner.
TEST(SpeedReportTest, AMeasurementThatMayEndEarlyIsProjectedForTheMostItTakes) {
    const SimulationConfig config = measurementThatMayEndEarly();
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The measurement: at most 52 steps, which are 7 of warm-up and then 3 paths times at most 3 intervals times 5 steps, so if it takes all of them, about 2.66 s of stepping and 1.84 s "
                           "of setting up, 4.50 s in all. It ends sooner if the latest 2 estimates of every exponent, kept every interval, differ by less than 0.001.")) << text;
}

/// Several measurements that may end early are projected as up to the time of one as many times.
TEST(SpeedReportTest, SeveralMeasurementsThatMayEndEarlyTakeUpToTheTimeOfOneAsManyTimes) {
    SimulationConfig config = measurementThatMayEndEarly();
    config.numberOfRuns = 3;
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "so up to about ")) << text;
}

/// A file that does not give the settings is a run, and its report says "A run does that once.", as it did.
TEST(SpeedReportTest, ARunIsToldThatItSetsUpOnce) {
    const SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "How long this run takes on this computer, from a rehearsal of a few steps (nothing was written):")) << text;
    EXPECT_TRUE(says(text, "and setting the starting flow. A run does that once.")) << text;
}

/// Measurements follow one another as runs do: 3 of them take 3 x (2.6624 + 1.84) = 13.5 s.
TEST(SpeedReportTest, SeveralMeasurementsTakeTheTimeOfOneAsManyTimes) {
    SimulationConfig config = measurementOfTwoExponents();
    config.numberOfRuns = 3;
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "4.50 s in all. The file asks for 3 runs, one after the other (program.what_to_do_with_this_file), so about 13.5 s in all.")) << text;
}

/// The orthonormalization at the end of an interval and the copying of the paths into the solver and out of it are not timed, and a timed step is one step of the time scheme in the solver.
TEST(SpeedReportTest, WhatTheTimedStepsOfAMeasurementLeaveOutIsSaid) {
    const SimulationConfig config = measurementOfTwoExponents();
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "Not included, and added to this: the orthonormalization of the perturbations at the end of each interval, the copying of each path into the solver and out of it "
                           "(once for each path at every interval), and printing.")) << text;
    EXPECT_TRUE(says(text, "Each timed step is one step of the time scheme in the solver.")) << text;
    EXPECT_FALSE(says(text, "is copied into the solver, one step of the time scheme is taken")) << "a timed step has no copy in or out";
    EXPECT_FALSE(says(text, "checkpoint")) << "a measurement writes no files";
    expectLinesToFit(text);
    expectSettingNamesToExist(text);
}

/// A measurement that engines share takes the time of the busiest engine's steps: 37 steps in a row of the 52 in all, each of them 51.2 ms.
TEST(SpeedReportTest, ASharedMeasurementIsProjectedFromTheStepsOfTheBusiestEngine) {
    const SimulationConfig config = measurementSharedBetweenEnginesOn({0, 1});
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The measurement: 37 steps in a row on the busiest of 2 engines, which are 7 of warm-up and then 2 paths times 3 intervals times 5 steps, "
                           "so about 1.89 s of stepping and 1.84 s of setting up, 3.73 s in all.")) << text;
}

/// The timed steps are the first engine's and stand for the others, and the copies between the GPUs are not timed; the report says both.
TEST(SpeedReportTest, WhatTheTimedStepsOfASharedMeasurementStandForAndLeaveOutIsSaid) {
    const SimulationConfig config = measurementSharedBetweenEnginesOn({0, 1});
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The steps timed are the first engine's, which stands for the others, so the engines are taken to be equally fast, and the copies of the paths to and from the "
                           "GPUs of the other engines, which are two for each path of such an engine at every interval, are not timed.")) << text;
    EXPECT_FALSE(says(renderSpeed(sampleMeasurement(), resource_estimate::estimate(measurementOfTwoExponents()), measurementOfTwoExponents()), "engine")) << "one solver has nothing to say of engines";
    expectLinesToFit(text);
    expectSettingNamesToExist(text);
}

/// Several measurements of engines take the steps of the busiest as many times, and the report says whose steps they are.
TEST(SpeedReportTest, SeveralSharedMeasurementsTakeTheStepsOfTheBusiestEngineAsManyTimes) {
    SimulationConfig config = measurementSharedBetweenEnginesOn({0, 1});
    config.numberOfRuns = 3;
    const Estimate estimate = resource_estimate::estimate(config);
    EXPECT_TRUE(says(render(estimate, twoGpus(kPlentiful)), "so the busiest engine takes 111 in all.")) << "3 x 37 steps";
    EXPECT_TRUE(says(renderSpeed(sampleMeasurement(), estimate, config), "so about 11.2 s in all.")) << "3 x (1.8944 + 1.84) seconds";
}

/// What the rehearsal in single precision measured: setting up took 0.62 s, 10 steps were timed after 3 warm-up steps and took 10.2 ms on average.
SpeedMeasurement sampleMeasurementInSinglePrecision() {
    SpeedMeasurement measurement;
    measurement.precision = Precision::Single;
    measurement.setupSeconds = 0.62;
    measurement.warmUpSteps = 3;
    measurement.timedSteps = 10;
    measurement.secondsPerStep = 0.0102;
    measurement.fastestStepSeconds = 0.0099;
    measurement.slowestStepSeconds = 0.0111;
    return measurement;
}

/// @return The sample measurement with the rehearsal in single precision that goes with it.
SpeedMeasurement sampleMeasurementWithSinglePrecision() {
    SpeedMeasurement measurement = sampleMeasurement();
    measurement.inSinglePrecision = std::make_shared<const SpeedMeasurement>(sampleMeasurementInSinglePrecision());
    return measurement;
}

/// The steps in single precision are timed at their own mean and the setting up of their solver is added: 48 steps of 51.2 ms and 4 of 10.2 ms make 2.50 s, and 1.84 s and 0.62 s of setting up make 2.46 s.
TEST(SpeedReportTest, TheStepsInSinglePrecisionAreProjectedFromTheirOwnTimeAndTheirSettingUpIsAdded) {
    const SimulationConfig config = measurementWithFourStepsInSinglePrecision();
    const std::string text = renderSpeed(sampleMeasurementWithSinglePrecision(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "so about 2.50 s of stepping and 2.46 s of setting up, 4.96 s in all.")) << text;
    EXPECT_TRUE(says(text, "Single precision: the first 4 steps of the warm-up take 10.2 ms a step, the mean of 10 steps timed (the fastest took 9.90 ms, the slowest 11.1 ms), "
                           "and setting up that solver takes 620 ms.")) << text;
    expectLinesToFit(text);
    expectSettingNamesToExist(text);
}

/// A measurement that takes no steps in single precision is projected from the steps of the run alone, whatever else was rehearsed, and the report says nothing of single precision.
TEST(SpeedReportTest, AMeasurementWithNoStepsInSinglePrecisionIsProjectedFromTheStepsOfTheRunAlone) {
    const SimulationConfig config = measurementOfTwoExponents();
    const std::string text = renderSpeed(sampleMeasurementWithSinglePrecision(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "so about 2.66 s of stepping and 1.84 s of setting up, 4.50 s in all.")) << text;
    EXPECT_FALSE(says(text, "Single precision:")) << text;
}

/// A measurement that was not rehearsed in single precision is projected from the steps of the run alone, and the report has no paragraph on single precision.
TEST(SpeedReportTest, AMeasurementThatWasNotRehearsedInSinglePrecisionIsProjectedFromTheStepsOfTheRunAlone) {
    const SimulationConfig config = measurementWithFourStepsInSinglePrecision();
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "so about 2.66 s of stepping and 1.84 s of setting up, 4.50 s in all.")) << text;
    EXPECT_FALSE(says(text, "Single precision:")) << text;
}

/// Several measurements each take the steps in both precisions and both settings up: 3 x (2.4984 + 2.46) seconds.
TEST(SpeedReportTest, SeveralMeasurementsEachTakeTheStepsInBothPrecisionsAndBothSettingsUp) {
    SimulationConfig config = measurementWithFourStepsInSinglePrecision();
    config.numberOfRuns = 3;
    const std::string text = renderSpeed(sampleMeasurementWithSinglePrecision(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "so about 14.9 s in all.")) << text;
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

TEST(UsageTextTest, TheUsageSaysWhatTheFileChoosesBetween) {
    const std::string usage = config_schema::usageText();
    EXPECT_TRUE(says(usage, "cfdSolver <config.json> Does what the file says to do with it: runs the simulation, unless the file's")) << usage;
    EXPECT_TRUE(says(usage, "program.what_to_do_with_this_file asks for its settings to be checked and a few steps timed, or for the largest grid to be found. "
                            "A file that gives the settings of lyapunov_exponents measures the Lyapunov exponents in place of a run.")) << usage;
}

// ------------------------------------------------------------------------------------------------------------------
// Whether this computer can time a few steps
// ------------------------------------------------------------------------------------------------------------------

/// A computer that has the GPU that the file names, with room for what the run needs there and for the computer's own memory, can time a few steps, and nothing is said.
TEST(ResourceEstimateTest, ARunThatThisComputerCanTakeStepsOfIsNotRefusedATiming) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    EXPECT_EQ(resource_estimate::whyItCannotBeTimed(estimate, oneGpu(kPlentiful)), "");
}

/// A computer without a GPU cannot time the steps, and the reason is the message that names the GPU that the file puts the fields on and says what to change.
TEST(ResourceEstimateTest, AComputerWithoutAGpuCannotTimeTheSteps) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const std::string why = resource_estimate::whyItCannotBeTimed(estimate, machineWith(0, {}, kPlentiful, kPlentiful));
    EXPECT_EQ(why, resource_estimate::lackingGpusMessage(estimate, 0));
    EXPECT_TRUE(says(why, "this computer has no CUDA GPU")) << why;
    EXPECT_TRUE(says(why, "Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has.")) << why;
}

/// A file that puts a field on a GPU that this computer lacks cannot be timed here, and the reason says which GPU.
TEST(ResourceEstimateTest, AGpuThatTheComputerLacksStopsTheTiming) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{1, true}, FieldGpuConfig{1, true}, FieldGpuConfig{1, true});
    const std::string why = resource_estimate::whyItCannotBeTimed(resource_estimate::estimate(config), oneGpu(kPlentiful));
    EXPECT_TRUE(says(why, "GPU 1")) << why;
    EXPECT_TRUE(says(why, "this computer has 1 GPU, numbered 0")) << why;
}

/// A GPU that has less room than the run needs there stops the timing, and the reason says how much it has, how much the run needs, and what to change.
TEST(ResourceEstimateTest, AGpuWithTooLittleRoomStopsTheTiming) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const std::string why = resource_estimate::whyItCannotBeTimed(estimate, oneGpu(100));
    EXPECT_TRUE(says(why, "This computer's GPU 0 has 100 B free, and the run needs " + humanBytes(estimate.gpus[0].total()) + " on it.")) << why;
    EXPECT_TRUE(says(why, "To make it fit: use a coarser grid, or ")) << why;
}

/// A measurement whose GPU has too little room for its states is told so in the same way, as a measurement.
TEST(ResourceEstimateTest, AGpuWithTooLittleRoomForAMeasurementStopsTheTiming) {
    const Estimate estimate = resource_estimate::estimate(measurementOfTwoExponents());
    EXPECT_TRUE(says(resource_estimate::whyItCannotBeTimed(estimate, oneGpu(100)), "and the measurement needs ")) << "a measurement is not called a run";
}

/// A computer whose own memory is short of what writing a checkpoint takes cannot time a run; one that does not say how much memory it has can.
TEST(ResourceEstimateTest, TooLittleComputerMemoryStopsTheTimingOfARun) {
    const Estimate estimate = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    ASSERT_GT(estimate.hostBytes, 1u);
    const MachineResources oneGpuNoRoomForTheHost = machineWith(1, {{0, "Test GPU", kPlentiful, kPlentiful}}, estimate.hostBytes - 1, kPlentiful);
    EXPECT_TRUE(says(resource_estimate::whyItCannotBeTimed(estimate, oneGpuNoRoomForTheHost), "of memory available, and the run needs up to " + humanBytes(estimate.hostBytes))) << "short";
    const MachineResources unknownHost = machineWith(1, {{0, "Test GPU", kPlentiful, kPlentiful}}, std::nullopt, kPlentiful);
    EXPECT_EQ(resource_estimate::whyItCannotBeTimed(estimate, unknownHost), "");
}

/// A measurement needs none of the computer's memory that a checkpoint takes, so a computer short of it can still time one.
TEST(ResourceEstimateTest, AMeasurementIsNotStoppedByTheComputersMemory) {
    const Estimate estimate = resource_estimate::estimate(measurementOfTwoExponents());
    const MachineResources noHostMemory = machineWith(1, {{0, "Test GPU", kPlentiful, kPlentiful}}, 0, kPlentiful);
    EXPECT_EQ(resource_estimate::whyItCannotBeTimed(estimate, noHostMemory), "");
}


namespace {

/// @return `config` with a start-up of 20 steps of 5e-05, which cover the simulated time 0.001.
SimulationConfig withAStartUpOfTwentySteps(SimulationConfig config) {
    config.startUpTimeStep = 5e-5;
    config.startUpDuration = 0.001;
    return config;
}

} // namespace

/// The estimate keeps the start-up apart from the run: the run's steps are those of numerics.total_time alone, and the start-up's steps are its own.
TEST(StartUpEstimateTest, TheEstimateCountsTheStepsOfTheStartUpApartFromTheStepsOfTheRun) {
    const Estimate plain = resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4)));
    const Estimate started = resource_estimate::estimate(withAStartUpOfTwentySteps(configOf(XYZ<int>(4, 4, 4))));
    EXPECT_EQ(started.startUp.steps, 20);
    EXPECT_EQ(started.startUp.timeStep, 5e-5);
    EXPECT_EQ(started.startUp.duration, 0.001);
    EXPECT_EQ(started.steps, plain.steps) << "the steps of the run do not count the start-up";
    EXPECT_EQ(plain.startUp.steps, 0);
}

TEST(StartUpEstimateTest, TheReportOfARunSaysHowManyStepsTheStartUpTakesAndThatTheRunsTimeDoesNotCountThem) {
    const std::string text = render(resource_estimate::estimate(withAStartUpOfTwentySteps(configOf(XYZ<int>(4, 4, 4)))), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "The start-up takes 20 more steps, of 5e-05 each (numerics.start_up_time_step_size), which cover the simulated time 0.001 (numerics.start_up_total_time); "
                           "numerics.total_time does not count them.")) << text;
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

TEST(StartUpEstimateTest, TheReportOfAMeasurementSaysThatTheWarmUpDoesNotCountTheStartUpAndNamesNoRunTime) {
    const std::string text = render(resource_estimate::estimate(withAStartUpOfTwentySteps(measurementOfTwoExponents())), oneGpu(kPlentiful));
    EXPECT_TRUE(says(text, "The start-up takes 20 more steps, of 5e-05 each (numerics.start_up_time_step_size), which cover the simulated time 0.001 (numerics.start_up_total_time); "
                           "lyapunov_exponents.warm_up_time_steps_before_measuring does not count them.")) << text;
    EXPECT_FALSE(says(text, "numerics.total_time")) << "a measurement is not as long as a run";
    expectSettingNamesToExist(text);
    expectLinesToFit(text);
}

TEST(StartUpEstimateTest, AReportWithoutAStartUpSaysNothingOfOne) {
    EXPECT_FALSE(says(render(resource_estimate::estimate(configOf(XYZ<int>(4, 4, 4))), oneGpu(kPlentiful)), "start-up"));
    EXPECT_FALSE(says(render(resource_estimate::estimate(measurementOfTwoExponents()), oneGpu(kPlentiful)), "start-up"));
    EXPECT_EQ(resource_estimate::startUpSentence(StartUpUse{}, "numerics.total_time"), "");
}

/// The sentence begins with a space, so that it follows the sentence before it, and names the setting that is given as not counting the start-up.
TEST(StartUpEstimateTest, TheSentenceFollowsAnotherAndNamesWhatDoesNotCountTheStartUp) {
    const std::string sentence = resource_estimate::startUpSentence(StartUpUse{20000, 20.0, 0.001}, "a setting of the test");
    EXPECT_EQ(sentence.substr(0, 25), " The start-up takes 20000");
    EXPECT_TRUE(contains(sentence, "a setting of the test does not count them."));
}

/// The solver that a measurement makes for its start-up is asked which GPUs this computer lacks, although the start-up is no measurement that ends early: its settings do not compare estimates.
TEST(StartUpGpusTest, TheGpusThatTheStartUpOfAMeasurementThatMayEndEarlyLacksCanBeAskedFor) {
    const SimulationConfig start = withAStartUpOfTwentySteps(measurementThatMayEndEarly()).forTheStartUp();
    EXPECT_NO_THROW(lackingGpusMessage(start));
}

/// The same for a start-up whose time is not a whole number of the measurement's intervals at the start-up's time step, which no measurement could be planned over.
TEST(StartUpGpusTest, TheGpusThatTheStartUpLacksCanBeAskedForWhateverTimeItTakes) {
    SimulationConfig config = measurementOfTwoExponents();
    config.startUpTimeStep = 7e-5;
    config.startUpDuration = 0.001;
    EXPECT_NO_THROW(lackingGpusMessage(config.forTheStartUp()));
}

/// The GPUs that the start-up of a measurement with engines lacks are those that its engines are on, which the solvers of the engines need to be there. No computer has the GPUs 1000 and 1001, so this
/// holds of every computer, whatever number of GPUs it has.
TEST(StartUpGpusTest, TheStartUpOfAMeasurementWithEnginesLacksTheGpusOfItsEngines) {
    const std::string lacking = lackingGpusMessage(withAStartUpOfTwentySteps(measurementSharedBetweenEnginesOn({1000, 1001})).forTheStartUp());
    EXPECT_TRUE(says(lacking, "The configuration puts engines on GPU 1000 (engine 1) and GPU 1001 (engine 2), and this computer has")) << lacking;
}

/// A configuration lacks the GPUs that its estimate lacks, whether it puts fields, the engines of a measurement or runs at the same time on them, on a computer with any number of GPUs. The
/// configurations that name the GPU 1000 lack it on every computer.
TEST(StartUpGpusTest, TheGpusAConfigurationLacksAreTheGpusItsEstimateLacks) {
    const std::vector<SimulationConfig> configs = {configOf(XYZ<int>(4, 4, 4)), measurementOfTwoExponents(), measurementThatMayEndEarly(), measurementSharedBetweenEnginesOn({0, 1000}), runsAtTheSameTimeOn(4, {0, 1000})};
    for (const SimulationConfig& config : configs)
        EXPECT_EQ(lackingGpusMessage(config), lackingGpusMessage(resource_estimate::estimate(config), countGpus()));
    EXPECT_TRUE(says(lackingGpusMessage(configs[3]), "GPU 1000 (engine 2)")) << lackingGpusMessage(configs[3]);
    EXPECT_TRUE(says(lackingGpusMessage(configs[4]), "GPU 1000 (run worker 2)")) << lackingGpusMessage(configs[4]);
}

/// The start-up is stepped in the precision of the run, so the time of a run that has one is its steps and the start-up's at the mean time of a timed step.
TEST(StartUpEstimateTest, TheSpeedReportOfARunAddsTheTimeOfTheStartUpToTheSteppingAndSaysSo) {
    const SimulationConfig config = withAStartUpOfTwentySteps(configOf(XYZ<int>(4, 4, 4)));
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The run: at most 1000 steps, so about 52.2 s of stepping and 1.84 s of setting up, 54.1 s in all.")) << text;
    EXPECT_TRUE(says(text, "The time of stepping includes 20 more steps, those of the start-up.")) << text;
}

TEST(StartUpEstimateTest, TheSpeedReportOfARunWithoutAStartUpIsAsItWas) {
    SimulationConfig config = configOf(XYZ<int>(4, 4, 4));
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The run: at most 1000 steps, so about 51.2 s of stepping and 1.84 s of setting up, 53.0 s in all.")) << text;
    EXPECT_FALSE(says(text, "start-up")) << text;
}

TEST(StartUpEstimateTest, TheSpeedReportOfAMeasurementAddsTheTimeOfTheStartUpAtTheSpeedOfTheRunsPrecision) {
    const SimulationConfig config = withAStartUpOfTwentySteps(measurementOfTwoExponents());
    const std::string text = renderSpeed(sampleMeasurement(), resource_estimate::estimate(config), config);
    EXPECT_TRUE(says(text, "The measurement: 52 steps")) << text;
    EXPECT_TRUE(says(text, "so about 3.69 s of stepping and 1.84 s of setting up, 5.53 s in all.")) << "52 steps and the 20 of the start-up at 51.2 ms: " << text;
    EXPECT_TRUE(says(text, "The time of stepping includes 20 more steps, those of the start-up.")) << text;
}
