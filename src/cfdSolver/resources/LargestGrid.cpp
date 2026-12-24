/**
 * @file LargestGrid.cpp
 * @ingroup cfd_solver
 * @brief Implementation of the search for the largest grid that fits.
 */

#include "LargestGrid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>

#include "src/cfdSolver/config/PlainText.h"
#include "src/cfdSolver/config/SimulationConfigSchema.h"

namespace resource_estimate {

namespace {

constexpr int kCeiling = 8192; ///< The longest axis the search tries: far more than any GPU holds.

/// @return The number with a comma between each three digits, such as "28,094,464".
std::string withCommas(uint64_t number) {
    std::string digits = std::to_string(number);
    for (int at = (int)digits.size() - 3; at > 0; at -= 3) digits.insert((size_t)at, ",");
    return digits;
}

/// @return The estimate for the file's run on the grid with this longest axis.
Estimate estimateOn(SimulationConfig config, int longestAxis) {
    config.gridIntervals = scaledGrid(config, longestAxis);
    return estimate(config);
}

/// @return The share of its free memory that the estimate takes from the GPU `use`; nothing if this computer did not say how much that GPU has free, or has none free.
std::optional<double> shareOfFreeMemory(const Estimate& estimate, const GpuUse& use, const MachineResources& machine) {
    const GpuMemory* gpu = machine.gpuNumbered(use.device);
    if (!gpu || gpu->freeBytes == 0) return std::nullopt;
    return (double)gpuBytesNeeded(estimate, use, machine) / (double)gpu->freeBytes;
}

/// @return The GPU whose share of its free memory the estimate takes most, and that share; device -1 if no GPU of the estimate is known.
std::pair<int, double> tightestGpu(const Estimate& estimate, const MachineResources& machine) {
    std::pair<int, double> tightest{-1, 0.0};
    for (const GpuUse& use : estimate.gpus) {
        const std::optional<double> share = shareOfFreeMemory(estimate, use, machine);
        if (share && (tightest.first < 0 || *share > tightest.second)) tightest = {use.device, *share};
    }
    return tightest;
}

/// @return Why this computer cannot answer for a GPU of the estimate that it says nothing about; empty if it says something about each.
std::string gpuNotReported(const Estimate& estimate, const MachineResources& machine) {
    for (const GpuUse& use : estimate.gpus)
        if (!machine.gpuNumbered(use.device))
            return "This computer did not say how much memory its GPU " + std::to_string(use.device) + " has free, so the largest grid cannot be worked out here.";
    return "";
}

/// @return Why this computer cannot answer for the estimate's GPUs; empty if it can.
std::string cannotAnswer(const Estimate& estimate, const MachineResources& machine) {
    if (machine.gpuCount == 0) return "No CUDA GPU was found on this computer, or CUDA could not be asked, so the largest grid cannot be worked out here.";
    const std::string lacking = lackingGpusMessage(estimate, machine.gpuCount);
    return lacking.empty() ? gpuNotReported(estimate, machine) : lacking;
}

/// @return Whether the estimate needs more of the computer's memory than a run may use, which is known only if the computer says how much it has.
bool tooBigForTheComputer(const Estimate& estimate, const MachineResources& machine) {
    return machine.hostAvailableBytes && estimate.hostBytes * 10 > *machine.hostAvailableBytes * kUsableTenths;
}

} // namespace

bool fitsWithSpare(const Estimate& estimate, const MachineResources& machine) {
    for (const GpuUse& use : estimate.gpus) {
        const GpuMemory* gpu = machine.gpuNumbered(use.device);
        if (!gpu || gpuBytesNeeded(estimate, use, machine) * 10 > gpu->freeBytes * kUsableTenths) return false;
    }
    return !tooBigForTheComputer(estimate, machine);
}

XYZ<int> scaledGrid(const SimulationConfig& config, int longestAxis) {
    const XYZ<int>& n = config.gridIntervals;
    const double longest = (double)std::max({n.x, n.y, n.z});
    const auto axis = [&](int intervals) { return std::max(2, (int)std::lround((double)longestAxis * (double)intervals / longest)); };
    return XYZ<int>(axis(n.x), axis(n.y), axis(n.z));
}

namespace {

/// @return The longest axis, in intervals, of the largest grid that fits, which the smallest grid is known to; the ceiling of the search if that fits.
int longestAxisThatFits(const SimulationConfig& config, const MachineResources& machine) {
    if (fitsWithSpare(estimateOn(config, kCeiling), machine)) return kCeiling;
    int fits = 2, tooBig = kCeiling + 1;
    while (tooBig - fits > 1) {
        const int middle = fits + (tooBig - fits) / 2;
        if (fitsWithSpare(estimateOn(config, middle), machine)) fits = middle;
        else tooBig = middle;
    }
    return fits;
}

/// @return What the GPU `device` of the estimate holds, counting copies of other GPUs' fields where the estimate counts them; 0 if the estimate has no such GPU.
uint64_t bytesHeldBy(const Estimate& estimate, int device, const MachineResources& machine) {
    for (const GpuUse& use : estimate.gpus)
        if (use.device == device) return gpuBytesNeeded(estimate, use, machine);
    return 0;
}

/// @brief Says what stops the grid with one more interval on its longest axis than `fits`: the memory of the computer, or the tightest GPU, with what it holds and has free.
void describeTheLimit(LargestGrid& answer, const SimulationConfig& config, const MachineResources& machine, int fits) {
    const Estimate next = estimateOn(config, fits + 1);
    const std::pair<int, double> tightest = tightestGpu(next, machine);
    answer.limit = tooBigForTheComputer(next, machine) ? GridLimit::ComputerMemory : GridLimit::GpuMemory;
    answer.limitingGpu = tightest.first;
    answer.bytesOnLimitingGpu = bytesHeldBy(estimateOn(config, fits), tightest.first, machine);
    if (const GpuMemory* gpu = machine.gpuNumbered(tightest.first)) answer.freeBytesOnLimitingGpu = gpu->freeBytes;
}

/// @brief Finds the largest grid that fits, which is known to be at least the smallest, and says what stops the next one.
void describeTheLargest(LargestGrid& answer, const SimulationConfig& config, const MachineResources& machine) {
    const int fits = longestAxisThatFits(config, machine);
    answer.intervals = scaledGrid(config, fits);
    if (fits == kCeiling) answer.limit = GridLimit::CeilingOfSearch;
    else describeTheLimit(answer, config, machine, fits);
}

/// @return The sentence that says how large the largest grid is, in elements and in intervals.
std::string largestGridSentence(const XYZ<int>& n) {
    return "With this GPU and floating point configuration, the maximum number of elements in your mesh is " + withCommas((uint64_t)(n.x + 1) * (n.y + 1) * (n.z + 1)) +
           ": a grid of " + plain_text::countsText(n, " x ") + " intervals, in the proportions of this file's grid.";
}

/// @return What to tell of the answer: why the computer cannot give one, that not even the smallest grid fits, or how large the largest grid is.
std::string answerSentence(const LargestGrid& answer) {
    if (!answer.answered) return answer.whyNot;
    if (!answer.anyFits) return "Not even a grid of 2 x 2 x 2 fits: the GPUs have too little free memory, or the computer has too little memory.";
    return largestGridSentence(answer.intervals);
}

} // namespace

LargestGrid largestGridThatFits(const SimulationConfig& config, const MachineResources& machine) {
    LargestGrid answer;
    const Estimate smallest = estimateOn(config, 2);
    answer.whyNot = cannotAnswer(smallest, machine);
    answer.answered = answer.whyNot.empty();
    answer.anyFits = answer.answered && fitsWithSpare(smallest, machine);
    if (answer.anyFits) describeTheLargest(answer, config, machine);
    return answer;
}

std::string renderLargestGrid(const SimulationConfig& config, const MachineResources& machine) {
    const LargestGrid answer = largestGridThatFits(config, machine);
    return "\n" + config_schema::wrapText(answerSentence(answer), 100, "  ") + (answer.answered && answer.anyFits ? "" : "\n");
}

} // namespace resource_estimate
