/**
 * @file LargestGrid.cpp
 * @ingroup cfd_solver
 * @brief Implementation of the search for the largest grid that fits.
 */

#include "LargestGrid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "SimulationConfigSchema.h"

namespace resource_estimate {

namespace {

constexpr int kCeiling = 8192; ///< The longest axis the search tries: far more than any GPU holds.

/// @return What this computer reports for the GPU, or nullptr.
const GpuMemory* gpuOf(const MachineResources& machine, int device) {
    for (const GpuMemory& gpu : machine.gpus)
        if (gpu.device == device) return &gpu;
    return nullptr;
}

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

/// @return The GPU whose share of its free memory the estimate takes most, and that share; device -1 if no GPU of the estimate is known.
std::pair<int, double> tightestGpu(const Estimate& estimate, const MachineResources& machine) {
    std::pair<int, double> tightest{-1, 0.0};
    for (const GpuUse& use : estimate.gpus) {
        const GpuMemory* gpu = gpuOf(machine, use.device);
        if (!gpu || gpu->freeBytes == 0) continue;
        const double share = (double)gpuBytesNeeded(estimate, use, machine) / (double)gpu->freeBytes;
        if (tightest.first < 0 || share > tightest.second) tightest = {use.device, share};
    }
    return tightest;
}

/// @return Why this computer cannot answer for the estimate's GPUs; empty if it can.
std::string cannotAnswer(const Estimate& estimate, const MachineResources& machine) {
    if (machine.gpuCount == 0) return "No CUDA GPU was found on this computer, or CUDA could not be asked, so the largest grid cannot be worked out here.";
    const std::string lacking = lackingGpusMessage(estimate, machine.gpuCount);
    if (!lacking.empty()) return lacking;
    for (const GpuUse& use : estimate.gpus)
        if (!gpuOf(machine, use.device)) return "This computer did not say how much memory its GPU " + std::to_string(use.device) + " has free, so the largest grid cannot be worked out here.";
    return "";
}

} // namespace

bool fitsWithSpare(const Estimate& estimate, const MachineResources& machine) {
    for (const GpuUse& use : estimate.gpus) {
        const GpuMemory* gpu = gpuOf(machine, use.device);
        if (!gpu || gpuBytesNeeded(estimate, use, machine) * 10 > gpu->freeBytes * kUsableTenths) return false;
    }
    return !machine.hostAvailableBytes || estimate.hostBytes * 10 <= *machine.hostAvailableBytes * kUsableTenths;
}

XYZ<int> scaledGrid(const SimulationConfig& config, int longestAxis) {
    const XYZ<int>& n = config.gridIntervals;
    const double longest = (double)std::max({n.x, n.y, n.z});
    const auto axis = [&](int intervals) { return std::max(2, (int)std::lround((double)longestAxis * (double)intervals / longest)); };
    return XYZ<int>(axis(n.x), axis(n.y), axis(n.z));
}

LargestGrid largestGridThatFits(const SimulationConfig& config, const MachineResources& machine) {
    LargestGrid answer;
    answer.whyNot = cannotAnswer(estimateOn(config, 2), machine);
    if (!answer.whyNot.empty()) return answer;
    answer.answered = true;
    if (!fitsWithSpare(estimateOn(config, 2), machine)) return answer;
    answer.anyFits = true;
    int fits = 2, tooBig = kCeiling + 1;
    if (fitsWithSpare(estimateOn(config, kCeiling), machine)) fits = kCeiling;
    while (tooBig - fits > 1 && fits != kCeiling) {
        const int middle = fits + (tooBig - fits) / 2;
        (fitsWithSpare(estimateOn(config, middle), machine) ? fits : tooBig) = middle;
    }
    answer.intervals = scaledGrid(config, fits);
    if (fits == kCeiling) {
        answer.limit = GridLimit::CeilingOfSearch;
        return answer;
    }
    const Estimate next = estimateOn(config, fits + 1);
    const auto tightest = tightestGpu(next, machine);
    const bool computerMemory = machine.hostAvailableBytes && next.hostBytes * 10 > *machine.hostAvailableBytes * kUsableTenths;
    answer.limit = computerMemory ? GridLimit::ComputerMemory : GridLimit::GpuMemory;
    const Estimate at = estimateOn(config, fits);
    for (const GpuUse& use : at.gpus)
        if (use.device == tightest.first) answer.bytesOnLimitingGpu = gpuBytesNeeded(at, use, machine);
    answer.limitingGpu = tightest.first;
    if (const GpuMemory* gpu = gpuOf(machine, tightest.first)) answer.freeBytesOnLimitingGpu = gpu->freeBytes;
    return answer;
}

std::string renderLargestGrid(const SimulationConfig& config, const MachineResources& machine) {
    const LargestGrid answer = largestGridThatFits(config, machine);
    const std::string indent = "  ";
    std::ostringstream out;
    out << "\n";
    if (!answer.answered) {
        out << config_schema::wrapText(answer.whyNot, 100, indent) << "\n";
        return out.str();
    }
    if (!answer.anyFits) {
        out << config_schema::wrapText("Not even a grid of 2 x 2 x 2 fits: the GPUs have too little free memory, or the computer has too little memory.", 100, indent) << "\n";
        return out.str();
    }
    const XYZ<int>& n = answer.intervals;
    out << config_schema::wrapText("With this GPU and floating point configuration, the maximum number of elements in your mesh is " + withCommas((uint64_t)(n.x + 1) * (n.y + 1) * (n.z + 1)) +
                                   ": a grid of " + std::to_string(n.x) + " x " + std::to_string(n.y) + " x " + std::to_string(n.z) + " intervals, in the proportions of this file's grid.", 100, indent);
    return out.str();
}

} // namespace resource_estimate
