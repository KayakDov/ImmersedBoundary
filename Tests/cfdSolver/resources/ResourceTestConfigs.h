#ifndef CFDSOLVER_TESTS_RESOURCETESTCONFIGS_H
#define CFDSOLVER_TESTS_RESOURCETESTCONFIGS_H

/**
 * @file ResourceTestConfigs.h
 * @brief The configurations that the tests of the resource estimate and of the largest grid start from.
 */

#include "config/SimulationConfig.h"

namespace resource_test {

/// @return A configuration for a grid of these intervals with every field on GPU 0, and everything else as the program has it unless a test changes it.
inline SimulationConfig configOf(const XYZ<int>& intervals) {
    SimulationConfig config;
    config.gridIntervals = intervals;
    config.gpuTemperature = FieldGpuConfig{0, true};
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{0, true}, FieldGpuConfig{0, true}, FieldGpuConfig{0, true});
    config.gpuPressure = FieldGpuConfig{0, false};
    config.gpuPotential = FieldGpuConfig{0, false};
    return config;
}

/// @return The configuration that configOf gives for these intervals, computing in `precision`.
inline SimulationConfig configOf(const XYZ<int>& intervals, Precision precision) {
    SimulationConfig config = configOf(intervals);
    config.precision = precision;
    return config;
}

}  // namespace resource_test

#endif  // CFDSOLVER_TESTS_RESOURCETESTCONFIGS_H
