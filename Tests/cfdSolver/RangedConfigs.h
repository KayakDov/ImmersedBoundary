#ifndef CFDSOLVER_TESTS_RANGEDCONFIGS_H
#define CFDSOLVER_TESTS_RANGEDCONFIGS_H

/**
 * @file RangedConfigs.h
 * @brief The configurations that the tests of runs at many values of the constants build in code: grashof and hartmann looped over ranges, and the pressure started at random.
 */

#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "config/ValueRange.h"
#include "src/third_party/json.hpp"

namespace cfd_configs {

/**
 * @param config A configuration.
 * @param grashofValues How many numbers physics.grashof takes: 1000, 2000, 3000 and so on; at least 1.
 * @param hartmannValues How many numbers physics.hartmann takes: 100, 200, 300 and so on; at least 1.
 * @return `config`, with both constants looped over those numbers, as a file that gives them as ranges has them: it has grashofValues times hartmannValues points.
 */
inline SimulationConfig loopedOverRanges(SimulationConfig config, int grashofValues, int hartmannValues) {
    config.sweep.set("physics.grashof", ValueRange::of(1000, 1000 + 1000 * grashofValues, 1000));
    config.sweep.set("physics.hartmann", ValueRange::of(100, 100 + 100 * hartmannValues, 100));
    return config;
}

/**
 * @param config A configuration.
 * @param seed The value of initial.random_seed.
 * @return `config`, with the starting pressure drawn at random from uniform(0, 1) with that seed, and the other starting values as they were.
 */
inline SimulationConfig withRandomPressure(SimulationConfig config, int seed) {
    config.initialRandomSeed = seed;
    config_schema::findSetting("initial", "pressure")->assign(config, nlohmann::json("uniform(0, 1)"));
    return config;
}

} // namespace cfd_configs

#endif //CFDSOLVER_TESTS_RANGEDCONFIGS_H
