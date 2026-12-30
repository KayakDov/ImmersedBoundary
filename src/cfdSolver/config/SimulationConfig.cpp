/**
 * @file SimulationConfig.cpp
 * @ingroup cfd_solver
 * @brief Reads a SimulationConfig from its JSON file. The reading itself is in SimulationConfigLoader.cpp, against the
 * table of settings in SimulationConfigSchema.cpp.
 */

#include "SimulationConfig.h"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "SimulationConfigSchema.h"

SimulationConfig SimulationConfig::loadFromText(const std::string& text, const std::string& source) {
    return config_schema::loadConfig(text, source).config;
}

SimulationConfig SimulationConfig::loadFromFile(const std::string& path) { return config_schema::loadConfigFile(path).config; }

long long SimulationConfig::stepsToCover(double duration, double timeStep) {
    constexpr double kMostStepsToCount = 1e8;
    if (duration / timeStep > kMostStepsToCount) return (long long)std::ceil(duration / timeStep);
    long long steps = 0;
    double clock = 0.0;
    do {
        clock += timeStep;
        ++steps;
    } while (clock < duration);
    return steps;
}

namespace config_schema {

LoadedConfig loadConfigFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Could not open config file: " + path);
    std::ostringstream text;
    text << in.rdbuf();
    return loadConfig(text.str(), path);
}

} // namespace config_schema
