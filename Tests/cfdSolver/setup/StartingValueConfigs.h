#ifndef CFDSOLVER_TESTS_STARTINGVALUECONFIGS_H
#define CFDSOLVER_TESTS_STARTINGVALUECONFIGS_H

/**
 * @file StartingValueConfigs.h
 * @brief The text of a small configuration, with the sections that a test of the starting values adds to it, and what loading it gives, for the tests of the settings of the
 * `initial` section and of the settings of earlier versions that it took the place of.
 */

#include <string>
#include <vector>

#include "common/ThrownErrors.h"
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "setup/StartingFields.h"

namespace starting_value_configs {

/// @return The text of the section `name` that holds `body`, which is the text of a JSON object: `"name": body`.
inline std::string sectionText(const std::string& name, const std::string& body) { return "\"" + name + "\": " + body; }

/**
 * @param sections The sections that follow the required ones, each as the text `"name": {...}`; none for an empty list.
 * @param precision The setting numerics.floating_point_precision, "double" or "single".
 * @return The text of a configuration of 2 x 3 x 4 intervals, the grid of StartingValueFiles.h.
 */
inline std::string configWith(const std::vector<std::string>& sections, const std::string& precision) {
    std::string text = std::string(R"({
  "grid_length": { "x": 2, "y": 3, "z": 4 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
  "numerics": { "total_time": 0.01, "floating_point_precision": ")") +
                       precision + R"(" },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })";
    for (const std::string& section : sections) text += ",\n  " + section;
    return text + "\n}";
}

/// @return What loading the configuration of `configWith(sections, precision)` says is wrong with it, or "" if it loads.
inline std::string problemsOf(const std::vector<std::string>& sections, const std::string& precision) {
    return test_errors::runtimeErrorOf([&] { SimulationConfig::loadFromText(configWith(sections, precision), "the test"); });
}

/// @return The configuration that `configWith(sections, precision)` loads to.
inline SimulationConfig loaded(const std::vector<std::string>& sections, const std::string& precision) {
    return SimulationConfig::loadFromText(configWith(sections, precision), "the test");
}

/// @return The sections of a configuration that hold `initialSection`, the text of the initial section, and `restartSection`, the text of the restart section; empty text leaves a section out.
inline std::vector<std::string> sectionsOf(const std::string& initialSection, const std::string& restartSection) {
    std::vector<std::string> sections;
    if (!initialSection.empty()) sections.push_back(sectionText("initial", initialSection));
    if (!restartSection.empty()) sections.push_back(sectionText("restart", restartSection));
    return sections;
}

/// @return The text of a configuration of the 2 x 3 x 4 grid, with the sections that `sectionsOf` makes.
inline std::string configWithInitial(const std::string& initialSection, const std::string& restartSection, const std::string& precision) {
    return configWith(sectionsOf(initialSection, restartSection), precision);
}

/// @return What is wrong with the configuration that the initial and restart sections make, in the given precision, or "" if it loads.
inline std::string problemsWithInitialRestartAndPrecision(const std::string& initialSection, const std::string& restartSection, const std::string& precision) {
    return problemsOf(sectionsOf(initialSection, restartSection), precision);
}

/// @return What is wrong with the configuration that the initial section makes, with no restart section, in double precision, or "" if it loads.
inline std::string problemsWithInitial(const std::string& initialSection) { return problemsWithInitialRestartAndPrecision(initialSection, "", "double"); }

/// @return What is wrong with the configuration that the initial and restart sections make, in double precision, or "" if it loads.
inline std::string problemsWithInitialAndRestart(const std::string& initialSection, const std::string& restartSection) {
    return problemsWithInitialRestartAndPrecision(initialSection, restartSection, "double");
}

/// @return What is wrong with the configuration that the initial section makes, with no restart section, in the given precision, or "" if it loads.
inline std::string problemsWithInitialInPrecision(const std::string& initialSection, const std::string& precision) {
    return problemsWithInitialRestartAndPrecision(initialSection, "", precision);
}

/// @return The configuration that the text of the initial section gives, for a run in double precision.
inline SimulationConfig loadedWithInitial(const std::string& initialSection) { return loaded(sectionsOf(initialSection, ""), "double"); }

/// @return The entry of the schema for the setting that starts `field`.
inline const config_schema::Setting* schemaSettingOf(initial_fields_file::Field field) { return config_schema::findSettingByPath(starting_fields::settingOf(field)); }

/// @return The text of an initial section that gives `field` the text `value`, which is written in quotes: the name of a file, or a random start.
inline std::string sectionNaming(initial_fields_file::Field field, const std::string& value) {
    const std::string setting = starting_fields::settingOf(field).substr(std::string("initial.").size());
    if (setting.compare(0, 9, "velocity.") != 0) return "{ \"" + setting + "\": \"" + value + "\" }";
    return "{ \"velocity\": { \"" + setting.substr(9) + "\": \"" + value + "\" } }";
}

}  // namespace starting_value_configs

#endif  // CFDSOLVER_TESTS_STARTINGVALUECONFIGS_H
