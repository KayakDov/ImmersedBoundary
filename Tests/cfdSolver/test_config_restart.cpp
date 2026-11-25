/**
 * @file test_config_restart.cpp
 * @brief GoogleTest suite for the restart section of the configuration: the defaults, every setting by its long name and by the
 * names older files used, the spellings of the file formats, and the combinations that the configuration refuses.
 *
 * The configurations are written as JSON text and loaded as a person's file would be, so these tests
 * go through the table that documents the settings as well as through the loader.
 */
#include <gtest/gtest.h>
#include "SimulationConfig.h"
#include <string>

namespace {

/// @return A configuration with only what is required, with `restartSection` as the text of the restart section (or empty for none).
std::string configWith(const std::string& restartSection) {
    return std::string(R"({
  "grid": { "grid_length_x": 8, "grid_length_y": 8, "grid_length_z": 8 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
               "biot": 0.0, "prandtl": 0.054, "hartmann": 10.0 },
  "numerics": { "delta_t": 0.01 },
  "temperature": { "boundary_x1": "dirichlet", "boundary_x2": "dirichlet", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" },
  "electric_potential": { "boundary_x1": "neumann", "boundary_x2": "neumann", "boundary_y1": "neumann", "boundary_y2": "neumann", "boundary_z1": "neumann", "boundary_z2": "neumann" })") +
           (restartSection.empty() ? "" : ",\n  \"restart\": " + restartSection) + "\n}";
}

/// @return The configuration that `restartSection` gives.
SimulationConfig load(const std::string& restartSection) { return SimulationConfig::loadFromText(configWith(restartSection), "the test"); }

/// @return What loading `restartSection` says is wrong with it, or an empty string if it loads.
std::string problemsOf(const std::string& restartSection) {
    try {
        load(restartSection);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "";
}

/// @return Whether `text` contains `part`.
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

} // namespace

TEST(RestartConfigTest, WithoutARestartSectionTheRunStartsFreshAndTheCheckpointsKeepTheirDefaults) {
    const SimulationConfig config = load("");
    EXPECT_FALSE(config.restartFile.has_value());
    EXPECT_EQ(config.restartFormat, RestartFormat::DetectFromFile);
    EXPECT_FALSE(config.restartResetClock);
    EXPECT_FALSE(config.interpolateRestartOntoThisGrid);
    EXPECT_EQ(config.checkpointEvery, 1000);
    EXPECT_TRUE(config.alsoWriteConvDdd) << "the original's Outp writes Conv.ddd every Iprint steps and at the end, so it is on";
}

TEST(RestartConfigTest, EverySettingIsReadByItsLongName) {
    const SimulationConfig config = load(R"({
      "resume_from_this_restart_file": "/data/run/Conv.ddd",
      "restart_file_format": "original_fortran_conv_ddd",
      "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true,
      "reset_clock_to_zero_after_reading": true,
      "write_checkpoint_every_this_many_time_steps": 250,
      "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint": false })");
    ASSERT_TRUE(config.restartFile.has_value());
    EXPECT_EQ(*config.restartFile, "/data/run/Conv.ddd");
    EXPECT_EQ(config.restartFormat, RestartFormat::AlexConvDdd);
    EXPECT_TRUE(config.interpolateRestartOntoThisGrid);
    EXPECT_TRUE(config.restartResetClock);
    EXPECT_EQ(config.checkpointEvery, 250);
    EXPECT_FALSE(config.alsoWriteConvDdd) << "the default is on, so a file that says false must be what turns it off";
}

TEST(RestartConfigTest, TheNamesOlderFilesUsedStillWork) {
    const SimulationConfig config = load(R"({
      "read_from_file": "old.cfdc",
      "interpolate_restart_onto_this_grid": true,
      "write_checkpoint_every": 40,
      "also_write_conv_ddd": false })");
    ASSERT_TRUE(config.restartFile.has_value());
    EXPECT_EQ(*config.restartFile, "old.cfdc");
    EXPECT_TRUE(config.interpolateRestartOntoThisGrid);
    EXPECT_EQ(config.checkpointEvery, 40);
    EXPECT_FALSE(config.alsoWriteConvDdd) << "the default is on, so the old name must be what turns it off";
}

TEST(RestartConfigTest, EachSpellingOfEachFileFormatIsAccepted) {
    const std::pair<const char*, RestartFormat> spellings[] = {
        {"detect_from_the_file_itself", RestartFormat::DetectFromFile}, {"detect", RestartFormat::DetectFromFile},
        {"this_programs_checkpoint", RestartFormat::Cfdc},              {"cfdc", RestartFormat::Cfdc},
        {"original_fortran_conv_ddd", RestartFormat::AlexConvDdd},      {"alex_conv_ddd", RestartFormat::AlexConvDdd},
        {"conv_ddd", RestartFormat::AlexConvDdd}};
    for (const auto& [spelling, expected] : spellings) {
        const SimulationConfig config = load(std::string(R"({ "resume_from_this_restart_file": "f", "restart_file_format": ")") + spelling + "\" }");
        EXPECT_EQ(config.restartFormat, expected) << spelling;
    }
}

TEST(RestartConfigTest, AnUnknownFileFormatIsRefusedWithTheNamesThatAreAccepted) {
    const std::string problems = problemsOf(R"({ "resume_from_this_restart_file": "f", "restart_file_format": "fortran" })");
    EXPECT_TRUE(contains(problems, "restart_file_format")) << problems;
    EXPECT_TRUE(contains(problems, "detect_from_the_file_itself")) << problems;
    EXPECT_TRUE(contains(problems, "this_programs_checkpoint")) << problems;
    EXPECT_TRUE(contains(problems, "original_fortran_conv_ddd")) << problems;
}

TEST(RestartConfigTest, RestartOptionsWithoutARestartFileAreRefusedAndEachProblemIsNamed) {
    const std::string clock = problemsOf(R"({ "reset_clock_to_zero_after_reading": true })");
    EXPECT_TRUE(contains(clock, "restart.reset_clock_to_zero_after_reading")) << clock;
    EXPECT_TRUE(contains(clock, "restart.resume_from_this_restart_file")) << clock;

    const std::string interpolate = problemsOf(R"({ "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
    EXPECT_TRUE(contains(interpolate, "restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs")) << interpolate;

    const std::string format = problemsOf(R"({ "restart_file_format": "cfdc" })");
    EXPECT_TRUE(contains(format, "restart.restart_file_format")) << format;

    const std::string all = problemsOf(R"({ "reset_clock_to_zero_after_reading": true, "restart_file_format": "cfdc",
                                           "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
    EXPECT_TRUE(contains(all, "3 problems")) << all;
}

TEST(RestartConfigTest, TheCheckpointIntervalMustBeAtLeastOneStep) {
    const std::string problems = problemsOf(R"({ "write_checkpoint_every_this_many_time_steps": 0 })");
    EXPECT_TRUE(contains(problems, "write_checkpoint_every_this_many_time_steps")) << problems;
    EXPECT_EQ(load(R"({ "write_checkpoint_every_this_many_time_steps": 1 })").checkpointEvery, 1);
}

TEST(RestartConfigTest, ARestartFileMayBeNamedWithAnyOfTheOptionsTogether) {
    const SimulationConfig config = load(R"({ "resume_from_this_restart_file": "x.ddd", "restart_file_format": "conv_ddd",
        "reset_clock_to_zero_after_reading": true, "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
    EXPECT_TRUE(config.restartFile.has_value());
    EXPECT_TRUE(config.restartResetClock);
    EXPECT_TRUE(config.interpolateRestartOntoThisGrid);
    EXPECT_EQ(config.restartFormat, RestartFormat::AlexConvDdd);
}
