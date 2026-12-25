/**
 * @file SimulationConfigRestartTest.cpp
 * @brief GoogleTest suite for the restart section of the configuration: the defaults, every setting by its long name, the names of the
 * file formats, and the combinations that the configuration refuses.
 *
 * The configurations are written as JSON text and loaded as a person's file would be, so these tests
 * go through the table that documents the settings as well as through the loader.
 */
#include <gtest/gtest.h>
#include "config/SimulationConfig.h"
#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include <string>

namespace {

using test_errors::runtimeErrorOf;
using test_text::contains;

/// @return A configuration with only what is required, with `restartSection` as the text of the restart section (or empty for none).
std::string configWith(const std::string& restartSection) {
    return std::string(R"({
  "grid_length": { "x": 8, "y": 8, "z": 8 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0,
               "prandtl": 0.054, "hartmann": 10.0 },
  "numerics": { "total_time": 0.01 },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })") +
           (restartSection.empty() ? "" : ",\n  \"restart\": " + restartSection) + "\n}";
}

/// @return The configuration that `restartSection` gives.
SimulationConfig load(const std::string& restartSection) { return SimulationConfig::loadFromText(configWith(restartSection), "the test"); }

/// @return What loading `restartSection` says is wrong with it, or an empty string if it loads.
std::string problemsOf(const std::string& restartSection) {
    return runtimeErrorOf([&] { load(restartSection); });
}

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

TEST(RestartConfigTest, EachFileFormatIsAcceptedByItsName) {
    const std::pair<const char*, RestartFormat> names[] = {{"detect_from_the_file_itself", RestartFormat::DetectFromFile},
                                                           {"this_programs_checkpoint", RestartFormat::Cfdc},
                                                           {"original_fortran_conv_ddd", RestartFormat::AlexConvDdd}};
    for (const auto& [name, expected] : names) {
        const SimulationConfig config = load(std::string(R"({ "resume_from_this_restart_file": "f", "restart_file_format": ")") + name + "\" }");
        EXPECT_EQ(config.restartFormat, expected) << name;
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

    const std::string format = problemsOf(R"({ "restart_file_format": "this_programs_checkpoint" })");
    EXPECT_TRUE(contains(format, "restart.restart_file_format")) << format;

    const std::string all = problemsOf(R"({ "reset_clock_to_zero_after_reading": true, "restart_file_format": "this_programs_checkpoint",
                                           "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
    EXPECT_TRUE(contains(all, "3 problems")) << all;
}

TEST(RestartConfigTest, TheCheckpointIntervalIsAtLeastOneStepOrFalseWhichIsZero) {
    const std::string problems = problemsOf(R"({ "write_checkpoint_every_this_many_time_steps": -1 })");
    EXPECT_TRUE(contains(problems, "write_checkpoint_every_this_many_time_steps")) << problems;
    EXPECT_EQ(load(R"({ "write_checkpoint_every_this_many_time_steps": 1 })").checkpointEvery, 1);
    EXPECT_EQ(load(R"({ "write_checkpoint_every_this_many_time_steps": 0 })").checkpointEvery, kNoCheckpointsWhileRunning);
    EXPECT_EQ(load(R"({ "write_checkpoint_every_this_many_time_steps": false })").checkpointEvery, kNoCheckpointsWhileRunning);
}

TEST(RestartConfigTest, ARestartFileMayBeNamedWithAnyOfTheOptionsTogether) {
    const SimulationConfig config = load(R"({ "resume_from_this_restart_file": "x.ddd", "restart_file_format": "original_fortran_conv_ddd",
        "reset_clock_to_zero_after_reading": true, "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs": true })");
    EXPECT_TRUE(config.restartFile.has_value());
    EXPECT_TRUE(config.restartResetClock);
    EXPECT_TRUE(config.interpolateRestartOntoThisGrid);
    EXPECT_EQ(config.restartFormat, RestartFormat::AlexConvDdd);
}
