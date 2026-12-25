/**
 * @file SimulationConfigTest.cpp
 * @brief GoogleTest suite for SimulationConfig: round-trips a config
 * matching the real Conv.dat settings this project has used throughout
 * (100^3 grid, Time=0.1, the 0,1,1,1,0,0 GPU split, EVD_BCx=0/EVD_BCy=1/
 * EVD_BCz=1), and exercises the required-field and bad-enum-value error
 * paths.
 */

#include <gtest/gtest.h>
#include "config/SimulationConfig.h"
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

/// Writes `contents` to a uniquely-named temp file for the duration of
/// one test, removing it on destruction.
class TempJsonFile {
public:
    /// @brief Writes a file called `name` that holds `contents`.
    TempJsonFile(std::string name, const std::string& contents) : path_(std::move(name)) {
        std::ofstream f(path_);
        f << contents;
    }
    /// @brief Removes the file.
    ~TempJsonFile() { std::remove(path_.c_str()); }
    /// @return The name of the file.
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

/// @return The JSON of a section that gives both walls of each axis one kind: `x` for the two walls along x, `y` for those along y and `z` for those along z.
std::string wallsJson(const std::string& x, const std::string& y, const std::string& z) {
    const std::vector<std::pair<std::string, std::string>> kinds = {{"x", x}, {"y", y}, {"z", z}};
    std::string json;
    for (const auto& [axis, kind] : kinds)
        for (const char* wall : {"1", "2"}) json += (json.empty() ? "{" : ",") + std::string("\"") + axis + wall + "\":\"" + kind + "\"";
    return json + "}";
}

constexpr const char* kRealSettingsJson = R"({
  "grid_length": { "x": 100, "y": 100, "z": 100 },
  "physics": {
    "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1.85185185e7,
    "prandtl": 0.054, "hartmann": 1000.0
  },
  "numerics": {
    "stop_early_when_largest_residual_is_below": 0.000001,
    "time_step_size": 0.0001, "total_time": 0.1, "print_every_n_steps": 1000
  },
  "diagnostics": { "print_conservation_checks_to_terminal_every_this_many_time_steps": false },
  "temperature": { "solve_as_stationary_without_time_derivative": false },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "time_averaging": { "accumulate_time_averages_and_fourier_modes": false, "fourier_angular_frequencies": [1.17114, 3.32] },
  "gpu": {
    "temperature": { "gpu_index_that_holds_and_solves_this_field": 0, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true },
    "velocity": {
      "x": { "gpu_index_that_holds_and_solves_this_field": 0, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true },
      "y": { "gpu_index_that_holds_and_solves_this_field": 1, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true },
      "z": { "gpu_index_that_holds_and_solves_this_field": 1, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": true }
    },
    "pressure": { "gpu_index_that_holds_and_solves_this_field": 0, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false },
    "electric_potential": { "gpu_index_that_holds_and_solves_this_field": 1, "use_thomas_algorithm_instead_of_eigendecomposition_along_y": false }
  },
  "mesh": { "tanh_clustering_strength_for_all_axes": 10.0 },
  "restart": { "resume_from_this_restart_file": null, "write_checkpoint_every_this_many_time_steps": 1000 },
  "output": { "write_serie_dat_and_history_dat_every_this_many_time_steps": 1 }
})";

} // namespace

TEST(SimulationConfigTest, RoundTripsRealSettings) {
    TempJsonFile file("test_real_settings.json", kRealSettingsJson);
    SimulationConfig cfg = SimulationConfig::loadFromFile(file.path());

    EXPECT_EQ(cfg.gridIntervals.x, 100);
    EXPECT_EQ(cfg.gridIntervals.y, 100);
    EXPECT_EQ(cfg.gridIntervals.z, 100);
    EXPECT_EQ(cfg.aspectRatio, 1.0);
    EXPECT_EQ(cfg.widthRatio, 1.0);
    EXPECT_EQ(cfg.grashof, 1.85185185e7);
    EXPECT_EQ(cfg.prandtl, 0.054);
    EXPECT_EQ(cfg.hartmann, 1000.0);
    EXPECT_EQ(cfg.epsConvergence, 0.000001);
    EXPECT_EQ(cfg.timeStep, 0.0001);
    EXPECT_EQ(cfg.runDuration, 0.1);
    EXPECT_EQ(cfg.printEvery, 1000);
    EXPECT_FALSE(cfg.runConservationChecks);
    EXPECT_FALSE(cfg.temperatureStationary);
    EXPECT_EQ(cfg.temperatureBoundaries.low.x, BoundaryKind::Dirichlet);
    EXPECT_EQ(cfg.temperatureBoundaries.low.y, BoundaryKind::Neumann);
    EXPECT_EQ(cfg.temperatureBoundaries.low.z, BoundaryKind::Neumann);
    EXPECT_EQ(cfg.potentialBoundaries.low.x, BoundaryKind::Neumann);
    EXPECT_EQ(cfg.potentialBoundaries.low.y, BoundaryKind::Neumann);
    EXPECT_EQ(cfg.potentialBoundaries.low.z, BoundaryKind::Neumann);
    EXPECT_EQ(cfg.temperatureBoundaries.high.x, BoundaryKind::Dirichlet);
    EXPECT_EQ(cfg.temperatureBoundaries.high.y, BoundaryKind::Neumann);
    EXPECT_EQ(cfg.temperatureBoundaries.high.z, BoundaryKind::Neumann);
    EXPECT_EQ(cfg.potentialBoundaries.high.x, BoundaryKind::Neumann);
    EXPECT_EQ(cfg.potentialBoundaries.high.y, BoundaryKind::Neumann);
    EXPECT_EQ(cfg.potentialBoundaries.high.z, BoundaryKind::Neumann);
    EXPECT_FALSE(cfg.timeAveragingEnabled);
    ASSERT_EQ(cfg.fourierFrequencies.size(), 2u);
    EXPECT_EQ(cfg.fourierFrequencies[0], 1.17114);
    EXPECT_EQ(cfg.fourierFrequencies[1], 3.32);
    EXPECT_EQ(cfg.gpuTemperature.device, 0);
    EXPECT_TRUE(cfg.gpuTemperature.useThomasAlgorithm);
    EXPECT_EQ(cfg.gpuVelocity.x.device, 0);
    EXPECT_TRUE(cfg.gpuVelocity.x.useThomasAlgorithm);
    EXPECT_EQ(cfg.gpuVelocity.y.device, 1);
    EXPECT_TRUE(cfg.gpuVelocity.y.useThomasAlgorithm);
    EXPECT_EQ(cfg.gpuVelocity.z.device, 1);
    EXPECT_TRUE(cfg.gpuVelocity.z.useThomasAlgorithm);
    EXPECT_EQ(cfg.gpuPressure.device, 0);
    EXPECT_FALSE(cfg.gpuPressure.useThomasAlgorithm);
    EXPECT_EQ(cfg.gpuPotential.device, 1);
    EXPECT_FALSE(cfg.gpuPotential.useThomasAlgorithm);
    EXPECT_EQ(cfg.meshStretchingFactor, 10.0);
    EXPECT_FALSE(cfg.restartFile.has_value());
    EXPECT_EQ(cfg.checkpointEvery, 1000);
}

TEST(SimulationConfigTest, MissingRequiredSectionThrowsClearError) {
    TempJsonFile file("test_missing_grid.json",
        R"({"physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1,"prandtl":0.05,"hartmann":1000},)"
        R"("temperature_boundary":)" + wallsJson("dirichlet", "dirichlet", "dirichlet") + "," +
        R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "," +
        R"("numerics":{"total_time":0.1}})");

    try {
        SimulationConfig::loadFromFile(file.path());
        FAIL() << "expected loadFromFile to throw for a config missing the grid section";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("grid"), std::string::npos) << "error message was: " << e.what();
    }
}

TEST(SimulationConfigTest, BadBoundaryKindThrowsClearError) {
    TempJsonFile file("test_bad_bc.json",
        R"({"grid_length":{"x":10,"y":10,"z":10},)"
        R"("physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1,"prandtl":0.05,"hartmann":1000},)"
        R"("numerics":{"total_time":0.1},)"
        R"("temperature_boundary":)" + wallsJson("neuman", "dirichlet", "dirichlet") + "," +
        R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "}");

    try {
        SimulationConfig::loadFromFile(file.path());
        FAIL() << "expected loadFromFile to throw for an invalid boundary-kind string";
    } catch (const std::exception& e) {
        /* The actual typo should be quoted back in the error message. */
        EXPECT_NE(std::string(e.what()).find("neuman"), std::string::npos) << "error message was: " << e.what();
    }
}

TEST(SimulationConfigTest, DefaultsApplyForMinimalConfig) {
    TempJsonFile file("test_minimal.json",
        R"({"grid_length":{"x":20,"y":20,"z":20},)"
        R"("physics":{"aspect_ratio":1,"width_ratio":1,"grashof":1e7,"prandtl":0.054,"hartmann":1000},)"
        R"("numerics":{"total_time":0.05},)"
        R"("temperature_boundary":)" + wallsJson("dirichlet", "dirichlet", "dirichlet") + "," +
        R"("electric_potential_boundary":)" + wallsJson("neumann", "neumann", "neumann") + "}");

    SimulationConfig minimal = SimulationConfig::loadFromFile(file.path());

    EXPECT_EQ(minimal.printEvery, 1000);
    EXPECT_FALSE(minimal.runConservationChecks);
    EXPECT_EQ(minimal.gpuVelocity.y.device, 1);
    EXPECT_EQ(minimal.meshStretchingFactor, 10.0);
    EXPECT_FALSE(minimal.restartFile.has_value());
}

TEST(SimulationConfigTest, FieldDevicesNamesEachGpuHoldingAFieldOnce) {
    TempJsonFile file("test_field_devices.json", kRealSettingsJson);
    EXPECT_EQ(SimulationConfig::loadFromFile(file.path()).fieldDevices(), (std::set<int>{0, 1}));
    EXPECT_EQ(SimulationConfig{}.fieldDevices(), (std::set<int>{0, 1}));
}

TEST(SimulationConfigTest, FieldDevicesDoesNotAddGpuZeroWhenNoFieldIsThere) {
    SimulationConfig config;
    for (FieldGpuConfig* field : {&config.gpuTemperature, &config.gpuVelocity.x, &config.gpuVelocity.y, &config.gpuVelocity.z,
                                  &config.gpuPressure, &config.gpuPotential})
        field->device = 2;
    EXPECT_EQ(config.fieldDevices(), std::set<int>{2});
}
