/**
 * @file ExperimentFilesTest.cpp
 * @brief GoogleTest verification of the file of the experiment that ships in the folder experiments of the project: it loads as the program loads a file, asks for a measurement that a plan can
 * be made of, and the solver that each of its runs makes, for the measurement and for its start-up, can be asked which GPUs this computer lacks.
 *
 * Nothing here needs a GPU. What the measurement finds is not tested, and neither is that it finishes: only that it can begin, which is what a file that the program refuses at its first step
 * costs a run of days to find out.
 */
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common/FileText.h"
#include "common/ProjectFiles.h"
#include "config/SimulationConfig.h"
#include "lyapunov/CfdLyapunov.h"
#include "resources/ResourceEstimate.h"
#include "runs/SeveralRuns.h"

namespace {

/// @return The file of the experiment of random starts, which ships in the folder experiments/ergodicity.
std::string theRandomStartsFile() { return test_project::projectFilePath("experiments/ergodicity/lyapunov_random_starts.json"); }

/// @return The configuration that the file at `path` gives, loaded as the program loads it.
SimulationConfig loadedFrom(const std::string& path) { return SimulationConfig::loadFromText(test_files::textOf(path), path); }

/// @return The GPUs that the runs of `config` are on at the same time; GPU 0 for a file that lists none.
std::vector<int> gpusOfTheRuns(const SimulationConfig& config) { return config.gpuOfEachRunAtTheSameTime.value_or(std::vector<int>{0}); }

}  // namespace

TEST(ExperimentFilesTest, TheFileOfRandomStartsLoadsAndAsksForAMeasurementThatAPlanCanBeMadeOf) {
    const SimulationConfig config = loadedFrom(theRandomStartsFile());
    ASSERT_TRUE(config.measuresLyapunovExponents()) << "the file gives the settings of lyapunov_exponents";
    EXPECT_NO_THROW(LyapunovPlan::from(config));
}

TEST(ExperimentFilesTest, TheSolverOfEachRunOfTheFileOfRandomStartsCanBeAskedWhichGpusThisComputerLacks) {
    const SimulationConfig config = loadedFrom(theRandomStartsFile());
    for (const int gpu : gpusOfTheRuns(config)) {
        const SimulationConfig run = several_runs::configOfRun(config, 1).withEveryFieldOn(gpu);
        EXPECT_NO_THROW(resource_estimate::lackingGpusMessage(run)) << "the solver of the measurement, on GPU " << gpu;
        if (run.hasStartUp()) EXPECT_NO_THROW(resource_estimate::lackingGpusMessage(run.forTheStartUp())) << "the solver of the start-up, on GPU " << gpu;
    }
}
