/**
 * @file CfdLyapunovReportTest.cpp
 * @brief GoogleTest verification of what the cfdSolver program does before and after it measures the Lyapunov exponents: how a plan is made from the settings, what it refuses, and the words it prints.
 *
 * The measurement itself is tested with the solver, in CfdTimeSequenceTest.cu. Nothing here needs a GPU.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "RangedConfigs.h"
#include "config/SimulationConfigSchema.h"
#include "lyapunov/CfdLyapunov.h"
#include "runs/SeveralRuns.h"
#include "common/TextChecks.h"

namespace {

using test_text::contains;
using test_text::flat;

/// What the report of a flow with three exponents that add up to a negative number must say.
const std::vector<std::string> kFullReport = {"alex_case.json",
                                              "30907000 numbers per point, in double precision, on a grid of 150 x 150 x 150 intervals",
                                              "100 intervals of 5000 steps of 0.002 = 1000 time units, after 10000 warm-up steps",
                                              "lambda 1 = 0.25",
                                              "lambda 3 = -1.5",
                                              "Sum of the exponents = -1.25",
                                              "Kaplan-Yorke dimension = 2.1666"};

/// Expects `text` to contain every one of `parts`.
void expectContainsAll(const std::string& text, const std::vector<std::string>& parts) {
    for (const std::string& part : parts) EXPECT_TRUE(contains(text, part)) << "\"" << part << "\" is not in:\n" << text;
}

/// @return The configuration of a measurement of 2 exponents over 100 intervals of 5000 steps of 0.002, which is a total time of 1000, with perturbations of 1e-6 and a warm-up of 10000 steps, as `change` leaves it.
SimulationConfig configChangedBy(const std::function<void(SimulationConfig&)>& change) {
    SimulationConfig config;
    config.lyapunov = LyapunovSettings{2, 5000, 1e-6, 10000};
    config.timeStep = 0.002;
    config.runDuration = 1000.0;
    change(config);
    return config;
}

/// @return The configuration of that measurement with the settings of lyapunov_exponents that `change` leaves.
SimulationConfig settingsChangedBy(const std::function<void(LyapunovSettings&)>& change) {
    return configChangedBy([&](SimulationConfig& config) { change(config.lyapunov); });
}

/// Expects the configuration that `config` is to be refused with an std::invalid_argument whose message contains `part`.
void expectConfigRefused(const SimulationConfig& config, const std::string& part) {
    try {
        LyapunovPlan::from(config);
        ADD_FAILURE() << "a configuration was accepted that should have been refused for \"" << part << "\"";
    } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(contains(error.what(), part)) << error.what();
    }
}

/// Expects the settings of lyapunov_exponents that `change` makes to be refused with an std::invalid_argument whose message contains `part`.
void expectRefusal(const std::function<void(LyapunovSettings&)>& change, const std::string& part) { expectConfigRefused(settingsChangedBy(change), part); }

/// Expects the configuration that `change` makes to be refused with an std::invalid_argument whose message contains `part`.
void expectRefusalOfConfig(const std::function<void(SimulationConfig&)>& change, const std::string& part) { expectConfigRefused(configChangedBy(change), part); }

/// Expects `plan` to ask for the given exponents, intervals, steps in an interval, perturbation length and warm-up steps.
void expectPlan(const LyapunovPlan& plan, size_t exponents, size_t intervals, size_t steps, double epsilon, size_t warmup) {
    EXPECT_EQ(plan.numExponents, exponents);
    EXPECT_EQ(plan.numIntervals, intervals);
    EXPECT_EQ(plan.stepsPerInterval, steps);
    EXPECT_EQ(plan.epsilon, epsilon);
    EXPECT_EQ(plan.warmupSteps, warmup);
}

/// @return A result of `exponents` that the Kaplan-Yorke dimension `dimension` was found from, for a state of 30907000 numbers measured over 100 intervals, which are 1000 time units, with no verdict on whether they settled.
LyapunovResult resultOf(const std::vector<double>& exponents, double dimension) { return {30907000, 1000.0, exponents, dimension, 100, {}, {}}; }

/// @return The words of the report for `result` of a run of 100 intervals of 5000 steps of 0.002 on a grid of 150 by 150 by 150 intervals.
std::string reportOf(const LyapunovResult& result) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(150, 150, 150);
    config.timeStep = 0.002;
    return renderLyapunov(result, {result.exponents.size(), 100, 5000, 1e-6, 10000, 0}, config, "alex_case.json");
}

/// @return The configuration of a file that asks for `runs` runs and starts the pressure at random from the seed 100.
SimulationConfig configOfRuns(int runs) {
    SimulationConfig config;
    config.numberOfRuns = runs;
    return cfd_configs::withRandomPressure(config, 100);
}

/// @return The results of three runs of three exponents each: the largest exponent 0.2, 0.4 and 0.3, then 0 and -1 in every run, and the dimensions 1.5, 2.5 and 2.
std::vector<LyapunovResult> threeRuns() {
    return {resultOf({0.2, 0.0, -1.0}, 1.5), resultOf({0.4, 0.0, -1.0}, 2.5), resultOf({0.3, 0.0, -1.0}, 2.0)};
}

/// @return The words of each line of `text` whose first word is `first`, in the order of the lines.
std::vector<std::vector<std::string>> wordsOfTheLinesThatBegin(const std::string& text, const std::string& first) {
    std::istringstream lines(text);
    std::vector<std::vector<std::string>> found;
    for (std::string line; std::getline(lines, line);) found.push_back(test_text::wordsOf(line));
    found.erase(std::remove_if(found.begin(), found.end(), [&](const std::vector<std::string>& words) { return words.empty() || words.front() != first; }), found.end());
    return found;
}

/// @return The words of the first line of `text` whose first word is `first`; none if there is no such line.
std::vector<std::string> wordsOfTheLineThatBegins(const std::string& text, const std::string& first) {
    const std::vector<std::vector<std::string>> found = wordsOfTheLinesThatBegin(text, first);
    return found.empty() ? std::vector<std::string>{} : found.front();
}

/// @return What the cfdSolver program prints after the runs that `results` found, for a file that asks for as many runs as there are.
std::string reportOfRuns(const std::vector<LyapunovResult>& results) { return renderLyapunovRuns(results, configOfRuns((int)results.size()), "alex_case.json"); }

/// @return The configuration of a file that asks for `starts` runs at each of the 4 points of grashof 1000 and 2000 with hartmann 100 and 200, and starts the pressure at random from the seed 100.
SimulationConfig configOfRunsOverRanges(int starts) {
    SimulationConfig config = configOfRuns(starts);
    config.gridIntervals = XYZ<int>(150, 150, 150);
    config.timeStep = 0.002;
    return cfd_configs::loopedOverRanges(config, 2, 2);
}

/// @return A result for each run of `config`: the largest exponent 0.1 in the first run and 0.1 higher in each run after it, then 0 and -1, and the dimension 1 in the first run and 0.2 higher in each.
std::vector<LyapunovResult> resultsOfTheRunsOf(const SimulationConfig& config) {
    std::vector<LyapunovResult> results;
    for (size_t run = 0; run < config.totalRuns(); ++run) results.push_back(resultOf({0.1 * (double)(run + 1), 0.0, -1.0}, 1.0 + 0.2 * (double)run));
    return results;
}

/// @return What the cfdSolver program prints after the runs of a file that asks for `starts` runs at each point of the ranges of configOfRunsOverRanges.
std::string reportOfRunsOverRanges(int starts) {
    const SimulationConfig config = configOfRunsOverRanges(starts);
    return renderLyapunovRuns(resultsOfTheRunsOf(config), config, "alex_case.json");
}

} // namespace

/// The four settings of lyapunov_exponents and the total time make the plan, in the order of its members: the total time over the time of an interval is its intervals.
TEST(CfdLyapunovReportTest, TheFourSettingsAndTheTotalTimeMakeAPlan) {
    expectPlan(LyapunovPlan::from(settingsChangedBy([](LyapunovSettings&) {})), 2, 100, 5000, 1e-6, 10000);
}

/// A warm-up of no steps is a plan, since the flow may start where the exponents are wanted.
TEST(CfdLyapunovReportTest, ANoStepWarmUpIsAllowed) {
    EXPECT_EQ(LyapunovPlan::from(settingsChangedBy([](LyapunovSettings& settings) { settings.warmupSteps = 0; })).warmupSteps, 0u);
}

/// A configuration that leaves one of the settings null is refused, and the message says that the settings of lyapunov_exponents are what it lacks.
TEST(CfdLyapunovReportTest, ASettingThatIsNullIsRefused) {
    expectRefusal([](LyapunovSettings& settings) { settings.numExponents.reset(); }, "lyapunov_exponents");
    expectRefusal([](LyapunovSettings& settings) { settings.stepsPerInterval.reset(); }, "lyapunov_exponents");
    expectRefusal([](LyapunovSettings& settings) { settings.epsilon.reset(); }, "lyapunov_exponents");
    expectRefusal([](LyapunovSettings& settings) { settings.warmupSteps.reset(); }, "lyapunov_exponents");
}

/// A count below zero is refused by the name of the setting, and not turned into an enormous number of steps.
TEST(CfdLyapunovReportTest, ACountBelowZeroIsRefusedByName) {
    expectRefusal([](LyapunovSettings& settings) { settings.numExponents = -1; }, "number_of_exponents_to_find");
    expectRefusal([](LyapunovSettings& settings) { settings.stepsPerInterval = -1; }, "time_steps_per_interval");
    expectRefusal([](LyapunovSettings& settings) { settings.warmupSteps = -1; }, "warm_up_time_steps_before_measuring");
}

/// A plan that asks for no exponent, no interval, no step, or perturbations that are not a positive length is refused.
TEST(CfdLyapunovReportTest, AUnusablePlanIsRefused) {
    expectRefusal([](LyapunovSettings& settings) { settings.numExponents = 0; }, "at least one exponent");
    expectRefusalOfConfig([](SimulationConfig& config) { config.runDuration = 0.0; }, "whole number of intervals, at least one: give 10");
    expectRefusal([](LyapunovSettings& settings) { settings.stepsPerInterval = 0; }, "at least one exponent");
    expectRefusal([](LyapunovSettings& settings) { settings.epsilon = 0.0; }, "positive");
    expectRefusal([](LyapunovSettings& settings) { settings.epsilon = -1e-6; }, "positive");
}

/// A total time that is not a whole number of intervals is refused, and the message says which times are, on either side of it; a total time of one interval is a plan.
TEST(CfdLyapunovReportTest, ATotalTimeThatIsNotAWholeNumberOfIntervalsIsRefused) {
    expectRefusalOfConfig([](SimulationConfig& config) { config.runDuration = 1005.0; }, "numerics.total_time is 1005, which is 100.5 intervals of 10");
    expectRefusalOfConfig([](SimulationConfig& config) { config.runDuration = 1005.0; }, "give 1000 or 1010.");
    expectRefusalOfConfig([](SimulationConfig& config) { config.runDuration = 4.0; }, "give 10.");
    EXPECT_EQ(LyapunovPlan::from(configChangedBy([](SimulationConfig& config) { config.runDuration = 10.0; })).numIntervals, 1u);
}

/// The steps that a measurement takes are the warm-up and, in each interval, the steps of the flow itself and of each perturbed flow.
TEST(CfdLyapunovReportTest, ASolverStepIsTakenByEveryPathInEveryInterval) {
    const LyapunovPlan plan{2, 100, 5000, 1e-6, 10000, 0};
    EXPECT_EQ(plan.solverSteps(), 10000u + 3u * 100u * 5000u);
    EXPECT_TRUE(contains(announceLyapunov(plan, 1), "1510000 steps of the solver, each as long as a step that \"check_settings\" times"));
}

/// Several engines share the steps, and step at the same time, so the announcement says how long the measurement takes in steps, which is the busiest engine's.
TEST(CfdLyapunovReportTest, ASharedMeasurementIsAnnouncedWithItsEnginesAndTheStepsOfTheBusiestOne) {
    const LyapunovPlan plan{2, 100, 5000, 1e-6, 10000, 0};
    expectContainsAll(announceLyapunov(plan, 2), {"1510000 steps of the solver in all. They are shared between 2 engines that step at the same time, so the measurement takes as long as 1010000 of them in a row, "
                                                  "each as long as a step that \"check_settings\" times."});
    EXPECT_FALSE(contains(announceLyapunov(plan, 1), "engines")) << "one solver has nothing to share";
}

/// A measurement that writes its progress says where it goes and how often, and that nothing else is printed; one that does not says that nothing is printed until it is done.
TEST(CfdLyapunovReportTest, TheAnnouncementSaysWhatIsTold) {
    EXPECT_EQ(tellingWhileMeasuring("", 10), "Nothing is printed until they are done.\n");
    EXPECT_EQ(tellingWhileMeasuring("output_3/Lyapunov.dat", 10),
              "Its progress is written to output_3/Lyapunov.dat after every 10 intervals, and nothing else is printed until it is done.\n");
}

/// The report of a measurement that engines shared says how many there were and which GPUs they were on, and the report of one that they did not share says nothing of engines.
TEST(CfdLyapunovReportTest, TheReportOfASharedMeasurementNamesTheEnginesAndTheirGpus) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(150, 150, 150);
    config.timeStep = 0.002;
    const LyapunovResult result = resultOf({0.25, 0.0, -1.5}, 2.1666);
    const LyapunovPlan plan{3, 100, 5000, 1e-6, 10000, 0};
    EXPECT_FALSE(contains(renderLyapunov(result, plan, config, "alex_case.json"), "Engines:"));
    config.lyapunov.gpuOfEachEngine = std::vector<int>{0, 1};
    expectContainsAll(renderLyapunov(result, plan, config, "alex_case.json"), {"Engines: 2, each a complete solver, on GPUs 0, 1; the paths of the measurement were shared between them"});
}

// ------------------------------------------------------------------------------------------------------------------
// The warm-up steps that are taken in single precision
// ------------------------------------------------------------------------------------------------------------------

/// The steps in single precision are some of the warm-up steps of the plan, and the rest of the warm-up is what the precision of the run takes.
TEST(CfdLyapunovReportTest, TheWarmUpStepsInSinglePrecisionAreSomeOfTheWarmUpStepsOfThePlan) {
    const LyapunovPlan plan = LyapunovPlan::from(settingsChangedBy([](LyapunovSettings& settings) { settings.singlePrecisionWarmupSteps = 4000; }));
    EXPECT_EQ(plan.warmupSteps, 10000u);
    EXPECT_EQ(plan.singlePrecisionWarmupSteps, 4000u);
    EXPECT_EQ(plan.warmupStepsInThePrecisionOfTheRun(), 6000u);
}

/// A plan that asks for none takes the whole warm-up in the precision of the run, and a plan may take all of the warm-up in single precision.
TEST(CfdLyapunovReportTest, ThePlanTakesNoWarmUpStepsInSinglePrecisionUnlessAskedAndMayTakeAllOfThem) {
    const LyapunovPlan none = LyapunovPlan::from(settingsChangedBy([](LyapunovSettings&) {}));
    EXPECT_EQ(none.singlePrecisionWarmupSteps, 0u);
    EXPECT_EQ(none.warmupStepsInThePrecisionOfTheRun(), 10000u);
    const LyapunovPlan all = LyapunovPlan::from(settingsChangedBy([](LyapunovSettings& settings) { settings.singlePrecisionWarmupSteps = 10000; }));
    EXPECT_EQ(all.warmupStepsInThePrecisionOfTheRun(), 0u);
}

/// More steps in single precision than the warm-up has are refused, and a count below zero is refused by the name of the setting.
TEST(CfdLyapunovReportTest, MoreWarmUpStepsInSinglePrecisionThanWarmUpStepsAreRefused) {
    expectRefusal([](LyapunovSettings& settings) { settings.singlePrecisionWarmupSteps = 10001; }, "there cannot be more of them");
    expectRefusal([](LyapunovSettings& settings) { settings.singlePrecisionWarmupSteps = -1; }, "warm_up_time_steps_taken_in_single_precision");
}

/// The report says how many of the warm-up steps were taken in single precision, and says nothing of single precision for a measurement that took none.
TEST(CfdLyapunovReportTest, TheReportSaysHowManyOfTheWarmUpStepsWereTakenInSinglePrecision) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(150, 150, 150);
    config.timeStep = 0.002;
    const std::string report = renderLyapunov(resultOf({0.25, 0.0, -1.5}, 2.1666), {3, 100, 5000, 1e-6, 10000, 4000}, config, "alex_case.json");
    expectContainsAll(report, {"after 10000 warm-up steps, the first 4000 of them in single precision; perturbations of length 1e-06"});
    EXPECT_FALSE(contains(reportOf(resultOf({0.25, 0.0, -1.5}, 2.1666)), "single")) << "a measurement that took none says nothing of it";
}

/// The announcement says that the first warm-up steps are taken in single precision and that "check_settings" times them too, for one engine and for several.
TEST(CfdLyapunovReportTest, TheAnnouncementSaysThatTheWarmUpStepsInSinglePrecisionAreTimedToo) {
    const LyapunovPlan plan{2, 100, 5000, 1e-6, 10000, 4000};
    const std::string note = ", except the first 4000 of the warm-up, which are taken in single precision and which it times too.\n";
    expectContainsAll(announceLyapunov(plan, 1), {"1510000 steps of the solver, each as long as a step that \"check_settings\" times" + note});
    expectContainsAll(announceLyapunov(plan, 2), {"so the measurement takes as long as 1010000 of them in a row, each as long as a step that \"check_settings\" times" + note});
    EXPECT_FALSE(contains(announceLyapunov({2, 100, 5000, 1e-6, 10000, 0}, 1), "single precision"));
}

/// @return The configuration of the report's flow with a start-up of 20000 steps of 0.001, which cover the simulated time 20.
SimulationConfig configWithAStartUp() {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(150, 150, 150);
    config.timeStep = 0.002;
    config.startUpTimeStep = 0.001;
    config.startUpDuration = 20.0;
    return config;
}

/// The report says how many steps the start-up took and at what time step, before the warm-up, and says nothing of a start-up that was not taken.
TEST(CfdLyapunovReportTest, TheReportSaysHowManyStepsTheStartUpTookBeforeTheWarmUp) {
    const std::string report = renderLyapunov(resultOf({0.25, 0.0, -1.5}, 2.1666), {3, 100, 5000, 1e-6, 10000, 0}, configWithAStartUp(), "alex_case.json");
    expectContainsAll(report, {"= 1000 time units, after 20000 start-up steps of 0.001 and then 10000 warm-up steps; perturbations of length 1e-06"});
    EXPECT_FALSE(contains(reportOf(resultOf({0.25, 0.0, -1.5}, 2.1666)), "start-up")) << "a measurement that took none says nothing of it";
}

/// The announcement of a start-up says how many steps it takes, of what time step, over what time, and that the warm-up does not count them; a measurement without one announces none.
TEST(CfdLyapunovReportTest, TheAnnouncementOfAStartUpSaysWhatItTakesAndThatTheWarmUpDoesNotCountIt) {
    EXPECT_EQ(announceStartUp(configWithAStartUp()),
              "The start-up takes 20000 more steps, of 0.001 each (numerics.start_up_time_step_size), which cover the simulated time 20 (numerics.start_up_total_time); "
              "lyapunov_exponents.warm_up_time_steps_before_measuring does not count them.\n");
    EXPECT_EQ(announceStartUp(SimulationConfig()), "");
}

/// The report says what was run, lists the exponents in the order they were found with their sum, and gives the dimension as a value when the exponents are enough to find it.
TEST(CfdLyapunovReportTest, TheReportListsTheRunTheExponentsAndTheDimension) {
    const std::string report = reportOf(resultOf({0.25, 0.0, -1.5}, 2.1666));
    expectContainsAll(report, kFullReport);
    EXPECT_FALSE(contains(report, "ask for more"));
}

/// Exponents whose sum is not negative do not give a dimension, only a bound, and the report says that more are needed.
TEST(CfdLyapunovReportTest, AnExhaustedSpectrumGivesABoundNotAValue) {
    expectContainsAll(reportOf(resultOf({0.25, 0.0}, 2.0)), {"Kaplan-Yorke dimension >= 2", "ask for more of them"});
}

/// When even the largest exponent is negative the report says that perturbations die out, as in a steady state, and that a short run shows this too.
TEST(CfdLyapunovReportTest, ANegativeLargestExponentIsSaidToBeASteadyStateOrAShortRun) {
    expectContainsAll(reportOf(resultOf({-0.5, -2.0}, 0.0)), {"settles to a steady state", "A short run", "Kaplan-Yorke dimension = 0"});
}

/// The largest exponent is the largest of them all and not the first: a negative first exponent with a positive one after it is not a steady state.
TEST(CfdLyapunovReportTest, TheLargestExponentIsJudgedByValueNotByPlace) {
    EXPECT_FALSE(contains(reportOf(resultOf({-2.0, 0.3, -1.0}, 1.0)), "steady state"));
}

/// Exponents that are not in decreasing order have not settled, and the report says that the run is too short.
TEST(CfdLyapunovReportTest, ExponentsOutOfOrderAreSaidNotToHaveSettled) {
    expectContainsAll(reportOf(resultOf({0.25, -1.5, -0.5}, 1.0)), {"not in decreasing order", "Use more intervals"});
}

/// Exponents in decreasing order, equal ones among them, are not said to be unsettled.
TEST(CfdLyapunovReportTest, ExponentsInOrderAreNotSaidToBeUnsettled) {
    EXPECT_FALSE(contains(reportOf(resultOf({0.25, 0.25, -1.5}, 2.0)), "not in decreasing order"));
}

// ------------------------------------------------------------------------------------------------------------------
// Several runs
// ------------------------------------------------------------------------------------------------------------------

/// The report over the runs says what it is of, how the runs differ and how the deviation is worked out.
TEST(CfdLyapunovReportTest, TheReportOverSeveralRunsSaysWhatItIsOfAndHowTheRunsDiffer) {
    const std::string report = reportOfRuns(threeRuns());
    expectContainsAll(flat(report), {"Lyapunov exponents of the flow in alex_case.json, from 3 runs, per unit of simulated time",
                                     "The file asks for 3 runs, one after the other (program.what_to_do_with_this_file)", "which is 100 for the first run and 102 for the last",
                                     "The deviation divides by the number of runs."});
    EXPECT_FALSE(contains(report, ">=")) << report;
    EXPECT_FALSE(contains(report, "\n\n\n")) << "one blank line between the note and the table, not two\n" << report;
}

/// Each run has a row with its number, its dimension and its exponents, in the order of the runs.
TEST(CfdLyapunovReportTest, TheTableHasARowForEachRunWithItsDimensionAndItsExponents) {
    const std::string report = reportOfRuns(threeRuns());
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "1"), (std::vector<std::string>{"1", "1.5", "0.2", "0", "-1"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "2"), (std::vector<std::string>{"2", "2.5", "0.4", "0", "-1"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "3"), (std::vector<std::string>{"3", "2", "0.3", "0", "-1"})) << report;
}

/// The head of the table names the columns: the dimension, and a lambda for each exponent.
TEST(CfdLyapunovReportTest, TheHeadOfTheTableNamesTheDimensionAndEachExponent) {
    EXPECT_EQ(wordsOfTheLineThatBegins(reportOfRuns(threeRuns()), "run"),
              (std::vector<std::string>{"run", "dimension", "lambda", "1", "lambda", "2", "lambda", "3"}));
}

/// The mean of a column is the mean over the runs, and the deviation divides by the number of runs, so that the deviation of three runs of 1.5, 2.5 and 2 is the square root of 0.5 / 3.
TEST(CfdLyapunovReportTest, TheMeanAndTheDeviationOfEachColumnAreTakenOverTheRuns) {
    const std::string report = reportOfRuns(threeRuns());
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "mean"), (std::vector<std::string>{"mean", "2", "0.3", "0", "-1"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "deviation"), (std::vector<std::string>{"deviation", "0.40825", "0.08165", "0", "0"})) << report;
}

/// Runs that find the same thing have no deviation, and the table says so with zeros and not with a blank.
TEST(CfdLyapunovReportTest, RunsThatFindTheSameThingHaveNoDeviation) {
    const std::string report = reportOfRuns({resultOf({0.25, -1.5}, 1.1), resultOf({0.25, -1.5}, 1.1)});
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "mean"), (std::vector<std::string>{"mean", "1.1", "0.25", "-1.5"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "deviation"), (std::vector<std::string>{"deviation", "0", "0", "0"})) << report;
}

/// A dimension that is only a lower bound is marked in its row, makes the mean one too, has no deviation, and the note says what the mark means.
TEST(CfdLyapunovReportTest, ADimensionThatIsOnlyABoundMakesTheMeanABoundAndLeavesNoDeviation) {
    const std::string report = reportOfRuns({resultOf({0.2, 0.1, 0.05}, 3.0), resultOf({0.4, 0.0, -1.0}, 2.5)});
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "1"), (std::vector<std::string>{"1", ">=", "3", "0.2", "0.1", "0.05"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "2"), (std::vector<std::string>{"2", "2.5", "0.4", "0", "-1"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "mean"), (std::vector<std::string>{"mean", ">=", "2.75", "0.3", "0.05", "-0.475"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "deviation").at(1), "-") << report;
    expectContainsAll(report, {">= marks a dimension that is only a lower bound", "ask for more of them", "has no deviation"});
}

/// A single exponent in each run is a table of two columns, and every number of the table has five significant digits at most.
TEST(CfdLyapunovReportTest, ATableOfOneExponentIsATableOfTwoColumnsWithFiveSignificantDigits) {
    const std::string report = reportOfRuns({resultOf({0.123456789}, 0.5), resultOf({0.123456781}, 0.5)});
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "1"), (std::vector<std::string>{"1", "0.5", "0.12346"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "mean"), (std::vector<std::string>{"mean", "0.5", "0.12346"})) << report;
}

/// The first column is eleven characters wide after two spaces, and every other column twelve, with the numbers at their right edge.
TEST(CfdLyapunovReportTest, TheRowsOfTheTableAreSetInColumnsOfTwelveCharactersAfterALabelOfEleven) {
    const std::string report = reportOfRuns(threeRuns());
    EXPECT_TRUE(contains(report, "\n  run           dimension    lambda 1    lambda 2    lambda 3\n")) << report;
    EXPECT_TRUE(contains(report, "\n  mean                  2         0.3           0          -1\n")) << report;
}

/// A line of the report is no wider than a terminal of a hundred columns, however the note on the runs is worded, for a table of a few exponents.
TEST(CfdLyapunovReportTest, NoLineOfTheReportOverSeveralRunsIsWiderThanAHundredColumns) {
    std::istringstream lines(reportOfRuns(threeRuns()));
    for (std::string line; std::getline(lines, line);) EXPECT_LE(line.size(), 100u) << line;
}


// ------------------------------------------------------------------------------------------------------------------
// Several runs at each point of ranges
// ------------------------------------------------------------------------------------------------------------------

/// The report over runs at the points of ranges says what it is of, how many runs there are at each point, and over which constants.
TEST(CfdLyapunovReportTest, TheReportOverRangesSaysTheRunsTheirPointsAndTheConstantsThatVary) {
    expectContainsAll(flat(reportOfRunsOverRanges(2)), {"Lyapunov exponents of the flow in alex_case.json, from 8 runs, per unit of simulated time",
                                                         "The file asks for 8 runs, 2 at each of the 4 points of the ranges, one after the other (program.what_to_do_with_this_file), over physics.grashof "
                                                         "(2 values: 1000, 2000) and physics.hartmann (2 values: 100, 200)",
                                                         "which is 100 for the first start and 101 for the last"});
}

/// The head of the table has a column for each constant that has a range, before the dimension, named without its section.
TEST(CfdLyapunovReportTest, TheHeadOfTheTableOverRangesHasAColumnForEachConstantBeforeTheDimension) {
    EXPECT_EQ(wordsOfTheLineThatBegins(reportOfRunsOverRanges(2), "run"),
              (std::vector<std::string>{"run", "grashof", "hartmann", "dimension", "lambda", "1", "lambda", "2", "lambda", "3"}));
}

/// A row for each run, numbered over all the points, gives the constants of its point before its dimension and its exponents.
TEST(CfdLyapunovReportTest, EachRunOverRangesHasARowWithTheConstantsOfItsPoint) {
    const std::string report = reportOfRunsOverRanges(2);
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "1"), (std::vector<std::string>{"1", "1000", "100", "1", "0.1", "0", "-1"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "2"), (std::vector<std::string>{"2", "1000", "100", "1.2", "0.2", "0", "-1"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "7"), (std::vector<std::string>{"7", "2000", "200", "2.2", "0.7", "0", "-1"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "8"), (std::vector<std::string>{"8", "2000", "200", "2.4", "0.8", "0", "-1"})) << report;
}

/// Each point has its own mean and deviation, under its runs and over them alone, with the constants of the point in front.
TEST(CfdLyapunovReportTest, EachPointOverRangesHasItsOwnMeanAndDeviationOverItsRuns) {
    const std::string report = reportOfRunsOverRanges(2);
    const std::vector<std::vector<std::string>> means = wordsOfTheLinesThatBegin(report, "mean");
    const std::vector<std::vector<std::string>> deviations = wordsOfTheLinesThatBegin(report, "deviation");
    ASSERT_EQ(means.size(), 4u) << report;
    ASSERT_EQ(deviations.size(), 4u) << report;
    EXPECT_EQ(means.front(), (std::vector<std::string>{"mean", "1000", "100", "1.1", "0.15", "0", "-1"}));
    EXPECT_EQ(means.back(), (std::vector<std::string>{"mean", "2000", "200", "2.3", "0.75", "0", "-1"}));
    EXPECT_EQ(deviations.front(), (std::vector<std::string>{"deviation", "1000", "100", "0.1", "0.05", "0", "0"}));
    EXPECT_EQ(deviations.at(1), (std::vector<std::string>{"deviation", "1000", "200", "0.1", "0.05", "0", "0"}));
}

/// The rows of a point come in a block, so a mean is under the runs that it is the mean of, and the points come in the order of the loops.
TEST(CfdLyapunovReportTest, TheRowsOverRangesComeInBlocksOfAPointInTheOrderOfTheLoops) {
    std::vector<std::string> firstWords;
    std::istringstream lines(reportOfRunsOverRanges(2));
    for (std::string line; std::getline(lines, line);) {
        std::istringstream in(line);
        std::string word;
        if (in >> word) firstWords.push_back(word);
    }
    const std::vector<std::string> block = {"1", "2", "mean", "deviation", "3", "4", "mean", "deviation", "5", "6", "mean", "deviation", "7", "8", "mean", "deviation"};
    const auto begin = std::search(firstWords.begin(), firstWords.end(), block.begin(), block.end());
    EXPECT_NE(begin, firstWords.end()) << "the rows are not in blocks of a point";
}

/// The note under the table says that the first columns are the constants of the point, and what the mean and the deviation are over.
TEST(CfdLyapunovReportTest, TheNoteUnderTheTableOverRangesSaysWhatTheConstantColumnsAndTheMeanAreOver) {
    expectContainsAll(flat(reportOfRunsOverRanges(2)), {"The columns before the dimension give the constants of the point. The mean and the deviation under the runs of a point are over those runs, "
                                                         "and the deviation divides by the number of them."});
}

/// With one run at each point there is nothing to take a mean or a deviation of, and the note says so in place of the note on the mean.
TEST(CfdLyapunovReportTest, OneRunAtEachPointHasNoMeanOrDeviationAndTheNoteSaysSo) {
    const std::string report = reportOfRunsOverRanges(1);
    EXPECT_TRUE(wordsOfTheLinesThatBegin(report, "mean").empty()) << report;
    EXPECT_TRUE(wordsOfTheLinesThatBegin(report, "deviation").empty()) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "4"), (std::vector<std::string>{"4", "2000", "200", "1.6", "0.4", "0", "-1"})) << report;
    expectContainsAll(flat(report), {"from 4 runs", "one at each of the 4 points of the ranges", "each point has one run, so there is no mean or deviation."});
    EXPECT_FALSE(contains(report, "The deviation divides")) << report;
}

/// A dimension that is only a bound is marked in its row in a table over ranges as it is in one without them.
TEST(CfdLyapunovReportTest, ADimensionThatIsOnlyABoundIsMarkedInATableOverRangesToo) {
    const SimulationConfig config = configOfRunsOverRanges(1);
    std::vector<LyapunovResult> results = resultsOfTheRunsOf(config);
    results.front() = resultOf({0.2, 0.1, 0.05}, 3.0);
    const std::string report = renderLyapunovRuns(results, config, "alex_case.json");
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "1"), (std::vector<std::string>{"1", "1000", "100", ">=", "3", "0.2", "0.1", "0.05"})) << report;
    expectContainsAll(report, {">= marks a dimension that is only a lower bound"});
}

/// No line of the report over ranges is wider than a terminal of a hundred columns, the notes under the table included.
TEST(CfdLyapunovReportTest, NoLineOfTheReportOverRangesIsWiderThanAHundredColumns) {
    for (const int starts : {1, 2}) {
        std::istringstream lines(reportOfRunsOverRanges(starts));
        for (std::string line; std::getline(lines, line);) EXPECT_LE(line.size(), 100u) << line;
    }
}

/// The report of one run of a file with ranges says which run it is, its point and its start, and what the constants of its point are.
TEST(CfdLyapunovReportTest, TheReportOfOneRunOverRangesNamesItsPointItsStartAndItsConstants) {
    const SimulationConfig run = several_runs::configOfRun(configOfRunsOverRanges(2), 3);
    const std::string report = renderLyapunov(resultOf({0.2, 0.0, -1.0}, 2.2), {3, 100, 5000, 1e-6, 10000, 0}, run, "alex_case.json");
    EXPECT_TRUE(contains(report, "Lyapunov exponents of the flow in alex_case.json, run 3 of 8 (point 2 of 4, start 1 of 2)\n")) << report;
    EXPECT_TRUE(contains(report, "\n  Constants: physics.grashof = 1000, physics.hartmann = 200\n")) << report;
}

/// The report of one of several runs of a file with no ranges names the run and says nothing of constants, as it did before the ranges.
TEST(CfdLyapunovReportTest, TheReportOfOneOfSeveralRunsWithoutRangesNamesTheRunAndNoConstants) {
    const SimulationConfig run = several_runs::configOfRun(configOfRuns(3), 3);
    const std::string report = renderLyapunov(resultOf({0.2, 0.0, -1.0}, 2.2), {3, 100, 5000, 1e-6, 10000, 0}, run, "alex_case.json");
    EXPECT_TRUE(contains(report, "Lyapunov exponents of the flow in alex_case.json, run 3 of 3\n")) << report;
    EXPECT_FALSE(contains(report, "Constants:")) << report;
}

/// The report of the one run of a file that makes one run does not name a run at all, as before.
TEST(CfdLyapunovReportTest, TheReportOfTheOnlyRunNamesNoRun) {
    EXPECT_TRUE(contains(reportOf(resultOf({0.25, 0.0, -1.5}, 2.1666)), "Lyapunov exponents of the flow in alex_case.json\n"));
}

// ------------------------------------------------------------------------------------------------------------------
// A measurement that ends when its estimates settle
// ------------------------------------------------------------------------------------------------------------------

namespace {

/// @return The rule that the latest 5 estimates, kept every 10 intervals, must differ by less than 0.001.
SettlingRule theRule() { return SettlingRule{10, 5, 1e-3}; }

/// @return The plan of 3 exponents over at most 100 intervals of 5000 steps that ends when the estimates settle by theRule(), or takes every interval if `withTheRule` is false.
LyapunovPlan planThatMayEndEarly(bool withTheRule = true) {
    LyapunovPlan plan{3, 100, 5000, 1e-6, 10000, 0};
    if (withTheRule) plan.settling = theRule();
    return plan;
}

/// @return A result of `exponents` after `intervals` intervals of 5000 steps of 0.002, whose latest estimates differ by `spread`, of which `settled` say which settled; its dimension is 2.1666.
LyapunovResult resultAfter(size_t intervals, const std::vector<double>& exponents, const std::vector<double>& spread, const std::vector<bool>& settled) {
    return {30907000, static_cast<double>(intervals * 5000) * 0.002, exponents, 2.1666, intervals, spread, settled};
}

/// @return The result of a run that ended after 40 intervals with all of its three exponents settled.
LyapunovResult aRunThatSettled() { return resultAfter(40, {0.25, 0.0, -1.5}, {1e-4, 2e-4, 3e-4}, {true, true, true}); }

/// @return The result of a run that ended after 100 intervals with its first and third exponents not settled.
LyapunovResult aRunThatDidNotSettle() { return resultAfter(100, {0.25, 0.0, -1.5}, {0.004, 1e-4, 0.02}, {false, true, false}); }

/// @return The words of the report of `result`, which came of planThatMayEndEarly(), on the grid of the Alex case, with the lines run together.
std::string flatReportOf(const LyapunovResult& result) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(150, 150, 150);
    config.timeStep = 0.002;
    return flat(renderLyapunov(result, planThatMayEndEarly(), config, "alex_case.json"));
}

/// @return The configuration of a file that asks for `runs` runs of at most 100 intervals of 5000 steps of 0.002, which is a total time of 1000.
SimulationConfig configOfRunsOfAtMost100Intervals(int runs) {
    SimulationConfig config = configOfRuns(runs);
    config.lyapunov = LyapunovSettings{3, 5000, 1e-6, 10000};
    config.timeStep = 0.002;
    config.runDuration = 1000.0;
    return config;
}

/// @return The three runs of the table: the second has its first exponent, and so its dimension, not settled; the first and the third settled.
std::vector<LyapunovResult> threeRunsOfWhichTheSecondDidNotSettle() {
    return {resultAfter(40, {0.2, 0.0, -1.0}, {1e-4, 1e-4, 1e-4}, {true, true, true}), resultAfter(100, {0.4, 0.0, -1.0}, {0.01, 1e-4, 1e-4}, {false, true, true}),
            resultAfter(70, {0.3, 0.0, -1.0}, {1e-4, 1e-4, 1e-4}, {true, true, true})};
}

}  // namespace

/// The settings that compare estimates and the residual setting make the rule of the plan, in the order that the rule holds them; without the settings that compare the plan has no rule, whatever the residual
/// setting is.
TEST(CfdLyapunovReportTest, TheSettingsThatCompareEstimatesMakeTheRuleOfThePlan) {
    EXPECT_FALSE(LyapunovPlan::from(settingsChangedBy([](LyapunovSettings&) {})).settling.has_value());
    EXPECT_FALSE(LyapunovPlan::from(configChangedBy([](SimulationConfig& config) { config.epsConvergence = 1e-3; })).settling.has_value());
    const LyapunovPlan plan = LyapunovPlan::from(configChangedBy([](SimulationConfig& config) {
        config.epsConvergence = 1e-3;
        config.lyapunov.settleEveryIntervals = 10;
        config.lyapunov.settleEstimatesCompared = 5;
    }));
    ASSERT_TRUE(plan.settling.has_value());
    EXPECT_EQ(plan.settling->everyIntervals, 10u);
    EXPECT_EQ(plan.settling->estimatesCompared, 5u);
    EXPECT_EQ(plan.settling->tolerance, 1e-3);
}

/// One of the two settings that say how to compare, or both without a number for the residual, make no plan, and the message says that they are given together with it.
TEST(CfdLyapunovReportTest, SomeOfTheSettingsThatCompareEstimatesAndNotAllAreRefused) {
    expectRefusalOfConfig([](SimulationConfig& config) { config.epsConvergence = 1e-3; config.lyapunov.settleEveryIntervals = 10; }, "given together");
    expectRefusalOfConfig([](SimulationConfig& config) { config.epsConvergence = 1e-3; config.lyapunov.settleEstimatesCompared = 5; }, "given together");
    expectRefusalOfConfig([](SimulationConfig& config) { config.epsConvergence = 0.0; config.lyapunov.settleEveryIntervals = 10; config.lyapunov.settleEstimatesCompared = 5; }, "given together");
}

/// A rule that needs more intervals before every estimate is there than the plan has could never end the measurement, so the plan is refused and the message says so.
TEST(CfdLyapunovReportTest, ARuleThatCouldNeverEndTheMeasurementIsRefused) {
    expectRefusalOfConfig([](SimulationConfig& config) { config.epsConvergence = 1e-3; config.lyapunov.settleEveryIntervals = 30; config.lyapunov.settleEstimatesCompared = 4; }, "could never end early");
    EXPECT_NO_THROW(LyapunovPlan::from(configChangedBy([](SimulationConfig& config) { config.epsConvergence = 1e-3; config.lyapunov.settleEveryIntervals = 25; config.lyapunov.settleEstimatesCompared = 4; })));
}

/// A rule that cannot be used, such as one that compares one estimate, is refused when the plan is checked.
TEST(CfdLyapunovReportTest, ARuleThatCannotBeUsedIsRefusedWhenThePlanIsChecked) {
    LyapunovPlan plan = planThatMayEndEarly();
    plan.settling = SettlingRule{10, 1, 1e-3};
    EXPECT_THROW(plan.requireUsable(), std::invalid_argument);
    plan.settling = SettlingRule{10, 5, 0.0};
    EXPECT_THROW(plan.requireUsable(), std::invalid_argument);
    plan.settling = theRule();
    EXPECT_NO_THROW(plan.requireUsable());
}

/// A measurement that may end early takes at most the steps that it is announced to take, and the announcement says when it ends sooner; one that takes every interval says neither.
TEST(CfdLyapunovReportTest, TheAnnouncementSaysAtMostAndWhenTheMeasurementEndsSooner) {
    const std::string announced = flat(announceLyapunov(planThatMayEndEarly(), 1));
    expectContainsAll(announced, {"takes at most 2010000 steps of the solver", "It ends sooner if the latest 5 estimates of every exponent, kept every 10 intervals, differ by less than 0.001."});
    const std::string plain = flat(announceLyapunov(planThatMayEndEarly(false), 1));
    EXPECT_FALSE(contains(plain, "at most")) << plain;
    EXPECT_FALSE(contains(plain, "ends sooner")) << plain;
}

/// The report of a run that ended early says how many intervals it took of the most that were allowed, and the time that they come to.
TEST(CfdLyapunovReportTest, TheReportSaysHowManyIntervalsAnEarlyEndTookOfTheMostAllowed) {
    EXPECT_TRUE(contains(flatReportOf(aRunThatSettled()), "Run: 40 of at most 100 intervals of 5000 steps of 0.002 = 400 time units")) << flatReportOf(aRunThatSettled());
    EXPECT_TRUE(contains(flatReportOf(aRunThatDidNotSettle()), "Run: 100 of at most 100 intervals of 5000 steps of 0.002 = 1000 time units")) << flatReportOf(aRunThatDidNotSettle());
}

/// A run that settled says so, after how many intervals, and by how much the latest estimates of the exponent that moved most differ; every exponent says by how much its own differ, and nothing is flagged.
TEST(CfdLyapunovReportTest, ARunThatSettledSaysSoAndFlagsNothing) {
    const std::string report = flatReportOf(aRunThatSettled());
    expectContainsAll(report, {"Settled after 40 intervals: the latest 5 estimates of every exponent, kept every 10 intervals, differ by less than 0.001, by 0.0003 at most.",
                               "lambda 1 = 0.25 (its latest estimates differ by 0.0001)", "lambda 2 = 0 (its latest estimates differ by 0.0002)",
                               "lambda 3 = -1.5 (its latest estimates differ by 0.0003)", "Kaplan-Yorke dimension = 2.1666"});
    EXPECT_FALSE(contains(report, "NOT SETTLED")) << report;
}

/// Each exponent that did not settle is flagged on its own line with by how much its latest estimates differ, and an exponent that did settle beside it is not.
TEST(CfdLyapunovReportTest, EachExponentThatDidNotSettleIsFlaggedOnItsOwnLine) {
    const std::string report = flatReportOf(aRunThatDidNotSettle());
    expectContainsAll(report, {"lambda 1 = 0.25 NOT SETTLED: its latest estimates differ by 0.004", "lambda 2 = 0 (its latest estimates differ by 0.0001)",
                               "lambda 3 = -1.5 NOT SETTLED: its latest estimates differ by 0.02"});
}

/// The dimension is flagged when any exponent did not settle, since it is found from them, and not when they all did.
TEST(CfdLyapunovReportTest, TheDimensionIsFlaggedWhenAnyExponentDidNotSettle) {
    EXPECT_TRUE(contains(flatReportOf(aRunThatDidNotSettle()), "Kaplan-Yorke dimension = 2.1666 NOT SETTLED: it is found from exponents that have not settled")) << flatReportOf(aRunThatDidNotSettle());
    EXPECT_FALSE(contains(flatReportOf(aRunThatSettled()), "found from exponents that have not settled")) << flatReportOf(aRunThatSettled());
}

/// A summary names the exponents that did not settle, in how many intervals, and by how much the worst of them still differs, and says not to rely on them or the dimension.
TEST(CfdLyapunovReportTest, ASummaryNamesTheExponentsThatDidNotSettleAndSaysNotToRelyOnThem) {
    EXPECT_TRUE(contains(flatReportOf(aRunThatDidNotSettle()),
                         "NOT SETTLED: lambda 1 and lambda 3 did not settle in the 100 intervals taken: the latest 5 estimates of every exponent, kept every 10 intervals, still differ by 0.001 or more, "
                         "by up to 0.02. Take more intervals before relying on them or on the dimension.")) << flatReportOf(aRunThatDidNotSettle());
}

/// The sentence that the report and the progress file share is what unsettledSentence() gives; it is empty when every exponent settled, and when the plan has no rule.
TEST(CfdLyapunovReportTest, TheSentenceOnTheExponentsThatDidNotSettleIsEmptyWhenNoneDidAndWhenThePlanHasNoRule) {
    EXPECT_EQ(unsettledSentence(aRunThatSettled(), planThatMayEndEarly()), "");
    EXPECT_EQ(unsettledSentence(aRunThatDidNotSettle(), planThatMayEndEarly(false)), "");
    EXPECT_NE(unsettledSentence(aRunThatDidNotSettle(), planThatMayEndEarly()), "");
}

/// A run that compared no estimates, which is the one of a plan without a rule, says nothing of settling and flags nothing, as before.
TEST(CfdLyapunovReportTest, ARunThatComparedNoEstimatesSaysNothingOfSettling) {
    const std::string report = reportOf(resultOf({0.25, 0.0, -1.5}, 2.1666));
    EXPECT_FALSE(contains(report, "NOT SETTLED")) << report;
    EXPECT_FALSE(contains(report, "Settled after")) << report;
    EXPECT_FALSE(contains(report, "its latest estimates")) << report;
    EXPECT_FALSE(contains(report, "at most")) << report;
}

/// In the table over runs a value that did not settle is marked with a star, in its row; the values that did settle are not.
TEST(CfdLyapunovReportTest, AValueThatDidNotSettleIsMarkedWithAStarInItsRow) {
    const std::string report = renderLyapunovRuns(threeRunsOfWhichTheSecondDidNotSettle(), configOfRunsOfAtMost100Intervals(3), "alex_case.json");
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "1"), (std::vector<std::string>{"1", "2.1666", "0.2", "0", "-1"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "2"), (std::vector<std::string>{"2", "2.1666*", "0.4*", "0", "-1"})) << report;
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "3"), (std::vector<std::string>{"3", "2.1666", "0.3", "0", "-1"})) << report;
}

/// The mean and the deviation of a column are marked when any run's value in that column did not settle, since they are made of it.
TEST(CfdLyapunovReportTest, TheMeanAndTheDeviationOfAColumnAreMarkedWhenAnyRunDidNotSettleItsValue) {
    const std::string report = renderLyapunovRuns(threeRunsOfWhichTheSecondDidNotSettle(), configOfRunsOfAtMost100Intervals(3), "alex_case.json");
    EXPECT_EQ(wordsOfTheLineThatBegins(report, "mean"), (std::vector<std::string>{"mean", "2.1666*", "0.3*", "0", "-1"})) << report;
    const std::vector<std::string> deviation = wordsOfTheLineThatBegins(report, "deviation");
    ASSERT_EQ(deviation.size(), 5u) << report;
    EXPECT_EQ(deviation[1], "0*") << "the dimension is the same in every run, so its deviation is 0, and it is made of a value that did not settle: " << report;
    EXPECT_EQ(deviation[2].back(), '*') << report;
    EXPECT_EQ(deviation[3], "0") << report;
    EXPECT_EQ(deviation[4], "0") << report;
}

/// The note under the table says what a star marks and which runs have a value that did not settle, and how many intervals each run took of the most that the file allows.
TEST(CfdLyapunovReportTest, TheNoteUnderTheTableSaysWhatAStarMarksWhichRunsHaveOneAndHowManyIntervalsEachTook) {
    const std::string report = flat(renderLyapunovRuns(threeRunsOfWhichTheSecondDidNotSettle(), configOfRunsOfAtMost100Intervals(3), "alex_case.json"));
    expectContainsAll(report, {"* marks a value that has not settled", "Runs with a value that has not settled: 2.", "Intervals taken, of at most 100, in the order of the runs: 40, 100, 70."});
}

/// A table whose runs all settled has no stars and no note on them, but still says how many intervals each run took.
TEST(CfdLyapunovReportTest, ATableOfRunsThatAllSettledHasNoStarsAndStillSaysTheIntervalsTaken) {
    const std::vector<LyapunovResult> results = {resultAfter(40, {0.2, 0.0, -1.0}, {1e-4, 1e-4, 1e-4}, {true, true, true}), resultAfter(60, {0.3, 0.0, -1.0}, {1e-4, 1e-4, 1e-4}, {true, true, true})};
    const std::string report = flat(renderLyapunovRuns(results, configOfRunsOfAtMost100Intervals(2), "alex_case.json"));
    EXPECT_FALSE(contains(report, "*")) << report;
    EXPECT_TRUE(contains(report, "Intervals taken, of at most 100, in the order of the runs: 40, 60.")) << report;
}

/// A table of runs that compared no estimates, as the tables of the plans without a rule do, has no stars and says nothing of the intervals taken.
TEST(CfdLyapunovReportTest, ATableOfRunsThatComparedNoEstimatesHasNoStarsAndNoNoteOnIntervals) {
    const std::string report = flat(reportOfRuns(threeRuns()));
    EXPECT_FALSE(contains(report, "*")) << report;
    EXPECT_FALSE(contains(report, "Intervals taken")) << report;
}
