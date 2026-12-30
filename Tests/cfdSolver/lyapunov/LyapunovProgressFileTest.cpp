/**
 * @file LyapunovProgressFileTest.cpp
 * @brief GoogleTest verification, without a GPU, of Lyapunov.dat (LyapunovProgressFile.h): what its lines say and how they line up, that the file is made when its first line is written and
 * flushed with every line, how long it can be, and what happens when it cannot be made or written.
 *
 * That a measurement tells the file as it goes is tested with the measurement, in CfdTimeSequenceTest.cu.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/CapturedStreams.h"
#include "common/FileText.h"
#include "common/TemporaryFolder.h"
#include "common/TextChecks.h"
#include "lyapunov/LyapunovProgressFile.h"

namespace {

using lyapunov_progress::ProgressFile;
using lyapunov_progress::Report;
using test_files::TemporaryFolder;
using test_text::contains;
using test_text::wordsOf;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN(); ///< What a column that holds nothing says.
constexpr double kTimeStep = 0.5;                                 ///< The time that a step takes in these tests.
constexpr size_t kEvery = 8;                                      ///< The intervals between the lines in these tests.

/// @return The plan of a short measurement: 3 exponents from 40 intervals of 20 steps, after a warm-up of 250 steps.
LyapunovPlan shortPlan() { return LyapunovPlan{3, 40, 20, 1e-6, 250, 0}; }

/// @return The plan of the measurement that the first experiment asks for: 3 exponents, 1000 intervals of 500 steps, after 6,500,000 steps.
LyapunovPlan experimentPlan() { return LyapunovPlan{3, 1000, 500, 1e-6, 6500000, 0}; }

/// @return What a measurement of `plan` finds if it takes every interval and its exponents are `exponents`, whose dimension is 2.5.
LyapunovResult resultOf(const LyapunovPlan& plan, const std::vector<double>& exponents) {
    return LyapunovResult{100, static_cast<double>(plan.numIntervals * plan.stepsPerInterval) * kTimeStep, exponents, 2.5, plan.numIntervals, {}, {}};
}

/// @return The progress file of the short measurement at `path`, with a line every kEvery intervals and `description` as the line that says which run it is.
ProgressFile fileAt(const std::filesystem::path& path, const std::string& description) { return ProgressFile(path, shortPlan(), kTimeStep, kEvery, description); }

/// @return The lines of the file at `path`, without their line ends.
std::vector<std::string> linesOf(const std::filesystem::path& path) {
    std::vector<std::string> lines;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    return lines;
}

/// @return The lines of the file at `path` that report something: those that do not begin with "#".
std::vector<std::string> reportLinesOf(const std::filesystem::path& path) {
    std::vector<std::string> reports;
    for (const std::string& line : linesOf(path))
        if (line.empty() || line[0] != '#') reports.push_back(line);
    return reports;
}

/// @return The lines of the file at `path` that begin with "#".
std::vector<std::string> topLinesOf(const std::filesystem::path& path) {
    std::vector<std::string> top;
    for (const std::string& line : linesOf(path))
        if (!line.empty() && line[0] == '#') top.push_back(line);
    return top;
}

/// @return The position after the last character of each word of `line`.
std::vector<size_t> endsOfTheWordsOf(const std::string& line) {
    std::vector<size_t> ends;
    for (size_t at = 0; at < line.size(); ++at)
        if (line[at] != ' ' && (at + 1 == line.size() || line[at + 1] == ' ')) ends.push_back(at + 1);
    return ends;
}

/// @return The words of `words` from the one at `first` on.
std::vector<std::string> wordsFrom(const std::vector<std::string>& words, size_t first) { return std::vector<std::string>(words.begin() + first, words.end()); }

/// @return The report of a measuring line of the short measurement, with the numbers of the exponents that the tests use.
Report measuringReport() { return Report{lyapunov_progress::kMeasuring, 180, 90.0, 4, 12.5, {0.9, 0.0, -14.5}, 2.06}; }

/// @return The report of a line of the warm-up of the short measurement.
Report warmUpReport() { return Report{lyapunov_progress::kWarmUp, 160, 80.0, 0, 3.0, {}, kNaN}; }

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// The lines
// ------------------------------------------------------------------------------------------------------------------

/// A line of the warm-up has the stage, the steps, the flow time and the seconds, no intervals, and "nan" for each exponent and for the dimension.
TEST(LyapunovProgressFileTest, ALineOfTheWarmUpHasNoIntervalsAndNanWhereNothingIsMeasured) {
    const std::vector<std::string> words = wordsOf(lyapunov_progress::lineOf(warmUpReport(), 3));
    EXPECT_EQ(words, (std::vector<std::string>{"warm_up", "160", "80.0000", "0", "3.0", "nan", "nan", "nan", "nan"}));
}

/// A line of the measurement has the exponents that the intervals so far give, and their dimension.
TEST(LyapunovProgressFileTest, ALineOfTheMeasurementHasTheExponentsAndTheDimension) {
    const std::vector<std::string> words = wordsOf(lyapunov_progress::lineOf(measuringReport(), 3));
    EXPECT_EQ(words, (std::vector<std::string>{"measuring", "180", "90.0000", "4", "12.5", "0.9", "0", "-14.5", "2.06000"}));
}

/// A line that has fewer exponents than the measurement asks for, which a report that lacks some would be, says "nan" for the rest.
TEST(LyapunovProgressFileTest, AnExponentThatAReportLacksIsNan) {
    Report report = measuringReport();
    report.exponents = {0.9};
    const std::vector<std::string> words = wordsOf(lyapunov_progress::lineOf(report, 3));
    EXPECT_EQ(wordsFrom(words, 5).front(), "0.9");
    EXPECT_EQ(wordsFrom(words, 6).front(), "nan");
    EXPECT_EQ(wordsFrom(words, 7).front(), "nan");
}

/// The line of the column names names each column that a line has: the stage, the steps, the flow time, the intervals, the seconds, an exponent for each of those asked for, and the dimension.
TEST(LyapunovProgressFileTest, TheColumnNamesNameEveryColumn) {
    EXPECT_EQ(wordsOf(lyapunov_progress::columnNames(3)),
              (std::vector<std::string>{"#", "stage", "steps", "flow_time", "intervals", "seconds", "lambda_1", "lambda_2", "lambda_3", "dimension"}));
    EXPECT_EQ(wordsOf(lyapunov_progress::columnNames(1)).size(), 8u);
}

/// A line has one word for each column that the names have, and every column ends where the end of its name is, so that the file reads as a table.
TEST(LyapunovProgressFileTest, TheColumnsOfALineEndWhereTheirNamesEnd) {
    const std::vector<size_t> names = endsOfTheWordsOf(lyapunov_progress::columnNames(3));
    for (const Report& report : {warmUpReport(), measuringReport()}) {
        const std::vector<size_t> line = endsOfTheWordsOf(lyapunov_progress::lineOf(report, 3));
        ASSERT_EQ(line.size() + 1, names.size()) << "the name of the stage has two words, the # and the name";
        for (size_t column = 1; column < line.size(); ++column) EXPECT_EQ(line[column], names[column + 1]) << "column " << column;
    }
}

/// A number that is wider than its column keeps all its digits, so that no line says something that the measurement did not find.
TEST(LyapunovProgressFileTest, ANumberWiderThanItsColumnKeepsItsDigits) {
    Report report = measuringReport();
    report.steps = 12345678901ull;
    report.intervalsDone = 98765432101ull;
    report.exponents = {-123456789.5, 0.0, 0.0};
    const std::vector<std::string> words = wordsOf(lyapunov_progress::lineOf(report, 3));
    EXPECT_EQ(words[1], "12345678901");
    EXPECT_EQ(words[3], "98765432101");
    EXPECT_EQ(words[5], "-1.23457e+08") << "an exponent has six significant digits";
}

// ------------------------------------------------------------------------------------------------------------------
// The file
// ------------------------------------------------------------------------------------------------------------------

/// The file is not made until the first line is written, so that a measurement that fails before it takes a step leaves nothing behind.
TEST(LyapunovProgressFileTest, TheFileIsMadeWhenItsFirstLineIsWrittenAndNotBefore) {
    const TemporaryFolder folder("lyapunov_progress_made_");
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "");
    EXPECT_FALSE(std::filesystem::exists(folder.inside("Lyapunov.dat")));
    file.warmedUp(160);
    EXPECT_TRUE(std::filesystem::exists(folder.inside("Lyapunov.dat")));
}

/// A file that was there before is replaced by the new one, not added to.
TEST(LyapunovProgressFileTest, AFileThatWasThereIsReplaced) {
    const TemporaryFolder folder("lyapunov_progress_replaced_");
    std::ofstream(folder.inside("Lyapunov.dat")) << "the progress of an earlier measurement\n";
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "");
    file.warmedUp(160);
    EXPECT_FALSE(contains(test_files::textOf(folder.inside("Lyapunov.dat")), "earlier measurement"));
}

/// Every line is in the file as soon as it is written, so that another program that reads the file at any moment finds what has been told so far.
TEST(LyapunovProgressFileTest, EveryLineIsInTheFileAsSoonAsItIsWritten) {
    const TemporaryFolder folder("lyapunov_progress_flushed_");
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "");
    file.warmedUp(160);
    EXPECT_EQ(reportLinesOf(folder.inside("Lyapunov.dat")).size(), 1u);
    file.warmedUp(250);
    EXPECT_EQ(reportLinesOf(folder.inside("Lyapunov.dat")).size(), 2u);
    file.measured(8, {0.9, 0.0, -14.5}, 2.06);
    EXPECT_EQ(reportLinesOf(folder.inside("Lyapunov.dat")).size(), 3u);
}

/// The lines at the top begin with "#": what the measurement is, how often the lines come, what the stages and the columns are, and then the names of the columns.
TEST(LyapunovProgressFileTest, TheLinesAtTheTopAreCommentsThatSayWhatTheMeasurementIsAndWhatTheColumnsAre) {
    const TemporaryFolder folder("lyapunov_progress_top_");
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "");
    file.warmedUp(160);
    const std::vector<std::string> top = topLinesOf(folder.inside("Lyapunov.dat"));
    const std::string all = test_text::flat(test_files::textOf(folder.inside("Lyapunov.dat")));
    EXPECT_TRUE(contains(all, "3 exponents from 40 intervals of 20 steps of 0.5 time units (400 time units), perturbations of length 1e-06, after 250 warm-up steps (125 time units).")) << all;
    EXPECT_TRUE(contains(all, "A line every 8 intervals (160 steps) of the measurement, and the warm-up writes one after as many steps.")) << all;
    EXPECT_EQ(top.back(), lyapunov_progress::columnNames(3)) << "the names of the columns are the last of the lines at the top";
    EXPECT_EQ(linesOf(folder.inside("Lyapunov.dat"))[top.size()].substr(0, 7), "warm_up") << "and the first report follows them";
}

/// A measurement that takes some of its warm-up in single precision says so at the top of the file, after the warm-up; one that takes none says nothing of single precision.
TEST(LyapunovProgressFileTest, TheTopOfTheFileSaysHowManyOfTheWarmUpStepsAreTakenInSinglePrecision) {
    const TemporaryFolder folder("lyapunov_progress_single_");
    ProgressFile twoStages(folder.inside("two_stages.dat"), LyapunovPlan{3, 40, 20, 1e-6, 250, 100}, kTimeStep, kEvery, "");
    twoStages.warmedUp(100);
    ProgressFile oneStage = fileAt(folder.inside("one_stage.dat"), "");
    oneStage.warmedUp(160);
    const std::string two = test_text::flat(test_files::textOf(folder.inside("two_stages.dat")));
    EXPECT_TRUE(contains(two, "after 250 warm-up steps (125 time units), the first 100 of them in single precision.")) << two;
    EXPECT_FALSE(contains(test_text::flat(test_files::textOf(folder.inside("one_stage.dat"))), "single precision"));
}

/// The line that says which run it is, as several_runs::headerOf says it, comes next after the first line of the file; with none given there is no such line.
TEST(LyapunovProgressFileTest, TheLineThatSaysWhichRunItIsComesSecond) {
    const TemporaryFolder folder("lyapunov_progress_described_");
    ProgressFile described = fileAt(folder.inside("described.dat"), "Run 3 of 8, from random fields.");
    described.warmedUp(160);
    ProgressFile plain = fileAt(folder.inside("plain.dat"), "");
    plain.warmedUp(160);
    EXPECT_EQ(linesOf(folder.inside("described.dat"))[1], "# Run 3 of 8, from random fields.");
    EXPECT_EQ(topLinesOf(folder.inside("plain.dat")).size() + 1, topLinesOf(folder.inside("described.dat")).size());
}

// ------------------------------------------------------------------------------------------------------------------
// What the lines say of the measurement
// ------------------------------------------------------------------------------------------------------------------

/// A line of the warm-up has the steps that were taken, and the flow time that they come to.
TEST(LyapunovProgressFileTest, ALineOfTheWarmUpHasTheStepsTakenAndTheTimeTheyComeTo) {
    const TemporaryFolder folder("lyapunov_progress_warmup_");
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "");
    file.warmedUp(160);
    const std::vector<std::string> words = wordsOf(reportLinesOf(folder.inside("Lyapunov.dat")).front());
    EXPECT_EQ(wordsFrom(words, 0).size(), 9u);
    EXPECT_EQ(words[0], "warm_up");
    EXPECT_EQ(words[1], "160");
    EXPECT_EQ(words[2], "80.0000");
    EXPECT_EQ(words[3], "0");
    EXPECT_EQ(words[5], "nan");
}

/// A line of the measurement has the steps of the warm-up and of the intervals done, the time that they come to, and the intervals done.
TEST(LyapunovProgressFileTest, ALineOfTheMeasurementCountsTheWarmUpAndTheIntervalsDone) {
    const TemporaryFolder folder("lyapunov_progress_measuring_");
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "");
    file.measured(4, {0.9, 0.0, -14.5}, 2.06);
    const std::vector<std::string> words = wordsOf(reportLinesOf(folder.inside("Lyapunov.dat")).front());
    EXPECT_EQ(words[0], "measuring");
    EXPECT_EQ(words[1], "330") << "250 steps of the warm-up and 4 intervals of 20 steps";
    EXPECT_EQ(words[2], "165.0000");
    EXPECT_EQ(words[3], "4");
    EXPECT_EQ(words[5], "0.9");
    EXPECT_EQ(words[8], "2.06000");
}

/// The last line says "done", holds the steps of the whole measurement and the exponents and the dimension that it found, which are what the program prints.
TEST(LyapunovProgressFileTest, TheLastLineHoldsWhatTheWholeMeasurementFound) {
    const TemporaryFolder folder("lyapunov_progress_done_");
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "");
    file.finished(resultOf(shortPlan(), {0.91, 0.001, -14.25}));
    const std::vector<std::string> words = wordsOf(reportLinesOf(folder.inside("Lyapunov.dat")).front());
    EXPECT_EQ(words, (std::vector<std::string>{"done", "1050", "525.0000", "40", words[4], "0.91", "0.001", "-14.25", "2.50000"})) << "250 steps of warm-up and 40 intervals of 20 steps";
}

/// What a listener is told is written as the lines of the warm-up and of the measurement, and it asks to be told at the intervals that the file was made for.
TEST(LyapunovProgressFileTest, TheListenerWritesWhatTheMeasurementTells) {
    const TemporaryFolder folder("lyapunov_progress_listener_");
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "");
    const LyapunovProgress listener = file.listener();
    EXPECT_EQ(listener.everyIntervals, kEvery);
    listener.warmedUp(160);
    listener.measured(8, {0.9, 0.0, -14.5}, 2.06);
    const std::vector<std::string> reports = reportLinesOf(folder.inside("Lyapunov.dat"));
    ASSERT_EQ(reports.size(), 2u);
    EXPECT_EQ(wordsOf(reports[0]).front(), "warm_up");
    EXPECT_EQ(wordsOf(reports[1]).front(), "measuring");
}

// ------------------------------------------------------------------------------------------------------------------
// How long the file is
// ------------------------------------------------------------------------------------------------------------------

/// A file has a line after each stretch of the warm-up (the last stretch shorter if the warm-up is no multiple of it), one after every so many intervals, and the last line.
TEST(LyapunovProgressFileTest, TheFileHasALineAfterEachStretchOfTheWarmUpAndEachSoManyIntervalsAndTheLast) {
    EXPECT_EQ(lyapunov_progress::linesOfTheFile(shortPlan(), kEvery), 2u + 5u + 1u) << "stretches of 160 steps cover 250 steps in two, and 40 intervals give 5 lines";
    EXPECT_EQ(lyapunov_progress::linesOfTheFile(experimentPlan(), 10), 1300u + 100u + 1u);
    EXPECT_EQ(lyapunov_progress::linesOfTheFile(LyapunovPlan{3, 10, 20, 1e-6, 0, 0}, 4), 0u + 2u + 1u) << "no warm-up has no lines, and 10 intervals give a line at 4 and at 8";
}

/// The warm-up in single precision and the rest of it each end a stretch of their own, so that a boundary that falls inside a stretch of the whole warm-up adds a line.
TEST(LyapunovProgressFileTest, TheWarmUpInSinglePrecisionAndTheRestOfItEachEndAStretch) {
    EXPECT_EQ(lyapunov_progress::linesOfTheFile(LyapunovPlan{3, 40, 20, 1e-6, 320, 0}, kEvery), 2u + 5u + 1u) << "stretches of 160 steps cover 320 steps in two";
    EXPECT_EQ(lyapunov_progress::linesOfTheFile(LyapunovPlan{3, 40, 20, 1e-6, 320, 100}, kEvery), 1u + 2u + 5u + 1u) << "100 steps in single precision are one stretch, the other 220 are two";
    EXPECT_EQ(lyapunov_progress::linesOfTheFile(LyapunovPlan{3, 1000, 500, 1e-6, 6500000, 4000000}, 10), 800u + 500u + 100u + 1u) << "both stages are whole stretches of 5000 steps";
    EXPECT_EQ(lyapunov_progress::linesOfTheFile(LyapunovPlan{3, 1000, 500, 1e-6, 6500000, 4002500}, 10), 801u + 500u + 100u + 1u) << "the boundary falls inside a stretch";
    EXPECT_EQ(lyapunov_progress::linesOfTheFile(LyapunovPlan{3, 40, 20, 1e-6, 320, 320}, kEvery), 2u + 0u + 5u + 1u) << "all of the warm-up in single precision leaves no stretch for the rest";
}

/// A whole measurement that takes some of its warm-up in single precision writes the line after each stretch of both stages, counting the steps of the second from the end of the first.
TEST(LyapunovProgressFileTest, AWholeMeasurementInTwoStagesWritesNoMoreLinesOrBytesThanTheFileIsSaidToTake) {
    const TemporaryFolder folder("lyapunov_progress_two_stages_");
    const LyapunovPlan plan{3, 40, 20, 1e-6, 320, 100};
    ProgressFile file(folder.inside("Lyapunov.dat"), plan, kTimeStep, kEvery, "");
    for (const size_t steps : {100u, 260u, 320u}) file.warmedUp(steps);
    for (size_t intervals = kEvery; intervals <= 40; intervals += kEvery) file.measured(intervals, {-123456.789, -0.000123456, 98765.4321}, 2.99999);
    file.finished(resultOf(plan, {-123456.789, -0.000123456, 98765.4321}));
    EXPECT_EQ(reportLinesOf(folder.inside("Lyapunov.dat")).size(), lyapunov_progress::linesOfTheFile(plan, kEvery));
    EXPECT_LE(std::filesystem::file_size(folder.inside("Lyapunov.dat")), lyapunov_progress::largestFileBytes(plan, kEvery));
}

/// The file is never longer than it is said to be: the lines of a whole measurement, with exponents of the widest kind, take less than the most that is allowed for them.
TEST(LyapunovProgressFileTest, AWholeMeasurementWritesNoMoreLinesOrBytesThanTheFileIsSaidToTake) {
    const TemporaryFolder folder("lyapunov_progress_whole_");
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "Run 12345 of 99999, from random fields with a long description of how they were drawn.");
    file.warmedUp(160);
    file.warmedUp(250);
    for (size_t intervals = kEvery; intervals <= 40; intervals += kEvery) file.measured(intervals, {-123456.789, -0.000123456, 98765.4321}, 2.99999);
    file.finished(resultOf(shortPlan(), {-123456.789, -0.000123456, 98765.4321}));
    EXPECT_EQ(reportLinesOf(folder.inside("Lyapunov.dat")).size(), lyapunov_progress::linesOfTheFile(shortPlan(), kEvery));
    EXPECT_LE(std::filesystem::file_size(folder.inside("Lyapunov.dat")), lyapunov_progress::largestFileBytes(shortPlan(), kEvery));
}

/// The most that the file takes for the first experiment is far smaller than a megabyte, so that the estimate of the disk for it says almost nothing.
TEST(LyapunovProgressFileTest, TheLargestFileOfTheFirstExperimentIsSmall) {
    const uint64_t bytes = lyapunov_progress::largestFileBytes(experimentPlan(), 10);
    EXPECT_GT(bytes, 1401u * 100u) << "a line is longer than a hundred characters at the most, and the file is not allowed to be shorter than its lines";
    EXPECT_LT(bytes, 1u << 20);
}

/// A line at least every interval is what a file is made for, and a measurement of intervals without steps has nothing to say between the lines.
TEST(LyapunovProgressFileTest, ALineEveryZeroIntervalsOrOfIntervalsWithoutStepsIsRefused) {
    EXPECT_THROW(lyapunov_progress::linesOfTheFile(shortPlan(), 0), std::invalid_argument);
    EXPECT_THROW(lyapunov_progress::largestFileBytes(shortPlan(), 0), std::invalid_argument);
    EXPECT_THROW(lyapunov_progress::linesOfTheFile(LyapunovPlan{3, 40, 0, 1e-6, 250, 0}, kEvery), std::invalid_argument);
    EXPECT_THROW(ProgressFile("Lyapunov.dat", shortPlan(), kTimeStep, 0, ""), std::invalid_argument);
}

// ------------------------------------------------------------------------------------------------------------------
// A file that cannot be made or written
// ------------------------------------------------------------------------------------------------------------------

/// A file that cannot be made is an error when its first line is written, which names the file; the measurement then stops rather than goes on without telling anyone.
TEST(LyapunovProgressFileTest, AFileThatCannotBeMadeIsAnErrorThatNamesIt) {
    const TemporaryFolder folder("lyapunov_progress_missing_");
    const std::filesystem::path path = folder.inside("missing_folder") / "Lyapunov.dat";
    ProgressFile file = fileAt(path, "");
    try {
        file.warmedUp(160);
        FAIL() << "no error was thrown";
    } catch (const std::runtime_error& error) {
        EXPECT_TRUE(contains(error.what(), "cannot make " + path.string())) << error.what();
    }
}

/// A line that cannot be written, which a full disk does, is said once on the standard error, and the measurement goes on without writing any more.
TEST(LyapunovProgressFileTest, ALineThatCannotBeWrittenIsSaidOnceAndNothingIsThrown) {
    if (!std::filesystem::exists("/dev/full")) GTEST_SKIP() << "this computer has no /dev/full, which is what a full disk is made of here";
    ProgressFile file = fileAt("/dev/full", "");
    test_streams::CapturedStderr captured;
    EXPECT_NO_THROW(file.warmedUp(160));
    EXPECT_NO_THROW(file.measured(8, {0.9, 0.0, -14.5}, 2.06));
    EXPECT_NO_THROW(file.finished(resultOf(shortPlan(), {0.9, 0.0, -14.5})));
    const std::string said = captured.finish();
    EXPECT_TRUE(contains(said, "Lyapunov progress: /dev/full can no longer be written, so it stops here.")) << said;
    EXPECT_EQ(test_text::occurrences(said, "can no longer be written"), 1) << said;
}

// ------------------------------------------------------------------------------------------------------------------
// A measurement that ends when its estimates settle
// ------------------------------------------------------------------------------------------------------------------

namespace {

constexpr size_t kIntervalsTaken = 24; ///< The intervals that a measurement that ends early takes in these tests, a multiple of kEvery.

/// @return The plan of a short measurement that ends when the latest 3 estimates, kept every 4 intervals, differ by less than 0.001.
LyapunovPlan settlingPlan() {
    LyapunovPlan plan = shortPlan();
    plan.settling = SettlingRule{4, 3, 1e-3};
    return plan;
}

/// @return What a measurement of settlingPlan() finds when it ends after kIntervalsTaken intervals, with the exponents `exponents`, whose latest estimates differ by `spread`, of which `settled` say which settled.
LyapunovResult endedEarly(const std::vector<double>& exponents, const std::vector<double>& spread, const std::vector<bool>& settled) {
    return LyapunovResult{100, static_cast<double>(kIntervalsTaken * 20) * kTimeStep, exponents, 2.5, kIntervalsTaken, spread, settled};
}

/// @return The progress file of settlingPlan() at `path`, with a line every kEvery intervals.
ProgressFile settlingFileAt(const std::filesystem::path& path) { return ProgressFile(path, settlingPlan(), kTimeStep, kEvery, ""); }

}  // namespace

/// A measurement that may end early says at the top of the file that it takes at most so many intervals and when it ends sooner; one that takes every interval says neither.
TEST(LyapunovProgressFileTest, TheTopOfTheFileSaysAtMostAndWhenTheMeasurementEndsSooner) {
    const TemporaryFolder folder("lyapunov_progress_settling_top_");
    ProgressFile settling = settlingFileAt(folder.inside("settling.dat"));
    settling.warmedUp(160);
    ProgressFile every = fileAt(folder.inside("every.dat"), "");
    every.warmedUp(160);
    const std::string text = test_text::flat(test_files::textOf(folder.inside("settling.dat")));
    EXPECT_TRUE(contains(text, "3 exponents from at most 40 intervals of 20 steps of 0.5 time units (at most 400 time units), perturbations of length 1e-06, after 250 warm-up steps (125 time units).")) << text;
    EXPECT_TRUE(contains(text, "It ends sooner if the latest 3 estimates of every exponent, kept every 4 intervals, differ by less than 0.001.")) << text;
    const std::string plain = test_text::flat(test_files::textOf(folder.inside("every.dat")));
    EXPECT_FALSE(contains(plain, "at most 40")) << plain;
    EXPECT_FALSE(contains(plain, "ends sooner")) << plain;
}

/// The top of the file says what a line that begins NOT SETTLED is.
TEST(LyapunovProgressFileTest, TheTopOfTheFileSaysWhatANotSettledLineIs) {
    const TemporaryFolder folder("lyapunov_progress_settling_legend_");
    ProgressFile file = settlingFileAt(folder.inside("Lyapunov.dat"));
    file.warmedUp(160);
    const std::string text = test_text::flat(test_files::textOf(folder.inside("Lyapunov.dat")));
    EXPECT_TRUE(contains(text, "A line that begins NOT SETTLED after the done line names the exponents whose latest")) << text;
}

/// The last line of a measurement that ended early holds the steps and the intervals that it took, not those that it was allowed.
TEST(LyapunovProgressFileTest, TheDoneLineOfAMeasurementThatEndedEarlyHoldsTheIntervalsItTook) {
    const TemporaryFolder folder("lyapunov_progress_early_done_");
    ProgressFile file = settlingFileAt(folder.inside("Lyapunov.dat"));
    file.finished(endedEarly({0.91, 0.001, -14.25}, {1e-4, 2e-4, 3e-4}, {true, true, true}));
    const std::vector<std::string> words = wordsOf(reportLinesOf(folder.inside("Lyapunov.dat")).front());
    EXPECT_EQ(words, (std::vector<std::string>{"done", "730", "365.0000", "24", words[4], "0.91", "0.001", "-14.25", "2.50000"})) << "250 steps of warm-up and 24 intervals of 20 steps";
}

/// A measurement whose exponents all settled has nothing after its done line.
TEST(LyapunovProgressFileTest, NothingFollowsTheDoneLineOfAMeasurementWhoseExponentsAllSettled) {
    const TemporaryFolder folder("lyapunov_progress_all_settled_");
    ProgressFile file = settlingFileAt(folder.inside("Lyapunov.dat"));
    file.finished(endedEarly({0.91, 0.001, -14.25}, {1e-4, 2e-4, 3e-4}, {true, true, true}));
    EXPECT_EQ(wordsOf(linesOf(folder.inside("Lyapunov.dat")).back()).front(), "done");
}

/// A measurement without a rule has no verdicts, so nothing follows its done line, whatever its exponents are.
TEST(LyapunovProgressFileTest, NothingFollowsTheDoneLineOfAMeasurementThatComparedNoEstimates) {
    const TemporaryFolder folder("lyapunov_progress_no_verdicts_");
    ProgressFile file = fileAt(folder.inside("Lyapunov.dat"), "");
    file.finished(resultOf(shortPlan(), {0.91, 0.001, -14.25}));
    EXPECT_EQ(wordsOf(linesOf(folder.inside("Lyapunov.dat")).back()).front(), "done");
}

/// The exponents that did not settle are named in a comment line after the done line, with how many intervals were taken, by how much the latest estimates still differ, and what not to rely on.
TEST(LyapunovProgressFileTest, TheExponentsThatDidNotSettleAreNamedAfterTheDoneLine) {
    const TemporaryFolder folder("lyapunov_progress_not_settled_");
    ProgressFile file = settlingFileAt(folder.inside("Lyapunov.dat"));
    file.finished(endedEarly({0.91, 0.001, -14.25}, {1e-4, 0.0123, 3e-4}, {true, false, true}));
    const std::vector<std::string> lines = linesOf(folder.inside("Lyapunov.dat"));
    EXPECT_EQ(wordsOf(lines[lines.size() - 2]).front(), "done");
    EXPECT_EQ(lines.back(), "# NOT SETTLED: lambda 2 did not settle in the 24 intervals taken: the latest 3 estimates of every exponent, kept every 4 intervals, still differ by 0.001 or more, "
                            "by up to 0.0123. Take more intervals before relying on them or on the dimension.");
}

/// Several exponents that did not settle are named as a sentence names them, the largest of their spreads is the one given, and the ones that settled are left out.
TEST(LyapunovProgressFileTest, SeveralExponentsThatDidNotSettleAreAllNamed) {
    const TemporaryFolder folder("lyapunov_progress_several_not_settled_");
    ProgressFile file = settlingFileAt(folder.inside("Lyapunov.dat"));
    file.finished(endedEarly({0.91, 0.001, -14.25}, {0.004, 1e-4, 0.02}, {false, true, false}));
    const std::string last = linesOf(folder.inside("Lyapunov.dat")).back();
    EXPECT_TRUE(contains(last, "# NOT SETTLED: lambda 1 and lambda 3 did not settle in the 24 intervals taken")) << last;
    EXPECT_TRUE(contains(last, "by up to 0.02.")) << last;
    EXPECT_FALSE(contains(last, "lambda 2")) << last;
}

/// A measurement that ended early with exponents that did not settle writes no more lines and no more bytes than the file is said to take, with the line after the done line included.
TEST(LyapunovProgressFileTest, AMeasurementThatEndedEarlyWritesNoMoreThanTheFileIsSaidToTake) {
    const TemporaryFolder folder("lyapunov_progress_early_bound_");
    ProgressFile file = settlingFileAt(folder.inside("Lyapunov.dat"));
    for (const size_t steps : {160u, 250u}) file.warmedUp(steps);
    for (size_t intervals = kEvery; intervals <= kIntervalsTaken; intervals += kEvery) file.measured(intervals, {-123456.789, -0.000123456, 98765.4321}, 2.99999);
    file.finished(endedEarly({-123456.789, -0.000123456, 98765.4321}, {123456.789, 0.000123456, 98765.4321}, {false, false, false}));
    EXPECT_LE(reportLinesOf(folder.inside("Lyapunov.dat")).size(), lyapunov_progress::linesOfTheFile(settlingPlan(), kEvery));
    EXPECT_LE(std::filesystem::file_size(folder.inside("Lyapunov.dat")), lyapunov_progress::largestFileBytes(settlingPlan(), kEvery));
}
