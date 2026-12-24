#include "SeriesCommandLine.h"

#include <chrono>
#include <map>
#include <optional>
#include <sstream>

#include "../analysis/SeriesReport.h"
#include "commandLine/ArgumentNumbers.h"

namespace series {

namespace {

/// @brief The numbers of the command line, which are refused with a UsageError.
using Numbers = commandLine::ArgumentNumbers<UsageError>;

/// @return The whole numbers in a comma separated list.
std::vector<size_t> listFrom(const std::string& option, const std::string& text) {
    std::vector<size_t> numbers;
    std::stringstream parts(text);
    for (std::string part; std::getline(parts, part, ',');) numbers.push_back(Numbers::wholeNumberFrom(option, part, 1));
    return numbers;
}

/// @brief Reads the value after the option at `at`, and moves past it.
const std::string& valueAfter(const std::vector<std::string>& args, size_t& at) {
    if (at + 1 >= args.size()) throw UsageError(args[at] + " needs a value");
    return args[++at];
}

/// @brief What an option that takes a value does to the command line, given its name and its value.
using Handler = void (*)(CommandLine&, const std::string&, const std::string&);

/// @brief Sets the signals to analyse.
void setColumns(CommandLine& line, const std::string& option, const std::string& value) { line.columns = listFrom(option, value); }

/// @brief Sets the number of windows.
void setWindows(CommandLine& line, const std::string& option, const std::string& value) { line.windows = Numbers::wholeNumberFrom(option, value, 2); }

/// @brief Sets the largest dimension of the delay vectors.
void setMaxDim(CommandLine& line, const std::string& option, const std::string& value) { line.settings.maxEmbeddingDimension = Numbers::wholeNumberFrom(option, value, 3); }

/// @brief Sets the most samples used.
void setMaxPoints(CommandLine& line, const std::string& option, const std::string& value) { line.settings.maxPoints = Numbers::wholeNumberFrom(option, value, 1000); }

/// @brief Sets the delay in the time of the file.
void setDelay(CommandLine& line, const std::string& option, const std::string& value) { line.settings.delayTime = Numbers::numberFrom(option, value); }

/// @brief Sets the delay as a multiple of the decorrelation time.
void setDelayFactor(CommandLine& line, const std::string& option, const std::string& value) { line.settings.delayFactor = Numbers::numberFrom(option, value); }

/// @brief Sets the dimension of the vectors for the divergence rate.
void setLyapunovDimension(CommandLine& line, const std::string& option, const std::string& value) { line.settings.lyapunovDimension = Numbers::wholeNumberFrom(option, value, 1); }

/// @brief Sets the number of threads.
void setThreads(CommandLine& line, const std::string& option, const std::string& value) { line.settings.threads = Numbers::wholeNumberFrom(option, value, 1); }

/// @brief Sets how much a time step may differ from the usual one.
void setStepTolerance(CommandLine& line, const std::string& option, const std::string& value) { line.stepTolerance = Numbers::numberFrom(option, value); }

/// @brief Adds the options that choose what is analysed.
void addSelectionOptions(std::map<std::string, Handler>& options) {
    options["--columns"] = setColumns;
    options["--windows"] = setWindows;
    options["--lyap-dim"] = setLyapunovDimension;
    options["--threads"] = setThreads;
}

/// @brief Adds the options that set the sizes and times of the analysis.
void addSettingOptions(std::map<std::string, Handler>& options) {
    options["--max-dim"] = setMaxDim;
    options["--max-points"] = setMaxPoints;
    options["--delay"] = setDelay;
    options["--delay-factor"] = setDelayFactor;
    options["--step-tolerance"] = setStepTolerance;
}

/// @return The options that take a value, by name.
std::map<std::string, Handler> makeValueOptions() {
    std::map<std::string, Handler> made;
    addSelectionOptions(made);
    addSettingOptions(made);
    return made;
}

/// @return The options that take a value, by name.
const std::map<std::string, Handler>& valueOptions() {
    static const std::map<std::string, Handler> options = makeValueOptions();
    return options;
}

/// @return What the option that takes a value does.
/// @throws UsageError if there is no such option.
Handler handlerFor(const std::string& option) {
    const auto found = valueOptions().find(option);
    if (found == valueOptions().end()) throw UsageError("unknown option " + option);
    return found->second;
}

/// @return Whether the option is one of the pair that gives the times between which the divergence curve is fitted.
bool isFitOption(const std::string& option) { return option == "--fit-from" || option == "--fit-to"; }

/// @brief Throws if the option is one of the pair that is read apart from the others.
void rejectFitOption(const std::string& option) {
    if (isFitOption(option)) throw UsageError(option + " must be given together with the other of --fit-from and --fit-to");
}

/// @brief Applies one option to the command line.
void apply(CommandLine& line, const std::vector<std::string>& args, size_t& at) {
    const std::string& option = args[at];
    rejectFitOption(option);
    if (option == "--curve") line.showCurve = true;
    else handlerFor(option)(line, option, valueAfter(args, at));
}

/// @return The number after the last occurrence of the option, if it is there.
std::optional<double> numberAfterOption(const std::vector<std::string>& args, const std::string& name) {
    std::optional<double> found;
    for (size_t i = 0; i + 1 < args.size(); ++i) if (args[i] == name) found = Numbers::numberFrom(args[i], args[i + 1]);
    return found;
}

/// @brief Reads --fit-from and --fit-to, which come as a pair.
void readFitTimes(CommandLine& line, const std::vector<std::string>& args) {
    const std::optional<double> from = numberAfterOption(args, "--fit-from");
    const std::optional<double> to = numberAfterOption(args, "--fit-to");
    if (from.has_value() != to.has_value()) throw UsageError("--fit-from and --fit-to must be given together");
    if (from) line.settings.fitTimes = std::make_pair(*from, *to);
}

/// @return The arguments with --fit-from and --fit-to and their values taken out.
std::vector<std::string> withoutFitOptions(const std::vector<std::string>& args) {
    std::vector<std::string> kept;
    for (size_t i = 0; i < args.size(); ++i) if (isFitOption(args[i])) ++i; else kept.push_back(args[i]);
    return kept;
}

/// @brief Applies every option to the command line.
void applyAll(CommandLine& line, const std::vector<std::string>& options) {
    for (size_t at = 0; at < options.size(); ++at) apply(line, options, at);
}

/// @return The time the program has run for, as text.
std::string elapsedText(std::chrono::steady_clock::time_point since) {
    std::ostringstream out;
    out.precision(3);
    out << std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count() << " s";
    return out.str();
}

/// @return The numbers of all the signals of the series, counted from 1.
std::vector<size_t> allSignalNumbers(const RecordedSeries& series) {
    std::vector<size_t> numbers;
    for (size_t s = 1; s <= series.signalCount(); ++s) numbers.push_back(s);
    return numbers;
}

/// @brief Throws if the series has no signal with this number.
void requireSignal(size_t number, const RecordedSeries& series) {
    if (number > series.signalCount())
        throw std::runtime_error("the file has " + std::to_string(series.signalCount()) + " signals after the time, so there is no signal " + std::to_string(number));
}

/// @return The signal numbers to analyse, counted from 1: those asked for, or all of them.
std::vector<size_t> signalsToAnalyse(const CommandLine& line, const RecordedSeries& series) {
    const std::vector<size_t> numbers = line.columns.empty() ? allSignalNumbers(series) : line.columns;
    for (size_t n : numbers) requireSignal(n, series);
    return numbers;
}

/// @brief Writes the size of what was read.
void writeInputSize(std::ostream& out, const CommandLine& line, const RecordedSeries& all) {
    out << "File " << line.file << ", rows from t = " << line.startTime << " on: " << all.rows() << " rows, " << all.signalCount()
        << " signals after the time, step " << all.step() << ".\n";
}

/// @brief Writes that the clock of the file went back, if it did.
void writeRestarts(std::ostream& out, const RecordedSeries& all) {
    if (all.restarts().empty()) return;
    out << "The clock of the file goes back " << all.restarts().size() << (all.restarts().size() == 1 ? " time" : " times") << ", the first time from "
        << all.restarts().front().reached << " to " << all.restarts().front().returnedTo
        << ": the run was restarted, and the later rows replaced the earlier ones from the time it returned to.\n";
}

/// @brief Writes that only the longest even stretch of the rows is used, if the steps are not all even.
void writeUnevenSteps(std::ostream& out, const RecordedSeries& all, const RecordedSeries& used) {
    if (used.rows() >= all.rows()) return;
    out << "The time steps are not all even (the largest differs from the usual by " << all.largestStepDeviation() << " of it). The longest even stretch is used: "
        << used.rows() << " rows, t = " << used.times().front() << " to " << used.times().back() << ".\n";
}

/// @brief Writes what was read, and what had to be done to it.
void writeInput(std::ostream& out, const CommandLine& line, const RecordedSeries& all, const RecordedSeries& used) {
    writeInputSize(out, line, all);
    writeRestarts(out, all);
    writeUnevenSteps(out, all, used);
}

/// @return The result of analysing a window or a prefix of the record.
WindowResult analyseWindow(const RecordedSeries& part, size_t number, const CommandLine& line) {
    return {part.times().front(), part.times().back(), analyzeSignal(part, number - 1, line.settings)};
}

/// @brief Analyses window w of the record, and the first w + 1 windows together.
void addWindowPair(std::vector<WindowResult>& apart, std::vector<WindowResult>& growing, const RecordedSeries& used, size_t w, size_t length, size_t number, const CommandLine& line) {
    apart.push_back(analyseWindow(used.slice(w * length, (w + 1) * length), number, line));
    growing.push_back(analyseWindow(used.slice(0, (w + 1) * length), number, line));
}

/// @return The title of the table of consecutive windows.
std::string apartTitle(size_t number, size_t windows) {
    return "Signal " + std::to_string(number) + ": the record cut into " + std::to_string(windows) + " consecutive windows";
}

/// @return The title of the table of growing parts of the record.
std::string growingTitle(size_t number, size_t windows) {
    const std::string k = std::to_string(windows);
    return "Signal " + std::to_string(number) + ": the first 1/" + k + ", 2/" + k + ", ... of the record";
}

/// @brief Analyses the windows of one signal and writes the two tables.
void writeWindowChecks(std::ostream& out, const RecordedSeries& used, size_t number, const CommandLine& line) {
    std::vector<WindowResult> apart, growing;
    for (size_t w = 0; w < line.windows; ++w) addWindowPair(apart, growing, used, w, used.rows() / line.windows, number, line);
    writeWindowTable(out, apartTitle(number, line.windows), apart);
    writeWindowTable(out, growingTitle(number, line.windows), growing);
}

/// @brief Analyses one signal, and writes its report as soon as it is done.
void analyseAndWrite(std::vector<NamedAnalysis>& analyses, size_t number, const RecordedSeries& used, const CommandLine& line, std::ostream& out) {
    analyses.push_back({number, analyzeSignal(used, number - 1, line.settings)});
    writeSignalReport(out, analyses.back(), line.startTime, line.showCurve);
}

/// @return The analyses of the signals to analyse, each written to `out` as it is done.
std::vector<NamedAnalysis> analyseSignals(const CommandLine& line, const RecordedSeries& used, std::ostream& out) {
    std::vector<NamedAnalysis> analyses;
    for (size_t number : signalsToAnalyse(line, used)) analyseAndWrite(analyses, number, used, line, out);
    return analyses;
}

/// @brief Writes the window tables of every signal, if windows were asked for.
void writeAllWindowChecks(std::ostream& out, const RecordedSeries& used, const std::vector<NamedAnalysis>& analyses, const CommandLine& line) {
    if (line.windows < 2) return;
    for (const NamedAnalysis& n : analyses) writeWindowChecks(out, used, n.number, line);
}

/// @brief Analyses the signals and writes what was found.
void analyseAndReport(const CommandLine& line, const RecordedSeries& used, std::ostream& out) {
    const std::vector<NamedAnalysis> analyses = analyseSignals(line, used, out);
    writeSummary(out, analyses);
    writeAllWindowChecks(out, used, analyses, line);
}

/// @brief Writes what was read and what was found in it.
void reportAll(const CommandLine& line, const RecordedSeries& all, const RecordedSeries& used, std::ostream& out) {
    writeInput(out, line, all, used);
    analyseAndReport(line, used, out);
}

/// @return The first lines of the usage text: the command and what it does.
std::string usageIntro() {
    return "Usage: seriesAnalysis <file> <startTime> [options]\n"
           "\n"
           "Finds the dimension of the attractor and the largest Lyapunov exponent of each signal recorded in <file>. The first column of the file is the time,\n"
           "the columns after it are the signals; rows before <startTime> are ignored.\n";
}

/// @return The usage lines of the options that choose what is analysed.
std::string usageSelection() {
    return "\n"
           "Options:\n"
           "  --columns 1,2           analyse these signals (the columns after the time, counted from 1); default all\n"
           "  --windows K             also analyse K consecutive windows of the record, and its first 1/K, 2/K, ... parts, to see whether the answers depend on the length of the record\n";
}

/// @return The usage lines of the options that shape the delay vectors.
std::string usageEmbedding() {
    return "  --max-dim M             the largest dimension of the delay vectors (default 10)\n"
           "  --max-points N          the most samples of the thinned signal that are used (default 100000)\n"
           "  --delay T               the delay between the coordinates of a vector, in the time of the file (default: 1.5 times the time the autocorrelation takes to fall to 1/e)\n"
           "  --delay-factor F        the delay as a multiple of that time, instead of 1.5\n";
}

/// @return The usage lines of the options that shape the divergence rate and the run.
std::string usageRun() {
    return "  --lyap-dim M            the dimension of the vectors for the divergence rate (default: from the false neighbours and the correlation dimension)\n"
           "  --fit-from T --fit-to T fit the divergence curve between these times (default: chosen from its shape)\n"
           "  --curve                 list the divergence curves\n"
           "  --threads N             how many threads to use (default: all the cores)\n"
           "  --step-tolerance X      how much a time step may differ from the usual one, as a fraction of it (default 0.001)\n";
}

}  // namespace

std::string usageText() {
    return usageIntro() + usageSelection() + usageEmbedding() + usageRun();
}

CommandLine parseCommandLine(const std::vector<std::string>& arguments, size_t hardwareThreads) {
    if (arguments.size() < 2) throw UsageError("the file and the start time are needed");
    CommandLine line{arguments[0], Numbers::numberFrom("the start time", arguments[1]), {}, 0, false, 1e-3, AnalysisSettings::recommended(hardwareThreads)};
    readFitTimes(line, arguments);
    applyAll(line, withoutFitOptions(std::vector<std::string>(arguments.begin() + 2, arguments.end())));
    return line;
}

void runSeriesAnalysis(const CommandLine& line, std::ostream& out) {
    const std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now();
    const RecordedSeries all = RecordedSeries::fromFile(line.file, line.startTime);
    reportAll(line, all, all.longestEvenStretch(line.stepTolerance), out);
    out << "\nDone in " << elapsedText(began) << ".\n";
}

}  // namespace series
