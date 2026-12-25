/**
 * @file StartingFields.cpp
 * @ingroup cfd_solver
 * @brief Implementation of StartingFields.h.
 */

#include "StartingFields.h"

#include <limits>
#include <optional>
#include <stdexcept>

#include "../config/PlainText.h"
#include "../runs/RunWords.h"
#include "RandomField.h"

namespace starting_fields {

using initial_fields_file::Field;
using initial_fields_file::FieldName;

namespace {

/// @return What the configuration starts each field from, in the order of the enum Field.
std::vector<const StartingValue*> valuesInFieldOrder(const SimulationConfig& config) {
    return {&config.initialTemperature, &config.initialVelocity.x, &config.initialVelocity.y, &config.initialVelocity.z, &config.initialPressure};
}

/// @return The sentence for a start, which `what` says is a file or random, that a run which resumes cannot use.
std::string restartConflict(Field field, const std::string& what) {
    return settingOf(field) + " " + what + ", and restart.resume_from_this_restart_file is set, but a run that resumes takes every field from its restart file, so nothing "
           "is left for it to set. Give the field a number, or set the restart file to null.";
}

/// @return The sentence on how to write a random start, if the name of a file has a bracket, which a random start that is spelt wrong has; empty if it has none.
std::string hintOnRandomStarts(const std::string& fileName) {
    if (fileName.find('(') == std::string::npos) return "";
    return " If " + fileName + " was meant as a random start, write it as uniform(low, high) or gaussian(mean, standard_deviation).";
}

/// @brief Checks the file that the starting value of the field names, which must hold the field in the precision `Real`.
template<typename Real>
void checkFileOf(Field field, const SimulationConfig& config, const StaggeredGrid& grid) {
    initial_fields_file::checkField<Real>(valueOf(config, field).fileName(), field, grid);
}

/// @return The problem with the file that the starting value of the field names, if there is one.
std::optional<std::string> problemWithTheFileOf(Field field, const SimulationConfig& config, const StaggeredGrid& grid) {
    try {
        if (config.precision == Precision::Single) checkFileOf<float>(field, config, grid);
        else checkFileOf<double>(field, config, grid);
        return std::nullopt;
    } catch (const std::exception& error) {
        return settingOf(field) + ": " + error.what() + hintOnRandomStarts(valueOf(config, field).fileName());
    }
}

/// @brief Adds what is wrong with the file of the field, which a starting value names, to `problems`.
void addProblemsWithTheFileOf(Field field, const SimulationConfig& config, const StaggeredGrid& grid, std::vector<std::string>& problems) {
    if (config.restartFile) problems.push_back(restartConflict(field, "names a file"));
    if (const std::optional<std::string> problem = problemWithTheFileOf(field, config, grid)) problems.push_back(*problem);
}

/// @return The largest number that the precision of the run holds.
double largestNumberOfThePrecision(const SimulationConfig& config) {
    return config.precision == Precision::Single ? (double)std::numeric_limits<float>::max() : std::numeric_limits<double>::max();
}

/// @return The problem with the values that the random start of the field can give, if they can be too large for the precision of the run.
std::optional<std::string> problemWithTheRangeOf(Field field, const SimulationConfig& config) {
    const RandomStart& start = valueOf(config, field).randomStart();
    const double largest = random_field::largestMagnitudeThatCanBeDrawn(start);
    if (largest <= largestNumberOfThePrecision(config)) return std::nullopt;
    return settingOf(field) + ": " + start.text() + " can give values as large as " + plain_text::numberText(largest) + ", which is too large for " +
           (config.precision == Precision::Single ? "single" : "double") + " precision (numerics.floating_point_precision).";
}

/// @brief Adds what is wrong with the random start of the field to `problems`.
void addProblemsWithTheRandomStartOf(Field field, const SimulationConfig& config, std::vector<std::string>& problems) {
    if (config.restartFile) problems.push_back(restartConflict(field, "draws random values"));
    if (const std::optional<std::string> problem = problemWithTheRangeOf(field, config)) problems.push_back(*problem);
}

/// @brief Adds what is wrong with the start of the field, whichever way its starting value gives it, to `problems`.
void addProblemsWithTheStartOf(Field field, const SimulationConfig& config, const StaggeredGrid& grid, std::vector<std::string>& problems) {
    const StartingValue& start = valueOf(config, field);
    if (start.isFile()) addProblemsWithTheFileOf(field, config, grid, problems);
    if (start.isRandom()) addProblemsWithTheRandomStartOf(field, config, problems);
}

/// @return The paths of the settings of the fields that start from random values, such as "initial.pressure".
std::vector<std::string> settingsOfRandomStarts(const SimulationConfig& config) {
    std::vector<std::string> paths;
    for (const FieldName& known : initial_fields_file::fieldNames())
        if (valueOf(config, known.field).isRandom()) paths.push_back(settingOf(known.field));
    return paths;
}

/// @return The sentence for the random starts of the settings, which are drawn from a seed that the configuration does not give.
std::string missingSeed(const std::vector<std::string>& settings) {
    return "initial.random_seed is null, but " + plain_text::commaSeparated(settings) + (settings.size() == 1 ? " starts" : " start") + " from random values, which are drawn from "
           "the seed. Give it a whole number of at least 0: the same number gives the same start every time, and another number gives another start.";
}

/// @return The seed as a configuration writes it: the number, or null.
std::string seedText(const SimulationConfig& config) { return config.initialRandomSeed ? std::to_string(*config.initialRandomSeed) : "null"; }

/// @return The number that the seed of run `runNumber` is, counting from 1: `seed` plus one for each run before it. It may be too large to be a seed.
long long seedOfRun(int seed, int runNumber) { return (long long)seed + runNumber - 1; }

/// @return Whether the seed of the configuration, which it must give, makes the seed of run `runNumber` too large to be a seed.
bool seedIsTooLarge(const SimulationConfig& config, int runNumber) { return seedOfRun(*config.initialRandomSeed, runNumber) > std::numeric_limits<int>::max(); }

/// @return The sentence for a seed of the configuration that makes the seed of run `runNumber` too large.
std::string tooLargeSeed(const SimulationConfig& config, int runNumber) {
    return "The seed of run " + std::to_string(runNumber) + " is initial.random_seed (" + seedText(config) + ") plus " + std::to_string(runNumber - 1) + ", which is " +
           std::to_string(seedOfRun(*config.initialRandomSeed, runNumber)) + ", and a seed must not exceed " + std::to_string(std::numeric_limits<int>::max()) +
           ". Give initial.random_seed a smaller number, or ask program.what_to_do_with_this_file for fewer runs.";
}

/// @return The seed that the random starts of the run that the configuration is are drawn from.
int seedOf(const SimulationConfig& config) {
    if (!config.initialRandomSeed) throw std::invalid_argument(missingSeed(settingsOfRandomStarts(config)));
    if (seedIsTooLarge(config, config.runNumber)) throw std::invalid_argument(tooLargeSeed(config, config.runNumber));
    return (int)seedOfRun(*config.initialRandomSeed, config.runNumber);
}

/// @brief Adds the sentence on the seed to `problems`, if some start is random and the configuration gives no seed, or one that the last run cannot have.
void addProblemWithTheSeed(const SimulationConfig& config, std::vector<std::string>& problems) {
    if (!startsAtRandom(config)) return;
    if (!config.initialRandomSeed) problems.push_back(missingSeed(settingsOfRandomStarts(config)));
    else if (seedIsTooLarge(config, config.numberOfRuns)) problems.push_back(tooLargeSeed(config, config.numberOfRuns));
}

/// @return The name of each field whose starting value `has`, followed by what `describe` says of the value, joined with commas.
template<typename Has, typename Describe>
std::string fieldsListed(const SimulationConfig& config, Has has, Describe describe) {
    std::string text;
    for (const FieldName& known : initial_fields_file::fieldNames()) {
        const StartingValue& start = valueOf(config, known.field);
        if (has(start)) text += (text.empty() ? "" : ", ") + known.name + describe(start);
    }
    return text;
}

/// @return "name from file", for each field that is read from a file, joined with commas.
std::string fieldsReadFromFiles(const SimulationConfig& config) {
    return fieldsListed(config, [](const StartingValue& start) { return start.isFile(); }, [](const StartingValue& start) { return " from " + start.fileName(); });
}

/// @return "name from uniform(low, high)" or "name from gaussian(mean, standard_deviation)", for each field that is drawn at random, joined with commas.
std::string fieldsDrawnAtRandom(const SimulationConfig& config) {
    return fieldsListed(config, [](const StartingValue& start) { return start.isRandom(); }, [](const StartingValue& start) { return " from " + start.text(); });
}

/// @return "name = number", for each field that starts from a number, joined with commas.
std::string fieldsStartedFromNumbers(const SimulationConfig& config) {
    return fieldsListed(config, [](const StartingValue& start) { return start.isNumber(); }, [](const StartingValue& start) { return " = " + plain_text::numberText(start.number()); });
}

/// @return What the note on the random starts says the seed is: the seed of the file, or for one of several runs the seed of this run and how it comes from the seed of the file.
std::string seedPhrase(const SimulationConfig& config) {
    if (config.numberOfRuns <= 1) return "initial.random_seed = " + seedText(config);
    return "the seed " + seedOfTheRunText(config) + " (initial.random_seed = " + seedText(config) + " plus " + std::to_string(config.runNumber - 1) + ")";
}

/// @return The line that says which of several runs this is, and for a file with ranges, at which constants.
std::string runNote(const SimulationConfig& config) {
    const std::string where = config.sweep.axes().empty() ? " (program.what_to_do_with_this_file)." : ", with " + config.sweep.describePoint((size_t)config.sweepPoint - 1) + ".";
    return " This is " + run_words::nameOf(config) + where;
}

/// @brief Adds the line that says `what` of the fields that `list` names to `notes`, if the list is not empty.
void addNote(std::vector<std::string>& notes, const std::string& what, const std::string& list) {
    if (!list.empty()) notes.push_back(what + list + ".");
}

} // namespace

const StartingValue& valueOf(const SimulationConfig& config, Field field) { return *valuesInFieldOrder(config)[(size_t)field]; }

bool startsAtRandom(const SimulationConfig& config) { return !settingsOfRandomStarts(config).empty(); }

std::string seedOfTheRunText(const SimulationConfig& config) {
    return config.initialRandomSeed ? std::to_string(seedOfRun(*config.initialRandomSeed, config.runNumber)) : "null";
}

std::string settingOf(Field field) {
    static const std::vector<std::string> paths = {"initial.temperature_deviation", "initial.velocity.x", "initial.velocity.y", "initial.velocity.z", "initial.pressure"};
    return paths[(size_t)field];
}

std::vector<std::string> problemsWithTheStart(const SimulationConfig& config) {
    std::vector<std::string> problems;
    const StaggeredGrid grid(config);
    for (const FieldName& known : initial_fields_file::fieldNames()) addProblemsWithTheStartOf(known.field, config, grid, problems);
    addProblemWithTheSeed(config, problems);
    return problems;
}

template<typename Real>
HostField<Real> cellValuesOf(const SimulationConfig& config, Field field, const StaggeredGrid& grid) {
    const StartingValue& start = valueOf(config, field);
    if (start.isFile()) return initial_fields_file::readField<Real>(start.fileName(), field, grid);
    const XYZ<int> extents = initial_fields_file::extentsOf(field, grid);
    return {random_field::draw<Real>(start.randomStart(), seedOf(config), (int)field, cellCount(extents)), extents};
}

std::vector<std::string> notesOnTheStart(const SimulationConfig& config) {
    std::vector<std::string> notes;
    addNote(notes, " Starting values are read from files: ", fieldsReadFromFiles(config));
    addNote(notes, " Starting values are drawn at random, with " + seedPhrase(config) + ": ", fieldsDrawnAtRandom(config));
    if (!notes.empty()) addNote(notes, " The other fields start from the numbers of the initial section: ", fieldsStartedFromNumbers(config));
    if (config.totalRuns() > 1) notes.insert(notes.begin(), runNote(config));
    return notes;
}

template HostField<float> cellValuesOf<float>(const SimulationConfig&, Field, const StaggeredGrid&);
template HostField<double> cellValuesOf<double>(const SimulationConfig&, Field, const StaggeredGrid&);

} // namespace starting_fields
