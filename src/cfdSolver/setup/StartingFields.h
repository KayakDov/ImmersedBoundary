/**
 * @file StartingFields.h
 * @ingroup cfd_solver
 * @brief Which setting starts which field of a fresh run, what is wrong with the start that the settings describe, and the values that a start gives the cells.
 *
 * The five fields are the ones that InitialFieldsFile.h reads. A setting of the `initial` section gives each of them a StartingValue: a number that every cell takes, the name of
 * a file that gives each cell its own value, or a random start that each cell draws its own value from, with the seed that initial.random_seed gives. When the program makes
 * several runs (program.what_to_do_with_this_file), run n draws with that seed plus n - 1.
 */

#ifndef CFDSOLVER_STARTINGFIELDS_H
#define CFDSOLVER_STARTINGFIELDS_H

#include <string>
#include <vector>

#include "../config/SimulationConfig.h"
#include "../fields/HostField.h"
#include "InitialFieldsFile.h"

namespace starting_fields {

/**
 * @param config A run's configuration.
 * @param field One of the five fields that a fresh run starts.
 * @return What the configuration starts the field from.
 */
const StartingValue& valueOf(const SimulationConfig& config, initial_fields_file::Field field);

/// @return The dotted path of the setting that gives the field its starting value, such as "initial.velocity.x".
std::string settingOf(initial_fields_file::Field field);

/// @return Whether the starting value of some field is a random start.
bool startsAtRandom(const SimulationConfig& config);

/**
 * @param config A run's configuration, whose runNumber says which of the runs it is.
 * @return The seed that the run draws its random starts with, as a number in text: initial.random_seed plus the number of the run minus 1. "null" if the configuration gives no seed.
 */
std::string seedOfTheRunText(const SimulationConfig& config);

/**
 * @brief Checks the start that the settings describe, as a run that starts from it would use it.
 * @param config A run's configuration, whose grid and precision fix what a file must hold and what a random start may give.
 * @return One sentence for each problem, naming the setting: a file that cannot be read or is wrong; a random start that can give values too large for the precision of the
 * run; a file or a random start beside a restart file, because a run that resumes takes every field from its restart file; random starts without a seed; and a seed that makes
 * the seed of the last of the runs larger than a seed can be.
 */
std::vector<std::string> problemsWithTheStart(const SimulationConfig& config);

/**
 * @brief The value of every cell of a field that does not start from one number: the values of the file that its starting value names, or values drawn from its random start.
 * @tparam Real The precision of the run.
 * @param config A run's configuration, which gives the starting value of the field, the seed and which of the runs this is.
 * @param field A field whose starting value is a file or a random start.
 * @param grid The grid of the run, which fixes how many values the field has.
 * @return The values, numbered as the cells of a file are.
 * @throws std::runtime_error If the file cannot be read or is wrong.
 * @throws std::invalid_argument If the start is random and the configuration gives no seed, or a seed that makes the seed of this run too large.
 */
template<typename Real>
HostField<Real> cellValuesOf(const SimulationConfig& config, initial_fields_file::Field field, const StaggeredGrid& grid);

/**
 * @param config A run's configuration.
 * @return The lines of Conv.out that say where a fresh start comes from: the fields that are read from files, the fields that are drawn at random and with which seed, and then
 * the numbers that start the rest. Empty if every field starts from a number. When the configuration asks for several runs there is also a first line that says which run this is,
 * and the seed is the one of this run.
 */
std::vector<std::string> notesOnTheStart(const SimulationConfig& config);

} // namespace starting_fields

#endif //CFDSOLVER_STARTINGFIELDS_H
