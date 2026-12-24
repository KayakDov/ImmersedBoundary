#ifndef CFDSOLVER_TESTS_STARTINGVALUEFILES_H
#define CFDSOLVER_TESTS_STARTINGVALUEFILES_H

/**
 * @file StartingValueFiles.h
 * @brief The text of files that give the fields of a fresh run their starting values, as the tests of the reader and of the settings that name the files write them.
 */

#include <string>
#include <vector>

#include "setup/InitialFieldsFile.h"

namespace starting_value_files {

/// @return `count` values that increase by 1 from `first`, five to a line, with no field name before them.
inline std::string bareValues(size_t count, double first) {
    std::string text;
    for (size_t i = 0; i < count; ++i) text += std::to_string(first + (double)i) + (i % 5 == 4 ? "\n" : " ");
    return text + "\n";
}

/// @return A section that begins with `name`, and then holds `count` values that increase by 1 from `first`, five to a line.
inline std::string section(const std::string& name, size_t count, double first) { return name + "\n" + bareValues(count, first); }

/// @return The five fields that a run starts from, in the order of initial_fields_file::Field.
inline std::vector<initial_fields_file::Field> everyField() {
    std::vector<initial_fields_file::Field> fields;
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) fields.push_back(known.field);
    return fields;
}

/// @return The grid of the tests of the starting values, 2 x 3 x 4 intervals, which gives each kind of field a different number of cells.
inline StaggeredGrid smallGrid() { return StaggeredGrid(XYZ<int>(2, 3, 4)); }

/// @return How many values a file must give `field` on the small grid.
inline size_t countOf(initial_fields_file::Field field) { return cellCount(initial_fields_file::extentsOf(field, smallGrid())); }

/// @return A file of values alone that is right for `field` on the small grid; the values are 0, 1, 2 and so on.
inline std::string valuesAloneFor(initial_fields_file::Field field) { return bareValues(countOf(field), 0); }

}  // namespace starting_value_files

#endif  // CFDSOLVER_TESTS_STARTINGVALUEFILES_H
