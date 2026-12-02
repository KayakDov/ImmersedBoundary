/**
 * @file InitialFieldsFile.cpp
 * @ingroup cfd_solver
 * @brief Implementation of InitialFieldsFile.h.
 */

#include "InitialFieldsFile.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "../AxisNames.h"

namespace initial_fields_file {

const std::vector<FieldName>& fieldNames() {
    static const std::vector<FieldName> names = {
        {Field::TemperatureDeviation, "temperature_deviation", {"tmpr"}},
        {Field::VelocityX, "x_velocity", {"velocity_x", "vmx"}},
        {Field::VelocityY, "y_velocity", {"velocity_y", "vmy"}},
        {Field::VelocityZ, "z_velocity", {"velocity_z", "vmz"}},
        {Field::Pressure, "pressure", {"prs"}},
    };
    return names;
}

XYZ<int> extentsOf(Field field, const StaggeredGrid& grid) {
    switch (field) {
        case Field::VelocityX: return grid.velocity(0);
        case Field::VelocityY: return grid.velocity(1);
        case Field::VelocityZ: return grid.velocity(2);
        case Field::TemperatureDeviation:
        case Field::Pressure: break;
    }
    return grid.cellCentred();
}

namespace {

/// @return Whether `c` ends a word: a space, a tab, a comma or a line end.
bool separates(char c) { return std::isspace((unsigned char)c) || c == ','; }

/// @return The text in lower case.
std::string lowerCase(std::string text) {
    for (char& c : text) c = (char)std::tolower((unsigned char)c);
    return text;
}

/// @return The field that `word` names in any case of letters, by the name the documentation uses or by one of its aliases.
std::optional<Field> fieldNamed(const std::string& word) {
    const std::string wanted = lowerCase(word);
    for (const FieldName& known : fieldNames()) {
        if (wanted == known.name) return known.field;
        for (const std::string& alias : known.aliases)
            if (wanted == alias) return known.field;
    }
    return std::nullopt;
}

/// @return The documentation's name for the field.
const std::string& nameOf(Field field) {
    for (const FieldName& known : fieldNames())
        if (known.field == field) return known.name;
    throw std::logic_error("initial_fields_file: a field without a name");
}

/// @return The names of every field joined as a sentence would, such as "a, b or c".
std::string allNames() {
    std::string text;
    const std::vector<FieldName>& known = fieldNames();
    for (size_t i = 0; i < known.size(); ++i) text += (i == 0 ? "" : (i + 1 == known.size() ? " or " : ", ")) + known[i].name;
    return text;
}

/// @return The number as text with up to 15 significant digits.
std::string numberText(double value) {
    char text[32];
    std::snprintf(text, sizeof text, "%.15g", value);
    return text;
}

/// @return The start of every message about a line: the file and the line.
std::string atLine(const std::string& path, size_t lineNumber) { return path + ", line " + std::to_string(lineNumber) + ": "; }

/// @return The axis along which a velocity component is staggered, or 3 for a field that is not.
size_t ownAxisOf(Field field) {
    switch (field) {
        case Field::VelocityX: return 0;
        case Field::VelocityY: return 1;
        case Field::VelocityZ: return 2;
        case Field::TemperatureDeviation:
        case Field::Pressure: break;
    }
    return 3;
}

/// @return What a field's number of values is on a grid, such as "Nx x (Ny+1) x (Nz+1) = 10 x 9 x 11 = 990 values on a grid of 10 x 8 x 10 intervals".
std::string requirement(Field field, const StaggeredGrid& grid) {
    const XYZ<int> extents = extentsOf(field, grid);
    std::string formula, counts;
    for (size_t axis = 0; axis < 3; ++axis) {
        const std::string n = std::string("N") + axisLetters[axis];
        formula += (axis == 0 ? "" : " x ") + (ownAxisOf(field) == axis ? n : "(" + n + "+1)");
        counts += (axis == 0 ? "" : " x ") + std::to_string(extents[axis]);
    }
    const size_t total = (size_t)extents.x * (size_t)extents.y * (size_t)extents.z;
    return formula + " = " + counts + " = " + std::to_string(total) + " values on a grid of " + std::to_string(grid.intervals.x) + " x " +
           std::to_string(grid.intervals.y) + " x " + std::to_string(grid.intervals.z) + " intervals";
}

/// @return The number that the characters from `begin` to `end` spell, if they spell nothing else; a Fortran exponent letter, d or D, counts as e.
std::optional<double> numberOf(const char* begin, const char* end) {
    bool hasFortranExponent = false;
    for (const char* c = begin; c != end; ++c) hasFortranExponent = hasFortranExponent || *c == 'd' || *c == 'D';
    char* stop = nullptr;
    if (!hasFortranExponent) {
        const double value = std::strtod(begin, &stop);
        if (stop != end) return std::nullopt;
        return value;
    }
    std::string spelling(begin, end);
    for (char& c : spelling)
        if (c == 'd' || c == 'D') c = 'e';
    const double value = std::strtod(spelling.c_str(), &stop);
    if (stop != spelling.c_str() + spelling.size()) return std::nullopt;
    return value;
}

/**
 * @brief Reads the file once, calling `sink` on every value, and refuses everything that is wrong with it.
 * @tparam Real Type the values will be held in; a number it cannot hold is refused.
 * @tparam Sink Callable taking a Field and a double.
 * @param path The file.
 * @param grid The run's grid.
 * @param sink Receives each value, in the file's order, with the field it belongs to.
 * @throws std::runtime_error as read() describes.
 */
template<typename Real, typename Sink>
void scan(const std::string& path, const StaggeredGrid& grid, Sink&& sink) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open the initial fields file " + path);

    const double largest = (double)std::numeric_limits<Real>::max();
    const size_t kFields = fieldNames().size();
    std::vector<size_t> beganAt(kFields, 0);
    std::optional<Field> current;
    size_t expected = 0, have = 0, lineNumber = 0, currentBeganAt = 0;
    size_t sections = 0;

    const auto endSection = [&] {
        if (current && have != expected)
            throw std::runtime_error(atLine(path, currentBeganAt) + "the section " + nameOf(*current) + ", which begins here, has " + std::to_string(have) +
                                     " values, but " + nameOf(*current) + " needs " + requirement(*current, grid) + ".");
    };

    std::string line;
    while (std::getline(file, line)) {
        ++lineNumber;
        const char* position = line.c_str();
        while (true) {
            while (*position != '\0' && separates(*position)) ++position;
            if (*position == '\0' || *position == '#') break;
            const char* end = position;
            while (*end != '\0' && !separates(*end) && *end != '#') ++end;
            if (std::isalpha((unsigned char)*position) || *position == '_') {
                if (const std::optional<Field> named = fieldNamed(std::string(position, end))) {
                    endSection();
                    const size_t index = (size_t)*named;
                    if (beganAt[index] != 0)
                        throw std::runtime_error(atLine(path, lineNumber) + nameOf(*named) + " is given twice; its first section begins at line " +
                                                 std::to_string(beganAt[index]) + ".");
                    beganAt[index] = lineNumber;
                    current = named;
                    currentBeganAt = lineNumber;
                    const XYZ<int> extents = extentsOf(*named, grid);
                    expected = (size_t)extents.x * (size_t)extents.y * (size_t)extents.z;
                    have = 0;
                    ++sections;
                    position = end;
                    continue;
                }
            }

            const std::optional<double> value = numberOf(position, end);
            if (!value)
                throw std::runtime_error(atLine(path, lineNumber) + "\"" + std::string(position, end) + "\" is neither a number nor the name of a field. The fields are " + allNames() + ".");
            if (!current)
                throw std::runtime_error(atLine(path, lineNumber) + "\"" + std::string(position, end) + "\" comes before the first field name. Every section begins with the name of its field: " +
                                         allNames() + ".");
            if (!std::isfinite(*value)) throw std::runtime_error(atLine(path, lineNumber) + "\"" + std::string(position, end) + "\" is not a finite number.");
            if (std::fabs(*value) > largest)
                throw std::runtime_error(atLine(path, lineNumber) + "\"" + std::string(position, end) + "\" is too large for single precision, whose largest number is " + numberText(largest) + ".");
            if (have == expected)
                throw std::runtime_error(atLine(path, lineNumber) + nameOf(*current) + " already has all the values it needs, and this is one more. " + nameOf(*current) +
                                         " needs " + requirement(*current, grid) + ". If this number belongs to another field, a line that names that field must come before it.");
            sink(*current, *value);
            ++have;
            position = end;
        }
    }
    endSection();
    if (sections == 0)
        throw std::runtime_error(path + " sets no field. It must have at least one section, which begins with the name of its field: " + allNames() + ".");
}

} // namespace

template<typename Real>
Contents<Real> read(const std::string& path, const StaggeredGrid& grid) {
    Contents<Real> contents;
    Field open = Field::Pressure;
    std::vector<Real>* cells = nullptr;
    scan<Real>(path, grid, [&](Field field, double value) {
        if (!cells || field != open) {
            open = field;
            const XYZ<int> extents = extentsOf(field, grid);
            std::optional<HostField<Real>>& target = contents.of(field);
            target = HostField<Real>{std::vector<Real>(), extents};
            target->cells.reserve((size_t)extents.x * (size_t)extents.y * (size_t)extents.z);
            cells = &target->cells;
        }
        cells->push_back((Real)value);
    });
    return contents;
}

template<typename Real>
void check(const std::string& path, const StaggeredGrid& grid) {
    scan<Real>(path, grid, [](Field, double) {});
}

template Contents<double> read<double>(const std::string&, const StaggeredGrid&);
template Contents<float> read<float>(const std::string&, const StaggeredGrid&);
template void check<double>(const std::string&, const StaggeredGrid&);
template void check<float>(const std::string&, const StaggeredGrid&);

} // namespace initial_fields_file
