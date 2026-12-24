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
#include <utility>

#include "../config/AxisNames.h"
#include "../config/PlainText.h"

namespace initial_fields_file {

const std::vector<FieldName>& fieldNames() {
    static const std::vector<FieldName> names = {
        {Field::TemperatureDeviation, "temperature_deviation", {"tmpr"}},
        {Field::VelocityX, "x_velocity", {"velocity.x", "vmx"}},
        {Field::VelocityY, "y_velocity", {"velocity.y", "vmy"}},
        {Field::VelocityZ, "z_velocity", {"velocity.z", "vmz"}},
        {Field::Pressure, "pressure", {"prs"}},
    };
    return names;
}

const std::string& nameOf(Field field) {
    for (const FieldName& known : fieldNames())
        if (known.field == field) return known.name;
    throw std::logic_error("initial_fields_file: a field without a name");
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

using plain_text::lowerCase;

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

/// @return The names of every field joined as a sentence would, such as "a, b or c".
std::string allNames() {
    std::string text;
    const std::vector<FieldName>& known = fieldNames();
    for (size_t i = 0; i < known.size(); ++i) text += (i == 0 ? "" : (i + 1 == known.size() ? " or " : ", ")) + known[i].name;
    return text;
}

using plain_text::countsText;
using plain_text::numberOf;
using plain_text::numberText;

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
    std::string formula;
    for (size_t axis = 0; axis < 3; ++axis) {
        const std::string n = std::string("N") + axisLetters[axis];
        formula += (axis == 0 ? "" : " x ") + (ownAxisOf(field) == axis ? n : "(" + n + "+1)");
    }
    return formula + " = " + countsText(extents, " x ") + " = " + std::to_string(cellCount(extents)) + " values on a grid of " +
           countsText(grid.intervals, " x ") + " intervals";
}

/// @return The message for a file that has no section, which is a message about the whole file.
std::string noFieldMessage(const std::string& path) {
    return path + " sets no field. It must have at least one section, which begins with the name of its field: " + allNames() + ".";
}

/// @return The characters from `begin` to `end` in quotes.
std::string quotedWord(const char* begin, const char* end) { return "\"" + std::string(begin, end) + "\""; }

/// @return `position`, moved past any separators.
const char* pastSeparators(const char* position) {
    while (*position != '\0' && separates(*position)) ++position;
    return position;
}

/// @return The end of the word that begins at `position`: the next separator, the start of a comment, or the end of the line.
const char* endOfWord(const char* position) {
    while (*position != '\0' && !separates(*position) && *position != '#') ++position;
    return position;
}

/// @brief Calls `visit(begin, end)` on each word of a line, leaving out the separators and the comment.
template<typename Visit>
void forEachWordOfLine(const std::string& line, Visit&& visit) {
    for (const char* position = pastSeparators(line.c_str()); *position != '\0' && *position != '#'; position = pastSeparators(position)) {
        const char* end = endOfWord(position);
        visit(position, end);
        position = end;
    }
}

/**
 * @brief Calls `visit(begin, end, line)` on every word of the file, in order, with the number of the line it is on.
 * @throws std::runtime_error naming the file if it cannot be opened.
 */
template<typename Visit>
void forEachWord(const std::string& path, Visit&& visit) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open the initial fields file " + path);
    std::string line;
    for (size_t number = 1; std::getline(file, line); ++number)
        forEachWordOfLine(line, [&](const char* begin, const char* end) { visit(begin, end, number); });
}

/// @return The field that the word from `begin` to `end` names; nothing if it is a number, or a word that is no field's name.
std::optional<Field> fieldNamedAt(const char* begin, const char* end) {
    const bool startsLikeAName = std::isalpha((unsigned char)*begin) || *begin == '_';
    return startsLikeAName ? fieldNamed(std::string(begin, end)) : std::nullopt;
}

/**
 * @brief Follows a file's sections as its words arrive, hands each value to a sink, and refuses everything that is wrong with the file.
 * @tparam Real Type the values will be held in; a number it cannot hold is refused.
 * @tparam Sink Callable taking a Field and a double.
 */
template<typename Real, typename Sink>
class Scan {
public:
    /**
     * @param path The file, which the messages name.
     * @param grid The run's grid, which fixes how many values each field must have.
     * @param forField The field the file is read for: values that come before any field's name belong to it. Empty if every value must follow a name.
     * @param sink Receives each value, in the file's order, with the field it belongs to.
     */
    Scan(const std::string& path, const StaggeredGrid& grid, std::optional<Field> forField, Sink& sink)
        : path_(path), grid_(grid), forField_(forField), sink_(sink), beganAt_(fieldNames().size(), 0) {}

    /// @brief Takes the word from `begin` to `end`, on line `line`: a field's name begins a section, and anything else is a value.
    void accept(const char* begin, const char* end, size_t line) {
        if (const std::optional<Field> named = fieldNamedAt(begin, end)) beginSection(*named, line);
        else acceptValue(begin, end, line);
    }

    /// @brief Ends the last section, and refuses a file that holds no section, or none for the field it is read for.
    void finish() {
        endSection();
        if (sections_ == 0) throw std::runtime_error(forField_ ? holdsNoValuesMessage() : noFieldMessage(path_));
        if (forField_ && beganAt_[(size_t)*forField_] == 0) throw std::runtime_error(noSectionMessage());
    }

private:
    /// @return The start of every message about a line: the file and the line.
    std::string here(size_t line) const { return atLine(path_, line); }

    /// @brief Ends the open section and begins the section of `named`, which begins on line `line`.
    void beginSection(Field named, size_t line) {
        endSection();
        refuseRepeat(named, line);
        openSection(named, line);
    }

    /// @brief Refuses a second section of the same field.
    void refuseRepeat(Field named, size_t line) const {
        const size_t first = beganAt_[(size_t)named];
        if (first != 0) throw std::runtime_error(here(line) + nameOf(named) + " is given twice; its first section begins at line " + std::to_string(first) + ".");
    }

    /// @brief Makes the section of `named`, which begins on line `line`, the open one.
    void openSection(Field named, size_t line) {
        openedByItsValues_ = false;
        beganAt_[(size_t)named] = line;
        current_ = named;
        currentBeganAt_ = line;
        expected_ = cellCount(extentsOf(named, grid_));
        have_ = 0;
        ++sections_;
    }

    /// @brief Refuses the open section if it has fewer or more values than its field needs.
    void endSection() const {
        if (current_ && have_ != expected_) throw std::runtime_error(shortSectionMessage());
    }

    /// @return What is said of an open section that ends with the wrong number of values.
    std::string shortSectionMessage() const {
        const std::string name = nameOf(*current_);
        return here(currentBeganAt_) + whatTheOpenSectionHas(name) + ", but " + name + " needs " + requirement(*current_, grid_) + ".";
    }

    /// @return How many values the open section of the field called `name` has, in words that suit how the section began.
    std::string whatTheOpenSectionHas(const std::string& name) const {
        const std::string count = std::to_string(have_);
        if (openedByItsValues_) return "the values of " + name + ", which begin here, number " + count;
        return "the section " + name + ", which begins here, has " + count + " values";
    }

    /// @brief Takes the word from `begin` to `end`, on line `line`, as a value of the open section.
    void acceptValue(const char* begin, const char* end, size_t line) {
        const double value = numberAt(begin, end, line);
        if (!current_) openImpliedSection(begin, end, line);
        refuseUnfit(value, begin, end, line);
        refuseExtra(line);
        sink_(*current_, value);
        ++have_;
    }

    /// @return The number that the word is, or an error naming the word.
    double numberAt(const char* begin, const char* end, size_t line) const {
        const std::optional<double> value = numberOf(begin, end);
        if (!value) throw std::runtime_error(here(line) + quotedWord(begin, end) + " is neither a number nor the name of a field. The fields are " + allNames() + ".");
        return *value;
    }

    /// @brief Begins the section of the field the file is read for, at its first value; refuses the value if the file is read for no field.
    void openImpliedSection(const char* begin, const char* end, size_t line) {
        if (!forField_)
            throw std::runtime_error(here(line) + quotedWord(begin, end) + " comes before the first field name. Every section begins with the name of its field: " + allNames() + ".");
        beginSection(*forField_, line);
        openedByItsValues_ = true;
    }

    /// @return The largest number the run's type can hold.
    static double largest() { return (double)std::numeric_limits<Real>::max(); }

    /// @brief Refuses a value that is not finite, or that the run's type cannot hold.
    void refuseUnfit(double value, const char* begin, const char* end, size_t line) const {
        if (!std::isfinite(value)) throw std::runtime_error(here(line) + quotedWord(begin, end) + " is not a finite number.");
        if (std::fabs(value) > largest())
            throw std::runtime_error(here(line) + quotedWord(begin, end) + " is too large for single precision, whose largest number is " + numberText(largest()) + ".");
    }

    /// @brief Refuses a value that comes after the open section has all the values its field needs.
    void refuseExtra(size_t line) const {
        if (have_ != expected_) return;
        const std::string name = nameOf(*current_);
        throw std::runtime_error(here(line) + name + " already has all the values it needs, and this is one more. " + name + " needs " + requirement(*current_, grid_) +
                                 ". If this number belongs to another field, a line that names that field must come before it.");
    }

    /// @return What is said of a file that holds nothing, when it is read for a field.
    std::string holdsNoValuesMessage() const {
        const std::string name = nameOf(*forField_);
        return path_ + " holds no values for " + name + ". It needs " + requirement(*forField_, grid_) + ", or a section that begins with the name " + name + ".";
    }

    /// @return What is said of a file that has sections, none of them for the field it is read for.
    std::string noSectionMessage() const {
        return path_ + " has no section for " + nameOf(*forField_) + ", which it is read for. The sections it has are " + namesOfSectionsSeen() + ".";
    }

    /// @return The names of the fields that have a section so far, in the order of fieldNames().
    std::string namesOfSectionsSeen() const {
        std::string names;
        for (const FieldName& known : fieldNames())
            if (beganAt_[(size_t)known.field] != 0) names += (names.empty() ? "" : ", ") + known.name;
        return names;
    }

    const std::string& path_;      ///< The file.
    const StaggeredGrid& grid_;    ///< The run's grid.
    std::optional<Field> forField_; ///< The field the file is read for, if any.
    Sink& sink_;                   ///< Receives each value.
    std::vector<size_t> beganAt_;  ///< For each field, the line its section began on; 0 for a field with no section yet.
    std::optional<Field> current_; ///< The field of the open section.
    size_t expected_ = 0;          ///< The values the open section needs.
    size_t have_ = 0;              ///< The values the open section has.
    size_t currentBeganAt_ = 0;    ///< The line the open section began on.
    size_t sections_ = 0;          ///< The sections begun.
    bool openedByItsValues_ = false; ///< Whether the open section began at its first value, in a file that is read for one field and does not name it.
};

/**
 * @brief Reads the file once, calling `sink` on every value, and refuses everything that is wrong with it.
 * @tparam Real Type the values will be held in; a number it cannot hold is refused.
 * @tparam Sink Callable taking a Field and a double.
 * @param path The file.
 * @param grid The run's grid.
 * @param forField The field the file is read for, or empty.
 * @param sink Receives each value, in the file's order, with the field it belongs to.
 * @throws std::runtime_error as read() describes.
 */
template<typename Real, typename Sink>
void scan(const std::string& path, const StaggeredGrid& grid, std::optional<Field> forField, Sink sink) {
    Scan<Real, Sink> scanner(path, grid, forField, sink);
    forEachWord(path, [&](const char* begin, const char* end, size_t line) { scanner.accept(begin, end, line); });
    scanner.finish();
}

/// @brief Appends each value to its field, beginning the field's storage when its section begins.
template<typename Real>
class Appender {
public:
    /// @param contents Where the fields are kept.
    /// @param grid The run's grid, which fixes each field's extents.
    Appender(Contents<Real>& contents, const StaggeredGrid& grid) : contents_(contents), grid_(grid) {}

    /// @brief Appends `value` to `field`.
    void operator()(Field field, double value) {
        if (!cells_ || field != open_) begin(field);
        cells_->push_back((Real)value);
    }

private:
    /// @brief Makes `field`, which begins here, the field that values are appended to.
    void begin(Field field) {
        open_ = field;
        const XYZ<int> extents = extentsOf(field, grid_);
        std::optional<HostField<Real>>& target = contents_.of(field);
        target = HostField<Real>{std::vector<Real>(), extents};
        target->cells.reserve(cellCount(extents));
        cells_ = &target->cells;
    }

    Contents<Real>& contents_;        ///< Where the fields are kept.
    const StaggeredGrid& grid_;       ///< The run's grid.
    Field open_ = Field::Pressure;    ///< The field that values are appended to.
    std::vector<Real>* cells_ = nullptr; ///< The values of that field, or null before the first section.
};

/// @return The fields that `marked` flags, as the fieldNames() order lists them.
std::vector<Field> fieldsMarked(const std::vector<bool>& marked) {
    std::vector<Field> fields;
    for (const FieldName& known : fieldNames())
        if (marked[(size_t)known.field]) fields.push_back(known.field);
    return fields;
}

/// @return The fields of the file, read for `forField` if there is one.
template<typename Real>
Contents<Real> readFor(const std::string& path, const StaggeredGrid& grid, std::optional<Field> forField) {
    Contents<Real> contents;
    scan<Real>(path, grid, forField, Appender<Real>(contents, grid));
    return contents;
}

} // namespace

template<typename Real>
Contents<Real> read(const std::string& path, const StaggeredGrid& grid) {
    return readFor<Real>(path, grid, std::nullopt);
}

template<typename Real>
void check(const std::string& path, const StaggeredGrid& grid) {
    scan<Real>(path, grid, std::nullopt, [](Field, double) {});
}

template<typename Real>
HostField<Real> readField(const std::string& path, Field field, const StaggeredGrid& grid) {
    return std::move(*readFor<Real>(path, grid, field).of(field));
}

template<typename Real>
void checkField(const std::string& path, Field field, const StaggeredGrid& grid) {
    scan<Real>(path, grid, field, [](Field, double) {});
}

std::vector<Field> fieldsWithASectionIn(const std::string& path) {
    std::vector<bool> has(fieldNames().size(), false);
    forEachWord(path, [&](const char* begin, const char* end, size_t) {
        if (const std::optional<Field> named = fieldNamedAt(begin, end)) has[(size_t)*named] = true;
    });
    std::vector<Field> fields = fieldsMarked(has);
    if (fields.empty()) throw std::runtime_error(noFieldMessage(path));
    return fields;
}

template Contents<double> read<double>(const std::string&, const StaggeredGrid&);
template Contents<float> read<float>(const std::string&, const StaggeredGrid&);
template void check<double>(const std::string&, const StaggeredGrid&);
template void check<float>(const std::string&, const StaggeredGrid&);
template HostField<double> readField<double>(const std::string&, Field, const StaggeredGrid&);
template HostField<float> readField<float>(const std::string&, Field, const StaggeredGrid&);
template void checkField<double>(const std::string&, Field, const StaggeredGrid&);
template void checkField<float>(const std::string&, Field, const StaggeredGrid&);

} // namespace initial_fields_file
