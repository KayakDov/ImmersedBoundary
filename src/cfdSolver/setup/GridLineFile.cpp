/**
 * @file GridLineFile.cpp
 * @ingroup cfd_solver
 * @brief Implementation of GridLineFile.h.
 */

#include "GridLineFile.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "../AxisNames.h"

namespace grid_line_file {

namespace {

/// @return Whether the text is a single letter naming an axis, and if so its index through `axis`.
bool isAxisHeader(const std::string& text, size_t& axis) {
    if (text.size() != 1) return false;
    for (size_t candidate = 0; candidate < 3; ++candidate)
        if (std::tolower((unsigned char)text[0]) == axisLetters[candidate][0]) {
            axis = candidate;
            return true;
        }
    return false;
}

/// @return The line with its comment taken off and its separators made spaces.
std::string withoutCommentOrCommas(std::string line) {
    const size_t comment = line.find('#');
    if (comment != std::string::npos) line.erase(comment);
    for (char& c : line)
        if (c == ',') c = ' ';
    return line;
}

/// @return `value` written with up to 15 significant digits and no trailing zeros, so that 0.4 reads as 0.4.
std::string number(double value) {
    char text[32];
    std::snprintf(text, sizeof text, "%.15g", value);
    return text;
}

/// @return What to say of an axis in an error message: its letter, and the file and line it begins at.
std::string describe(const std::string& path, size_t axis) {
    return path + ", axis " + axisLetters[axis];
}

} // namespace

XYZ<std::vector<double>> read(const std::string& path, const XYZ<int>& intervals, const XYZ<double>& lengths) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open the grid line file " + path);

    XYZ<std::vector<double>> positions{{}, {}, {}};
    XYZ<bool> seen(false, false, false);
    bool inAxis = false;
    size_t axis = 0, lineNumber = 0;
    std::string line;
    while (std::getline(file, line)) {
        ++lineNumber;
        std::istringstream words(withoutCommentOrCommas(line));
        std::string word;
        while (words >> word) {
            size_t header = 0;
            if (isAxisHeader(word, header)) {
                if (seen[header]) throw std::runtime_error(path + ", line " + std::to_string(lineNumber) + ": axis " + axisLetters[header] + " is given twice.");
                seen[header] = true;
                axis = header;
                inAxis = true;
                continue;
            }
            if (!inAxis) throw std::runtime_error(path + ", line " + std::to_string(lineNumber) + ": \"" + word + "\" comes before the first axis letter (x, y or z).");
            std::size_t used = 0;
            double value = 0;
            try {
                value = std::stod(word, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (used != word.size())
                throw std::runtime_error(path + ", line " + std::to_string(lineNumber) + ": \"" + word + "\" is neither a number nor an axis letter.");
            positions[axis].push_back(value);
        }
    }

    for (size_t a = 0; a < 3; ++a) {
        if (!seen[a]) throw std::runtime_error(path + " has no section for axis " + std::string(axisLetters[a]) + ".");
        const std::vector<double>& line = positions[a];
        const size_t expected = (size_t)intervals[a] + 2;
        if (line.size() != expected)
            throw std::runtime_error(describe(path, a) + " has " + std::to_string(line.size()) + " positions, but " + std::to_string(intervals[a]) +
                                     " intervals need " + std::to_string(expected) + ": the 0 of one wall, the interval ends, and the length of the axis, " +
                                     "which is the other wall.");
        const double tolerance = 1e-9 * lengths[a];
        if (std::fabs(line.front()) > tolerance)
            throw std::runtime_error(describe(path, a) + " begins at " + number(line.front()) + ", not at 0.");
        if (std::fabs(line.back() - lengths[a]) > tolerance)
            throw std::runtime_error(describe(path, a) + " ends at " + number(line.back()) + ", but the cavity is " + number(lengths[a]) +
                                     " long along " + axisLetters[a] + " (physics.aspect_ratio and physics.width_ratio set the lengths along x and y; z is 1).");
        for (size_t i = 1; i < line.size(); ++i)
            if (!(line[i] > line[i - 1]))
                throw std::runtime_error(describe(path, a) + ": position " + std::to_string(i + 1) + " is not greater than the one before it, so the grid lines are not in increasing order.");
    }
    return positions;
}

} // namespace grid_line_file
