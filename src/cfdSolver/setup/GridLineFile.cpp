/**
 * @file GridLineFile.cpp
 * @ingroup cfd_solver
 * @brief Implementation of GridLineFile.h.
 */

#include "GridLineFile.h"

#include <cctype>
#include <cmath>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "../config/AxisNames.h"
#include "../config/PlainText.h"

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

using plain_text::numberText;

/// @return What to say of an axis in an error message: the file and the axis's letter.
std::string describe(const std::string& path, size_t axis) {
    return path + ", axis " + axisLetters[axis];
}

/// @brief Collects what the sections of a grid line file give, one line at a time.
class SectionCollector {
public:
    /// @param path The file, which the messages name.
    explicit SectionCollector(std::string path) : path_(std::move(path)) {}

    /// @brief Takes the next line of the file.
    /// @throws std::runtime_error naming the line if it gives an axis a second time, gives a position before the first axis letter, or has a word that is neither a number nor an axis letter.
    void takeLine(const std::string& line) {
        ++lineNumber_;
        std::istringstream words(withoutCommentOrCommas(line));
        for (std::string word; words >> word;) takeWord(word);
    }

    /// @return Whether the file has given a section to `axis`.
    bool hasSection(size_t axis) const { return seen_[axis]; }

    /// @return The positions that the file gave to each axis, in the order given.
    const XYZ<std::vector<double>>& positions() const { return positions_; }

private:
    /// @brief Takes the next word of a line: an axis letter, which begins the section of that axis, or a position in the open section.
    void takeWord(const std::string& word) {
        size_t axis = 0;
        if (isAxisHeader(word, axis)) beginSection(axis);
        else takePosition(word);
    }

    /// @brief Gives the open section the position that `word` spells.
    void takePosition(const std::string& word) {
        std::vector<double>& section = openSection(word);
        section.push_back(positionSpelledBy(word));
    }

    /// @brief Begins the section of `axis`; what follows is its positions.
    void beginSection(size_t axis) {
        if (seen_[axis]) throw problemAtThisLine(std::string("axis ") + axisLetters[axis] + " is given twice.");
        seen_[axis] = true;
        openAxis_ = axis;
    }

    /// @return The positions of the section that is open, in which the position `word` is to go.
    /// @throws std::runtime_error if no section is open yet.
    std::vector<double>& openSection(const std::string& word) {
        if (!openAxis_) throw problemAtThisLine("\"" + word + "\" comes before the first axis letter (x, y or z).");
        return positions_[*openAxis_];
    }

    /// @return The number that `word` spells.
    /// @throws std::runtime_error if it spells something else.
    double positionSpelledBy(const std::string& word) const {
        const std::optional<double> position = plain_text::numberToTheEnd(word.data(), word.data() + word.size());
        if (!position) throw problemAtThisLine("\"" + word + "\" is neither a number nor an axis letter.");
        return *position;
    }

    /// @return The error that says `what` is wrong at the line that was taken last.
    std::runtime_error problemAtThisLine(const std::string& what) const {
        return std::runtime_error(path_ + ", line " + std::to_string(lineNumber_) + ": " + what);
    }

    std::string path_;                                             ///< The file, which the messages name.
    size_t lineNumber_ = 0;                                        ///< The number of the line that was taken last, counting from 1.
    XYZ<std::vector<double>> positions_{{}, {}, {}};               ///< The positions given to each axis so far.
    XYZ<bool> seen_ = XYZ<bool>::fill(false);                      ///< Whether each axis has had its section begun.
    std::optional<size_t> openAxis_;                               ///< The axis whose section is open; none before the first axis letter.
};

/// @return What the lines of the file `path` give.
/// @throws std::runtime_error if the file cannot be opened, or a line is not as the file is described.
SectionCollector collectSections(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open the grid line file " + path);
    SectionCollector sections(path);
    for (std::string line; std::getline(file, line);) sections.takeLine(line);
    return sections;
}

/// @brief Requires `line`, the positions of `axis`, to number two more than the intervals along it.
void requireRightCount(const std::string& path, size_t axis, const std::vector<double>& line, int intervals) {
    const size_t expected = (size_t)intervals + 2;
    if (line.size() != expected)
        throw std::runtime_error(describe(path, axis) + " has " + std::to_string(line.size()) + " positions, but " + std::to_string(intervals) +
                                 " intervals need " + std::to_string(expected) + ": the 0 of one wall, the interval ends, and the length of the axis, " +
                                 "which is the other wall.");
}

/// @brief Requires `line`, the positions of `axis`, to begin at 0 and end at `length`.
void requireEnds(const std::string& path, size_t axis, const std::vector<double>& line, double length) {
    const double tolerance = 1e-9 * length;
    if (std::fabs(line.front()) > tolerance)
        throw std::runtime_error(describe(path, axis) + " begins at " + numberText(line.front()) + ", not at 0.");
    if (std::fabs(line.back() - length) > tolerance)
        throw std::runtime_error(describe(path, axis) + " ends at " + numberText(line.back()) + ", but the cavity is " + numberText(length) +
                                 " long along " + axisLetters[axis] + " (physics.aspect_ratio and physics.width_ratio set the lengths along x and y; z is 1).");
}

/// @brief Requires each of `line`, the positions of `axis`, to be greater than the one before it.
void requireIncreasing(const std::string& path, size_t axis, const std::vector<double>& line) {
    for (size_t i = 1; i < line.size(); ++i)
        if (!(line[i] > line[i - 1]))
            throw std::runtime_error(describe(path, axis) + ": position " + std::to_string(i + 1) + " is not greater than the one before it, so the grid lines are not in increasing order.");
}

/// @brief Requires `line`, the positions of `axis`, to fit `intervals` intervals along an axis of length `length`.
void requireGoodAxis(const std::string& path, size_t axis, const std::vector<double>& line, int intervals, double length) {
    requireRightCount(path, axis, line, intervals);
    requireEnds(path, axis, line, length);
    requireIncreasing(path, axis, line);
}

} // namespace

XYZ<std::vector<double>> read(const std::string& path, const XYZ<int>& intervals, const XYZ<double>& lengths) {
    const SectionCollector sections = collectSections(path);
    for (size_t axis = 0; axis < 3; ++axis) {
        if (!sections.hasSection(axis)) throw std::runtime_error(path + " has no section for axis " + std::string(axisLetters[axis]) + ".");
        requireGoodAxis(path, axis, sections.positions()[axis], intervals[axis], lengths[axis]);
    }
    return sections.positions();
}

} // namespace grid_line_file
