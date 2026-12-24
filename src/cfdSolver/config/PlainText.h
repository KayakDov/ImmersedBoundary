/**
 * @file PlainText.h
 * @ingroup cfd_solver
 * @brief Numbers and letters as plain text, which the messages, the reports and the configuration documents share.
 */

#ifndef CFDSOLVER_PLAINTEXT_H
#define CFDSOLVER_PLAINTEXT_H

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "math/XYZ.cuh"

namespace plain_text {

/// @return `text` in lower case.
inline std::string lowerCase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return text;
}

/// @return `value` written with up to `digits` significant digits and no trailing zeros.
inline std::string numberText(double value, int digits) {
    char text[32];
    std::snprintf(text, sizeof text, "%.*g", digits, value);
    return text;
}

/// @return `value` written with up to 15 significant digits and no trailing zeros, so that 0.4 reads as 0.4.
inline std::string numberText(double value) { return numberText(value, 15); }

/**
 * @param counts Cell counts, or grid intervals, along (x, y, z).
 * @param between The text that goes between two counts.
 * @return The counts joined by `between`: "30x20x40" for "x", and "30 x 20 x 40" for " x ".
 */
inline std::string countsText(const XYZ<int>& counts, const std::string& between) {
    return std::to_string(counts.x) + between + std::to_string(counts.y) + between + std::to_string(counts.z);
}

/// @return A grid size, or any cell counts, as text, such as "30x20x40".
inline std::string gridName(const XYZ<int>& counts) { return countsText(counts, "x"); }

/// @return Whether `letter` is the letter that a Fortran number writes its exponent with, d or D.
inline bool isFortranExponentLetter(char letter) { return letter == 'd' || letter == 'D'; }

/// @return The number that the characters from `begin` to `end` spell, if they spell nothing else and spell something.
inline std::optional<double> numberToTheEnd(const char* begin, const char* end) {
    if (begin == end) return std::nullopt;
    char* stop = nullptr;
    const double value = std::strtod(begin, &stop);
    if (stop != end) return std::nullopt;
    return value;
}

/// @return The number that the characters from `begin` to `end` spell, if they spell nothing else; a Fortran exponent letter, d or D, counts as e.
inline std::optional<double> numberOf(const char* begin, const char* end) {
    if (std::none_of(begin, end, isFortranExponentLetter)) return numberToTheEnd(begin, end);
    std::string spelling(begin, end);
    std::replace_if(spelling.begin(), spelling.end(), isFortranExponentLetter, 'e');
    return numberToTheEnd(spelling.c_str(), spelling.c_str() + spelling.size());
}

/// @return `text` without the spaces and tabs at either end.
inline std::string trimmed(const std::string& text) {
    const size_t first = text.find_first_not_of(" \t");
    if (first == std::string::npos) return "";
    return text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

/// @return Whether `lowerText`, which is in lower case, begins with `word` and then a bracket, which may stand after some spaces.
inline bool beginsWithWordAndBracket(const std::string& lowerText, const std::string& word) {
    if (lowerText.compare(0, word.size(), word) != 0) return false;
    const size_t next = lowerText.find_first_not_of(" \t", word.size());
    return next != std::string::npos && lowerText[next] == '(';
}

/**
 * @param text A text that begins with a word and a bracket.
 * @param form How the text is to be written, such as "range(start, stop, step)", for the refusal.
 * @return What stands between the first bracket of `text` and its last character, without the spaces at either end.
 * @throws std::invalid_argument if the last character is not a closing bracket.
 */
inline std::string insideTheBrackets(const std::string& text, const std::string& form) {
    if (text.back() != ')') throw std::invalid_argument("\"" + text + "\" has no closing bracket; write it as " + form + ".");
    const size_t open = text.find('(');
    return trimmed(text.substr(open + 1, text.size() - open - 2));
}

/// @return The pieces of `text` between its commas, each without the spaces at either end, and one more, empty, if the text ends with a comma; none for a text with nothing in it.
inline std::vector<std::string> piecesBetweenCommas(const std::string& text) {
    std::vector<std::string> pieces;
    std::istringstream stream(text);
    for (std::string piece; std::getline(stream, piece, ',');) pieces.push_back(trimmed(piece));
    if (!text.empty() && text.back() == ',') pieces.emplace_back();
    return pieces;
}

/// @return The finite number that `piece`, a part of `text`, spells.
/// @throws std::invalid_argument if it spells none, which says what `piece` is and what `text` it is a part of.
inline double finiteNumberIn(const std::string& piece, const std::string& text) {
    const std::optional<double> value = numberOf(piece.data(), piece.data() + piece.size());
    if (value && std::isfinite(*value)) return *value;
    const std::string what = piece.empty() ? "a number is missing" : "\"" + piece + "\" is not a finite number";
    throw std::invalid_argument("in \"" + text + "\", " + what + ".");
}

/// @return The count that the refusals of a form say in words, for two, three, four or five; the digits for another.
inline std::string countInWords(size_t count) {
    static const char* const words[] = {"zero", "one", "two", "three", "four", "five"};
    return count < 6 ? words[count] : std::to_string(count);
}

/// @throws std::invalid_argument if `found` is not `count`, saying how many numbers `form` takes and how many `text` gives, and `hint` after that, if it is not empty.
inline void requireCountOfPieces(size_t found, const std::string& text, const std::string& form, size_t count, const std::string& hint) {
    if (found == count) return;
    throw std::invalid_argument(form + " takes " + countInWords(count) + " numbers, but \"" + text + "\" gives " + std::to_string(found) + "." + (hint.empty() ? "" : " " + hint));
}

/**
 * @param text A text that begins with a word and a bracket, such as "range(1, 10, 2)".
 * @param form How the text is to be written, such as "range(start, stop, step)", for the refusals.
 * @param count How many numbers the text must give inside its brackets, separated by commas.
 * @param hint A sentence that follows the refusal of a text with the wrong count; empty for none.
 * @return The numbers, in order.
 * @throws std::invalid_argument saying what is wrong, if the text has no closing bracket, gives another count of numbers, or gives a piece that is not a finite number.
 */
inline std::vector<double> numbersInBrackets(const std::string& text, const std::string& form, size_t count, const std::string& hint) {
    const std::vector<std::string> pieces = piecesBetweenCommas(insideTheBrackets(text, form));
    requireCountOfPieces(pieces.size(), text, form, count, hint);
    std::vector<double> numbers;
    for (const std::string& piece : pieces) numbers.push_back(finiteNumberIn(piece, text));
    return numbers;
}

/// @return What follows the last dot of `path`, such as "grashof" for "physics.grashof"; all of `path` if it has no dot.
inline std::string lastPartOf(const std::string& path) { return path.substr(path.rfind('.') + 1); }

/// @return What comes before the last dot of `path`, such as "physics" for "physics.grashof"; all of `path` if it has no dot.
inline std::string allButLastPartOf(const std::string& path) { return path.substr(0, path.rfind('.')); }

/// @return `names` one after another with `separator` between them, such as "a; b; c" for "; "; an empty string for no name.
inline std::string joinedBy(const std::vector<std::string>& names, const std::string& separator) {
    std::string text;
    for (const std::string& name : names) text += (text.empty() ? "" : separator) + name;
    return text;
}

/// @return `names` one after another with ", " between them, such as "a, b, c"; an empty string for no name.
inline std::string commaSeparated(const std::vector<std::string>& names) { return joinedBy(names, ", "); }

/// @return The lists one after another as one list.
template<typename Item>
std::vector<Item> concatenated(std::initializer_list<std::vector<Item>> lists) {
    std::vector<Item> all;
    for (const std::vector<Item>& list : lists) all.insert(all.end(), list.begin(), list.end());
    return all;
}

/// @return What the parts make when they are written one after another as a stream writes them: a number with up to six significant digits.
template<typename... Parts>
std::string textOf(const Parts&... parts) {
    std::ostringstream text;
    (text << ... << parts);
    return text.str();
}

/// @return `names` as a sentence lists them: "a", "a and b", or "a, b and c"; an empty string for no name.
inline std::string listedWithAnd(const std::vector<std::string>& names) {
    std::string text;
    for (size_t index = 0; index < names.size(); ++index) text += (index == 0 ? "" : (index + 1 == names.size() ? " and " : ", ")) + names[index];
    return text;
}

/// @return One text for each of `numbers`, in their order, such as "0" and "1" for 0 and 1: the names that commaSeparated() joins.
template<typename Numbers>
std::vector<std::string> numbersAsText(const Numbers& numbers) {
    std::vector<std::string> names;
    for (const auto number : numbers) names.push_back(std::to_string(number));
    return names;
}

}  // namespace plain_text

#endif  // CFDSOLVER_PLAINTEXT_H
