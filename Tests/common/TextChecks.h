#ifndef CUDABANDED_TEXTCHECKS_H
#define CUDABANDED_TEXTCHECKS_H

/**
 * @file TextChecks.h
 * @brief What the tests ask of the text that a program prints, and the text of numbers that they write.
 */

#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace test_text {

/// @return Whether `text` contains `part`.
inline bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

/// @return `text` with every run of white space made into one space, so that a phrase can be looked for where a report broke a line in it.
inline std::string flat(const std::string& text) {
    std::istringstream words(text);
    std::string word, joined;
    while (words >> word) joined += (joined.empty() ? "" : " ") + word;
    return joined;
}

/// @return The words of `line`: its pieces between white space, in order; none for a line that holds nothing but white space.
inline std::vector<std::string> wordsOf(const std::string& line) {
    std::istringstream in(line);
    std::vector<std::string> words;
    for (std::string word; in >> word;) words.push_back(word);
    return words;
}

/// @return How many times `part` occurs in `text`, not counting overlaps.
inline int occurrences(const std::string& text, const std::string& part) {
    int count = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++count;
    return count;
}

/// @return A number as text with the 17 significant digits that give the same double back.
inline std::string exactText(double value) {
    char text[40];
    std::snprintf(text, sizeof text, "%.17g", value);
    return text;
}

}  // namespace test_text

#endif  // CUDABANDED_TEXTCHECKS_H
