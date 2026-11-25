#pragma once

#include <sstream>
#include <string>
#include <vector>

/**
 * @file
 * What the tests of the shipped documents need to read a table out of a Markdown file. The README and the guide each say where a
 * setting, a file or a command is in a table whose first column names it, and a test that only looked for the name somewhere in the
 * text would pass when the table lost its row but a sentence further down still used the name.
 */
namespace markdown_tables {

/**
 * @param markdown The text of a Markdown file.
 * @return The rows of its tables, each as the whole line: the lines that begin with a bar.
 */
inline std::vector<std::string> rowsOf(const std::string& markdown) {
    std::vector<std::string> rows;
    std::istringstream in(markdown);
    std::string line;
    while (std::getline(in, line))
        if (!line.empty() && line.front() == '|') rows.push_back(line);
    return rows;
}

/**
 * @param row A row of a table, as the whole line.
 * @return The row's first cell, from the bar that begins the line to the bar that ends the cell, neither included.
 */
inline std::string firstCellOf(const std::string& row) {
    const size_t end = row.find('|', 1);
    return row.substr(1, end == std::string::npos ? std::string::npos : end - 1);
}

/**
 * @param markdown The text of a Markdown file.
 * @param name What a first cell is to contain, such as a setting's name in the backquotes that the documents put it in.
 * @return The rows of the file's tables whose first cell contains `name`.
 */
inline std::vector<std::string> rowsWhoseFirstCellContains(const std::string& markdown, const std::string& name) {
    std::vector<std::string> found;
    for (const std::string& row : rowsOf(markdown))
        if (firstCellOf(row).find(name) != std::string::npos) found.push_back(row);
    return found;
}

} // namespace markdown_tables
