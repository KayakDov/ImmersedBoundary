/**
 * @file test_document_locations.cpp
 * @brief GoogleTest verification that the documents of cfdSolver are in the folder docs/cfdSolver of the project, and that the places which
 * they and the top-level README name are places that exist.
 *
 * The documents are the README that says how to build and run the program, the guide to the JSON file and the reference of every setting.
 * They were once in cfdSolver's source folder, and a path written in prose is the first thing to go out of date when files move, so these
 * tests read the documents and look for every place in the project that they name.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "GoldenSupport.h"

namespace {

using namespace cfd_golden;

/// @return The names of the documents of cfdSolver, which ship in the folder docs/cfdSolver of the project.
const std::vector<std::string>& theDocuments() {
    static const std::vector<std::string> names = {"README_Alex_CFD_ENGINE.md", "CONFIG_GUIDE.md", "CONFIG_REFERENCE.md"};
    return names;
}

/// @return The folder of the documents of cfdSolver.
fs::path documentsFolder() { return projectRoot() / "docs" / "cfdSolver"; }

/// @return The folder of the source of cfdSolver, where the documents used to be.
fs::path sourceFolder() { return projectRoot() / "src" / "cfdSolver"; }

/// @return The text of a file, which is empty where the file cannot be opened, so that a test that looks for words in it fails.
std::string textOf(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/// @return Whether the line opens or closes a fenced block of code.
bool isFence(const std::string& line) { return line.rfind("```", 0) == 0; }

/// @return The lines of `text` that are not in a fenced block of code, each followed by a newline.
std::string proseOf(const std::string& text) {
    std::istringstream lines(text);
    std::string prose;
    bool inBlock = false;
    for (std::string line; std::getline(lines, line);) {
        if (isFence(line)) inBlock = !inBlock;
        else if (!inBlock) prose += line + "\n";
    }
    return prose;
}

/// @return The text between each pair of backticks in `prose`.
std::vector<std::string> codeSpansOf(const std::string& prose) {
    std::vector<std::string> spans;
    size_t open = prose.find('`');
    while (open != std::string::npos) {
        const size_t close = prose.find('`', open + 1);
        if (close == std::string::npos) break;
        spans.push_back(prose.substr(open + 1, close - open - 1));
        open = prose.find('`', close + 1);
    }
    return spans;
}

/// @return The words of `text`, which are separated by white space.
std::vector<std::string> wordsOf(const std::string& text) {
    std::istringstream in(text);
    return std::vector<std::string>(std::istream_iterator<std::string>(in), std::istream_iterator<std::string>());
}

/// @return `word` without the marks after a name that belong to the sentence around it: a full stop, a comma, a colon, a semicolon or a closing bracket.
std::string withoutTrailingMarks(std::string word) {
    while (!word.empty() && std::string(".,:;)").find(word.back()) != std::string::npos) word.pop_back();
    return word;
}

/**
 * @return The first parts of the places in the project that a document may name, each written from the project root. The folder exampleConfigs
 * is among them although it is not in the project root: it was beside the documents, so a document that still names it from there, without
 * src/cfdSolver before it, points nowhere.
 */
const std::set<std::string>& firstPartsOfPlaces() {
    static const std::set<std::string> names = {"src", "Tests", "docs", "exampleConfigs"};
    return names;
}

/// @return Whether `word` names a place in the project: it begins with one of the first parts, and it is a name, not a pattern with a star, an angle bracket, a dollar sign or an ellipsis in it.
bool namesAPlace(const std::string& word) {
    const bool isPattern = word.find_first_of("*<>$") != std::string::npos || word.find("...") != std::string::npos;
    return !isPattern && firstPartsOfPlaces().count(word.substr(0, word.find('/'))) > 0;
}

/// @return The places in the project that the prose of `document` names in spans of code, each as it is written.
std::vector<std::string> placesNamedIn(const std::string& document) {
    std::vector<std::string> places;
    for (const std::string& span : codeSpansOf(proseOf(document)))
        for (const std::string& word : wordsOf(span))
            if (namesAPlace(withoutTrailingMarks(word))) places.push_back(withoutTrailingMarks(word));
    return places;
}

/// @return The targets of the Markdown links in `prose` that lead into the project: web addresses and places on the same page are left out, and so is a #section after a file.
std::vector<std::string> linksIntoTheProject(const std::string& prose) {
    std::vector<std::string> targets;
    for (size_t at = prose.find("]("); at != std::string::npos; at = prose.find("](", at + 2)) {
        const size_t close = prose.find(')', at);
        if (close == std::string::npos) break;
        const std::string target = prose.substr(at + 2, close - at - 2);
        if (target.rfind("http", 0) != 0 && target.rfind('#', 0) != 0) targets.push_back(target.substr(0, target.find('#')));
    }
    return targets;
}

/// @return The links of the top-level README that lead into the project.
std::vector<std::string> linksOfTheTopLevelReadme() { return linksIntoTheProject(proseOf(textOf(projectRoot() / "README.md"))); }

} // namespace

/// The three documents are in the folder docs/cfdSolver of the project.
TEST(DocumentLocationsTest, TheDocumentsAreInTheDocsFolder) {
    for (const std::string& name : theDocuments())
        EXPECT_FALSE(textOf(documentsFolder() / name).empty()) << name << " should be in " << documentsFolder();
}

/// None of them is left in the folder of the source, where they used to be: a second copy would drift from the first.
TEST(DocumentLocationsTest, NoneOfTheDocumentsIsLeftBesideTheSource) {
    for (const std::string& name : theDocuments())
        EXPECT_FALSE(fs::exists(sourceFolder() / name)) << name << " is in " << sourceFolder() << ", where it should not be";
}

/// Every place that the documents name in their prose exists, written as a reader would follow it, from the project root.
TEST(DocumentLocationsTest, EveryPlaceTheDocumentsNameExists) {
    size_t named = 0;
    for (const std::string& name : theDocuments())
        for (const std::string& place : placesNamedIn(textOf(documentsFolder() / name))) {
            EXPECT_TRUE(fs::exists(projectRoot() / place)) << name << " names " << place << ", which is not in the project";
            ++named;
        }
    EXPECT_GE(named, 6u) << "the documents name several places; the reading of them has probably gone wrong";
}

/// Every link of the top-level README that leads into the project leads to a file or folder that exists.
TEST(DocumentLocationsTest, EveryLinkOfTheTopLevelReadmeLeadsToAPlaceThatExists) {
    const std::vector<std::string> links = linksOfTheTopLevelReadme();
    for (const std::string& link : links)
        EXPECT_TRUE(fs::exists(projectRoot() / link)) << "README.md links to " << link << ", which is not in the project";
    EXPECT_GE(links.size(), 2u) << "the top-level README links to the documents of the solver; the reading of it has probably gone wrong";
}

/// The top-level README sends readers who want the solver to the README of the solver, and to the reference of its settings, in the folder of the documents.
TEST(DocumentLocationsTest, TheTopLevelReadmeSendsReadersToTheSolversDocumentsInTheDocsFolder) {
    const std::vector<std::string> links = linksOfTheTopLevelReadme();
    for (const char* name : {"README_Alex_CFD_ENGINE.md", "CONFIG_REFERENCE.md"})
        EXPECT_NE(std::find(links.begin(), links.end(), "docs/cfdSolver/" + std::string(name)), links.end()) << "README.md should link to docs/cfdSolver/" << name;
}
