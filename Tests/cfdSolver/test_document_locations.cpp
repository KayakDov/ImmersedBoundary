/**
 * @file test_document_locations.cpp
 * @brief GoogleTest verification that the document of cfdSolver is in the folder docs/cfdSolver of the project, that the guide and the reference that
 * it replaced are gone, and that the places which it and the top-level README name are places that exist.
 *
 * The document is the README, which says how to compile and run the program, where the JSON files that already exist are, and what every setting does.
 * It was once three documents in cfdSolver's source folder, and a path written in prose is the first thing to go out of date when files move, so these
 * tests read the document and look for every place in the project that it names.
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
    static const std::vector<std::string> names = {"README_Alex_CFD_ENGINE.md"};
    return names;
}

/// @return The names of the documents that the README replaced, which must be found nowhere.
const std::vector<std::string>& theDocumentsTheReadmeReplaced() {
    static const std::vector<std::string> names = {"CONFIG_GUIDE.md", "CONFIG_REFERENCE.md"};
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

/// The README is in the folder docs/cfdSolver of the project.
TEST(DocumentLocationsTest, TheDocumentsAreInTheDocsFolder) {
    for (const std::string& name : theDocuments())
        EXPECT_FALSE(textOf(documentsFolder() / name).empty()) << name << " should be in " << documentsFolder();
}

/// It is not in the folder of the source, where it used to be: a second copy would drift from the first.
TEST(DocumentLocationsTest, NoneOfTheDocumentsIsLeftBesideTheSource) {
    for (const std::string& name : theDocuments())
        EXPECT_FALSE(fs::exists(sourceFolder() / name)) << name << " is in " << sourceFolder() << ", where it should not be";
}

/// The guide and the reference that the README replaced are in neither folder: a second description of the settings is a second place for them to be wrong.
TEST(DocumentLocationsTest, TheGuideAndTheReferenceThatTheReadmeReplacedAreGone) {
    for (const std::string& name : theDocumentsTheReadmeReplaced()) {
        EXPECT_FALSE(fs::exists(documentsFolder() / name)) << name << " is in " << documentsFolder() << ", where it should not be";
        EXPECT_FALSE(fs::exists(sourceFolder() / name)) << name << " is in " << sourceFolder() << ", where it should not be";
    }
}

/// Every place that the documents name in their prose exists, written as a reader would follow it, from the project root.
TEST(DocumentLocationsTest, EveryPlaceTheDocumentsNameExists) {
    size_t named = 0;
    for (const std::string& name : theDocuments())
        for (const std::string& place : placesNamedIn(textOf(documentsFolder() / name))) {
            EXPECT_TRUE(fs::exists(projectRoot() / place)) << name << " names " << place << ", which is not in the project";
            ++named;
        }
    EXPECT_GE(named, 3u) << "the README names the two default files and the script that times the placements; the reading of it has probably gone wrong";
}

/// Every link of the top-level README that leads into the project leads to a file or folder that exists.
TEST(DocumentLocationsTest, EveryLinkOfTheTopLevelReadmeLeadsToAPlaceThatExists) {
    const std::vector<std::string> links = linksOfTheTopLevelReadme();
    for (const std::string& link : links)
        EXPECT_TRUE(fs::exists(projectRoot() / link)) << "README.md links to " << link << ", which is not in the project";
    EXPECT_GE(links.size(), 1u) << "the top-level README links to the README of the solver; the reading of it has probably gone wrong";
}

/// The top-level README sends readers who want the solver to the README of the solver, in the folder of the documents.
TEST(DocumentLocationsTest, TheTopLevelReadmeSendsReadersToTheSolversReadmeInTheDocsFolder) {
    const std::vector<std::string> links = linksOfTheTopLevelReadme();
    for (const std::string& name : theDocuments())
        EXPECT_NE(std::find(links.begin(), links.end(), "docs/cfdSolver/" + name), links.end()) << "README.md should link to docs/cfdSolver/" << name;
    for (const std::string& name : theDocumentsTheReadmeReplaced())
        EXPECT_EQ(std::find(links.begin(), links.end(), "docs/cfdSolver/" + name), links.end()) << "README.md links to docs/cfdSolver/" << name << ", which is gone";
}
