/**
 * @file MainGoldenPathsTest.cpp
 * @brief GoogleTest verification that the golden-value test finds Alex's Fortran project from the place of the tests inside the project,
 * so that it looks in the same place on every computer that has the project, whatever folder the project is in.
 *
 * What these tests cannot say is whether the Fortran program has been built: it is not checked in, and the golden test itself reports that.
 */
#include <gtest/gtest.h>

#include <fstream>
#include <iterator>
#include <string>

#include "GoldenSupport.h"

namespace {

using namespace cfd_golden;

/// @return The text of a file of the project, which is empty where the file cannot be opened, so that a test that looks for words in it fails.
std::string textOfProjectFile(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/// @return Whether `text` holds `part`.
bool holds(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

/// @return `path` as it is written from the project root, which is the same on every computer.
fs::path fromTheProjectRoot(const fs::path& path) {
    return path.lexically_relative(projectRoot());
}

} // namespace

/// The two folders below the root of the project are where the tests live, so the root is the folder that holds the top-level CMakeLists.txt.
TEST(GoldenPathsTest, TheProjectRootIsTheFolderThatHoldsTheTopLevelCMakeLists) {
    EXPECT_TRUE(fs::is_regular_file(projectRoot() / "CMakeLists.txt")) << "not the project root: " << projectRoot();
}

/// The Fortran project and the Conv.dat that the golden test renders its inputs from are checked in, so they are found on any checkout.
TEST(GoldenPathsTest, TheFortranProjectAndItsBaseConvDatAreFoundInsideTheProject) {
    EXPECT_TRUE(fs::is_regular_file(fortranProjectFolder() / "CMakeLists.txt")) << fortranProjectFolder();
    EXPECT_TRUE(fs::is_regular_file(fortranBaseConvDat())) << fortranBaseConvDat();
}

/// Written from the project root, the Fortran program's place does not name a user, a computer or the folder that the project was cloned into.
TEST(GoldenPathsTest, TheFortranProgramIsLookedForInTheBuildFolderOfTheFortranProjectWhateverTheProjectsOwnFolder) {
    EXPECT_EQ(fromTheProjectRoot(fortranExecutable()), fs::path("Alex Code") / "CFDSolverModified" / "cmake-build-debug" / "CFDSolver");
    EXPECT_EQ(fromTheProjectRoot(fortranBaseConvDat()), fs::path("Alex Code") / "CFDSolverModified" / "Conv.dat");
}

/// Every place that the golden test looks in is inside the project, none above it.
TEST(GoldenPathsTest, EveryPathStartsInsideTheProjectRoot) {
    for (const fs::path& path : {fortranProjectFolder(), fortranExecutable(), fortranBaseConvDat()})
        EXPECT_NE(fromTheProjectRoot(path).begin()->string(), "..") << path;
}

/// The golden test, when it cannot find the Fortran program, names a command with no flags, and the top-level project defines the target that the command names.
TEST(GoldenPathsTest, TheCommandThatBuildsTheFortranProgramNamesATargetTheTopLevelProjectDefines) {
    const std::string topLevel = textOfProjectFile(projectRoot() / "CMakeLists.txt");
    ASSERT_FALSE(topLevel.empty());
    EXPECT_TRUE(holds(topLevel, "add_custom_target(fortran_reference"));
    EXPECT_TRUE(holds(fortranBuildCommand(), "--target fortran_reference"));
    EXPECT_FALSE(holds(fortranBuildCommand(), "-D")) << "the command takes no flags";
}

/// The target builds the program that the golden test runs, into the folder where the golden test looks for it, from the Fortran project that is checked in.
TEST(GoldenPathsTest, TheTargetBuildsTheProgramInTheFolderWhereTheGoldenTestLooksForIt) {
    const std::string topLevel = textOfProjectFile(projectRoot() / "CMakeLists.txt");
    const std::string buildFolder = fortranExecutable().parent_path().filename().string();
    EXPECT_TRUE(holds(topLevel, "/" + buildFolder + "\"")) << "the target builds into " << buildFolder;
    EXPECT_TRUE(holds(topLevel, "--target " + fortranExecutable().filename().string())) << "the target builds the program " << fortranExecutable().filename();
    EXPECT_TRUE(holds(topLevel, fromTheProjectRoot(fortranProjectFolder()).generic_string())) << "the target builds the project in " << fortranProjectFolder();
}

/// The Fortran project builds against the library that the top-level build has just made, because the target gives it that library's folder and the project takes it.
TEST(GoldenPathsTest, TheFortranProjectUsesTheLibraryFolderThatTheTargetGivesIt) {
    const std::string topLevel = textOfProjectFile(projectRoot() / "CMakeLists.txt");
    const std::string fortran = textOfProjectFile(fortranProjectFolder() / "CMakeLists.txt");
    ASSERT_FALSE(fortran.empty());
    EXPECT_TRUE(holds(topLevel, "-DDEP_LIB_DIR=$<TARGET_FILE_DIR:CudaBandedLib>"));
    EXPECT_TRUE(holds(fortran, "if(DEFINED DEP_LIB_DIR)")) << "a folder that is given is used before the Fortran project chooses one";
}

/// Nothing that builds the project names a folder of one person's computer, which is what made the golden test fail anywhere but the computer it was written on.
TEST(GoldenPathsTest, TheTopLevelCMakeListsNamesNoFolderOfAnyonesComputer) {
    const std::string topLevel = textOfProjectFile(projectRoot() / "CMakeLists.txt");
    ASSERT_FALSE(topLevel.empty());
    for (const char* home : {"/home/", "/Users/", "C:\\Users", "C:/Users"}) EXPECT_FALSE(holds(topLevel, home)) << home;
}
