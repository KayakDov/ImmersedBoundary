/**
 * @file test_golden_paths.cpp
 * @brief GoogleTest verification that the golden-value test finds Alex's Fortran project from the place of the tests inside the project,
 * so that it looks in the same place on every computer that has the project, whatever folder the project is in.
 *
 * What these tests cannot say is whether the Fortran program has been built: it is not checked in, and the golden test itself reports that.
 */
#include <gtest/gtest.h>

#include "GoldenSupport.h"

namespace {

using namespace cfd_golden;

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
