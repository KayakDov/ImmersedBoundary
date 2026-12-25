/**
 * @file TestMain.cpp
 * @brief The entry point of the unit-test binary. It prints one line first, so that a run that dies while the CUDA libraries load still shows that
 * the binary started, and it ends a run on a computer that has no GPU that CUDA can use before the first test, with a message that says so.
 *
 * A request only to list the tests, which is what the build makes of every test program, needs no GPU and is met on any computer.
 */

#include <gtest/gtest.h>

#include <iostream>
#include <string_view>

#include "FileActions.h"

namespace {

/// @return Whether the program is asked only to list its tests.
bool asksOnlyToListTheTests(int argc, char **argv) {
    for (int argument = 1; argument < argc; ++argument)
        if (std::string_view(argv[argument]).rfind("--gtest_list_tests", 0) == 0) return true;
    return false;
}

}

int main(int argc, char **argv) {

    std::cout << "--- DIAGNOSTIC: Test Binary Starting ---" << std::endl;
    const bool onlyLists = asksOnlyToListTheTests(argc, argv);
    testing::InitGoogleTest(&argc, argv);
    const int gpuStatus = onlyLists ? 0 : checkForAGpu();

    return gpuStatus != 0 ? gpuStatus : RUN_ALL_TESTS();
}
