/**
 * @file TestMain.cpp
 * @brief The entry point of the unit-test binary. It prints one line first, so that a run that dies while the CUDA libraries load still shows that
 * the binary started.
 */

#include <gtest/gtest.h>

#include <iostream>

int main(int argc, char **argv) {

    std::cout << "--- DIAGNOSTIC: Test Binary Starting ---" << std::endl;
    testing::InitGoogleTest(&argc, argv);

    return RUN_ALL_TESTS();
}
