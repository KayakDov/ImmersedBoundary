/**
 * @file NoGpuTest.cpp
 * @brief Tests that the programs of the project that need a GPU stop at once, with a message that says so, on a computer that has none, and that what needs none still works there.
 *
 * A computer without a GPU is made by starting the program with CUDA_VISIBLE_DEVICES=-1, which leaves CUDA no GPU to count, so these tests run on any computer that has one.
 */
#include <gtest/gtest.h>

#include <sys/wait.h>

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "GoldenSupport.h"

namespace {

/// @brief What a program printed, standard output and standard error together, and what it returned.
struct Finished {
    int status;         ///< What the program returned, or -1 if it did not return.
    std::string output; ///< What it printed.
};

/// @return Everything that the pipe holds, until it ends.
std::string readAll(FILE* pipe) {
    std::string text;
    char buffer[4096];
    while (const size_t got = std::fread(buffer, 1, sizeof buffer, pipe)) text.append(buffer, got);
    return text;
}

/**
 * @param program The program to start.
 * @param arguments What it is given, as the shell reads them.
 * @return What the program printed and returned when it was started with CUDA_VISIBLE_DEVICES=-1.
 */
Finished runWithoutAGpu(const std::filesystem::path& program, const std::string& arguments) {
    FILE* pipe = popen(("CUDA_VISIBLE_DEVICES=-1 " + cfd_golden::shellQuote(program) + " " + arguments + " 2>&1").c_str(), "r");
    if (!pipe) throw std::runtime_error("Cannot start " + program.string());
    const std::string text = readAll(pipe);
    const int status = pclose(pipe);
    return Finished{WIFEXITED(status) ? WEXITSTATUS(status) : -1, text};
}

/// @return Whether the text names the lack of a GPU.
bool saysThereIsNoGpu(const std::string& text) { return text.find("no GPU") != std::string::npos; }

}

/// @brief cfdSolver, given a file, says that there is no GPU and returns 3 before it reads the file, which here does not exist: reading it would have given a different message and 1.
TEST(NoGpu, CfdSolverStopsAtOnceWithAMessage) {
    const Finished run = runWithoutAGpu(CFD_CPP_EXE, "no_such_file.json");
    EXPECT_EQ(run.status, 3) << run.output;
    EXPECT_TRUE(saysThereIsNoGpu(run.output)) << run.output;
}

/// @brief What needs no GPU still works without one: cfdSolver prints its usage and returns 0.
TEST(NoGpu, CfdSolverStillPrintsItsUsage) {
    const Finished run = runWithoutAGpu(CFD_CPP_EXE, "--help");
    EXPECT_EQ(run.status, 0) << run.output;
    EXPECT_FALSE(saysThereIsNoGpu(run.output)) << run.output;
}

/// @brief The program that runs the tests returns 3 with the message before it starts any test, which is what a person at a computer without a GPU is to see, not a list of skipped tests.
TEST(NoGpu, TheTestProgramReturnsAtOnceWithAMessageAndStartsNoTest) {
    const Finished run = runWithoutAGpu(std::filesystem::read_symlink("/proc/self/exe"), "--gtest_filter=GpuSystemAnywhere.CountsTheGpusThatCudaCounts");
    EXPECT_EQ(run.status, 3) << run.output;
    EXPECT_TRUE(saysThereIsNoGpu(run.output)) << run.output;
    EXPECT_EQ(run.output.find("[ RUN"), std::string::npos) << run.output;
}

/// @brief The build asks the test program only to list its tests, which needs no GPU, so a computer without one can still make and list them.
TEST(NoGpu, TheTestProgramStillListsItsTests) {
    const Finished run = runWithoutAGpu(std::filesystem::read_symlink("/proc/self/exe"), "--gtest_list_tests");
    EXPECT_EQ(run.status, 0) << run.output;
    EXPECT_NE(run.output.find("GpuSystemAnywhere."), std::string::npos) << run.output;
}
