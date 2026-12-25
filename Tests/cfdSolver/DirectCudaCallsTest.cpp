/**
 * @file DirectCudaCallsTest.cpp
 * @brief GoogleTest verification that the project asks the library's tools for what they do, and not CUDA: a thread is moved to a GPU only by GpuIndex, and the code of the solver and of the
 * ODE solvers leaves the questions about the GPUs to GpuSystem, and memory, streams, events and the CUDA libraries to the arrays and the handles of the library.
 *
 * The tests read the source files, so a call that is added later is found at once, on a computer with a GPU and on one without.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/ProjectFiles.h"

namespace {

namespace fs = std::filesystem;
using test_project::projectRoot;

/// @brief A name of the CUDA runtime or of a CUDA library that code must not call, and the tool of the library that does what the name does.
struct ForbiddenName {
    std::string name;  ///< The name, or the start of a family of names such as cudaMemcpy, cudaMemcpyAsync and cudaMemcpyDeviceToHost.
    std::string tool;  ///< What to use instead.
};

/// What moves a thread to a GPU; GpuIndex remembers where each thread is, and is right only if nothing else moves one.
const ForbiddenName kSetDevice = {"cudaSetDevice", "GpuIndex(device).switchDevice(), or GpuIndex::switchDevice(device, action) to run an action on the GPU and come back"};

/// @return The names that the code of the solver and of the ODE solvers must not call, because the arrays and the handles of the library do what they do.
const std::vector<ForbiddenName>& namesTheLibraryHasToolsFor() {
    static const std::vector<ForbiddenName> names = {
        kSetDevice,
        {"cudaGetDeviceCount", "GpuSystem::instance().count()"},
        {"cudaGetDevice(", "GpuSystem::instance().current()"},
        {"cudaGetDeviceProperties", "GpuSystem::instance().nameOf()"},
        {"cudaMemGetInfo", "GpuSystem::instance().memoryOf()"},
        {"cudaDeviceCanAccessPeer", "GpuSystem::instance().canRead()"},
        {"cudaDeviceEnablePeerAccess", "GpuSystem::instance().allowReading()"},
        {"cudaMalloc", "the arrays of deviceArrays (Vec, Mat, Tensor, SimpleArray)"},
        {"cudaFree", "the arrays of deviceArrays, which free their own memory"},
        {"cudaMemcpy", "the arrays of deviceArrays: set(), get() and copy"},
        {"cudaMemset", "the arrays of deviceArrays"},
        {"cudaDeviceSynchronize", "Handle::synch() or Handles::synch()"},
        {"cudaStreamCreate", "Handle, which makes and owns a stream"},
        {"cudaStreamSynchronize", "Handle::synch()"},
        {"cudaStreamDestroy", "Handle, which owns its stream"},
        {"cudaStreamWaitEvent", "Handle and Event"},
        {"cudaEvent", "Event"},
        {"cublas", "the arrays and the handles of deviceArrays"},
        {"cusolver", "the arrays and the handles of deviceArrays"},
        {"cusparse", "the arrays and the handles of deviceArrays"},
    };
    return names;
}

/// The one file that calls cudaSetDevice() is the one that remembers where every thread is.
const std::string kGpuIndexSource = "src/deviceArrays/defFiles/GpuIndex.cu";

/// This file, which has the names in it in order to look for them.
const std::string kThisFile = "Tests/cfdSolver/DirectCudaCallsTest.cpp";

/// @return Whether `path` is a file of source code.
bool isSource(const fs::path& path) {
    const std::string extension = path.extension().string();
    return extension == ".h" || extension == ".hpp" || extension == ".cuh" || extension == ".cu" || extension == ".cpp";
}

/// @return What a line of source code does, which is the line without its comment; a line that begins a comment of several lines, or goes on in one, counts as no code.
std::string codeOf(const std::string& line) {
    const size_t first = line.find_first_not_of(" \t");
    if (first == std::string::npos || line[first] == '*' || line.compare(first, 2, "/*") == 0) return "";
    return line.substr(0, line.find("//"));
}

/// @return The path of `path` from the project root.
std::string fromTheProjectRoot(const fs::path& path) { return fs::relative(path, projectRoot()).string(); }

/// @return The places in the file at `path` where code contains `name`, each written file:line, with the file from the project root.
std::vector<std::string> placesCalling(const fs::path& path, const std::string& name) {
    std::vector<std::string> places;
    std::ifstream in(path);
    size_t number = 0;
    for (std::string line; std::getline(in, line);) {
        ++number;
        if (codeOf(line).find(name) != std::string::npos) places.push_back(fromTheProjectRoot(path) + ":" + std::to_string(number));
    }
    return places;
}

/// @return The source files under `folder`, which is written from the project root, except the files in `exceptions`, which are written from it too.
std::vector<fs::path> sourcesUnder(const std::string& folder, const std::vector<std::string>& exceptions) {
    std::vector<fs::path> sources;
    for (const fs::directory_entry& entry : fs::recursive_directory_iterator(projectRoot() / folder)) {
        const bool excepted = std::find(exceptions.begin(), exceptions.end(), fromTheProjectRoot(entry.path())) != exceptions.end();
        if (entry.is_regular_file() && isSource(entry.path()) && !excepted) sources.push_back(entry.path());
    }
    return sources;
}

/// @return A line for each place in the source files under `folders` that calls `forbidden`, which says what to use; empty if there is none.
std::string callsOf(const ForbiddenName& forbidden, const std::vector<std::string>& folders, const std::vector<std::string>& exceptions) {
    std::string message;
    for (const std::string& folder : folders)
        for (const fs::path& source : sourcesUnder(folder, exceptions))
            for (const std::string& place : placesCalling(source, forbidden.name)) message += "\n  " + place + " calls " + forbidden.name + ": use " + forbidden.tool + " in its place";
    return message;
}

}  // namespace

TEST(DirectCudaCallsTest, OnlyGpuIndexMovesAThreadToAGpu) {
    ASSERT_TRUE(fs::is_regular_file(projectRoot() / kGpuIndexSource)) << "not the project root, or GpuIndex moved: " << projectRoot();
    EXPECT_EQ(callsOf(kSetDevice, {"src", "Tests"}, {kGpuIndexSource, kThisFile}), "")
        << "a thread that is moved behind the back of GpuIndex is on another GPU than GpuIndex believes, and its next switchDevice() to the GPU it believes in does nothing";
}

TEST(DirectCudaCallsTest, TheSolverAndTheOdeSolversLeaveTheGpusMemoryStreamsAndTheCudaLibrariesToTheLibrary) {
    ASSERT_TRUE(fs::is_directory(projectRoot() / "src" / "cfdSolver")) << "not the project root: " << projectRoot();
    for (const ForbiddenName& forbidden : namesTheLibraryHasToolsFor()) EXPECT_EQ(callsOf(forbidden, {"src/cfdSolver", "src/ODE"}, {}), "") << "in the code of the solver and the ODE solvers";
}
