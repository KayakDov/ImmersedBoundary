/**
 * @file PhasePortrait3dTest.cu
 * @brief Tests for the VTK phase-portrait viewer (src/ODE/PhasePortrait3d.h) and for the trajectories that it draws
 * (src/ODE/TimeSequence.h, src/ODE/Lorenz.cuh). Suite: ODETrajectory.
 *
 * This is the only test file that needs VTK. CMake leaves it out where VTK is not found, and the other tests in this folder still build.
 */

#include "ODE/Lorenz.cuh"
#include "ODE/PhasePortrait3d.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/handle.h"
#include "math/Real3d.h"

#include <gtest/gtest.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>
#if defined(__unix__)
#include <fcntl.h>
#include <unistd.h>
#endif

/**
 * Draws the curves in one window and returns when the window is closed, or after
 * closeAfterSeconds when that is positive. Uses no CUDA call.
 */
static void showCurves(const std::vector<std::vector<double>>& curves, const XYZ<double>* colors, double closeAfterSeconds) {
    PhasePortrait<double> portrait("Lorenz trajectory test", closeAfterSeconds);
    for (size_t i = 0; i < curves.size(); ++i) portrait.draw(curves[i], colors[i]);
    portrait.show();
}

#if defined(__unix__)
/**
 * @brief Runs in the viewer process that the test forks: shows the curves, makes no CUDA call, which that process must not, and ends the process.
 * @param curves The curves to draw.
 * @param colors One colour for each curve.
 * @param closeAfterSeconds As for showCurves.
 */
[[noreturn]] static void showCurvesInViewerProcess(const std::vector<std::vector<double>>& curves, const XYZ<double>* colors, double closeAfterSeconds) {
    setsid();
    const int null = open("/dev/null", O_RDWR);
    dup2(null, 0);
    dup2(null, 1);
    dup2(null, 2);
    try {
        showCurves(curves, colors, closeAfterSeconds);
    } catch (...) {
    }
    _exit(0);
}
#endif

/**
 * @brief Checks trajectory creation and optionally opens its VTK window.
 *
 * Verifies the initial point, finite coordinates, and nonstationary motion.
 * This is a smoke test, not a numerical convergence test.
 *
 * Each curve is generated with TimeSequence::trajectory() into one shared
 * matrix and copied to the host, so the matrix is reused for the second one.
 *
 * The interactive window is only opened when SHOW_LORENZ_PORTRAIT=1 is set
 * in the environment (set by CMake's SHOW_LORENZ_PORTRAIT option when run
 * via ctest -- see CMakeLists.txt). It defaults to skipped, not shown, when
 * the variable is absent entirely, since that's what happens for a plain
 * run_unit_tests invocation outside ctest (e.g. a raw binary run or most
 * IDE "Run" configurations).
 *
 * The window opens in a separate process, started after the curves have been
 * computed and copied to the host, so the remaining tests keep running while it
 * is open. The window closes itself after LORENZ_WINDOW_SECONDS seconds
 * (CMake's LORENZ_WINDOW_SECONDS; 1 if unset); a negative value keeps it open
 * until it is closed by hand. On platforms without fork the window opens in
 * this process and blocks until it closes.
 */
TEST(ODETrajectory, CreatesLorenzCurve) {
    constexpr double stepSize = 0.005;
    constexpr size_t pointCount = 4001;

    Handle handle;
    Lorenz<double> equation(stepSize, handle);

    auto points = Mat<double>::create(3, pointCount, handle);
    auto scratch = Mat<double>::create(3, equation.scratchColumns(), handle);

    std::vector<std::vector<double>> curves;

    const Real3d starts[] = {{1.0, 1.0, 1.0}, {1.0, 1.1, 1.0}};
    const XYZ<double> colors[] = {{1, 0, 0}, {0, 1, 0}};

    for (size_t curveIndex = 0; curveIndex < std::size(starts); ++curveIndex) {
        double hostStart[3];
        starts[curveIndex].toArray(hostStart);
        points.col(0).set(hostStart, size_t{1}, handle);

        equation.trajectory(points, handle, scratch);

        std::vector<double> host = points.toHost(handle);

        for (double coordinate : host) ASSERT_TRUE(std::isfinite(coordinate));
        for (size_t k = 0; k < 3; ++k) EXPECT_NEAR(host[k], hostStart[k], 1e-12);
        EXPECT_NE(host[3 * (pointCount - 1)], host[0]);
        curves.push_back(std::move(host));
    }

    const char* showPortrait = std::getenv("SHOW_LORENZ_PORTRAIT");
    if (showPortrait && std::strcmp(showPortrait, "1") == 0) {
        const char* secondsText = std::getenv("LORENZ_WINDOW_SECONDS");
        const double closeAfterSeconds = secondsText ? std::atof(secondsText) : 1.0;
#if defined(__unix__)
        std::fflush(nullptr);
        const pid_t viewer = fork();
        ASSERT_NE(viewer, -1) << "could not start the viewer process";
        if (viewer == 0) showCurvesInViewerProcess(curves, colors, closeAfterSeconds);
#else
        showCurves(curves, colors, closeAfterSeconds);
#endif
    }
}
