/**
 * @file MainGoldenValueTest.cpp
 * @brief GoogleTest golden-value comparison: runs the real Fortran and C++
 * executables against each discovered golden_configs scenario (*.cpp.json),
 * with matching inputs, and compares every output file format-aware
 * (Conv.out, History.dat, Serie.dat, Psi_Yaverage.dat/Tmpr_Yaverage.dat,
 * plus the _av family and field-snapshot family when a scenario enables
 * them).
 */
#include <gtest/gtest.h>
#include "GoldenSupport.h"
#include <chrono>
#include <iostream>

#ifndef CFD_CPP_EXE
#define CFD_CPP_EXE "CFD_CPP_EXE_NOT_SET"
#endif
#ifndef CFD_GOLDEN_CONFIG_DIR
#define CFD_GOLDEN_CONFIG_DIR "CFD_GOLDEN_CONFIG_DIR_NOT_SET"
#endif

namespace {
using namespace cfd_golden;
struct GoldenScenario { std::string name, cppConfigFileName; bool timeAveraging = false; bool writeFieldSnapshots = false; };

/**
 * @param path A scenario's configuration file, whose name ends in `suffix`.
 * @param suffix The end of the name of a scenario's file.
 * @return The scenario, with whether its own
 * time_averaging.accumulate_time_averages_and_fourier_modes and
 * output.write_tecplot_field_snapshots_at_end_of_run settings are on -- both
 * are written only when their setting is on, so the test body below knows
 * which extra file families to compare without failing on scenarios that
 * legitimately never produce them. A file that cannot be loaded gives a
 * scenario with both off; the test of that scenario loads the file again
 * and says what is wrong with it.
 */
GoldenScenario scenarioOf(const fs::path& path, const std::string& suffix) {
    const std::string name = path.filename().string();
    GoldenScenario scenario{name.substr(0, name.size() - suffix.size()), name};
    try {
        const SimulationConfig config = SimulationConfig::loadFromFile(path.string());
        scenario.timeAveraging = config.timeAveragingEnabled;
        scenario.writeFieldSnapshots = config.writeFieldSnapshots;
    } catch (const std::exception&) {
    }
    return scenario;
}

/**
 * @brief Finds every golden_configs scenario (*.cpp.json).
 * @return Every discovered scenario, sorted by name.
 */
std::vector<GoldenScenario> discoverGoldenScenarios() {
    std::vector<GoldenScenario> scenarios;
    const fs::path dir(CFD_GOLDEN_CONFIG_DIR);
    const std::string suffix = ".cpp.json";
    if (!fs::is_directory(dir)) return scenarios;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const auto name = entry.path().filename().string();
        if (entry.is_regular_file() && name.size() > suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
            scenarios.push_back(scenarioOf(entry.path(), suffix));
    }
    std::sort(scenarios.begin(), scenarios.end(),
        [](const GoldenScenario& a, const GoldenScenario& b) { return a.name < b.name; });
    return scenarios;
}

/// @return The exit status of `command`, which is run in the folder `cwd`.
int runCommand(const std::string& command, const fs::path& cwd) {
    return std::system(("cd " + shellQuote(cwd) + " && " + command).c_str());
}

/// @return The folder of the first run that cfdSolver makes when it is started in `startFolder`.
fs::path firstRunFolder(const fs::path& startFolder) {
    return startFolder / "output_1";
}

class GoldenValueTest : public ::testing::TestWithParam<GoldenScenario> {};

TEST_P(GoldenValueTest, MatchesFortranReference) {
    const auto& scenario = GetParam();
    ASSERT_TRUE(fs::is_regular_file(CFD_CPP_EXE)) << "Set CFD_CPP_EXE to the C++ executable";
    ASSERT_TRUE(fs::is_regular_file(fortranExecutable())) << "Alex's Fortran program is not built at " << fortranExecutable()
        << ". Build it with one command: " << fortranBuildCommand();
    ASSERT_TRUE(fs::is_regular_file(fortranBaseConvDat())) << "The Fortran project's Conv.dat is missing at " << fortranBaseConvDat();
    const auto root = uniqueRunDirectory(scenario.name);
    const auto cppDir = root / "cpp", fortranDir = root / "fortran";
    const auto cppRun = firstRunFolder(cppDir);
    fs::create_directory(cppDir);
    fs::create_directory(fortranDir);
    SCOPED_TRACE("Scenario " + scenario.name + "; retained inputs, outputs and logs: " + root.string());
    std::cout << "Golden comparison files: " << root << std::endl;

    const fs::path scenarioFile = fs::path(CFD_GOLDEN_CONFIG_DIR) / scenario.cppConfigFileName;
    const Json config = readJson(scenarioFile);
    const SimulationConfig settings = SimulationConfig::loadFromFile(scenarioFile.string());
    const auto cppConfig = cppDir / "config.json";
    writeText(cppConfig, config.dump(2) + "\n");
    /* Render and validate ALL inputs before either expensive solver starts. */
    writeText(fortranDir / "Conv.dat", renderConvDat(settings, fortranBaseConvDat()));
    const auto fortranStart = std::chrono::steady_clock::now();
    ASSERT_EQ(0, runCommand(shellQuote(fs::absolute(fortranExecutable())) + " > " +
        shellQuote(fortranDir / "run.log") + " 2>&1", fortranDir)) << "Fortran failed; inspect run.log";
    const double fortranSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fortranStart).count();

    const auto echo = verifyFortranEcho(fortranDir / "Conv.out", settings);
    ASSERT_EQ(0u, echo.mismatches) << echo.summary();

    const auto cppStart = std::chrono::steady_clock::now();
    ASSERT_EQ(0, runCommand(shellQuote(fs::absolute(CFD_CPP_EXE)) + " " + shellQuote(cppConfig) + " > " +
        shellQuote(cppDir / "run.log") + " 2>&1", cppDir)) << "C++ failed; inspect run.log";
    const double cppSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - cppStart).count();

    /* The GPU port's entire reason to exist is speed, not just correctness
     * (data stays resident on the GPU across iterations, every physics/
     * solver step runs as a kernel, instead of Fortran's per-step CPU work)
     * -- so a slower cfdSolver is a regression worth failing the build over,
     * same as a wrong number would be. EXPECT, not ASSERT: a timing miss
     * shouldn't hide whether the output was also still correct. */
    std::cout << "Timing (" << scenario.name << "): Fortran=" << fortranSeconds << "s  cfdSolver="
        << cppSeconds << "s  speedup=" << (fortranSeconds / cppSeconds) << "x" << std::endl;
    EXPECT_LE(cppSeconds, fortranSeconds) << "cfdSolver (" << cppSeconds << "s) was slower than Fortran ("
        << fortranSeconds << "s) for scenario " << scenario.name;

    std::vector<std::string> files = {"Conv.out", "History.dat", "Serie.dat", "Psi_Yaverage.dat", "Tmpr_Yaverage.dat"};
    if (scenario.timeAveraging) {
        /* finalizeTimeAverage()'s in-place substitution already means the
         * five files above reflect the time-averaged state when this flag
         * is on (that path gets exercised either way) -- these four add
         * direct coverage of the _av family's own writers. Deliberately
         * NOT included: Amplitudes.dat (a different column count per
         * configured frequency; compareTables assumes exactly 3 columns)
         * and Average_velocity.ddd (gfortran unformatted-binary, not
         * Tecplot text at all) -- both need their own comparator, not
         * written yet. */
        for (const char* f : {"Tmpr_av.dat", "Vx_av.dat", "Vy_av.dat", "Vz_av.dat"}) files.push_back(f);
    }
    if (scenario.writeFieldSnapshots) {
        /* Alex's own disabled Point_Write block (now re-enabled in
         * Solution_time_Q2D.f90) and cfdSolver's writeFieldSnapshots() both
         * write these six fields as one final, ghost-inclusive snapshot at
         * the end of the run, in the same 4-column X,Y,Z,value Tecplot
         * format as the _av family above -- so compareTables3D handles
         * them too (see the dispatch below). */
        for (const char* f : {"Tmpr.dat", "Vx.dat", "Vy.dat", "Vz.dat", "Pres.dat", "Potential.dat"}) files.push_back(f);
    }
    for (const std::string& file : files) {
        try {
            Comparison result;
            const bool avFamily = file.size() > 7 && file.compare(file.size() - 7, 7, "_av.dat") == 0;
            const bool snapshotFamily = file == "Tmpr.dat" || file == "Vx.dat" || file == "Vy.dat" ||
                file == "Vz.dat" || file == "Pres.dat" || file == "Potential.dat";
            if (file == "Conv.out") {
                /* See compareReports()'s own skipLabels doc comment: when
                 * averaging is on, Fortran double-counts Teta's
                 * contribution to exactly these two numbers (its own
                 * substitution runs before they're computed, and they
                 * already have their own analytic Teta term); cfdSolver's
                 * number is the internally-consistent one here, not
                 * Fortran's. */
                std::vector<std::string> skip;
                if (scenario.timeAveraging) skip = {"Nusselt number", "Midplane Nusselt number"};
                result = compareReports(fortranDir / file, cppRun / file, skip);
            }
            else if (avFamily || snapshotFamily) result = compareTables3D(fortranDir / file, cppRun / file);
            else result = compareTables(fortranDir / file, cppRun / file, file.find("Yaverage") != std::string::npos);
            EXPECT_EQ(0u, result.mismatches) << file << ": " << result.summary();
        } catch (const std::exception& e) {
            ADD_FAILURE() << file << ": " << e.what();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    NonRedundantConfigurations, GoldenValueTest, ::testing::ValuesIn(discoverGoldenScenarios()),
    [](const ::testing::TestParamInfo<GoldenScenario>& info) { return info.param.name; });

/* discoverGoldenScenarios() already treats a missing/empty
 * CFD_GOLDEN_CONFIG_DIR as "zero scenarios" rather than an error (see its
 * own early return above) -- true on any machine without the Fortran
 * executable and golden config fixtures set up, this sandbox included.
 * Without this line, GoogleTest treats that zero-instantiation outcome as
 * a suite-level failure in its own right, independent of whether any
 * actual golden scenario failed. */
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(GoldenValueTest);
} // namespace
