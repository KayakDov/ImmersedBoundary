#pragma once

/**
 * @file GoldenSupport.h
 * @brief Host-only helpers for the golden-value test: renders Conv.dat
 * input, and reads/compares every Fortran-vs-C++ output file format
 * (plain 3-column tables, 3D Tecplot blocks, and the Conv.out/History.dat
 * iteration report) within numeric tolerance.
 */
#include "common/ProjectFiles.h"
#include "common/TextChecks.h"
#include "config/SimulationConfig.h"
#include "src/third_party/json.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cfd_golden {
namespace fs = std::filesystem;
using Json = nlohmann::json;

/// @brief Strips leading/trailing whitespace.
inline std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

/// @brief Trims and collapses internal whitespace runs to a single space.
inline std::string compact(const std::string& s) {
    return std::regex_replace(trim(s), std::regex("\\s+"), " ");
}

/// @brief Reads and parses a JSON file, throwing if it cannot be opened.
inline Json readJson(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    Json j;
    in >> j;
    return j;
}

/// @brief Writes text to a file, throwing if the write fails.
inline void writeText(const fs::path& path, const std::string& text) {
    std::ofstream out(path);
    out << text;
    out.close();
    if (!out) throw std::runtime_error("Cannot write " + path.string());
}

using test_project::projectRoot;

/// @return The folder of Alex's Fortran project, which is checked in beside the C++ code.
inline fs::path fortranProjectFolder() {
    return projectRoot() / "Alex Code" / "CFDSolverModified";
}

/// @return Where the golden test looks for Alex's Fortran program: the folder `cmake-build-debug`, which the project's .gitignore leaves out, so the program has to be built there.
inline fs::path fortranExecutable() {
    return fortranProjectFolder() / "cmake-build-debug" / "CFDSolver";
}

/// @return The one command that builds Alex's Fortran program where the golden test looks for it, which can be run from any computer that has the project.
inline std::string fortranBuildCommand() {
    return "cmake --build <your build folder> --target fortran_reference";
}

/// @return The Conv.dat of the Fortran project, which every Conv.dat that the golden test renders starts from.
inline fs::path fortranBaseConvDat() {
    return fortranProjectFolder() / "Conv.dat";
}

/**
 * @brief Renders a double into Conv.dat's fixed-format REAL input field.
 *
 * ConvMain reads REALs with G15.8, NOT list-directed input. An integer
 * spelling such as "1000" is therefore read as 0.00001000. Always emit a
 * decimal point, fit the entire field into 15 characters, and require an
 * exact double round trip. Reject an unrepresentable input instead of
 * silently changing the physics on one side of the comparison.
 */
inline std::string fortranReal(double x) {
    if (!std::isfinite(x)) throw std::runtime_error("Non-finite Conv.dat input");
    std::ostringstream fixed;
    fixed.imbue(std::locale::classic());
    fixed << std::fixed << std::setprecision(17) << x;
    std::string s = fixed.str();
    while (s.back() == '0') s.pop_back();
    if (s.size() <= 15 && std::stod(s) == x) return s;
    for (int p = 16; p >= 1; --p) {
        std::ostringstream sci;
        sci.imbue(std::locale::classic());
        sci << std::scientific << std::setprecision(p) << x;
        s = sci.str();
        if (s.size() <= 15 && std::stod(s) == x) return s;
    }
    throw std::runtime_error("Value cannot round-trip in Fortran's G15.8 input field: " + fixed.str());
}

/// @brief Renders an int into Conv.dat's I5 input field, throwing if it overflows.
inline std::string fortranInt(int x) {
    const std::string s = std::to_string(x);
    if (s.size() > 5) throw std::runtime_error("Integer exceeds Fortran's I5 input field: " + s);
    return s;
}

/**
 * @param walls The kind of every wall.
 * @param axis The axis, 0 for x, 1 for y and 2 for z.
 * @return Conv.dat's code for the kind of both walls of the axis: 0 for dirichlet and 1 for neumann. The original has one kind per axis, so the two walls must agree.
 */
inline int boundary(const WallBoundaries& walls, size_t axis) {
    if (walls.low[axis] != walls.high[axis])
        throw std::runtime_error("Golden comparison requires the same kind on both walls of an axis, as the reference Fortran has one kind per axis");
    return walls.low[axis] == BoundaryKind::Dirichlet ? 0 : 1;
}

/// @brief The Conv.dat line of the Biot number: cfdSolver has no setting for it and nothing in the original uses it, so Conv.dat gets the 0 that its shipped file has.
inline constexpr double kBiotNumber = 0.0;

/// @brief The Conv.dat line of Eps, which cfdSolver has no setting for.
inline constexpr double kEps = 1e-7;

/// @brief The Conv.dat line of ItMax, which the original never uses and cfdSolver has no setting for, so Conv.dat gets the 9000 that its shipped file has.
inline constexpr int kItMax = 9000;

/// @brief The index in the baseline of the line of Ncpus, which is not a physical parameter.
inline constexpr size_t kNcpusLine = 24;

/// @brief The lines of a Conv.dat that is being written, in the order of its settings.
class ConvDatLines {
public:
    /// @brief Adds a real, in Conv.dat's G15.8 input field.
    void real(double x) { lines_.push_back(fortranReal(x)); }

    /// @brief Adds an integer, in Conv.dat's I5 input field.
    void integer(int x) { lines_.push_back(fortranInt(x)); }

    /// @brief Adds a line as it is.
    void copied(const std::string& line) { lines_.push_back(line); }

    /// @return The lines, each ending in a newline.
    std::string text() const {
        std::string out;
        for (const auto& line : lines_) out += line + '\n';
        return out;
    }

private:
    std::vector<std::string> lines_;
};

/// @return The lines of the Conv.dat of the Fortran project, which must have at least 27.
inline std::vector<std::string> baselineLines(const fs::path& baseline) {
    std::ifstream in(baseline);
    if (!in) throw std::runtime_error("Cannot open baseline " + baseline.string());
    std::vector<std::string> lines;
    for (std::string s; std::getline(in, s);) lines.push_back(s);
    if (lines.size() < 27) throw std::runtime_error("Baseline Conv.dat needs at least 27 lines");
    return lines;
}

/// @brief Refuses a configuration that the original cannot be given, because Conv.dat has no way to say it.
inline void requireWhatConvDatCanSay(const SimulationConfig& config) {
    if (config.restartFile) throw std::runtime_error("Golden comparison requires fresh starts on both engines");
    if (config.meshStretchingFactor != 10.0) throw std::runtime_error("Reference Fortran hardcodes a mesh tanh clustering strength of 10");
    if (!config.writeSerieAndHistory) throw std::runtime_error("Golden comparison requires Serie.dat and History.dat");
    if (config.printEvery < 1) throw std::runtime_error("print_every_n_steps must be positive (negative means restart in Fortran)");
}

/// @brief Adds the six physical parameters.
inline void addPhysicsLines(ConvDatLines& conv, const SimulationConfig& config) {
    conv.real(config.aspectRatio);
    conv.real(config.widthRatio);
    conv.real(config.grashof);
    conv.real(kBiotNumber);
    conv.real(config.prandtl);
    conv.real(config.hartmann);
}

/// @brief Adds the grid, the convergence limits and the time stepping.
inline void addGridAndTimeLines(ConvDatLines& conv, const SimulationConfig& config) {
    for (size_t axis = 0; axis < 3; ++axis) conv.integer(config.gridIntervals[axis]);
    conv.real(kEps);
    conv.real(config.epsConvergence);
    conv.integer(kItMax);
    conv.real(config.timeStep);
    conv.real(config.runDuration);
    conv.integer(config.printEvery);
}

/// @brief Adds the switches for the checks and the stationary temperature, and the kind of every wall.
inline void addSwitchAndWallLines(ConvDatLines& conv, const SimulationConfig& config) {
    conv.integer(config.runConservationChecks ? 0 : 1);
    conv.integer(0);
    conv.integer(config.temperatureStationary ? 0 : 1);
    for (const WallBoundaries* walls : {&config.temperatureBoundaries, &config.potentialBoundaries})
        for (size_t axis = 0; axis < 3; ++axis) conv.integer(boundary(*walls, axis));
}

/// @brief Adds the switch for averaging over time and the frequencies of the Fourier amplitudes.
inline void addAveragingLines(ConvDatLines& conv, const SimulationConfig& config) {
    conv.integer(config.timeAveragingEnabled ? 0 : 1);
    conv.integer(static_cast<int>(config.fourierFrequencies.size()));
    for (double frequency : config.fourierFrequencies) conv.real(frequency);
}

/**
 * @brief Renders a scenario's configuration as a full Conv.dat input file.
 *
 * Covers every Conv.dat physics/numerics/BC/averaging input. Only Ncpus
 * comes from the baseline; the supplied Fortran overrides it anyway.
 * @param config The scenario's configuration, as the program loads it.
 * @param baseline The Conv.dat of the Fortran project.
 * @return The text of the Conv.dat.
 */
inline std::string renderConvDat(const SimulationConfig& config, const fs::path& baseline) {
    const auto base = baselineLines(baseline);
    requireWhatConvDatCanSay(config);
    ConvDatLines conv;
    addPhysicsLines(conv, config);
    addGridAndTimeLines(conv, config);
    addSwitchAndWallLines(conv, config);
    conv.copied(base.at(kNcpusLine));
    addAveragingLines(conv, config);
    return conv.text();
}

/**
 * @brief Creates and returns a fresh, uniquely-named scratch directory for one run.
 *
 * Atomic directory creation also protects against separate processes choosing the same timestamp.
 * Never deletes another run's directory.
 */
inline fs::path uniqueRunDirectory(const std::string& scenario) {
    static std::atomic<unsigned long long> serial{0};
    const auto stamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    for (unsigned i = 0; i < 1000; ++i) {
        auto p = fs::temp_directory_path() /
            ("cfd_golden_" + scenario + "_" + std::to_string(stamp) + "_" + std::to_string(serial++));
        if (fs::create_directory(p)) return p;
    }
    throw std::runtime_error("Cannot allocate a unique golden-test directory");
}

/// @brief Single-quotes a path for safe use in a shell command line.
inline std::string shellQuote(const fs::path& path) {
    std::string out = "'";
    for (char c : path.string()) out += c == '\'' ? "'\\''" : std::string(1, c);
    return out + "'";
}

/// @brief Accumulates mismatch counts and up to 20 example messages for one comparison.
struct Comparison {
    std::size_t mismatches = 0;
    std::vector<std::string> examples;
    /// @brief Counts a mismatch, and keeps its message if fewer than 20 are kept.
    void fail(const std::string& message) {
        ++mismatches;
        if (examples.size() < 20) examples.push_back(message);
    }
    /// @return The count of mismatches and the messages that were kept.
    std::string summary() const {
        std::ostringstream s;
        s << mismatches << " mismatch(es)";
        for (const auto& e : examples) s << '\n' << e;
        if (mismatches > examples.size()) s << "\nFurther differences omitted; inspect retained output files.";
        return s.str();
    }
};

/// @brief Parses a Fortran-style real (D/d exponent marker accepted) into a finite double.
inline bool number(std::string s, double& x) {
    std::replace(s.begin(), s.end(), 'D', 'E');
    std::replace(s.begin(), s.end(), 'd', 'e');
    char* end = nullptr;
    x = std::strtod(s.c_str(), &end);
    return end != s.c_str() && *end == '\0' && std::isfinite(x);
}

/**
 * @brief Half a unit in the last PRINTED decimal position of token @p s.
 *
 * Used only for the low-precision Tecplot and Conv.out reports, never for
 * History/Serie. A zero has no radius: a zero printed in scientific format does not imply +/- 5e-6.
 */
inline double roundingRadius(std::string s, double x) {
    if (x == 0) return 0;
    const auto dot = s.find('.');
    if (dot == std::string::npos) return 0;
    const auto e = s.find_first_of("eEdD");
    const auto end = e == std::string::npos ? s.size() : e;
    const int exponent = e == std::string::npos ? 0 : std::stoi(s.substr(e + 1));
    return 0.5 * std::pow(10.0, exponent - static_cast<int>(end - dot - 1));
}

/// @brief How far apart two numbers may be: within `relative` of the larger one, or within `absolute`, and, for printed numbers, also within what the printing rounded away.
struct Tolerance {
    double relative;
    double absolute;
    bool printed;
    int significantDigits;
};

/// @brief The tolerance of most comparisons of numbers that were written in full.
inline constexpr Tolerance kUsualTolerance{1e-6, 1e-12, false, 0};

/// @brief The tolerance of most comparisons of numbers that a report printed, with the digits that each token shows.
inline constexpr Tolerance kUsualPrintedTolerance{1e-6, 1e-12, true, 0};

/// @brief The tolerance for the inputs that Fortran echoes with G15.8, which are eight significant digits.
inline constexpr Tolerance kFortranEchoTolerance{1e-7, 1e-12, false, 0};

/**
 * @brief Half a unit in the last digit of a printed number.
 *
 * printf %g strips trailing zeros: "0.1" in a %.8g report still has eight
 * significant digits, not a +/- 0.05 uncertainty.
 * @param significantDigits The digits that the report printed, or 0 for the digits that the token shows.
 */
inline double printedRadius(const std::string& token, double value, int significantDigits) {
    if (significantDigits == 0) return roundingRadius(token, value);
    return value == 0 ? 0.0 : 0.5 * std::pow(10.0, std::floor(std::log10(std::abs(value))) - significantDigits + 1);
}

/// @return How far apart x, written as a, and y, written as b, may be.
inline double allowedDifference(const std::string& a, double x, const std::string& b, double y, const Tolerance& tolerance) {
    const double allowed = tolerance.absolute + tolerance.relative * std::max(std::abs(x), std::abs(y));
    if (!tolerance.printed) return allowed;
    return allowed + (printedRadius(a, x, tolerance.significantDigits) + printedRadius(b, y, tolerance.significantDigits));
}

/// @return The report of two numbers that are further apart than allowed.
inline std::string mismatchText(const std::string& where, const std::string& a, const std::string& b, double difference, double allowed) {
    std::ostringstream s;
    s << where << ": Fortran=" << a << " C++=" << b << " absDiff=" << difference << " allowed=" << allowed;
    return s.str();
}

/// @brief Compares two numeric tokens within a tolerance, recording any mismatch.
inline void compareNumber(Comparison& result, const std::string& where, const std::string& a, const std::string& b, const Tolerance& tolerance) {
    double x = 0, y = 0;
    if (!number(a, x) || !number(b, y)) {
        result.fail(where + ": invalid/non-finite numeric token; Fortran=" + a + " C++=" + b);
        return;
    }
    const double allowed = allowedDifference(a, x, b, y, tolerance);
    if (std::abs(x - y) > allowed) result.fail(mismatchText(where, a, b, std::abs(x - y), allowed));
}

/// @brief A parsed 2D Tecplot table (or plain 3-column data): variable labels, I/J extents, and rows.
struct Table {
    std::vector<std::string> labels;
    std::size_t ni = 0, nj = 0;
    std::vector<std::vector<std::string>> rows;
};

/// @brief What to pass as `tecplot` to readTable and compareTables for a file that starts with a 2D Tecplot VARIABLES/ZONE header.
inline constexpr bool kTecplotFile = true;

/// @brief Reads a 3-column data file, optionally parsing a 2D Tecplot VARIABLES/ZONE header first.
inline Table readTable(const fs::path& path, bool tecplot) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    Table t;
    std::string line;
    if (tecplot) {
        const std::regex variables(R"re(^\s*VARIABLES\s*=\s*"([^"]*)"\s*,\s*"([^"]*)"\s*,\s*"([^"]*)"\s*$)re");
        const std::regex zone(R"(^\s*ZONE\s+F\s*=\s*POINT\s*,\s*I\s*=\s*(\d+)\s*,\s*J\s*=\s*(\d+)\s*$)");
        std::smatch m;
        if (!std::getline(in, line) || !std::regex_match(line, m, variables))
            throw std::runtime_error("Invalid Tecplot VARIABLES header: " + path.string());
        for (int i = 1; i <= 3; ++i) t.labels.push_back(trim(m[i].str()));
        if (!std::getline(in, line) || !std::regex_match(line, m, zone))
            throw std::runtime_error("Invalid Tecplot ZONE header: " + path.string());
        t.ni = std::stoull(m[1].str());
        t.nj = std::stoull(m[2].str());
    }
    while (std::getline(in, line)) {
        auto row = test_text::wordsOf(line);
        if (row.empty()) continue;
        if (row.size() != 3) throw std::runtime_error("Expected 3 columns in " + path.string() + " at data row " + std::to_string(t.rows.size() + 1));
        for (const auto& s : row) {
            double x;
            if (!number(s, x)) throw std::runtime_error("Invalid/non-finite number in " + path.string() + ": " + s);
        }
        t.rows.push_back(std::move(row));
    }
    if (in.bad()) throw std::runtime_error("Read failure: " + path.string());
    if (t.rows.empty()) throw std::runtime_error("No data in " + path.string());
    if (tecplot && (t.ni == 0 || t.nj == 0 || t.rows.size() / t.ni != t.nj || t.rows.size() % t.ni != 0))
        throw std::runtime_error("Tecplot row count disagrees with I*J: " + path.string());
    return t;
}

/// @brief Compares the first `columns` columns of the rows that two tables share, and records that their row counts differ.
inline void compareRows(Comparison& result, const std::vector<std::vector<std::string>>& x, const std::vector<std::vector<std::string>>& y,
                        std::size_t columns, const Tolerance& tolerance) {
    if (x.size() != y.size()) result.fail("Data row counts differ: Fortran=" + std::to_string(x.size()) + " C++=" + std::to_string(y.size()));
    for (std::size_t i = 0; i < std::min(x.size(), y.size()); ++i)
        for (std::size_t c = 0; c < columns; ++c)
            compareNumber(result, "data row " + std::to_string(i + 1) + " column " + std::to_string(c + 1), x[i][c], y[i][c], tolerance);
}

/// @brief Compares two 3-column (optionally 2D Tecplot) data files cell-by-cell.
inline Comparison compareTables(const fs::path& a, const fs::path& b, bool tecplot) {
    Comparison result;
    const auto x = readTable(a, tecplot), y = readTable(b, tecplot);
    if (x.labels != y.labels) result.fail("Tecplot variable names differ");
    if (x.ni != y.ni || x.nj != y.nj) result.fail("Tecplot grid dimensions differ");
    compareRows(result, x.rows, y.rows, 3, tecplot ? kUsualPrintedTolerance : kUsualTolerance);
    return result;
}

/**
 * @brief A parsed 3D Tecplot table: variable labels, I/J/K extents, and rows.
 *
 * Matches writeTecplot3D()'s own format (Tmpr_av.dat/Vx_av.dat/Vy_av.dat/
 * Vz_av.dat): VARIABLES="X","Y","Z","<name>" over ZONE F=POINT,I=..,J=..,
 * K=.. -- four columns and a K dimension, unlike the 2D Y-averaged
 * diagnostics' three columns and I/J above. Kept as a separate
 * Table3D/readTable3D/compareTables3D trio rather than overloading
 * Table/readTable/compareTables with a variable column count, so the
 * existing, already-verified 2D path is untouched.
 */
struct Table3D {
    std::vector<std::string> labels;
    std::size_t ni = 0, nj = 0, nk = 0;
    std::vector<std::vector<std::string>> rows;
};

/**
 * @brief Reads a 3D Tecplot VARIABLES/ZONE block as a flat token stream.
 *
 * pointw.f90's own data format is `3(E12.5,1x)` -- three slots -- but
 * Point_Write writes four values per point (X,Y,Z,FFF). Fortran's
 * format-reversion rule means it wraps: X,Y,Z land on one physical line,
 * FFF alone starts the next. (Point_Write_2D doesn't have this problem --
 * it writes exactly 3 values into the same 3-slot format, an exact fit,
 * which is why readTable above can assume one line is one row.) Reading
 * the data section as one flat token stream, not line-by-line, makes that
 * wrap invisible here: four consecutive tokens is one point regardless of
 * which physical lines they fell across, on either side of the
 * comparison.
 */
inline Table3D readTable3D(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    Table3D t;
    std::string line;
    const std::regex variables(R"re(^\s*VARIABLES\s*=\s*"([^"]*)"\s*,\s*"([^"]*)"\s*,\s*"([^"]*)"\s*,\s*"([^"]*)"\s*$)re");
    const std::regex zone(R"(^\s*ZONE\s+F\s*=\s*POINT\s*,\s*I\s*=\s*(\d+)\s*,\s*J\s*=\s*(\d+)\s*,\s*K\s*=\s*(\d+)\s*$)");
    std::smatch m;
    if (!std::getline(in, line) || !std::regex_match(line, m, variables))
        throw std::runtime_error("Invalid Tecplot VARIABLES header: " + path.string());
    for (int i = 1; i <= 4; ++i) t.labels.push_back(trim(m[i].str()));
    if (!std::getline(in, line) || !std::regex_match(line, m, zone))
        throw std::runtime_error("Invalid Tecplot ZONE header: " + path.string());
    t.ni = std::stoull(m[1].str());
    t.nj = std::stoull(m[2].str());
    t.nk = std::stoull(m[3].str());
    std::vector<std::string> flat;
    for (std::string tok; in >> tok;) flat.push_back(tok);
    if (in.bad()) throw std::runtime_error("Read failure: " + path.string());
    if (flat.size() % 4 != 0)
        throw std::runtime_error("Token count " + std::to_string(flat.size()) + " not a multiple of 4 in " + path.string());
    for (std::size_t i = 0; i < flat.size(); i += 4) {
        std::vector<std::string> row(flat.begin() + (long)i, flat.begin() + (long)i + 4);
        for (const auto& s : row) {
            double x;
            if (!number(s, x)) throw std::runtime_error("Invalid/non-finite number in " + path.string() + ": " + s);
        }
        t.rows.push_back(std::move(row));
    }
    if (t.rows.empty()) throw std::runtime_error("No data in " + path.string());
    if (t.ni == 0 || t.nj == 0 || t.nk == 0 || t.rows.size() != t.ni * t.nj * t.nk)
        throw std::runtime_error("Tecplot row count disagrees with I*J*K: " + path.string());
    return t;
}

/// @brief Compares two 3D Tecplot data files cell-by-cell.
inline Comparison compareTables3D(const fs::path& a, const fs::path& b) {
    Comparison result;
    const auto x = readTable3D(a), y = readTable3D(b);
    if (x.labels != y.labels) result.fail("Tecplot variable names differ");
    if (x.ni != y.ni || x.nj != y.nj || x.nk != y.nk) result.fail("Tecplot grid dimensions differ");
    compareRows(result, x.rows, y.rows, 4, kUsualPrintedTolerance);
    return result;
}

/// @brief The final-report scalar labels every golden scenario must produce.
inline const std::vector<std::string>& finalLabels() {
    static const std::vector<std::string> labels = {"Nusselt number", "Midplane Nusselt number",
        "kinetic energy", "2D Nusselt number", "2D kinetic energy"};
    return labels;
}

/// @brief A parsed Conv.out/History.dat-style report: scalar fields plus one row per iteration.
struct Report {
    std::map<std::string, std::string> scalars;
    std::vector<std::vector<std::string>> iterations;
};

/// @brief Parses a Conv.out/History.dat-style report into its scalar fields and per-iteration rows.
inline Report readReport(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    Report r;
    const std::regex step(R"(^Istp=\s*(\S+)\s+Time Step=\s*(\S+)\s+Time=\s*(\S+)\s+End Time=\s*(\S+)\s*$)");
    const std::regex residual(R"(^RNSx=\s*(\S+)\s+RNSy=\s*(\S+)\s+RNSz=\s*(\S+)\s+RTmpr=\s*(\S+)\s+RDP=\s*(\S+)\s*$)");
    bool pending = false;
    for (std::string line; std::getline(in, line);) {
        line = compact(line);
        if (line.empty()) continue;
        std::smatch m;
        if (line.rfind("Istp=", 0) == 0) {
            if (pending || !std::regex_match(line, m, step)) throw std::runtime_error("Malformed iteration report in " + path.string());
            std::vector<std::string> row;
            for (int i = 1; i <= 4; ++i) row.push_back(m[i].str());
            r.iterations.push_back(row);
            pending = true;
        } else if (line.rfind("RNSx=", 0) == 0) {
            if (!pending || !std::regex_match(line, m, residual)) throw std::runtime_error("Malformed residual report in " + path.string());
            for (int i = 1; i <= 5; ++i) r.iterations.back().push_back(m[i].str());
            pending = false;
        } else {
            const auto eq = line.find('=');
            if (eq != std::string::npos && line.find('=', eq + 1) == std::string::npos) {
                const auto key = trim(line.substr(0, eq));
                if (!r.scalars.emplace(key, trim(line.substr(eq + 1))).second)
                    throw std::runtime_error("Duplicate report field: " + key + " in " + path.string());
            }
        }
    }
    if (in.bad() || pending) throw std::runtime_error("Incomplete report in " + path.string());
    for (const auto& key : finalLabels())
        if (!r.scalars.count(key)) throw std::runtime_error("Missing report field '" + key + "' in " + path.string());
    return r;
}

/// @return The tolerance for field `column` of an iteration report: the iteration number, which is the first, is exact, columns 2 and 3 print eight digits, and the others four.
inline Tolerance iterationReportTolerance(size_t column) {
    return Tolerance{column == 0 ? 0 : 1e-6, column == 0 ? 0 : 1e-12, column != 0, column == 2 || column == 3 ? 8 : 4};
}

/**
 * @brief Compares two reports' scalar fields and per-iteration rows within tolerance.
 * @param skipLabels finalLabels() entries to leave uncompared, for a scenario
 * where Fortran's own number is known not to be the one worth matching --
 * currently just "Nusselt number"/"Midplane Nusselt number" when
 * time-averaging is on: Solution_time_Q2D.f90's substitution
 * (Tmpr=Tmpr+Teta) runs before ekinem_3D.f90's Nusselt()/Nusselt_middle()
 * read Tmpr, and those already have their own explicit `1/AspRa + Snu`
 * term, so Fortran ends up counting Teta's contribution twice for exactly
 * these two numbers. cfdSolver's printFinalReport() deliberately keeps
 * temperature_ Teta-free to avoid that same double-count (see
 * CfdSimulation.cu's AverageFlow::run() call site), so its number is the
 * internally-consistent one here, not Fortran's. Empty means nothing is
 * skipped, the behavior every scenario before this one still gets.
 */
inline Comparison compareReports(const fs::path& a, const fs::path& b, const std::vector<std::string>& skipLabels) {
    Comparison result;
    const auto x = readReport(a), y = readReport(b);
    for (const auto& key : finalLabels()) {
        if (std::find(skipLabels.begin(), skipLabels.end(), key) != skipLabels.end()) continue;
        compareNumber(result, key, x.scalars.at(key), y.scalars.at(key), kUsualTolerance);
    }
    if (x.iterations.size() != y.iterations.size()) result.fail("Iteration report counts differ");
    for (std::size_t i = 0; i < std::min(x.iterations.size(), y.iterations.size()); ++i)
        for (std::size_t c = 0; c < 9; ++c)
            compareNumber(result, "iteration report " + std::to_string(i + 1) + " field " + std::to_string(c + 1),
                          x.iterations[i][c], y.iterations[i][c], iterationReportTolerance(c));
    return result;
}

/**
 * @brief Checks what Fortran actually READ back from Conv.dat, not just what was written.
 *
 * Catches e.g. G15.8/I5 truncation or using a different executable.
 */
inline Comparison verifyFortranEcho(const fs::path& report, const SimulationConfig& config) {
    Comparison result;
    const auto r = readReport(report);
    const auto check = [&](const char* label, double expected) {
        const auto it = r.scalars.find(label);
        if (it == r.scalars.end()) result.fail(std::string("Missing Fortran input echo: ") + label);
        else {
            std::ostringstream exact;
            exact.imbue(std::locale::classic());
            exact << std::scientific << std::setprecision(17) << expected;
            compareNumber(result, std::string("Fortran input echo: ") + label, it->second, exact.str(), kFortranEchoTolerance);
        }
    };
    const std::vector<std::pair<const char*, double>> physics = {
        {"Aspect Ratio", config.aspectRatio}, {"Width Ratio", config.widthRatio}, {"Grashof number", config.grashof},
        {"Prandtl number", config.prandtl}, {"Hartmann number", config.hartmann}};
    for (const auto& p : physics) check(p.first, p.second);
    check("Initial time step", config.timeStep);
    check("Time interval", config.runDuration);
    check("Print step", config.printEvery);
    return result;
}
} // namespace cfd_golden
