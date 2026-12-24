/**
 * @file AverageFlowTest.cpp
 * @brief GoogleTest direct verification of AverageFlow::run(): its actual shipped Y-average /
 * stream-function / 2D-diagnostics pipeline, checked against a hand-derived, Fortran-literal reference.
 *
 * The reference below reuses BoundaryConditions::readVelocity/readScalar -- the same production
 * boundary resolution AverageFlow.cu itself calls -- so it checks the Y-average/PsiInt/Nusselt_2D/
 * Ekinem_2D arithmetic and indexing, not a second hand-rolled boundary model. It takes the field
 * extents from the grid's documented staggering, not from the HostField extents the production
 * code reads, and the mesh spacings from a real stretched Mesh. The two Tecplot files are checked
 * with the project's existing comparator (cfd_golden::compareTables): the reference is written in
 * the same Tecplot point format and the two files are diffed against each other.
 */
#include <gtest/gtest.h>
#include "setup/AverageFlow.h"
#include "GoldenSupport.h"
#include "common/FileText.h"
#include "common/RandomNumbers.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using test_files::textOf;

test_random::UnitRange R(20261108);

/// @brief A 2D host array indexed like AverageFlow.cu's own private Plane. Reproduced here rather
/// than reused because that type is an anonymous-namespace implementation detail with no public header.
struct Array2D {
    /// @brief Makes an array of zeros for the indices 0 to ni and 0 to nk.
    Array2D(int ni, int nk) : nk_(nk), data_((size_t)(ni + 1) * (size_t)(nk + 1), 0.0) {}
    /// @return The element at (i, k), which can be changed.
    double& operator()(int i, int k) { return data_[(size_t)i * (size_t)(nk_ + 1) + (size_t)k]; }
    /// @return The element at (i, k).
    double operator()(int i, int k) const { return data_[(size_t)i * (size_t)(nk_ + 1) + (size_t)k]; }
    int nk_;
    std::vector<double> data_;
};

/// @brief One synthetic scenario's inputs: a configuration, its stretched mesh and a random flow.
struct Scenario {
    SimulationConfig config;
    Mesh<double> mesh;
    HostFlow<double> flow;
    double gravitationalScale;
};

/// @brief Fills every cell of `field` with a random value.
void FillRandom(HostField<double>& field) {
    for (double& value : field.cells) value = R();
}

/// @return Random but correctly sized inputs for one (nx, ny, nz, temperature boundaries) combination, writing into `directory`.
Scenario MakeScenario(int nx, int ny, int nz, const WallBoundaries& temperatureBoundaries, const std::filesystem::path& directory) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(nx, ny, nz);
    config.aspectRatio = 1.0 + std::abs(R());
    config.widthRatio = 1.0 + std::abs(R());
    config.meshStretchingFactor = 1.0 + std::abs(R());
    config.temperatureBoundaries = temperatureBoundaries;
    config.outputDirectory = directory.string();
    HostFlow<double> flow = HostFlow<double>::zeros(StaggeredGrid(config));
    FillRandom(flow.temperature);
    for (size_t axis = 0; axis < 3; ++axis) FillRandom(flow.velocity[axis]);
    return Scenario{config, Mesh<double>::generate(config), flow, 0.1 + std::abs(R())};
}

/// @brief The Y-averaged temperature, stream function, and 2D diagnostics, independently computed
/// from AverageFlow.cu's own documented formulas.
struct Reference {
    Array2D tr, psi;
    double nusselt2D, ekinem2D;
};

/// @brief Reference transcription of Average_flow/PsiInt/Nusselt_2D/Ekinem_2D, line-for-line
/// against AverageFlow.cu, using the real BoundaryConditions calls AverageFlow.cu itself uses.
Reference ComputeReference(const Scenario& s) {
    const int nx = s.config.gridIntervals.x, ny = s.config.gridIntervals.y, nz = s.config.gridIntervals.z;
    const int nx1 = nx + 1, nx2 = nx + 2, ny1 = ny + 1, nz1 = nz + 1, nz2 = nz + 2;
    const std::vector<double>& hx12 = s.mesh.cellWidths().x;
    const std::vector<double>& hy12 = s.mesh.cellWidths().y;
    const std::vector<double>& hz12 = s.mesh.cellWidths().z;
    const std::vector<double>& hpx = s.mesh.centreGaps().x;
    EXPECT_EQ(s.flow.velocity[0].cells.size(), (size_t)nx * ny1 * nz1);
    EXPECT_EQ(s.flow.velocity[2].cells.size(), (size_t)nx1 * ny1 * nz);
    EXPECT_EQ(s.flow.temperature.cells.size(), (size_t)nx1 * ny1 * nz1);
    FieldView<double> vxView(const_cast<double*>(s.flow.velocity[0].cells.data()), XYZ<int>(nx, ny1, nz1));
    FieldView<double> vzView(const_cast<double*>(s.flow.velocity[2].cells.data()), XYZ<int>(nx1, ny1, nz));
    FieldView<double> tView(const_cast<double*>(s.flow.temperature.cells.data()), XYZ<int>(nx1, ny1, nz1));

    Array2D ux(nx1, nz2), uz(nx2, nz1), tr(nx2, nz2);
    for (int i = 0; i <= nx1; ++i)
        for (int k = 0; k <= nz2; ++k) {
            double sum = 0;
            for (int j = 1; j <= ny1; ++j) sum += BoundaryConditions::readVelocity(vxView, XYZ<int>(i, j, k)) * hy12[j - 1];
            ux(i, k) = sum / s.config.widthRatio;
        }
    for (int i = 0; i <= nx2; ++i)
        for (int k = 0; k <= nz1; ++k) {
            double sum = 0;
            for (int j = 1; j <= ny1; ++j) sum += BoundaryConditions::readVelocity(vzView, XYZ<int>(i, j, k)) * hy12[j - 1];
            uz(i, k) = sum / s.config.widthRatio;
        }
    for (int i = 0; i <= nx2; ++i)
        for (int k = 0; k <= nz2; ++k) {
            double sum = 0;
            for (int j = 1; j <= ny1; ++j)
                sum += BoundaryConditions::readScalar(tView, XYZ<int>(i, j, k), s.config.temperatureBoundaries) * hy12[j - 1];
            tr(i, k) = sum / s.config.widthRatio;
        }

    Array2D psi(nx2, nz2);
    for (int i = 0; i <= nx2; ++i) {
        psi(i, 0) = 0;
        psi(i, nz2) = 0;
    }
    for (int k = 1; k <= nz1; ++k) {
        psi(0, k) = 0;
        psi(nx2, k) = 0;
        for (int i = 1; i <= nx1; ++i) {
            const double vz = (uz(i, k) + uz(i - 1, k) + uz(i, k - 1) + uz(i - 1, k - 1)) / 4.0;
            psi(i, k) = psi(i - 1, k) + vz * hpx[i - 1];
        }
    }

    double snu = 0;
    for (int j = 1; j <= nz1; ++j) snu += (tr(0, j) - tr(1, j)) / hpx[0] * hz12[j - 1];
    const double nusselt2D = 1.0 / s.config.aspectRatio + snu;

    double ekinem2D = 0;
    for (int i = 1; i <= nx1; ++i)
        for (int k = 1; k <= nz1; ++k) {
            const double uxTerm = ux(i, k) + ux(i - 1, k);
            const double uzTerm = uz(i, k) + uz(i, k - 1);
            ekinem2D += 0.25 * (uxTerm * uxTerm + uzTerm * uzTerm) * hx12[i - 1] * hz12[k - 1];
        }

    return Reference{tr, psi, nusselt2D, ekinem2D};
}

/// @return The largest |value| in the array.
double LargestMagnitude(const Array2D& array) {
    double largest = 0.0;
    for (double value : array.data_) largest = std::max(largest, std::abs(value));
    return largest;
}

/// @brief Writes one field as a Tecplot point-format file, in exactly the format
/// cfd_golden::readTable(tecplot=true) expects -- so the existing comparator, not a new one, is
/// what checks it against AverageFlow::run's real output file.
void WriteReferenceTecplot(const std::string& path, const Array2D& field, const std::vector<double>& r, const std::vector<double>& z,
                           int nr, int nz, const char* name) {
    std::FILE* out = std::fopen(path.c_str(), "w");
    ASSERT_NE(out, nullptr);
    std::fprintf(out, " VARIABLES = \"R\",\"Z\",\"%s\"\n", name);
    std::fprintf(out, "ZONE F=POINT, I=%4d, J=%4d\n", nr + 1, nz + 1);
    for (int k = 0; k <= nz; ++k)
        for (int i = 0; i <= nr; ++i) std::fprintf(out, "%12.5E %12.5E %12.5E\n", r[i], z[k], field(i, k));
    std::fclose(out);
}

/// @brief Formats a double the way AverageFlow::run prints it (`%.15g`), so compareNumber below
/// compares two printed tokens on equal terms instead of a printed token against a raw double.
std::string Format15g(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof buffer, "%.15g", value);
    return buffer;
}

/// @return The text after the first '=' of the first line of `text` that contains `label`, trimmed.
std::string ValueAfter(const std::string& text, const std::string& label) {
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);)
        if (line.find(label) != std::string::npos) return cfd_golden::trim(line.substr(line.find('=') + 1));
    ADD_FAILURE() << "no line contains '" << label << "'";
    return "";
}

/// @brief Runs AverageFlow::run on one scenario and checks its two output files, its console
/// line and its Conv.out lines against the reference.
void CheckScenario(int nx, int ny, int nz, const WallBoundaries& temperatureBoundaries) {
    const auto dir = cfd_golden::uniqueRunDirectory("average_flow");
    const Scenario s = MakeScenario(nx, ny, nz, temperatureBoundaries, dir);
    const Reference ref = ComputeReference(s);
    const auto psiPath = dir / "Psi_Yaverage.dat", tmprPath = dir / "Tmpr_Yaverage.dat";
    const auto refPsiPath = dir / "Psi_reference.dat", refTmprPath = dir / "Tmpr_reference.dat";

    const RunLog log(s.config);
    testing::internal::CaptureStdout();
    AverageFlow::run<double>(s.config, s.mesh, s.gravitationalScale, s.flow, log);
    const std::string console = testing::internal::GetCapturedStdout();

    WriteReferenceTecplot(refPsiPath.string(), ref.psi, s.mesh.centres().x, s.mesh.centres().z, nx + 2, nz + 2, "Psi");
    WriteReferenceTecplot(refTmprPath.string(), ref.tr, s.mesh.centres().x, s.mesh.centres().z, nx + 2, nz + 2, "Tmpr");
    const auto psiCmp = cfd_golden::compareTables(refPsiPath, psiPath, cfd_golden::kTecplotFile);
    EXPECT_EQ(psiCmp.mismatches, 0u) << psiCmp.summary();
    const auto tmprCmp = cfd_golden::compareTables(refTmprPath, tmprPath, cfd_golden::kTecplotFile);
    EXPECT_EQ(tmprCmp.mismatches, 0u) << tmprCmp.summary();

    const std::string convOut = textOf(dir / "Conv.out");
    cfd_golden::Comparison scalarCmp;
    for (const std::string* text : {&console, &convOut}) {
        cfd_golden::compareNumber(scalarCmp, "2D Nusselt number", ValueAfter(*text, "2D Nusselt number"), Format15g(ref.nusselt2D), cfd_golden::kUsualPrintedTolerance);
        cfd_golden::compareNumber(scalarCmp, "2D kinetic energy", ValueAfter(*text, "2D kinetic energy"), Format15g(ref.ekinem2D), cfd_golden::kUsualPrintedTolerance);
    }
    cfd_golden::compareNumber(scalarCmp, "MaxPsi_average", ValueAfter(console, "MaxPsi_average"),
                              Format15g(LargestMagnitude(ref.psi) / s.gravitationalScale), cfd_golden::kUsualPrintedTolerance);
    EXPECT_EQ(scalarCmp.mismatches, 0u) << scalarCmp.summary();
    EXPECT_EQ(convOut.find("MaxPsi_average"), std::string::npos) << "the largest stream function belongs on the console only";
}

} // namespace

TEST(AverageFlowTest, DirichletTemperature) {
    CheckScenario(4, 3, 5, WallBoundaries::fill(BoundaryKind::Dirichlet));
}

TEST(AverageFlowTest, MixedNeumannDirichletTemperature) {
    CheckScenario(6, 2, 3, WallBoundaries(BoundaryKind::Neumann, BoundaryKind::Dirichlet, BoundaryKind::Neumann));
}

TEST(AverageFlowTest, ThrowsWhenAnOutputFileCannotBeOpened) {
    const auto dir = cfd_golden::uniqueRunDirectory("average_flow");
    const Scenario s = MakeScenario(3, 2, 3, WallBoundaries::fill(BoundaryKind::Dirichlet), dir);
    const RunLog log(s.config);
    std::filesystem::create_directory(dir / "Psi_Yaverage.dat");
    EXPECT_THROW(AverageFlow::run<double>(s.config, s.mesh, s.gravitationalScale, s.flow, log), std::runtime_error);
}
