/**
 * @file test_mesh.cpp
 * @brief GoogleTest direct verification of Mesh's tanh-stretched grid
 * generation (computeAxisSpacing(), declared in Mesh.h), checked against an
 * independently-written reference transcription of MeshStretch.f90's
 * per-axis block, and of Mesh::generate(), which applies it to each axis
 * and adds the conduction profile.
 */
#include <gtest/gtest.h>
#include "setup/Mesh.h"
#include "setup/GridLineFile.h"
#include "CfdTestHelpers.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

/// @brief Independent transcription of MeshStretch.f90's per-axis block --
/// the same formula computeAxisSpacing() implements -- so this test checks
/// the real function rather than comparing it to itself.
template<typename Real>
AxisSpacing<Real> ReferenceAxisSpacing(int n, Real scale, Real stretchFactor) {
    const int n1 = n + 1;
    const int n2 = n1 + 1;
    std::vector<Real> node(n1 + 1), nodeHalf(n2 + 1);

    const Real h = Real(1) / Real(n1);
    node[0] = Real(0);
    for (int i = 1; i <= n1; ++i) node[i] = node[i - 1] + h;
    const Real tanhHalfStretch = std::tanh(Real(0.5) * stretchFactor);
    for (int i = 0; i <= n1; ++i)
        node[i] = scale * (Real(0.5) + Real(0.5) * std::tanh(stretchFactor * (node[i] - Real(0.5))) / tanhHalfStretch);

    nodeHalf[0] = Real(0);
    nodeHalf[n2] = scale;
    for (int i = 1; i <= n1; ++i) nodeHalf[i] = Real(0.5) * (node[i] + node[i - 1]);

    AxisSpacing<Real> result;
    result.hFull.resize(n + 1);
    for (int i = 0; i <= n; ++i) result.hFull[i] = node[i + 1] - node[i];
    result.hHalf.resize(n1 + 1);
    for (int i = 0; i <= n1; ++i) result.hHalf[i] = nodeHalf[i + 1] - nodeHalf[i];
    result.node = node;
    result.nodeHalf = nodeHalf;
    return result;
}

/// @brief Checks every element of all four arrays computeAxisSpacing()
/// returns, for one (n, scale, stretchFactor) combination.
void CheckAxis(int n, double scale, double stretchFactor, cfdtest::MismatchCollector& mismatches) {
    const AxisSpacing<double> ref = ReferenceAxisSpacing<double>(n, scale, stretchFactor);
    const AxisSpacing<double> impl = computeAxisSpacing<double>(n, scale, stretchFactor);
    ASSERT_EQ(ref.hFull.size(), impl.hFull.size());
    ASSERT_EQ(ref.hHalf.size(), impl.hHalf.size());
    ASSERT_EQ(ref.node.size(), impl.node.size());
    ASSERT_EQ(ref.nodeHalf.size(), impl.nodeHalf.size());
    for (size_t i = 0; i < ref.hFull.size(); ++i) mismatches.Check(ref.hFull[i], impl.hFull[i]);
    for (size_t i = 0; i < ref.hHalf.size(); ++i) mismatches.Check(ref.hHalf[i], impl.hHalf[i]);
    for (size_t i = 0; i < ref.node.size(); ++i) mismatches.Check(ref.node[i], impl.node[i]);
    for (size_t i = 0; i < ref.nodeHalf.size(); ++i) mismatches.Check(ref.nodeHalf[i], impl.nodeHalf[i]);
}

} // namespace

TEST(MeshTest, ComputeAxisSpacingAcrossGridSizesAndStretchFactors) {
    cfdtest::MismatchCollector mismatches("computeAxisSpacing");
    const std::vector<int> sizes = {4, 7, 12};
    /* 10.0 is the only value this project's golden-comparison harness ever
       actually uses (GoldenSupport.h's renderConvDat() hard-errors on any
       other mesh.tanh_clustering_strength_for_all_axes), but the formula itself is general, so
       this also sweeps two other stretch factors and a near-uniform one. */
    const std::vector<double> stretchFactors = {1.0, 3.0, 10.0};
    /* aspectRatio-like, widthRatio-like, and z's typically-1.0-like scales. */
    const std::vector<double> scales = {1.0, 2.5, 0.4};
    for (int n : sizes)
        for (double stretch : stretchFactors)
            for (double scale : scales)
                CheckAxis(n, scale, stretch, mismatches);
    mismatches.Finish();
}

TEST(MeshTest, EndpointsAreExactDomainBoundaries) {
    /* node[0]==0 and node[n+1]==scale (and likewise for nodeHalf) on every
       axis: the tanh remap is built so the two domain walls land exactly
       on 0 and scale regardless of stretch factor, since
       tanh(+-stretchFactor*0.5)/tanhHalfStretch == +-1 there by
       construction. A meaningful property beyond the reference-vs-impl
       diff above, since both compute the same expression at the boundary. */
    for (int n : {3, 9}) {
        for (double scale : {1.0, 2.5}) {
            const AxisSpacing<double> impl = computeAxisSpacing<double>(n, scale, 5.0);
            EXPECT_TRUE(cfdtest::IsClose(impl.node.front(), 0.0));
            EXPECT_TRUE(cfdtest::IsClose(impl.node.back(), scale));
            EXPECT_TRUE(cfdtest::IsClose(impl.nodeHalf.front(), 0.0));
            EXPECT_TRUE(cfdtest::IsClose(impl.nodeHalf.back(), scale));
        }
    }
}

namespace {

/// @return A configuration with distinct grid sizes and cavity ratios on every axis.
SimulationConfig distinctAxesConfig() {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(5, 7, 4);
    config.aspectRatio = 2.5;
    config.widthRatio = 0.4;
    config.meshStretchingFactor = 3.0;
    return config;
}

/**
 * @brief Expects two lists of mesh numbers to agree to the project's tolerance, cfdtest::IsClose, element by element.
 *
 * The mesh of Mesh::generate and the mesh of computeAxisSpacing are two compiled copies of one formula. A compiler whose default
 * floating-point model lets it fuse multiplications with additions, reorder arithmetic and call vector versions of the maths functions
 * (the default `-fp-model=fast` of Intel's icpx) may round the copies differently in the last digit, so it does not promise equal bits.
 * An axis given another size, length or clustering strength differs by many orders of magnitude more than the tolerance.
 * @param what Names the numbers in the message of a failure.
 * @param actual The numbers of Mesh::generate.
 * @param expected The numbers of computeAxisSpacing.
 */
void expectSameNumbers(const std::string& what, const std::vector<double>& actual, const std::vector<double>& expected) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    cfdtest::MismatchCollector mismatches(what);
    for (size_t i = 0; i < actual.size(); ++i) mismatches.Check(expected[i], actual[i]);
    mismatches.Finish();
}

} // namespace

TEST(MeshTest, GenerateAppliesEachAxisItsOwnSizeAndLength) {
    const SimulationConfig config = distinctAxesConfig();
    const Mesh<double> mesh = Mesh<double>::generate(config);
    const AxisSpacing<double> x = computeAxisSpacing<double>(config.gridIntervals.x, config.aspectRatio, config.meshStretchingFactor);
    const AxisSpacing<double> y = computeAxisSpacing<double>(config.gridIntervals.y, config.widthRatio, config.meshStretchingFactor);
    const AxisSpacing<double> z = computeAxisSpacing<double>(config.gridIntervals.z, 1.0, config.meshStretchingFactor);
    expectSameNumbers("cell widths along x", mesh.cellWidths().x, x.hFull);
    expectSameNumbers("cell widths along y", mesh.cellWidths().y, y.hFull);
    expectSameNumbers("cell widths along z", mesh.cellWidths().z, z.hFull);
    expectSameNumbers("centre gaps along x", mesh.centreGaps().x, x.hHalf);
    expectSameNumbers("centre gaps along y", mesh.centreGaps().y, y.hHalf);
    expectSameNumbers("centre gaps along z", mesh.centreGaps().z, z.hHalf);
    expectSameNumbers("cell centres along x", mesh.centres().x, x.nodeHalf);
    expectSameNumbers("cell centres along y", mesh.centres().y, y.nodeHalf);
    expectSameNumbers("cell centres along z", mesh.centres().z, z.nodeHalf);
    expectSameNumbers("cell corners along x", mesh.nodes().x, x.node);
    expectSameNumbers("cell corners along y", mesh.nodes().y, y.node);
    expectSameNumbers("cell corners along z", mesh.nodes().z, z.node);
}

TEST(MeshTest, ConductionProfileIsOneMinusPositionOverAspectRatioAtEveryCellCentreAlongX) {
    const SimulationConfig config = distinctAxesConfig();
    const Mesh<double> mesh = Mesh<double>::generate(config);
    const std::vector<double>& profile = mesh.conductionProfile();
    ASSERT_EQ(profile.size(), (size_t)config.gridIntervals.x + 3);
    for (size_t i = 0; i < profile.size(); ++i)
        EXPECT_TRUE(cfdtest::IsClose(profile[i], 1.0 - mesh.centres().x[i] / config.aspectRatio)) << "index " << i;
    EXPECT_EQ(profile.front(), 1.0);
    EXPECT_EQ(profile.back(), 0.0);
}

TEST(MeshTest, ConductionProfileInSinglePrecisionUsesTheSameFormula) {
    const SimulationConfig config = distinctAxesConfig();
    const Mesh<float> mesh = Mesh<float>::generate(config);
    for (size_t i = 0; i < mesh.conductionProfile().size(); ++i)
        EXPECT_NEAR(mesh.conductionProfile()[i], 1.0f - mesh.centres().x[i] / (float)config.aspectRatio, 1e-6) << "index " << i;
}

namespace {

/// @brief The sine law of MeshStretch.f90 with `waves` waves, written out again: the node at X of n + 1 equal steps is moved to
/// X - a sin(2 pi waves X), on an axis of length `scale`, with no tanh law.
std::vector<double> ReferenceSineNodes(int n, double scale, double amplitude, int waves) {
    const double pi = 4.0 * std::atan(1.0);
    std::vector<double> node(n + 2);
    for (int i = 0; i < n + 2; ++i) {
        const double x = double(i) / double(n + 1);
        node[i] = scale * (x - amplitude * std::sin(2.0 * pi * waves * x));
    }
    return node;
}

/// @brief A file in the temporary directory that is removed when the object goes.
class MeshTestFile {
public:
    /// @param name The file's name inside the temporary directory.
    /// @param text What the file holds.
    MeshTestFile(const std::string& name, const std::string& text) : path_(testing::TempDir() + name) {
        std::ofstream file(path_, std::ios::binary);
        file << text;
    }
    ~MeshTestFile() { std::remove(path_.c_str()); }
    MeshTestFile(const MeshTestFile&) = delete;
    MeshTestFile& operator=(const MeshTestFile&) = delete;

    /// @return The file's path.
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

/// @return The positions of an axis as text, one to a line.
std::string LinesOf(const std::vector<double>& positions) {
    std::ostringstream text;
    text.precision(17);
    for (double position : positions) text << position << "\n";
    return text.str();
}

} // namespace

TEST(MeshTest, OneSineWaveIsTheOriginalsCommentedLaw) {
    for (const int n : {4, 9}) {
        const AxisSpacing<double> axis = computeAxisSpacing<double>(n, 1.7, AxisLaw<double>(10.0, false, true, 0.12, 1));
        const std::vector<double> expected = ReferenceSineNodes(n, 1.7, 0.12, 1);
        ASSERT_EQ(axis.node.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(axis.node[i], expected[i], 1e-14) << "n " << n << " node " << i;
    }
}

TEST(MeshTest, SeveralSineWavesRepeatTheDistortionAndLeaveBothWallsWhereTheyAre) {
    const int n = 11;
    const AxisSpacing<double> axis = computeAxisSpacing<double>(n, 1.0, AxisLaw<double>(10.0, false, true, 0.04, 3));
    const std::vector<double> expected = ReferenceSineNodes(n, 1.0, 0.04, 3);
    for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(axis.node[i], expected[i], 1e-14) << "node " << i;
    EXPECT_NEAR(axis.node.front(), 0.0, 1e-15);
    EXPECT_NEAR(axis.node.back(), 1.0, 1e-14);
    for (size_t i = 1; i < axis.node.size(); ++i) EXPECT_GT(axis.node[i], axis.node[i - 1]) << "node " << i;
    /// A third of the axis later the distortion is the same, which is what a wavelength of a third of the axis means.
    for (size_t i = 0; i + 4 < axis.node.size(); ++i) {
        const double distortion = axis.node[i] - double(i) / double(n + 1);
        if (i + 4 < axis.node.size() && (n + 1) % 3 == 0) {
            const size_t later = i + (size_t)(n + 1) / 3;
            if (later < axis.node.size()) EXPECT_NEAR(axis.node[later] - double(later) / double(n + 1), distortion, 1e-14) << "node " << i;
        }
    }
}

TEST(MeshTest, TheSineWaveCountOfEachAxisReachesTheMesh) {
    SimulationConfig config = distinctAxesConfig();
    config.meshSineDistortionEnabled = true;
    config.meshTanhClusteringEnabled = false;
    config.meshSineAmplitude = XYZ<double>(0.05, 0.05, 0.05);
    config.meshSineWaves = XYZ<int>(1, 2, 3);
    const Mesh<double> mesh = Mesh<double>::generate(config);
    const XYZ<double> lengths(config.aspectRatio, config.widthRatio, 1.0);
    for (size_t axis = 0; axis < 3; ++axis) {
        const std::vector<double> expected = ReferenceSineNodes(config.gridIntervals[axis], lengths[axis], 0.05, config.meshSineWaves[axis]);
        ASSERT_EQ(mesh.nodes()[axis].size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(mesh.nodes()[axis][i], expected[i], 1e-14) << "axis " << axis << " node " << i;
    }
}

TEST(MeshTest, AGridLineFileGivesTheMeshItsExactPositions) {
    SimulationConfig config = distinctAxesConfig();
    const XYZ<std::vector<double>> expected(computeAxisSpacing<double>(5, config.aspectRatio, 2.0).node, computeAxisSpacing<double>(7, config.widthRatio, 6.0).node,
                                            computeAxisSpacing<double>(4, 1.0, 9.0).node);
    const MeshTestFile file("cfd_mesh_test_lines.txt", "# any spacing at all\nx\n" + LinesOf(expected.x) + "Y\n" + LinesOf(expected.y) + "z\n" + LinesOf(expected.z));
    config.meshGridLinesFile = file.path();
    const Mesh<double> mesh = Mesh<double>::generate(config);
    for (size_t axis = 0; axis < 3; ++axis) {
        EXPECT_EQ(mesh.nodes()[axis], expected[axis]) << "axis " << axis;
        const AxisSpacing<double> rebuilt = spacingOfNodes<double>(expected[axis], axis == 0 ? config.aspectRatio : axis == 1 ? config.widthRatio : 1.0);
        EXPECT_EQ(mesh.cellWidths()[axis], rebuilt.hFull) << "axis " << axis;
        EXPECT_EQ(mesh.centreGaps()[axis], rebuilt.hHalf) << "axis " << axis;
        EXPECT_EQ(mesh.centres()[axis], rebuilt.nodeHalf) << "axis " << axis;
    }
    EXPECT_NE(mesh.nodes().x, Mesh<double>::generate(distinctAxesConfig()).nodes().x) << "the file's x differs from the tanh law's";
}

TEST(MeshTest, AGridLineFileOfTheTanhLawsOwnPositionsGivesTheMeshTheLawGives) {
    SimulationConfig config = distinctAxesConfig();
    const Mesh<double> byLaw = Mesh<double>::generate(config);
    const MeshTestFile file("cfd_mesh_test_law_lines.txt", "x\n" + LinesOf(byLaw.nodes().x) + "y\n" + LinesOf(byLaw.nodes().y) + "z\n" + LinesOf(byLaw.nodes().z));
    config.meshGridLinesFile = file.path();
    config.meshStretchingFactor = 1.0; /// ignored once a file is named
    const Mesh<double> byFile = Mesh<double>::generate(config);
    for (size_t axis = 0; axis < 3; ++axis) {
        EXPECT_EQ(byFile.nodes()[axis], byLaw.nodes()[axis]);
        EXPECT_EQ(byFile.cellWidths()[axis], byLaw.cellWidths()[axis]);
        EXPECT_EQ(byFile.centreGaps()[axis], byLaw.centreGaps()[axis]);
        EXPECT_EQ(byFile.centres()[axis], byLaw.centres()[axis]);
    }
    EXPECT_EQ(byFile.conductionProfile(), byLaw.conductionProfile());
}

TEST(MeshTest, AGridLineFileGivesTheSinglePrecisionMeshToo) {
    SimulationConfig config = distinctAxesConfig();
    const Mesh<double> byLaw = Mesh<double>::generate(config);
    const MeshTestFile file("cfd_mesh_test_float_lines.txt", "x\n" + LinesOf(byLaw.nodes().x) + "y\n" + LinesOf(byLaw.nodes().y) + "z\n" + LinesOf(byLaw.nodes().z));
    config.meshGridLinesFile = file.path();
    const Mesh<float> mesh = Mesh<float>::generate(config);
    for (size_t axis = 0; axis < 3; ++axis) {
        ASSERT_EQ(mesh.nodes()[axis].size(), byLaw.nodes()[axis].size());
        for (size_t i = 0; i < byLaw.nodes()[axis].size(); ++i) EXPECT_FLOAT_EQ(mesh.nodes()[axis][i], (float)byLaw.nodes()[axis][i]);
    }
}

/**
 * The single precision mesh is the double precision mesh with each number rounded, whether the grid lines come from the laws or from
 * a file. The widths of narrow cells are differences of positions, and differences of 32-bit positions would keep few digits of them.
 */
TEST(MeshTest, TheSinglePrecisionMeshIsTheDoublePrecisionMeshRoundedWhetherItComesFromTheLawsOrFromAFile) {
    SimulationConfig config = distinctAxesConfig();
    config.meshStretchingFactor = 8.0;
    const Mesh<double> exactByLaw = Mesh<double>::generate(config);
    const MeshTestFile file("cfd_mesh_test_rounded_lines.txt", "x\n" + LinesOf(exactByLaw.nodes().x) + "y\n" + LinesOf(exactByLaw.nodes().y) + "z\n" + LinesOf(exactByLaw.nodes().z));
    SimulationConfig fromFile = config;
    fromFile.meshGridLinesFile = file.path();
    const Mesh<double> exactByFile = Mesh<double>::generate(fromFile);

    const auto expectRounded = [](const char* what, const XYZ<std::vector<double>>& exact, const XYZ<std::vector<float>>& rounded) {
        for (size_t axis = 0; axis < 3; ++axis) {
            ASSERT_EQ(exact[axis].size(), rounded[axis].size()) << what << ", axis " << axis;
            for (size_t i = 0; i < exact[axis].size(); ++i) ASSERT_EQ((float)exact[axis][i], rounded[axis][i]) << what << ", axis " << axis << ", index " << i;
        }
    };
    const Mesh<float> byLaw = Mesh<float>::generate(config);
    expectRounded("cell widths by law", exactByLaw.cellWidths(), byLaw.cellWidths());
    expectRounded("centre gaps by law", exactByLaw.centreGaps(), byLaw.centreGaps());
    expectRounded("centres by law", exactByLaw.centres(), byLaw.centres());
    expectRounded("nodes by law", exactByLaw.nodes(), byLaw.nodes());
    const Mesh<float> byFile = Mesh<float>::generate(fromFile);
    expectRounded("cell widths by file", exactByFile.cellWidths(), byFile.cellWidths());
    expectRounded("centre gaps by file", exactByFile.centreGaps(), byFile.centreGaps());
    expectRounded("centres by file", exactByFile.centres(), byFile.centres());
    expectRounded("nodes by file", exactByFile.nodes(), byFile.nodes());
}
