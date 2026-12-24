/**
 * @file DiagnosticsTest.cpp
 * @brief GoogleTest verification of Diagnostics (kinetic energy, Nusselt,
 * Nusselt_middle, Dist2D's relative-difference reduction) against the
 * exact formulas in ekinem_3D.f90 and sublid_3D.f90.
 */

#include <gtest/gtest.h>
#include "physics/Diagnostics.cuh"
#include "CfdTestHelpers.h"
#include "common/RandomNumbers.h"
#include <cmath>
#include <functional>
#include <random>
#include <vector>

namespace {

test_random::UnitRange R(42);

/// @brief Reads a velocity component, returning 0 for any index outside [1,nx]x[1,ny]x[1,nz] (velocity's always-Dirichlet-zero boundary).
double VelocityAt(const std::vector<double>& d, int i, int j, int k, int nx, int ny, int nz) {
    if (i < 1 || i > nx || j < 1 || j > ny || k < 1 || k > nz) return 0.0;
    return d[(size_t)(i - 1) + (size_t)nx * ((size_t)(j - 1) + (size_t)ny * (size_t)(k - 1))];
}

/// Shared grid extents and mesh spacing for every sub-test below -- matches
/// the single Spacing<double> object the original test built once in main().
class DiagnosticsTest : public ::testing::Test {
protected:
    int nx1 = 7, ny1 = 8, nz1 = 6;
    int nx = nx1 - 1, ny = ny1 - 1, nz = nz1 - 1;
    std::vector<double> hx12, hy12, hz12, hpx, hpy, hpz;

    /// @brief Fills the spacings with values that rise along each axis.
    void SetUp() override {
        hx12.resize(20); hy12.resize(20); hz12.resize(20);
        hpx.resize(20); hpy.resize(20); hpz.resize(20);
        for (int i = 0; i < 20; ++i) {
            hx12[i] = 0.3 + 0.1 * i; hy12[i] = 0.4 + 0.1 * i; hz12[i] = 0.5 + 0.1 * i;
            hpx[i] = 0.6 + 0.1 * i;  hpy[i] = 0.7 + 0.1 * i;  hpz[i] = 0.8 + 0.1 * i;
        }
    }

    /// @return The spacing as the arrays hold it.
    Spacing<double> spacing() const {
        return Spacing<double>{{hx12.data(), hy12.data(), hz12.data()}, {hpx.data(), hpy.data(), hpz.data()}};
    }
};

} // namespace

TEST_F(DiagnosticsTest, KineticEnergyMatchesEkinemFormula) {
    std::vector<double> vxData((size_t)nx * ny1 * nz1), vyData((size_t)nx1 * ny * nz1), vzData((size_t)nx1 * ny1 * nz);
    for (auto& v : vxData) v = R();
    for (auto& v : vyData) v = R();
    for (auto& v : vzData) v = R();

    double referenceSum = 0.0;
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) {
        double sx = VelocityAt(vxData, i, j, k, nx, ny1, nz1) + VelocityAt(vxData, i - 1, j, k, nx, ny1, nz1);
        double sy = VelocityAt(vyData, i, j, k, nx1, ny, nz1) + VelocityAt(vyData, i, j - 1, k, nx1, ny, nz1);
        double sz = VelocityAt(vzData, i, j, k, nx1, ny1, nz) + VelocityAt(vzData, i, j, k - 1, nx1, ny1, nz);
        referenceSum += 0.125 * (sx * sx + sy * sy + sz * sz) * hx12[i - 1] * hy12[j - 1] * hz12[k - 1];
    }

    FieldView<double> vx(vxData.data(), XYZ<int>(nx, ny1, nz1)), vy(vyData.data(), XYZ<int>(nx1, ny, nz1)), vz(vzData.data(), XYZ<int>(nx1, ny1, nz));
    double implSum = 0.0;
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k)
        implSum += Diagnostics::kineticEnergyCell(XYZ<int>(i, j, k), XYZ<FieldView<double>>(vx, vy, vz), spacing());

    EXPECT_TRUE(cfdtest::IsClose(referenceSum, implSum)) << "reference=" << referenceSum << " actual=" << implSum;
}

TEST_F(DiagnosticsTest, NusseltMatchesFormulaAndFinalCombination) {
    std::vector<double> tmprData((size_t)nx1 * ny1 * nz1);
    for (auto& v : tmprData) v = R();
    FieldView<double> tmpr(tmprData.data(), XYZ<int>(nx1, ny1, nz1));
    WallBoundaries bc{BoundaryKind::Dirichlet, BoundaryKind::Neumann, BoundaryKind::Neumann};

    std::function<double(int, int, int)> tempAt = [&](int i, int j, int k) -> double {
        BoundaryKind kinds[3] = {bc.low.x, bc.low.y, bc.low.z};
        int idxs[3] = {i, j, k};
        int lo[3] = {1, 1, 1}, hi[3] = {nx1, ny1, nz1};
        for (int ax = 0; ax < 3; ++ax) {
            if (idxs[ax] < lo[ax] || idxs[ax] > hi[ax]) {
                if (kinds[ax] == BoundaryKind::Dirichlet) return 0.0;
                int mirrored[3] = {i, j, k};
                mirrored[ax] = idxs[ax] < lo[ax] ? lo[ax] : hi[ax];
                return tempAt(mirrored[0], mirrored[1], mirrored[2]);
            }
        }
        return tmprData[(size_t)(i - 1) + (size_t)nx1 * ((size_t)(j - 1) + (size_t)ny1 * (size_t)(k - 1))];
    };

    double div = hpx[0] * hpx[1] * (hpx[0] + hpx[1]);
    double f0 = hpx[1] * (hpx[1] + 2.0 * hpx[0]);
    double f1 = -(hpx[1] + hpx[0]) * (hpx[1] + hpx[0]);
    double f2 = hpx[0] * hpx[0];

    double referenceSum = 0.0;
    for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) {
        double dT = (f0 * tempAt(0, j, k) + f1 * tempAt(1, j, k) + f2 * tempAt(2, j, k)) / div;
        referenceSum += dT * hy12[j - 1] * hz12[k - 1];
    }

    double implSum = 0.0;
    for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k)
        implSum += Diagnostics::nusseltCell(j, k, tmpr, bc, spacing());

    EXPECT_TRUE(cfdtest::IsClose(referenceSum, implSum)) << "reference=" << referenceSum << " actual=" << implSum;

    double aspectRatio = 1.3, widthRatio = 0.9;
    double referenceNusselt = 1.0 / aspectRatio + referenceSum / widthRatio;
    double implNusselt = Diagnostics::nusseltFromSum(implSum, aspectRatio, widthRatio);
    EXPECT_TRUE(cfdtest::IsClose(referenceNusselt, implNusselt)) << "reference=" << referenceNusselt << " actual=" << implNusselt;
}

TEST_F(DiagnosticsTest, NusseltMiddleMatchesFormulaAndFinalCombination) {
    std::vector<double> tmprData((size_t)nx1 * ny1 * nz1);
    for (auto& v : tmprData) v = R();
    FieldView<double> tmpr(tmprData.data(), XYZ<int>(nx1, ny1, nz1));
    WallBoundaries bc{BoundaryKind::Dirichlet, BoundaryKind::Neumann, BoundaryKind::Neumann};

    std::function<double(int, int, int)> tempAt = [&](int i, int j, int k) -> double {
        BoundaryKind kinds[3] = {bc.low.x, bc.low.y, bc.low.z};
        int idxs[3] = {i, j, k};
        int lo[3] = {1, 1, 1}, hi[3] = {nx1, ny1, nz1};
        for (int ax = 0; ax < 3; ++ax) {
            if (idxs[ax] < lo[ax] || idxs[ax] > hi[ax]) {
                if (kinds[ax] == BoundaryKind::Dirichlet) return 0.0;
                int mirrored[3] = {i, j, k};
                mirrored[ax] = idxs[ax] < lo[ax] ? lo[ax] : hi[ax];
                return tempAt(mirrored[0], mirrored[1], mirrored[2]);
            }
        }
        return tmprData[(size_t)(i - 1) + (size_t)nx1 * ((size_t)(j - 1) + (size_t)ny1 * (size_t)(k - 1))];
    };

    int ny2 = ny1 + 1;
    int midplaneY = ny2 / 2;

    double referenceSum = 0.0;
    for (int k = 1; k <= nz1; ++k) {
        double dT = (tempAt(0, midplaneY, k) - tempAt(1, midplaneY, k)) / hpx[0];
        referenceSum += dT * hz12[k - 1];
    }

    double implSum = 0.0;
    for (int k = 1; k <= nz1; ++k)
        implSum += Diagnostics::nusseltMiddleCell(k, midplaneY, tmpr, bc, spacing());

    EXPECT_TRUE(cfdtest::IsClose(referenceSum, implSum)) << "reference=" << referenceSum << " actual=" << implSum;

    double aspectRatio = 1.3;
    double referenceNusseltMiddle = 1.0 / aspectRatio + referenceSum;
    double implNusseltMiddle = Diagnostics::nusseltMiddleFromSum(implSum, aspectRatio);
    EXPECT_TRUE(cfdtest::IsClose(referenceNusseltMiddle, implNusseltMiddle))
        << "reference=" << referenceNusseltMiddle << " actual=" << implNusseltMiddle;
}

TEST_F(DiagnosticsTest, MaxRelativeDifferenceMatchesDist2DFormula) {
    std::vector<double> aData((size_t)nx1 * ny1 * nz1), bData((size_t)nx1 * ny1 * nz1);
    for (auto& v : aData) v = R() * 2.0;
    for (auto& v : bData) v = R() * 0.05;
    FieldView<double> a(aData.data(), XYZ<int>(nx1, ny1, nz1)), b(bData.data(), XYZ<int>(nx1, ny1, nz1));

    double referenceMax = 0.0;
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) {
        size_t idx = (size_t)(i - 1) + (size_t)nx1 * ((size_t)(j - 1) + (size_t)ny1 * (size_t)(k - 1));
        double diffVal = std::fabs(aData[idx] - bData[idx]);
        if (std::fabs(bData[idx]) > 0.1) diffVal /= std::fabs(bData[idx]);
        referenceMax = std::max(referenceMax, diffVal);
    }

    double implMax = 0.0;
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k)
        implMax = std::max(implMax, Diagnostics::relativeDifferenceCell(XYZ<int>(i, j, k), a, b));

    EXPECT_TRUE(cfdtest::IsClose(referenceMax, implMax)) << "reference=" << referenceMax << " actual=" << implMax;
}

TEST_F(DiagnosticsTest, AbsoluteValueIsNeverNegativeZero) {
    std::vector<double> data = {-0.0, 0.0, -2.5, 3.5, std::nan("")};
    FieldView<double> field(data.data(), XYZ<int>(5, 1, 1));
    for (int i = 1; i <= 5; ++i) {
        const double value = Diagnostics::absoluteValueCell(XYZ<int>(i, 1, 1), field);
        EXPECT_FALSE(std::signbit(value)) << "cell " << i;
        if (!std::isnan(data[i - 1])) EXPECT_EQ(value, std::fabs(data[i - 1])) << "cell " << i;
        else EXPECT_TRUE(std::isnan(value));
    }
}

TEST_F(DiagnosticsTest, RelativeDifferenceIsNeverNegativeZero) {
    std::vector<double> aData = {-0.0, 0.0, -0.0}, bData = {0.0, -0.0, -0.0};
    FieldView<double> a(aData.data(), XYZ<int>(3, 1, 1)), b(bData.data(), XYZ<int>(3, 1, 1));
    for (int i = 1; i <= 3; ++i) {
        const double value = Diagnostics::relativeDifferenceCell(XYZ<int>(i, 1, 1), a, b);
        EXPECT_EQ(value, 0.0) << "cell " << i;
        EXPECT_FALSE(std::signbit(value)) << "cell " << i;
    }
}

TEST_F(DiagnosticsTest, SinglePrecisionResidualCellsAreNeverNegativeZero) {
    std::vector<float> aData = {-0.0f, -3.0f}, bData = {0.0f, 0.5f};
    FieldView<float> a(aData.data(), XYZ<int>(2, 1, 1)), b(bData.data(), XYZ<int>(2, 1, 1));
    const float zero = Diagnostics::relativeDifferenceCell(XYZ<int>(1, 1, 1), a, b);
    EXPECT_FALSE(std::signbit(zero));
    EXPECT_FLOAT_EQ(Diagnostics::relativeDifferenceCell(XYZ<int>(2, 1, 1), a, b), 7.0f);
    EXPECT_FALSE(std::signbit(Diagnostics::absoluteValueCell(XYZ<int>(1, 1, 1), a)));
}
