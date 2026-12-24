/**
 * @file OperatorsPaddingEquivalenceTest.cpp
 * @brief GoogleTest proof that the boundary-conditional (no-ghost-padding)
 * rewrite of every finite-difference stencil in Alex's CFD solver produces
 * bit-identical output to the original ghost-padded (Fortran-matching)
 * version, across random data and every live EVD_BCx/y/z setting. Does not
 * exercise the eigendecomposition Poisson/Helmholtz solve itself (lives in
 * CudaBandedLib, already built/tested separately) -- isolates exactly the
 * architectural change in question: ghost-cell array padding vs. inline
 * boundary conditionals.
 */

#include <gtest/gtest.h>
#include "CfdTestHelpers.h"
#include "CfdTestPhysicsHelpers.h"
#include "common/RandomNumbers.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using std::vector;

namespace {

using cfdtest::PaddedField;

/// @brief A ghost-free 3D array: 1-indexed over the real interior [1, N] only.
struct UnpaddedField {
    XYZ<int> extents;
    vector<double> data;
    /// @brief Makes a field of zeros for the cells 1 to `cells` along each axis.
    explicit UnpaddedField(const XYZ<int>& cells) : extents(cells), data((size_t)cells.x * (size_t)cells.y * (size_t)cells.z, 0.0) {}
    /// @return The value of the cell, which can be changed.
    double& at(const XYZ<int>& cell) { return data[offset(cell)]; }
    /// @return The value of the cell.
    double at(const XYZ<int>& cell) const { return data[offset(cell)]; }

private:
    /// @return The place of the cell in `data`, where x varies fastest.
    size_t offset(const XYZ<int>& cell) const {
        return (size_t)(cell.x - 1) + (size_t)extents.x * ((size_t)(cell.y - 1) + (size_t)extents.y * (size_t)(cell.z - 1));
    }
};

test_random::UnitRange R(12345);

struct TempBC { bool neumannX, neumannY, neumannZ; };

/// Boundary-conditional reader for Temperature (unpadded) -- mirrors
/// EVDbounds exactly: Dirichlet -> 0, Neumann -> value at nearest real cell.
double TempRead(const UnpaddedField& t, const XYZ<int>& cell, const TempBC& bc) {
    const XYZ<bool> neumann(bc.neumannX, bc.neumannY, bc.neumannZ);
    XYZ<int> inside = cell;
    for (size_t axis = 0; axis < 3; ++axis) {
        if (cell[axis] >= 1 && cell[axis] <= t.extents[axis]) continue;
        if (!neumann[axis]) return 0.0;
        inside[axis] = cell[axis] < 1 ? 1 : t.extents[axis];
    }
    return t.at(inside);
}

/// @brief Fills the ghost layers of the temperature for the walls that `bc` names, as the operators expect them.
void FillTempGhosts(PaddedField& t, const TempBC& bc) {
    const auto kind = [](bool neumann) { return neumann ? BoundaryKind::Neumann : BoundaryKind::Dirichlet; };
    cfdtest::FillTempGhosts(t, kind(bc.neumannX), kind(bc.neumannY), kind(bc.neumannZ));
}

/// Velocity fields: ALWAYS Dirichlet-zero, unconditionally (confirmed from
/// bounds_3D.f90's VMxNew/VMyNew/VMzNew blocks -- no if/else, unlike Temp).
double VelRead(const UnpaddedField& v, const XYZ<int>& cell) {
    for (size_t axis = 0; axis < 3; ++axis)
        if (cell[axis] < 1 || cell[axis] > v.extents[axis]) return 0.0;
    return v.at(cell);
}

using cfdtest::FillVelGhostsZero;

/**
 * @brief Exercises Temperature ghosts (BC-dependent, both ends, all 3 axes)
 * AND velocity ghosts (always-zero, both ends, all 3 axes) simultaneously --
 * the most complex access pattern in the whole codebase.
 */
void CheckVgrTmp(int nx1, int ny1, int nz1, const TempBC& bc, const cfdtest::Sp& sp, cfdtest::MismatchCollector& mismatches) {
    int nx = nx1 - 1, ny = ny1 - 1, nz = nz1 - 1;
    int nx2 = nx1 + 1, ny2 = ny1 + 1, nz2 = nz1 + 1;

    PaddedField tmpr(XYZ<int>(nx2, ny2, nz2)), teta(XYZ<int>(nx2, ny2, nz2)), fdrhp(XYZ<int>(nx2, ny2, nz2));
    PaddedField vmx(XYZ<int>(nx1, ny2, nz2)), vmy(XYZ<int>(nx2, ny1, nz2)), vmz(XYZ<int>(nx2, ny2, nz1));
    UnpaddedField tmprU(XYZ<int>(nx1, ny1, nz1)), tetaU(XYZ<int>(nx1, ny1, nz1)), fdrhpU(XYZ<int>(nx1, ny1, nz1));
    UnpaddedField vmxU(XYZ<int>(nx, ny1, nz1)), vmyU(XYZ<int>(nx1, ny, nz1)), vmzU(XYZ<int>(nx1, ny1, nz));

    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) {
        double t = R(), te = R();
        tmpr.at(XYZ<int>(i, j, k)) = t; tmprU.at(XYZ<int>(i, j, k)) = t;
        teta.at(XYZ<int>(i, j, k)) = te; tetaU.at(XYZ<int>(i, j, k)) = te;
    }
    for (int i = 1; i <= nx; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmx.at(XYZ<int>(i, j, k)) = v; vmxU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmy.at(XYZ<int>(i, j, k)) = v; vmyU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz; ++k) { double v = R(); vmz.at(XYZ<int>(i, j, k)) = v; vmzU.at(XYZ<int>(i, j, k)) = v; }

    FillTempGhosts(tmpr, bc); FillTempGhosts(teta, bc);
    FillVelGhostsZero(vmx); FillVelGhostsZero(vmy); FillVelGhostsZero(vmz);

    for (int i = 1; i <= nx1; ++i) { double px = 0.5 / sp.hx12[i - 1];
        for (int j = 1; j <= ny1; ++j) { double py = 0.5 / sp.hy12[j - 1];
            for (int k = 1; k <= nz1; ++k) { double pz = 0.5 / sp.hz12[k - 1];
                double a1 = -vmy.at(XYZ<int>(i, j - 1, k)) * py, a4 = vmy.at(XYZ<int>(i, j, k)) * py;
                double a2 = -vmx.at(XYZ<int>(i - 1, j, k)) * px, a5 = vmx.at(XYZ<int>(i, j, k)) * px;
                double a6 = -vmz.at(XYZ<int>(i, j, k - 1)) * pz, a7 = vmz.at(XYZ<int>(i, j, k)) * pz;
                double a3 = -(a1 + a2 + a4 + a5 + a6 + a7);
                fdrhp.at(XYZ<int>(i, j, k)) = a1 * (tmpr.at(XYZ<int>(i, j - 1, k)) + teta.at(XYZ<int>(i, j - 1, k))) + a2 * (tmpr.at(XYZ<int>(i - 1, j, k)) + teta.at(XYZ<int>(i - 1, j, k)))
                    + a3 * (tmpr.at(XYZ<int>(i, j, k)) + teta.at(XYZ<int>(i, j, k))) + a4 * (tmpr.at(XYZ<int>(i, j + 1, k)) + teta.at(XYZ<int>(i, j + 1, k)))
                    + a5 * (tmpr.at(XYZ<int>(i + 1, j, k)) + teta.at(XYZ<int>(i + 1, j, k))) + a6 * (tmpr.at(XYZ<int>(i, j, k - 1)) + teta.at(XYZ<int>(i, j, k - 1))) + a7 * (tmpr.at(XYZ<int>(i, j, k + 1)) + teta.at(XYZ<int>(i, j, k + 1)));
            }}}

    for (int i = 1; i <= nx1; ++i) { double px = 0.5 / sp.hx12[i - 1];
        for (int j = 1; j <= ny1; ++j) { double py = 0.5 / sp.hy12[j - 1];
            for (int k = 1; k <= nz1; ++k) { double pz = 0.5 / sp.hz12[k - 1];
                double a1 = -VelRead(vmyU, XYZ<int>(i, j - 1, k)) * py, a4 = VelRead(vmyU, XYZ<int>(i, j, k)) * py;
                double a2 = -VelRead(vmxU, XYZ<int>(i - 1, j, k)) * px, a5 = VelRead(vmxU, XYZ<int>(i, j, k)) * px;
                double a6 = -VelRead(vmzU, XYZ<int>(i, j, k - 1)) * pz, a7 = VelRead(vmzU, XYZ<int>(i, j, k)) * pz;
                double a3 = -(a1 + a2 + a4 + a5 + a6 + a7);
                fdrhpU.at(XYZ<int>(i, j, k)) = a1 * (TempRead(tmprU, XYZ<int>(i, j - 1, k), bc) + TempRead(tetaU, XYZ<int>(i, j - 1, k), bc)) + a2 * (TempRead(tmprU, XYZ<int>(i - 1, j, k), bc) + TempRead(tetaU, XYZ<int>(i - 1, j, k), bc))
                    + a3 * (TempRead(tmprU, XYZ<int>(i, j, k), bc) + TempRead(tetaU, XYZ<int>(i, j, k), bc)) + a4 * (TempRead(tmprU, XYZ<int>(i, j + 1, k), bc) + TempRead(tetaU, XYZ<int>(i, j + 1, k), bc))
                    + a5 * (TempRead(tmprU, XYZ<int>(i + 1, j, k), bc) + TempRead(tetaU, XYZ<int>(i + 1, j, k), bc)) + a6 * (TempRead(tmprU, XYZ<int>(i, j, k - 1), bc) + TempRead(tetaU, XYZ<int>(i, j, k - 1), bc)) + a7 * (TempRead(tmprU, XYZ<int>(i, j, k + 1), bc) + TempRead(tetaU, XYZ<int>(i, j, k + 1), bc));
            }}}

    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k)
        mismatches.Check(fdrhp.at(XYZ<int>(i, j, k)), fdrhpU.at(XYZ<int>(i, j, k)));
}

/**
 * @brief VMy/VMz read at i+1 (may or may not be a ghost depending on i); VMx
 * read at both its own ghosts. Pure velocity -- always-zero boundary, no
 * BC-switch dependence.
 */
void CheckVgrdVx(int nx1, int ny1, int nz1, const cfdtest::Sp& sp, cfdtest::MismatchCollector& mismatches) {
    int nx = nx1 - 1, ny = ny1 - 1, nz = nz1 - 1, ny2 = ny1 + 1, nz2 = nz1 + 1;
    PaddedField vmx(XYZ<int>(nx1, ny2, nz2)), vmy(XYZ<int>(nx1 + 1, ny1, nz2)), vmz(XYZ<int>(nx1 + 1, ny2, nz1)), fdrhp(XYZ<int>(nx1, ny2, nz2));
    UnpaddedField vmxU(XYZ<int>(nx, ny1, nz1)), vmyU(XYZ<int>(nx1, ny, nz1)), vmzU(XYZ<int>(nx1, ny1, nz)), fdrhpU(XYZ<int>(nx, ny1, nz1));

    for (int i = 1; i <= nx; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmx.at(XYZ<int>(i, j, k)) = v; vmxU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmy.at(XYZ<int>(i, j, k)) = v; vmyU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz; ++k) { double v = R(); vmz.at(XYZ<int>(i, j, k)) = v; vmzU.at(XYZ<int>(i, j, k)) = v; }
    FillVelGhostsZero(vmx); FillVelGhostsZero(vmy); FillVelGhostsZero(vmz);

    for (int i = 1; i <= nx; ++i) { double px = 0.25 / sp.hpx[i];
        for (int j = 1; j <= ny1; ++j) { double py = px / sp.hy12[j - 1], py1 = sp.hx12[i - 1] * py, py2 = sp.hx12[i] * py;
            for (int k = 1; k <= nz1; ++k) { double pz = px / sp.hz12[k - 1], pz1 = sp.hx12[i - 1] * pz, pz2 = sp.hx12[i] * pz;
                double a1 = -py2 * vmy.at(XYZ<int>(i + 1, j - 1, k)) - py1 * vmy.at(XYZ<int>(i, j - 1, k));
                double a4 = py2 * vmy.at(XYZ<int>(i + 1, j, k)) + py1 * vmy.at(XYZ<int>(i, j, k));
                double a6 = -pz2 * vmz.at(XYZ<int>(i + 1, j, k - 1)) - pz1 * vmz.at(XYZ<int>(i, j, k - 1));
                double a7 = pz2 * vmz.at(XYZ<int>(i + 1, j, k)) + pz1 * vmz.at(XYZ<int>(i, j, k));
                double a2 = -vmx.at(XYZ<int>(i - 1, j, k)) * px, a5 = vmx.at(XYZ<int>(i + 1, j, k)) * px;
                double a3 = -(a1 + a4 + a6 + a7);
                fdrhp.at(XYZ<int>(i, j, k)) = a1 * vmx.at(XYZ<int>(i, j - 1, k)) + a2 * vmx.at(XYZ<int>(i - 1, j, k)) + a3 * vmx.at(XYZ<int>(i, j, k))
                    + a4 * vmx.at(XYZ<int>(i, j + 1, k)) + a5 * vmx.at(XYZ<int>(i + 1, j, k)) + a6 * vmx.at(XYZ<int>(i, j, k - 1)) + a7 * vmx.at(XYZ<int>(i, j, k + 1));
            }}}
    for (int i = 1; i <= nx; ++i) { double px = 0.25 / sp.hpx[i];
        for (int j = 1; j <= ny1; ++j) { double py = px / sp.hy12[j - 1], py1 = sp.hx12[i - 1] * py, py2 = sp.hx12[i] * py;
            for (int k = 1; k <= nz1; ++k) { double pz = px / sp.hz12[k - 1], pz1 = sp.hx12[i - 1] * pz, pz2 = sp.hx12[i] * pz;
                double a1 = -py2 * VelRead(vmyU, XYZ<int>(i + 1, j - 1, k)) - py1 * VelRead(vmyU, XYZ<int>(i, j - 1, k));
                double a4 = py2 * VelRead(vmyU, XYZ<int>(i + 1, j, k)) + py1 * VelRead(vmyU, XYZ<int>(i, j, k));
                double a6 = -pz2 * VelRead(vmzU, XYZ<int>(i + 1, j, k - 1)) - pz1 * VelRead(vmzU, XYZ<int>(i, j, k - 1));
                double a7 = pz2 * VelRead(vmzU, XYZ<int>(i + 1, j, k)) + pz1 * VelRead(vmzU, XYZ<int>(i, j, k));
                double a2 = -VelRead(vmxU, XYZ<int>(i - 1, j, k)) * px, a5 = VelRead(vmxU, XYZ<int>(i + 1, j, k)) * px;
                double a3 = -(a1 + a4 + a6 + a7);
                fdrhpU.at(XYZ<int>(i, j, k)) = a1 * VelRead(vmxU, XYZ<int>(i, j - 1, k)) + a2 * VelRead(vmxU, XYZ<int>(i - 1, j, k)) + a3 * VelRead(vmxU, XYZ<int>(i, j, k))
                    + a4 * VelRead(vmxU, XYZ<int>(i, j + 1, k)) + a5 * VelRead(vmxU, XYZ<int>(i + 1, j, k)) + a6 * VelRead(vmxU, XYZ<int>(i, j, k - 1)) + a7 * VelRead(vmxU, XYZ<int>(i, j, k + 1));
            }}}
    for (int i = 1; i <= nx; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k)
        mismatches.Check(fdrhp.at(XYZ<int>(i, j, k)), fdrhpU.at(XYZ<int>(i, j, k)));
}

/// @brief Same access-pattern class as CheckVgrdVx, for the Vy component.
void CheckVgrdVy(int nx1, int ny1, int nz1, const cfdtest::Sp& sp, cfdtest::MismatchCollector& mismatches) {
    int nx = nx1 - 1, ny = ny1 - 1, nz = nz1 - 1, ny2 = ny1 + 1, nz2 = nz1 + 1;
    PaddedField vmx(XYZ<int>(nx1, ny2, nz2)), vmy(XYZ<int>(nx1 + 1, ny1, nz2)), vmz(XYZ<int>(nx1 + 1, ny2, nz1)), fdrhp(XYZ<int>(nx1 + 1, ny1, nz2));
    UnpaddedField vmxU(XYZ<int>(nx, ny1, nz1)), vmyU(XYZ<int>(nx1, ny, nz1)), vmzU(XYZ<int>(nx1, ny1, nz)), fdrhpU(XYZ<int>(nx1, ny, nz1));
    for (int i = 1; i <= nx; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmx.at(XYZ<int>(i, j, k)) = v; vmxU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmy.at(XYZ<int>(i, j, k)) = v; vmyU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz; ++k) { double v = R(); vmz.at(XYZ<int>(i, j, k)) = v; vmzU.at(XYZ<int>(i, j, k)) = v; }
    FillVelGhostsZero(vmx); FillVelGhostsZero(vmy); FillVelGhostsZero(vmz);

    for (int j = 1; j <= ny; ++j) { double py = 0.25 / sp.hpy[j];
        for (int i = 1; i <= nx1; ++i) { double px = py / sp.hx12[i - 1], px1 = sp.hy12[j - 1] * px, px2 = sp.hy12[j] * px;
            for (int k = 1; k <= nz1; ++k) { double pz = py / sp.hz12[k - 1], pz1 = sp.hy12[j - 1] * pz, pz2 = sp.hy12[j] * pz;
                double a1 = -vmy.at(XYZ<int>(i, j - 1, k)) * py, a4 = vmy.at(XYZ<int>(i, j + 1, k)) * py;
                double a2 = -px2 * vmx.at(XYZ<int>(i - 1, j + 1, k)) - px1 * vmx.at(XYZ<int>(i - 1, j, k)), a5 = px2 * vmx.at(XYZ<int>(i, j + 1, k)) + px1 * vmx.at(XYZ<int>(i, j, k));
                double a6 = -pz2 * vmz.at(XYZ<int>(i, j + 1, k - 1)) - pz1 * vmz.at(XYZ<int>(i, j, k - 1)), a7 = pz2 * vmz.at(XYZ<int>(i, j + 1, k)) + pz1 * vmz.at(XYZ<int>(i, j, k));
                double a3 = -(a2 + a5 + a6 + a7);
                fdrhp.at(XYZ<int>(i, j, k)) = a1 * vmy.at(XYZ<int>(i, j - 1, k)) + a2 * vmy.at(XYZ<int>(i - 1, j, k)) + a3 * vmy.at(XYZ<int>(i, j, k)) + a4 * vmy.at(XYZ<int>(i, j + 1, k))
                    + a5 * vmy.at(XYZ<int>(i + 1, j, k)) + a6 * vmy.at(XYZ<int>(i, j, k - 1)) + a7 * vmy.at(XYZ<int>(i, j, k + 1));
            }}}
    for (int j = 1; j <= ny; ++j) { double py = 0.25 / sp.hpy[j];
        for (int i = 1; i <= nx1; ++i) { double px = py / sp.hx12[i - 1], px1 = sp.hy12[j - 1] * px, px2 = sp.hy12[j] * px;
            for (int k = 1; k <= nz1; ++k) { double pz = py / sp.hz12[k - 1], pz1 = sp.hy12[j - 1] * pz, pz2 = sp.hy12[j] * pz;
                double a1 = -VelRead(vmyU, XYZ<int>(i, j - 1, k)) * py, a4 = VelRead(vmyU, XYZ<int>(i, j + 1, k)) * py;
                double a2 = -px2 * VelRead(vmxU, XYZ<int>(i - 1, j + 1, k)) - px1 * VelRead(vmxU, XYZ<int>(i - 1, j, k)), a5 = px2 * VelRead(vmxU, XYZ<int>(i, j + 1, k)) + px1 * VelRead(vmxU, XYZ<int>(i, j, k));
                double a6 = -pz2 * VelRead(vmzU, XYZ<int>(i, j + 1, k - 1)) - pz1 * VelRead(vmzU, XYZ<int>(i, j, k - 1)), a7 = pz2 * VelRead(vmzU, XYZ<int>(i, j + 1, k)) + pz1 * VelRead(vmzU, XYZ<int>(i, j, k));
                double a3 = -(a2 + a5 + a6 + a7);
                fdrhpU.at(XYZ<int>(i, j, k)) = a1 * VelRead(vmyU, XYZ<int>(i, j - 1, k)) + a2 * VelRead(vmyU, XYZ<int>(i - 1, j, k)) + a3 * VelRead(vmyU, XYZ<int>(i, j, k)) + a4 * VelRead(vmyU, XYZ<int>(i, j + 1, k))
                    + a5 * VelRead(vmyU, XYZ<int>(i + 1, j, k)) + a6 * VelRead(vmyU, XYZ<int>(i, j, k - 1)) + a7 * VelRead(vmyU, XYZ<int>(i, j, k + 1));
            }}}
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny; ++j) for (int k = 1; k <= nz1; ++k)
        mismatches.Check(fdrhp.at(XYZ<int>(i, j, k)), fdrhpU.at(XYZ<int>(i, j, k)));
}

/// @brief Same access-pattern class as CheckVgrdVx, for the Vz component.
void CheckVgrdVz(int nx1, int ny1, int nz1, const cfdtest::Sp& sp, cfdtest::MismatchCollector& mismatches) {
    int nx = nx1 - 1, ny = ny1 - 1, nz = nz1 - 1, ny2 = ny1 + 1, nz2 = nz1 + 1;
    PaddedField vmx(XYZ<int>(nx1, ny2, nz2)), vmy(XYZ<int>(nx1 + 1, ny1, nz2)), vmz(XYZ<int>(nx1 + 1, ny2, nz1)), fdrhp(XYZ<int>(nx1 + 1, ny2, nz1));
    UnpaddedField vmxU(XYZ<int>(nx, ny1, nz1)), vmyU(XYZ<int>(nx1, ny, nz1)), vmzU(XYZ<int>(nx1, ny1, nz)), fdrhpU(XYZ<int>(nx1, ny1, nz));
    for (int i = 1; i <= nx; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmx.at(XYZ<int>(i, j, k)) = v; vmxU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmy.at(XYZ<int>(i, j, k)) = v; vmyU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz; ++k) { double v = R(); vmz.at(XYZ<int>(i, j, k)) = v; vmzU.at(XYZ<int>(i, j, k)) = v; }
    FillVelGhostsZero(vmx); FillVelGhostsZero(vmy); FillVelGhostsZero(vmz);

    for (int k = 1; k <= nz; ++k) { double pz = 0.25 / sp.hpz[k];
        for (int i = 1; i <= nx1; ++i) { double px = pz / sp.hx12[i - 1], px1 = sp.hz12[k - 1] * px, px2 = sp.hz12[k] * px;
            for (int j = 1; j <= ny1; ++j) { double py = pz / sp.hy12[j - 1], py1 = sp.hz12[k - 1] * py, py2 = sp.hz12[k] * py;
                double a6 = -vmz.at(XYZ<int>(i, j, k - 1)) * pz, a7 = vmz.at(XYZ<int>(i, j, k + 1)) * pz;
                double a2 = -px2 * vmx.at(XYZ<int>(i - 1, j, k + 1)) - px1 * vmx.at(XYZ<int>(i - 1, j, k)), a5 = px2 * vmx.at(XYZ<int>(i, j, k + 1)) + px1 * vmx.at(XYZ<int>(i, j, k));
                double a1 = -py2 * vmy.at(XYZ<int>(i, j - 1, k + 1)) - py1 * vmy.at(XYZ<int>(i, j - 1, k)), a4 = py2 * vmy.at(XYZ<int>(i, j, k + 1)) + py1 * vmy.at(XYZ<int>(i, j, k));
                double a3 = -(a2 + a5 + a1 + a4);
                fdrhp.at(XYZ<int>(i, j, k)) = a1 * vmz.at(XYZ<int>(i, j - 1, k)) + a2 * vmz.at(XYZ<int>(i - 1, j, k)) + a3 * vmz.at(XYZ<int>(i, j, k)) + a4 * vmz.at(XYZ<int>(i, j + 1, k))
                    + a5 * vmz.at(XYZ<int>(i + 1, j, k)) + a6 * vmz.at(XYZ<int>(i, j, k - 1)) + a7 * vmz.at(XYZ<int>(i, j, k + 1));
            }}}
    for (int k = 1; k <= nz; ++k) { double pz = 0.25 / sp.hpz[k];
        for (int i = 1; i <= nx1; ++i) { double px = pz / sp.hx12[i - 1], px1 = sp.hz12[k - 1] * px, px2 = sp.hz12[k] * px;
            for (int j = 1; j <= ny1; ++j) { double py = pz / sp.hy12[j - 1], py1 = sp.hz12[k - 1] * py, py2 = sp.hz12[k] * py;
                double a6 = -VelRead(vmzU, XYZ<int>(i, j, k - 1)) * pz, a7 = VelRead(vmzU, XYZ<int>(i, j, k + 1)) * pz;
                double a2 = -px2 * VelRead(vmxU, XYZ<int>(i - 1, j, k + 1)) - px1 * VelRead(vmxU, XYZ<int>(i - 1, j, k)), a5 = px2 * VelRead(vmxU, XYZ<int>(i, j, k + 1)) + px1 * VelRead(vmxU, XYZ<int>(i, j, k));
                double a1 = -py2 * VelRead(vmyU, XYZ<int>(i, j - 1, k + 1)) - py1 * VelRead(vmyU, XYZ<int>(i, j - 1, k)), a4 = py2 * VelRead(vmyU, XYZ<int>(i, j, k + 1)) + py1 * VelRead(vmyU, XYZ<int>(i, j, k));
                double a3 = -(a2 + a5 + a1 + a4);
                fdrhpU.at(XYZ<int>(i, j, k)) = a1 * VelRead(vmzU, XYZ<int>(i, j - 1, k)) + a2 * VelRead(vmzU, XYZ<int>(i - 1, j, k)) + a3 * VelRead(vmzU, XYZ<int>(i, j, k)) + a4 * VelRead(vmzU, XYZ<int>(i, j + 1, k))
                    + a5 * VelRead(vmzU, XYZ<int>(i + 1, j, k)) + a6 * VelRead(vmzU, XYZ<int>(i, j, k - 1)) + a7 * VelRead(vmzU, XYZ<int>(i, j, k + 1));
            }}}
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz; ++k)
        mismatches.Check(fdrhp.at(XYZ<int>(i, j, k)), fdrhpU.at(XYZ<int>(i, j, k)));
}

/// @brief Simplest pattern: each component read at its own lower ghost only (i-1/j-1/k-1 at the loop's lower bound).
void CheckFdDiv(int nx1, int ny1, int nz1, const cfdtest::Sp& sp, cfdtest::MismatchCollector& mismatches) {
    int nx = nx1 - 1, ny = ny1 - 1, nz = nz1 - 1, ny2 = ny1 + 1, nz2 = nz1 + 1;
    PaddedField vmx(XYZ<int>(nx1, ny2, nz2)), vmy(XYZ<int>(nx1 + 1, ny1, nz2)), vmz(XYZ<int>(nx1 + 1, ny2, nz1)), fdrhp(XYZ<int>(nx1, ny1, nz1));
    UnpaddedField vmxU(XYZ<int>(nx, ny1, nz1)), vmyU(XYZ<int>(nx1, ny, nz1)), vmzU(XYZ<int>(nx1, ny1, nz)), fdrhpU(XYZ<int>(nx1, ny1, nz1));
    for (int i = 1; i <= nx; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmx.at(XYZ<int>(i, j, k)) = v; vmxU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmy.at(XYZ<int>(i, j, k)) = v; vmyU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz; ++k) { double v = R(); vmz.at(XYZ<int>(i, j, k)) = v; vmzU.at(XYZ<int>(i, j, k)) = v; }
    FillVelGhostsZero(vmx); FillVelGhostsZero(vmy); FillVelGhostsZero(vmz);

    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k)
        fdrhp.at(XYZ<int>(i, j, k)) = (vmx.at(XYZ<int>(i, j, k)) - vmx.at(XYZ<int>(i - 1, j, k))) / sp.hx12[i - 1]
            + (vmy.at(XYZ<int>(i, j, k)) - vmy.at(XYZ<int>(i, j - 1, k))) / sp.hy12[j - 1]
            + (vmz.at(XYZ<int>(i, j, k)) - vmz.at(XYZ<int>(i, j, k - 1))) / sp.hz12[k - 1];
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k)
        fdrhpU.at(XYZ<int>(i, j, k)) = (VelRead(vmxU, XYZ<int>(i, j, k)) - VelRead(vmxU, XYZ<int>(i - 1, j, k))) / sp.hx12[i - 1]
            + (VelRead(vmyU, XYZ<int>(i, j, k)) - VelRead(vmyU, XYZ<int>(i, j - 1, k))) / sp.hy12[j - 1]
            + (VelRead(vmzU, XYZ<int>(i, j, k)) - VelRead(vmzU, XYZ<int>(i, j, k - 1))) / sp.hz12[k - 1];
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k)
        mismatches.Check(fdrhp.at(XYZ<int>(i, j, k)), fdrhpU.at(XYZ<int>(i, j, k)));
}

/**
 * @brief Temperature ONE-SIDED wall stencil, reads Tmpr(0,j,k) [ghost] AND
 * Tmpr(2,j,k) [real interior, 2 cells in] -- the case where a ghost read is
 * combined with a non-adjacent real read in the SAME formula.
 */
void CheckNusselt(int nx1, int ny1, int nz1, const TempBC& bc, const cfdtest::Sp& sp, cfdtest::MismatchCollector& mismatches) {
    PaddedField tmpr(XYZ<int>(nx1 + 1, ny1 + 1, nz1 + 1));
    UnpaddedField tmprU(XYZ<int>(nx1, ny1, nz1));
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); tmpr.at(XYZ<int>(i, j, k)) = v; tmprU.at(XYZ<int>(i, j, k)) = v; }
    FillTempGhosts(tmpr, bc);

    double div = sp.hpx[0] * sp.hpx[1] * (sp.hpx[0] + sp.hpx[1]);
    double f0 = sp.hpx[1] * (sp.hpx[1] + 2.0 * sp.hpx[0]);
    double f1 = -(sp.hpx[1] + sp.hpx[0]) * (sp.hpx[1] + sp.hpx[0]);
    double f2 = sp.hpx[0] * sp.hpx[0];

    double snuP = 0.0, snuU = 0.0;
    for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) {
        double dtP = (f0 * tmpr.at(XYZ<int>(0, j, k)) + f1 * tmpr.at(XYZ<int>(1, j, k)) + f2 * tmpr.at(XYZ<int>(2, j, k))) / div;
        snuP += dtP * sp.hy12[j - 1] * sp.hz12[k - 1];
        double dtU = (f0 * TempRead(tmprU, XYZ<int>(0, j, k), bc) + f1 * TempRead(tmprU, XYZ<int>(1, j, k), bc) + f2 * TempRead(tmprU, XYZ<int>(2, j, k), bc)) / div;
        snuU += dtU * sp.hy12[j - 1] * sp.hz12[k - 1];
    }
    mismatches.Check(snuP, snuU);
}

/// @brief Kinetic-energy integrand: each velocity component read at its own lower ghost, face-averaged and squared.
void CheckEkinem(int nx1, int ny1, int nz1, const cfdtest::Sp& sp, cfdtest::MismatchCollector& mismatches) {
    int nx = nx1 - 1, ny = ny1 - 1, nz = nz1 - 1, ny2 = ny1 + 1, nz2 = nz1 + 1;
    PaddedField vmx(XYZ<int>(nx1, ny2, nz2)), vmy(XYZ<int>(nx1 + 1, ny1, nz2)), vmz(XYZ<int>(nx1 + 1, ny2, nz1));
    UnpaddedField vmxU(XYZ<int>(nx, ny1, nz1)), vmyU(XYZ<int>(nx1, ny, nz1)), vmzU(XYZ<int>(nx1, ny1, nz));
    for (int i = 1; i <= nx; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmx.at(XYZ<int>(i, j, k)) = v; vmxU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny; ++j) for (int k = 1; k <= nz1; ++k) { double v = R(); vmy.at(XYZ<int>(i, j, k)) = v; vmyU.at(XYZ<int>(i, j, k)) = v; }
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz; ++k) { double v = R(); vmz.at(XYZ<int>(i, j, k)) = v; vmzU.at(XYZ<int>(i, j, k)) = v; }
    FillVelGhostsZero(vmx); FillVelGhostsZero(vmy); FillVelGhostsZero(vmz);

    double ssP = 0.0, ssU = 0.0;
    for (int i = 1; i <= nx1; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz1; ++k) {
        double tx = vmx.at(XYZ<int>(i, j, k)) + vmx.at(XYZ<int>(i - 1, j, k)); tx *= tx;
        double ty = vmy.at(XYZ<int>(i, j, k)) + vmy.at(XYZ<int>(i, j - 1, k)); ty *= ty;
        double tz = vmz.at(XYZ<int>(i, j, k)) + vmz.at(XYZ<int>(i, j, k - 1)); tz *= tz;
        ssP += 0.125 * (tx + ty + tz) * sp.hx12[i - 1] * sp.hy12[j - 1] * sp.hz12[k - 1];

        double ux = VelRead(vmxU, XYZ<int>(i, j, k)) + VelRead(vmxU, XYZ<int>(i - 1, j, k)); ux *= ux;
        double uy = VelRead(vmyU, XYZ<int>(i, j, k)) + VelRead(vmyU, XYZ<int>(i, j - 1, k)); uy *= uy;
        double uz = VelRead(vmzU, XYZ<int>(i, j, k)) + VelRead(vmzU, XYZ<int>(i, j, k - 1)); uz *= uz;
        ssU += 0.125 * (ux + uy + uz) * sp.hx12[i - 1] * sp.hy12[j - 1] * sp.hz12[k - 1];
    }
    mismatches.Check(ssP, ssU);
}

} // namespace

TEST(PaddingEquivalenceTest, VgrTmp) {
    cfdtest::MismatchCollector mismatches("VgrTmp");
    bool bcVals[] = {false, true};
    for (int nx1 : cfdtest::TestGridSizes()) for (int ny1 : cfdtest::TestGridSizes()) for (int nz1 : cfdtest::TestGridSizes()) {
        cfdtest::Sp sp(std::max({nx1, ny1, nz1}) + 2);
        for (bool bx : bcVals) for (bool by : bcVals) for (bool bz : bcVals)
            CheckVgrTmp(nx1, ny1, nz1, TempBC{bx, by, bz}, sp, mismatches);
    }
    mismatches.Finish();
}

TEST(PaddingEquivalenceTest, Nusselt) {
    cfdtest::MismatchCollector mismatches("Nusselt");
    bool bcVals[] = {false, true};
    for (int nx1 : cfdtest::TestGridSizes()) for (int ny1 : cfdtest::TestGridSizes()) for (int nz1 : cfdtest::TestGridSizes()) {
        cfdtest::Sp sp(std::max({nx1, ny1, nz1}) + 2);
        for (bool bx : bcVals) for (bool by : bcVals) for (bool bz : bcVals)
            CheckNusselt(nx1, ny1, nz1, TempBC{bx, by, bz}, sp, mismatches);
    }
    mismatches.Finish();
}

TEST(PaddingEquivalenceTest, VgrdVx) {
    cfdtest::MismatchCollector mismatches("VgrdVx");
    for (int nx1 : cfdtest::TestGridSizes()) for (int ny1 : cfdtest::TestGridSizes()) for (int nz1 : cfdtest::TestGridSizes()) {
        cfdtest::Sp sp(std::max({nx1, ny1, nz1}) + 2);
        CheckVgrdVx(nx1, ny1, nz1, sp, mismatches);
    }
    mismatches.Finish();
}

TEST(PaddingEquivalenceTest, VgrdVy) {
    cfdtest::MismatchCollector mismatches("VgrdVy");
    for (int nx1 : cfdtest::TestGridSizes()) for (int ny1 : cfdtest::TestGridSizes()) for (int nz1 : cfdtest::TestGridSizes()) {
        cfdtest::Sp sp(std::max({nx1, ny1, nz1}) + 2);
        CheckVgrdVy(nx1, ny1, nz1, sp, mismatches);
    }
    mismatches.Finish();
}

TEST(PaddingEquivalenceTest, VgrdVz) {
    cfdtest::MismatchCollector mismatches("VgrdVz");
    for (int nx1 : cfdtest::TestGridSizes()) for (int ny1 : cfdtest::TestGridSizes()) for (int nz1 : cfdtest::TestGridSizes()) {
        cfdtest::Sp sp(std::max({nx1, ny1, nz1}) + 2);
        CheckVgrdVz(nx1, ny1, nz1, sp, mismatches);
    }
    mismatches.Finish();
}

TEST(PaddingEquivalenceTest, FdDiv) {
    cfdtest::MismatchCollector mismatches("FdDiv");
    for (int nx1 : cfdtest::TestGridSizes()) for (int ny1 : cfdtest::TestGridSizes()) for (int nz1 : cfdtest::TestGridSizes()) {
        cfdtest::Sp sp(std::max({nx1, ny1, nz1}) + 2);
        CheckFdDiv(nx1, ny1, nz1, sp, mismatches);
    }
    mismatches.Finish();
}

TEST(PaddingEquivalenceTest, Ekinem) {
    cfdtest::MismatchCollector mismatches("Ekinem");
    for (int nx1 : cfdtest::TestGridSizes()) for (int ny1 : cfdtest::TestGridSizes()) for (int nz1 : cfdtest::TestGridSizes()) {
        cfdtest::Sp sp(std::max({nx1, ny1, nz1}) + 2);
        CheckEkinem(nx1, ny1, nz1, sp, mismatches);
    }
    mismatches.Finish();
}
