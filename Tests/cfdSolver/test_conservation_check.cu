/**
 * @file test_conservation_check.cu
 * @brief GoogleTest verification of ConservationCheck, the port of Check (check_3D.f90), against a transcription, loop for loop, of
 * the original's Fortran.
 *
 * The reference below is written from check_3D.f90 and the routines it calls (FDdiv, VgrTmp, VgrdVx, VgrdVy, VgrdVz, GradPx,
 * GradPy, GradPz), with the original's names, its ghost-padded arrays, its loop bounds (including the loop that runs one cell too
 * few in y in the last sum) and its order of arithmetic. Random velocity, temperature and pressure fields, the new velocity
 * and the velocity the step started from, go to the GPU and to the reference, over grids that differ along every axis and over
 * every combination of the temperature's boundary kinds; the sums are compared within rounding error of the size of their terms,
 * the maxima and their cells exactly as the original defines them. Further tests put single values where one cell must win, to
 * check the original's rules for the first of equal maxima, for the scaling by the speed, and for the cells at the corners of
 * the grid, which random fields rarely reach.
 *
 * Needs a real CUDA device; the tests skip themselves without one.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include "CfdSimulation.h"
#include "CfdTestHelpers.h"
#include "CfdTestPhysicsHelpers.h"
#include "physics/ConservationCheck.h"
#include "setup/GpuSolverSetup.h"

namespace {

using cfdtest::PaddedField;

/// @return The number of CUDA devices; 0 if the query fails.
int deviceCount() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

/// @brief The grid and boundary kinds of one test case, and the seed of its random fields.
struct Case {
    int nx, ny, nz;
    BoundaryKind bx, by, bz;
    unsigned seed;
};

/// @return A configuration of the case's grid with every field on GPU 0, a clustered mesh and ratios other than 1.
SimulationConfig configurationOf(const Case& c) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(c.nx, c.ny, c.nz);
    config.aspectRatio = 2.5;
    config.widthRatio = 0.4;
    config.grashof = 1.85185185e7;
    config.prandtl = 0.054;
    config.hartmann = 10.0;
    config.timeStep = 1e-4;
    config.meshStretchingFactor = 3.0;
    config.temperatureBoundaries = WallBoundaries(c.bx, c.by, c.bz);
    for (FieldGpuConfig* field : {&config.gpuTemperature, &config.gpuVelocity.x, &config.gpuVelocity.y, &config.gpuVelocity.z, &config.gpuPressure, &config.gpuPotential})
        field->device = 0;
    return config;
}

/**
 * @return The grids and boundary kinds the random comparisons run over: every combination of the temperature's boundary kinds on
 * one grid, and further grids with different sizes along each axis, so that no axis is mistaken for another.
 */
std::vector<Case> randomCases() {
    const BoundaryKind D = BoundaryKind::Dirichlet, N = BoundaryKind::Neumann;
    std::vector<Case> cases;
    unsigned seed = 1;
    for (BoundaryKind bx : {D, N})
        for (BoundaryKind by : {D, N})
            for (BoundaryKind bz : {D, N}) cases.push_back({5, 7, 6, bx, by, bz, seed++});
    cases.push_back({8, 5, 9, D, N, N, seed++});
    cases.push_back({13, 8, 5, N, D, N, seed++});
    cases.push_back({6, 11, 7, D, D, N, seed++});
    return cases;
}

/// @brief Fills fields with values of both small and large speed, so that the scaling of the divergence applies to some cells and not others.
class Random {
public:
    explicit Random(unsigned seed) : engine_(seed) {}

    /// @return A value in [-1, 1).
    double signedUnit() { return unit_(engine_); }

    /// @return A velocity component: mostly small, sometimes large enough that the squared speed of a cell exceeds 1.
    double velocity() { return signedUnit() * (pick_(engine_) == 0 ? 1.6 : 0.4); }

private:
    std::mt19937 engine_;
    std::uniform_real_distribution<double> unit_{-1.0, 1.0};
    std::uniform_int_distribution<int> pick_{0, 2};
};

/// @brief Everything one check reads: the level the step started from, the level it solved (only its velocity is read) and the pressure.
template<typename Real>
struct CheckInputs {
    HostFlow<Real> started;
    HostFlow<Real> solved;
    HostField<Real> pressure;
};

/// @return A flow with random temperature and velocity.
template<typename Real>
HostFlow<Real> randomFlow(const StaggeredGrid& grid, Random& random) {
    HostFlow<Real> flow = HostFlow<Real>::zeros(grid);
    for (Real& value : flow.temperature.cells) value = (Real)random.signedUnit();
    for (size_t axis = 0; axis < 3; ++axis)
        for (Real& value : flow.velocity[axis].cells) value = (Real)random.velocity();
    return flow;
}

/// @return Random inputs for the grid of `config`.
template<typename Real>
CheckInputs<Real> randomInputs(const SimulationConfig& config, unsigned seed) {
    const StaggeredGrid grid(config);
    Random random(seed);
    CheckInputs<Real> inputs{randomFlow<Real>(grid, random), randomFlow<Real>(grid, random), HostField<Real>::zeros(grid.cellCentred())};
    for (Real& value : inputs.pressure.cells) value = (Real)random.signedUnit();
    return inputs;
}

/// @return Inputs of zeros for the grid of `config`.
template<typename Real>
CheckInputs<Real> zeroInputs(const SimulationConfig& config) {
    const StaggeredGrid grid(config);
    return CheckInputs<Real>{HostFlow<Real>::zeros(grid), HostFlow<Real>::zeros(grid), HostField<Real>::zeros(grid.cellCentred())};
}

/// @brief A run's mesh, fields and device meshes, built as CfdSimulation builds them.
template<typename Real>
struct Rig {
    explicit Rig(SimulationConfig configuration)
        : config(std::move(configuration)), coefficients(config), mesh(Mesh<Real>::generate(config)), meshes(mesh, config),
          fields(GpuSolverBuilder::build<Real>(config, coefficients, mesh)) {}

    /// @brief Puts the two levels and the pressure of `inputs` on the GPU: the started level as current, the solved level as the one just solved.
    void load(const CheckInputs<Real>& inputs) {
        fields.uploadLevels(inputs.started, inputs.solved);
        fields.pressure.upload(inputs.pressure.cells, fields.pressureCorrection.handle());
        fields.synch();
    }

    SimulationConfig config;
    Coefficients<Real> coefficients;
    Mesh<Real> mesh;
    DeviceMeshes<Real> meshes;
    FlowFields<Real> fields;
};

/// @return The report of a check of `inputs` on the GPU.
template<typename Real>
ConservationReport<Real> measureOnGpu(const SimulationConfig& config, const CheckInputs<Real>& inputs) {
    Rig<Real> rig(config);
    rig.load(inputs);
    ConservationCheck<Real> check(rig.config, rig.meshes, rig.fields);
    return check.measure();
}

/// @return `field` as a ghost-padded array, with zero in the ghosts.
template<typename Real>
PaddedField padded(const HostField<Real>& field) {
    PaddedField result(XYZ<int>(field.extents.x + 1, field.extents.y + 1, field.extents.z + 1));
    for (int k = 1; k <= field.extents.z; ++k)
        for (int j = 1; j <= field.extents.y; ++j)
            for (int i = 1; i <= field.extents.x; ++i)
                result.at(XYZ<int>(i, j, k)) = (double)field.cells[cfdtest::Uidx(XYZ<int>(i, j, k), field.extents.x, field.extents.y)];
    return result;
}

/// @return `values` in double precision.
template<typename Real>
std::vector<double> widened(const std::vector<Real>& values) {
    return std::vector<double>(values.begin(), values.end());
}

/// @brief The arrays of the original, under its names: ghost-padded, 1-based, with the temperature's ghosts set by its boundary kinds.
struct OriginalArrays {
    int Nx, Ny, Nz, Nx1, Ny1, Nz1;
    std::vector<double> Hx12, Hy12, Hz12, HPx, HPy, HPz, Teta;
    PaddedField VMx, VMy, VMz;
    PaddedField VMxNew, VMyNew, VMzNew;
    PaddedField Tmpr, Prs;
};

/// @return The original's arrays for `inputs`, on `mesh`, with the temperature's boundary kinds `bc`.
template<typename Real>
OriginalArrays originalArraysOf(const Mesh<Real>& mesh, const CheckInputs<Real>& inputs, const WallBoundaries& bc) {
    const int nx = inputs.started.velocity[0].extents.x;
    const int ny = inputs.started.velocity[1].extents.y;
    const int nz = inputs.started.velocity[2].extents.z;
    OriginalArrays a{nx, ny, nz, nx + 1, ny + 1, nz + 1,
                     widened(mesh.cellWidths().x), widened(mesh.cellWidths().y), widened(mesh.cellWidths().z),
                     widened(mesh.centreGaps().x), widened(mesh.centreGaps().y), widened(mesh.centreGaps().z),
                     widened(mesh.conductionProfile()),
                     padded(inputs.started.velocity[0]), padded(inputs.started.velocity[1]), padded(inputs.started.velocity[2]),
                     padded(inputs.solved.velocity[0]), padded(inputs.solved.velocity[1]), padded(inputs.solved.velocity[2]),
                     padded(inputs.started.temperature), padded(inputs.pressure)};
    cfdtest::FillTempGhosts(a.Tmpr, bc.low.x, bc.low.y, bc.low.z);
    return a;
}

/// @brief A sum and the sum of the sizes of its terms, which is the scale of the rounding error that any order of adding them may carry.
struct Sum {
    double value = 0.0;
    double termSize = 0.0;

    void add(double term) {
        value += term;
        termSize += std::fabs(term);
    }
};

/// @brief What the first part of Check finds.
struct DivergenceFindings {
    double largest;
    double largestScaledSquare;
    XYZ<int> cell;
};

/**
 * @brief FDdiv (divvel_3D_alloc.f90) and the first two parts of Check, lines 16 to 52 of check_3D.f90.
 *
 * The divergence of the new velocity, VMxNew, VMyNew and VMzNew, is taken at every cell; ` Div=` is the largest |FDRHP| and
 * `Maximum of Div(V)` the square root of the largest pp, where pp is FDRHP squared and, if the squared speed vv of the velocity
 * VMx, VMy, VMz the step started from exceeds 1, divided by vv. A cell replaces the largest only if its pp is strictly greater,
 * so the first of equal values, in the order of loops i, j, k, is the one reported.
 */
DivergenceFindings divergenceOfNewVelocity(const OriginalArrays& a) {
    PaddedField FDRHP(XYZ<int>(a.Nx1 + 1, a.Ny1 + 1, a.Nz1 + 1));
    double largest = 0.0;
    for (int i = 1; i <= a.Nx1; ++i)
        for (int j = 1; j <= a.Ny1; ++j)
            for (int k = 1; k <= a.Nz1; ++k) {
                FDRHP.at(XYZ<int>(i, j, k)) = (a.VMxNew.at(XYZ<int>(i, j, k)) - a.VMxNew.at(XYZ<int>(i - 1, j, k))) / a.Hx12[i - 1]
                                  + (a.VMyNew.at(XYZ<int>(i, j, k)) - a.VMyNew.at(XYZ<int>(i, j - 1, k))) / a.Hy12[j - 1]
                                  + (a.VMzNew.at(XYZ<int>(i, j, k)) - a.VMzNew.at(XYZ<int>(i, j, k - 1))) / a.Hz12[k - 1];
                largest = std::max(largest, std::fabs(FDRHP.at(XYZ<int>(i, j, k))));
            }
    double SSS = 0.0;
    XYZ<int> cell(0, 0, 0);
    for (int i = 1; i <= a.Nx1; ++i)
        for (int j = 1; j <= a.Ny1; ++j)
            for (int k = 1; k <= a.Nz1; ++k) {
                double pp = FDRHP.at(XYZ<int>(i, j, k)) * FDRHP.at(XYZ<int>(i, j, k));
                const double vx = 0.5 * (a.VMx.at(XYZ<int>(i, j, k)) + a.VMx.at(XYZ<int>(i - 1, j, k)));
                const double vy = 0.5 * (a.VMy.at(XYZ<int>(i, j, k)) + a.VMy.at(XYZ<int>(i, j - 1, k)));
                const double vz = 0.5 * (a.VMz.at(XYZ<int>(i, j, k)) + a.VMz.at(XYZ<int>(i, j, k - 1)));
                const double vv = vx * vx + vy * vy + vz * vz;
                if (vv > 1.0) pp = pp / vv;
                if (pp > SSS) {
                    SSS = pp;
                    cell = XYZ<int>(i, j, k);
                }
            }
    return DivergenceFindings{largest, SSS, cell};
}

/// @brief The three parts of a sum over the volume, one per axis.
struct SumsByAxis {
    Sum x, y, z;
};

/// @brief `Check of <grad(p),V>`, lines 56 to 99 of check_3D.f90 with GradPx, GradPy and GradPz of gradp_3D.f90.
SumsByAxis pressureWork(const OriginalArrays& a) {
    SumsByAxis s;
    for (int i = 1; i <= a.Nx; ++i)
        for (int j = 1; j <= a.Ny1; ++j)
            for (int k = 1; k <= a.Nz1; ++k) {
                const double RHSx = (a.Prs.at(XYZ<int>(i + 1, j, k)) - a.Prs.at(XYZ<int>(i, j, k))) / a.HPx[i];
                s.x.add(a.VMx.at(XYZ<int>(i, j, k)) * RHSx * a.HPx[i] * a.Hy12[j - 1] * a.Hz12[k - 1]);
            }
    for (int i = 1; i <= a.Nx1; ++i)
        for (int j = 1; j <= a.Ny; ++j)
            for (int k = 1; k <= a.Nz1; ++k) {
                const double RHSy = (a.Prs.at(XYZ<int>(i, j + 1, k)) - a.Prs.at(XYZ<int>(i, j, k))) / a.HPy[j];
                s.y.add(a.VMy.at(XYZ<int>(i, j, k)) * RHSy * a.Hx12[i - 1] * a.HPy[j] * a.Hz12[k - 1]);
            }
    for (int i = 1; i <= a.Nx1; ++i)
        for (int j = 1; j <= a.Ny1; ++j)
            for (int k = 1; k <= a.Nz; ++k) {
                const double RHSz = (a.Prs.at(XYZ<int>(i, j, k + 1)) - a.Prs.at(XYZ<int>(i, j, k))) / a.HPz[k];
                s.z.add(a.VMz.at(XYZ<int>(i, j, k)) * RHSz * a.Hx12[i - 1] * a.Hy12[j - 1] * a.HPz[k]);
            }
    return s;
}

/**
 * @brief `Check of < (Vgrad)Tmpr,Tmpr>`, lines 104 to 122 of check_3D.f90 with VgrTmp of vgradf_3D.f90.
 *
 * Tmpr is the temperature the step started from and Teta the conduction profile, which depends on the x index only.
 */
Sum temperatureAdvectionWork(const OriginalArrays& a) {
    Sum Stmpr;
    for (int i = 1; i <= a.Nx1; ++i) {
        const double px = 0.5 / a.Hx12[i - 1];
        for (int j = 1; j <= a.Ny1; ++j) {
            const double py = 0.5 / a.Hy12[j - 1];
            for (int k = 1; k <= a.Nz1; ++k) {
                const double pz = 0.5 / a.Hz12[k - 1];
                const double A1 = -a.VMy.at(XYZ<int>(i, j - 1, k)) * py;
                const double A4 = a.VMy.at(XYZ<int>(i, j, k)) * py;
                const double A2 = -a.VMx.at(XYZ<int>(i - 1, j, k)) * px;
                const double A5 = a.VMx.at(XYZ<int>(i, j, k)) * px;
                const double A6 = -a.VMz.at(XYZ<int>(i, j, k - 1)) * pz;
                const double A7 = a.VMz.at(XYZ<int>(i, j, k)) * pz;
                const double A3 = -(A1 + A2 + A4 + A5 + A6 + A7);
                const double FDRHP = A1 * (a.Tmpr.at(XYZ<int>(i, j - 1, k)) + a.Teta[i]) + A2 * (a.Tmpr.at(XYZ<int>(i - 1, j, k)) + a.Teta[i - 1])
                                   + A3 * (a.Tmpr.at(XYZ<int>(i, j, k)) + a.Teta[i]) + A4 * (a.Tmpr.at(XYZ<int>(i, j + 1, k)) + a.Teta[i])
                                   + A5 * (a.Tmpr.at(XYZ<int>(i + 1, j, k)) + a.Teta[i + 1]) + A6 * (a.Tmpr.at(XYZ<int>(i, j, k - 1)) + a.Teta[i])
                                   + A7 * (a.Tmpr.at(XYZ<int>(i, j, k + 1)) + a.Teta[i]);
                Stmpr.add(FDRHP * (a.Tmpr.at(XYZ<int>(i, j, k)) + a.Teta[i]) * a.Hx12[i - 1] * a.Hy12[j - 1] * a.Hz12[k - 1]);
            }
        }
    }
    return Stmpr;
}

/// @brief What the momentum part of Check finds: the sums per axis, and per axis the largest of 0 and the cell values of advection times velocity.
struct MomentumFindings {
    SumsByAxis sums;
    XYZ<double> largest;
};

/**
 * @brief `Check of < (Vgrad)V, V>` and `Maximal values of convective terms`, lines 124 to 195 of check_3D.f90 with VgrdVx, VgrdVy
 * and VgrdVz of vgradf_3D.f90.
 */
MomentumFindings momentumAdvectionWork(const OriginalArrays& a) {
    SumsByAxis s;
    double Px = 0.0, Py = 0.0, Pz = 0.0;
    for (int i = 1; i <= a.Nx; ++i) {
        const double px = 0.25 / a.HPx[i];
        for (int j = 1; j <= a.Ny1; ++j) {
            const double py = px / a.Hy12[j - 1];
            const double py1 = a.Hx12[i - 1] * py;
            const double py2 = a.Hx12[i] * py;
            for (int k = 1; k <= a.Nz1; ++k) {
                const double pz = px / a.Hz12[k - 1];
                const double pz1 = a.Hx12[i - 1] * pz;
                const double pz2 = a.Hx12[i] * pz;
                const double A1 = -py2 * a.VMy.at(XYZ<int>(i + 1, j - 1, k)) - py1 * a.VMy.at(XYZ<int>(i, j - 1, k));
                const double A4 = py2 * a.VMy.at(XYZ<int>(i + 1, j, k)) + py1 * a.VMy.at(XYZ<int>(i, j, k));
                const double A6 = -pz2 * a.VMz.at(XYZ<int>(i + 1, j, k - 1)) - pz1 * a.VMz.at(XYZ<int>(i, j, k - 1));
                const double A7 = pz2 * a.VMz.at(XYZ<int>(i + 1, j, k)) + pz1 * a.VMz.at(XYZ<int>(i, j, k));
                const double A2 = -a.VMx.at(XYZ<int>(i - 1, j, k)) * px;
                const double A5 = a.VMx.at(XYZ<int>(i + 1, j, k)) * px;
                const double A3 = -(A1 + A4 + A6 + A7);
                const double FDRHP = A1 * a.VMx.at(XYZ<int>(i, j - 1, k)) + A2 * a.VMx.at(XYZ<int>(i - 1, j, k)) + A3 * a.VMx.at(XYZ<int>(i, j, k))
                                   + A4 * a.VMx.at(XYZ<int>(i, j + 1, k)) + A5 * a.VMx.at(XYZ<int>(i + 1, j, k)) + A6 * a.VMx.at(XYZ<int>(i, j, k - 1))
                                   + A7 * a.VMx.at(XYZ<int>(i, j, k + 1));
                const double expr = FDRHP * a.VMx.at(XYZ<int>(i, j, k));
                s.x.add(expr * a.HPx[i] * a.Hy12[j - 1] * a.Hz12[k - 1]);
                Px = std::max(Px, expr);
            }
        }
    }
    for (int j = 1; j <= a.Ny; ++j) {
        const double py = 0.25 / a.HPy[j];
        for (int i = 1; i <= a.Nx1; ++i) {
            const double px = py / a.Hx12[i - 1];
            const double px1 = a.Hy12[j - 1] * px;
            const double px2 = a.Hy12[j] * px;
            for (int k = 1; k <= a.Nz1; ++k) {
                const double pz = py / a.Hz12[k - 1];
                const double pz1 = a.Hy12[j - 1] * pz;
                const double pz2 = a.Hy12[j] * pz;
                const double A1 = -a.VMy.at(XYZ<int>(i, j - 1, k)) * py;
                const double A4 = a.VMy.at(XYZ<int>(i, j + 1, k)) * py;
                const double A2 = -px2 * a.VMx.at(XYZ<int>(i - 1, j + 1, k)) - px1 * a.VMx.at(XYZ<int>(i - 1, j, k));
                const double A5 = px2 * a.VMx.at(XYZ<int>(i, j + 1, k)) + px1 * a.VMx.at(XYZ<int>(i, j, k));
                const double A6 = -pz2 * a.VMz.at(XYZ<int>(i, j + 1, k - 1)) - pz1 * a.VMz.at(XYZ<int>(i, j, k - 1));
                const double A7 = pz2 * a.VMz.at(XYZ<int>(i, j + 1, k)) + pz1 * a.VMz.at(XYZ<int>(i, j, k));
                const double A3 = -(A2 + A5 + A6 + A7);
                const double FDRHP = A1 * a.VMy.at(XYZ<int>(i, j - 1, k)) + A2 * a.VMy.at(XYZ<int>(i - 1, j, k)) + A3 * a.VMy.at(XYZ<int>(i, j, k))
                                   + A4 * a.VMy.at(XYZ<int>(i, j + 1, k)) + A5 * a.VMy.at(XYZ<int>(i + 1, j, k)) + A6 * a.VMy.at(XYZ<int>(i, j, k - 1))
                                   + A7 * a.VMy.at(XYZ<int>(i, j, k + 1));
                const double expr = FDRHP * a.VMy.at(XYZ<int>(i, j, k));
                s.y.add(expr * a.Hx12[i - 1] * a.HPy[j] * a.Hz12[k - 1]);
                Py = std::max(Py, expr);
            }
        }
    }
    for (int k = 1; k <= a.Nz; ++k) {
        const double pz = 0.25 / a.HPz[k];
        for (int i = 1; i <= a.Nx1; ++i) {
            const double px = pz / a.Hx12[i - 1];
            const double px1 = a.Hz12[k - 1] * px;
            const double px2 = a.Hz12[k] * px;
            for (int j = 1; j <= a.Ny1; ++j) {
                const double py = pz / a.Hy12[j - 1];
                const double py1 = a.Hz12[k - 1] * py;
                const double py2 = a.Hz12[k] * py;
                const double A6 = -a.VMz.at(XYZ<int>(i, j, k - 1)) * pz;
                const double A7 = a.VMz.at(XYZ<int>(i, j, k + 1)) * pz;
                const double A2 = -px2 * a.VMx.at(XYZ<int>(i - 1, j, k + 1)) - px1 * a.VMx.at(XYZ<int>(i - 1, j, k));
                const double A5 = px2 * a.VMx.at(XYZ<int>(i, j, k + 1)) + px1 * a.VMx.at(XYZ<int>(i, j, k));
                const double A1 = -py2 * a.VMy.at(XYZ<int>(i, j - 1, k + 1)) - py1 * a.VMy.at(XYZ<int>(i, j - 1, k));
                const double A4 = py2 * a.VMy.at(XYZ<int>(i, j, k + 1)) + py1 * a.VMy.at(XYZ<int>(i, j, k));
                const double A3 = -(A2 + A5 + A1 + A4);
                const double FDRHP = A1 * a.VMz.at(XYZ<int>(i, j - 1, k)) + A2 * a.VMz.at(XYZ<int>(i - 1, j, k)) + A3 * a.VMz.at(XYZ<int>(i, j, k))
                                   + A4 * a.VMz.at(XYZ<int>(i, j + 1, k)) + A5 * a.VMz.at(XYZ<int>(i + 1, j, k)) + A6 * a.VMz.at(XYZ<int>(i, j, k - 1))
                                   + A7 * a.VMz.at(XYZ<int>(i, j, k + 1));
                const double expr = FDRHP * a.VMz.at(XYZ<int>(i, j, k));
                s.z.add(expr * a.Hx12[i - 1] * a.Hy12[j - 1] * a.HPz[k]);
                Pz = std::max(Pz, expr);
            }
        }
    }
    return MomentumFindings{s, XYZ<double>(Px, Py, Pz)};
}

/**
 * @brief `Check of <grad(V*V),V>`, lines 197 to 253 of check_3D.f90.
 *
 * DPrs is half the sum of the squares of the six face velocities around a cell. The z part sums y cells 1 to Ny, one fewer than the
 * x part's Ny1, as the original's loop does; its z cells 1 to Nz1 include one the gradient does not reach, where the velocity is
 * the wall's zero, so it adds nothing and is left out here.
 * @return The sum before the division by 2 that the original does last.
 */
Sum kineticEnergyGradientWork(const OriginalArrays& a) {
    PaddedField DPrs(XYZ<int>(a.Nx1 + 1, a.Ny1 + 1, a.Nz1 + 1));
    for (int i = 1; i <= a.Nx1; ++i)
        for (int j = 1; j <= a.Ny1; ++j)
            for (int k = 1; k <= a.Nz1; ++k)
                DPrs.at(XYZ<int>(i, j, k)) = 0.5 * (a.VMx.at(XYZ<int>(i, j, k)) * a.VMx.at(XYZ<int>(i, j, k)) + a.VMx.at(XYZ<int>(i - 1, j, k)) * a.VMx.at(XYZ<int>(i - 1, j, k))
                                          + a.VMy.at(XYZ<int>(i, j, k)) * a.VMy.at(XYZ<int>(i, j, k)) + a.VMy.at(XYZ<int>(i, j - 1, k)) * a.VMy.at(XYZ<int>(i, j - 1, k))
                                          + a.VMz.at(XYZ<int>(i, j, k)) * a.VMz.at(XYZ<int>(i, j, k)) + a.VMz.at(XYZ<int>(i, j, k - 1)) * a.VMz.at(XYZ<int>(i, j, k - 1)));
    Sum SS;
    for (int i = 1; i <= a.Nx; ++i)
        for (int j = 1; j <= a.Ny1; ++j)
            for (int k = 1; k <= a.Nz1; ++k) {
                const double RHSx = (DPrs.at(XYZ<int>(i + 1, j, k)) - DPrs.at(XYZ<int>(i, j, k))) / a.HPx[i];
                SS.add(a.VMx.at(XYZ<int>(i, j, k)) * RHSx * a.HPx[i] * a.Hy12[j - 1] * a.Hz12[k - 1]);
            }
    for (int i = 1; i <= a.Nx1; ++i)
        for (int j = 1; j <= a.Ny; ++j)
            for (int k = 1; k <= a.Nz1; ++k) {
                const double RHSy = (DPrs.at(XYZ<int>(i, j + 1, k)) - DPrs.at(XYZ<int>(i, j, k))) / a.HPy[j];
                SS.add(a.VMy.at(XYZ<int>(i, j, k)) * RHSy * a.Hx12[i - 1] * a.HPy[j] * a.Hz12[k - 1]);
            }
    for (int i = 1; i <= a.Nx1; ++i)
        for (int j = 1; j <= a.Ny; ++j)
            for (int k = 1; k <= a.Nz; ++k) {
                const double RHSz = (DPrs.at(XYZ<int>(i, j, k + 1)) - DPrs.at(XYZ<int>(i, j, k))) / a.HPz[k];
                SS.add(a.VMz.at(XYZ<int>(i, j, k)) * RHSz * a.Hx12[i - 1] * a.Hy12[j - 1] * a.HPz[k]);
            }
    return SS;
}

/// @brief Everything Check prints, with the size of the terms behind each sum.
struct OriginalResult {
    DivergenceFindings divergence;
    SumsByAxis pressure;
    Sum temperature;
    MomentumFindings momentum;
    Sum kinetic;
};

/// @return What the original's Check computes for `a`.
OriginalResult originalCheck(const OriginalArrays& a) {
    return OriginalResult{divergenceOfNewVelocity(a), pressureWork(a), temperatureAdvectionWork(a), momentumAdvectionWork(a),
                          kineticEnergyGradientWork(a)};
}

/// @brief Expects `actual` to be within `tolerance` of `expected` on the scale `scale`.
void expectNear(const std::string& what, double expected, double actual, double scale, double tolerance) {
    EXPECT_LE(std::fabs(expected - actual), tolerance * scale) << what << ": the original gives " << expected << ", the port " << actual
                                                              << " (scale " << scale << ")";
}

/// @brief Expects a maximum to match to `tolerance` of its own size.
void expectSameMaximum(const std::string& what, double expected, double actual, double tolerance) {
    expectNear(what, expected, actual, std::max(std::fabs(expected), std::fabs(actual)), tolerance);
}

/// @brief Expects a sum to match to `tolerance` of the size of its terms.
void expectSameSum(const std::string& what, const Sum& expected, double actual, double tolerance) {
    expectNear(what, expected.value, actual, expected.termSize, tolerance);
}

/**
 * @brief Expects every number of `actual` to be what the original's Check computes.
 * @param locationIsDecisive Whether the cell of the largest divergence must also match; it need not where the largest values
 * are within rounding error of each other.
 */
template<typename Real>
void expectMatchesOriginal(const std::string& context, const OriginalResult& expected, const ConservationReport<Real>& actual,
                           double tolerance, bool locationIsDecisive) {
    SCOPED_TRACE(context);
    expectSameMaximum("Div=", expected.divergence.largest, (double)actual.largestDivergence, tolerance);
    expectSameMaximum("Maximum of Div(V)", std::sqrt(expected.divergence.largestScaledSquare), (double)actual.largestScaledDivergence, tolerance);
    if (locationIsDecisive) {
        EXPECT_EQ(expected.divergence.cell.x, actual.largestScaledDivergenceCell.x) << "i of the largest divergence";
        EXPECT_EQ(expected.divergence.cell.y, actual.largestScaledDivergenceCell.y) << "j of the largest divergence";
        EXPECT_EQ(expected.divergence.cell.z, actual.largestScaledDivergenceCell.z) << "k of the largest divergence";
    }
    expectSameSum("<grad(p),V> along x", expected.pressure.x, (double)actual.pressureWorkByAxis.x, tolerance);
    expectSameSum("<grad(p),V> along y", expected.pressure.y, (double)actual.pressureWorkByAxis.y, tolerance);
    expectSameSum("<grad(p),V> along z", expected.pressure.z, (double)actual.pressureWorkByAxis.z, tolerance);
    expectNear("<grad(p),V>", expected.pressure.x.value + expected.pressure.y.value + expected.pressure.z.value, (double)actual.pressureWork,
               expected.pressure.x.termSize + expected.pressure.y.termSize + expected.pressure.z.termSize, tolerance);
    expectSameSum("<(Vgrad)Tmpr,Tmpr>", expected.temperature, (double)actual.temperatureAdvectionWork, tolerance);
    expectSameSum("<(Vgrad)V,V> along x", expected.momentum.sums.x, (double)actual.momentumAdvectionWorkByAxis.x, tolerance);
    expectSameSum("<(Vgrad)V,V> along y", expected.momentum.sums.y, (double)actual.momentumAdvectionWorkByAxis.y, tolerance);
    expectSameSum("<(Vgrad)V,V> along z", expected.momentum.sums.z, (double)actual.momentumAdvectionWorkByAxis.z, tolerance);
    expectNear("<(Vgrad)V,V>", expected.momentum.sums.x.value + expected.momentum.sums.y.value + expected.momentum.sums.z.value,
               (double)actual.momentumAdvectionWork,
               expected.momentum.sums.x.termSize + expected.momentum.sums.y.termSize + expected.momentum.sums.z.termSize, tolerance);
    expectSameMaximum("Px", expected.momentum.largest.x, (double)actual.largestMomentumAdvection.x, tolerance);
    expectSameMaximum("Py", expected.momentum.largest.y, (double)actual.largestMomentumAdvection.y, tolerance);
    expectSameMaximum("Pz", expected.momentum.largest.z, (double)actual.largestMomentumAdvection.z, tolerance);
    expectNear("<grad(V*V),V>", expected.kinetic.value / 2.0, (double)actual.kineticEnergyGradientWork, expected.kinetic.termSize / 2.0, tolerance);
}

/**
 * @brief Runs one random case on the GPU and in the reference and compares them.
 * @param c The grid, boundary kinds and seed.
 * @param tolerance The relative tolerance of every number.
 * @param locationIsDecisive Whether the cell of the largest divergence must match; in single precision two cells whose values differ
 * by less than the rounding error can swap places, so only the values are compared.
 */
template<typename Real>
void compareRandomCase(const Case& c, double tolerance, bool locationIsDecisive) {
    const SimulationConfig config = configurationOf(c);
    const CheckInputs<Real> inputs = randomInputs<Real>(config, c.seed);
    const Mesh<Real> mesh = Mesh<Real>::generate(config);
    const OriginalResult expected = originalCheck(originalArraysOf(mesh, inputs, config.temperatureBoundaries));
    const ConservationReport<Real> actual = measureOnGpu<Real>(config, inputs);
    expectMatchesOriginal("grid " + std::to_string(c.nx) + "x" + std::to_string(c.ny) + "x" + std::to_string(c.nz) + ", boundary kinds " +
                              std::to_string((int)c.bx) + std::to_string((int)c.by) + std::to_string((int)c.bz),
                          expected, actual, tolerance, locationIsDecisive);
}

/// @brief Sets the one value of the velocity component `axis` at face (i, j, k), whose cells' counts the grid of `config` fixes.
template<typename Real>
void setFace(HostFlow<Real>& flow, size_t axis, int i, int j, int k, Real value) {
    HostField<Real>& component = flow.velocity[axis];
    ASSERT_GE(i, 1);
    ASSERT_LE(i, component.extents.x);
    ASSERT_GE(j, 1);
    ASSERT_LE(j, component.extents.y);
    ASSERT_GE(k, 1);
    ASSERT_LE(k, component.extents.z);
    component.cells[cfdtest::Uidx(XYZ<int>(i, j, k), component.extents.x, component.extents.y)] = value;
}

/// @return The case of the tests that put single values on a 6 by 5 by 7 grid.
Case singleValueCase() { return Case{6, 5, 7, BoundaryKind::Dirichlet, BoundaryKind::Neumann, BoundaryKind::Neumann, 1}; }

/// @brief Expects the cell of the largest divergence to be (i, j, k).
void expectCell(const ConservationReport<double>& report, int i, int j, int k) {
    EXPECT_EQ(i, report.largestScaledDivergenceCell.x) << "i of the cell of the largest divergence";
    EXPECT_EQ(j, report.largestScaledDivergenceCell.y) << "j of the cell of the largest divergence";
    EXPECT_EQ(k, report.largestScaledDivergenceCell.z) << "k of the cell of the largest divergence";
}

/**
 * @brief Expects two fields to hold the same cells, up to the rounding that two runs of the library's solvers may differ by.
 *
 * A step is repeatable on one GPU, but a library routine whose order of summation depends on scheduling may differ in the last bits
 * between two runs. A check that wrongly wrote into the flow would differ by far more, so the tolerance is 1e-12 of the largest cell.
 */
void expectSameCells(const std::string& what, const std::vector<double>& expected, const std::vector<double>& actual) {
    ASSERT_EQ(expected.size(), actual.size()) << what;
    double largest = 0.0;
    for (double value : expected) largest = std::max(largest, std::fabs(value));
    for (size_t n = 0; n < expected.size(); ++n)
        ASSERT_LE(std::fabs(expected[n] - actual[n]), 1e-12 * largest) << what << ", cell " << n;
}

}

TEST(ConservationCheckTest, MatchesTheOriginalOnRandomFlowsOverGridsAndBoundaryKinds) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    for (const Case& c : randomCases()) compareRandomCase<double>(c, 1e-11, true);
}

/**
 * @brief The library refuses a single-precision mesh, so a single-precision run cannot be built.
 *
 * The library's FluxLapl axes check that their deltas tile the segment wall to wall to 1e-10 of the largest delta. The widths of a
 * clustered mesh in single precision differ from that tiling by about 1e-7, so the library throws while the solvers are built.
 * The check itself is the same code in both precisions; it is compared with the original in double precision above.
 */
TEST(ConservationCheckTest, SinglePrecisionMeshIsRefusedByTheLibraryWhenTheSolversAreBuilt) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const SimulationConfig config = configurationOf(randomCases()[0]);
    try {
        Rig<float> rig(config);
        FAIL() << "the library accepted a single-precision clustered mesh";
    } catch (const std::exception& refusal) {
        EXPECT_NE(std::string::npos, std::string(refusal.what()).find("FluxLapl deltas are inconsistent")) << refusal.what();
    }
}

/**
 * @brief Among cells whose scaled divergence is exactly equal, the first in the original's loop order (i outermost, then j, then k)
 * is reported, however the cells are arranged in memory or in the GPU's blocks.
 *
 * Every divergence below is the value of one face over the width of a cell, so equal values are equal to the last bit.
 */
TEST(ConservationCheckTest, ReportsTheFirstOfEqualMaximaInTheOrderOfLoopsIJK) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const SimulationConfig config = configurationOf(singleValueCase());
    const Mesh<double> mesh = Mesh<double>::generate(config);
    ASSERT_LT(mesh.cellWidths().x[0], mesh.cellWidths().x[1]) << "the cells at the wall are the narrower ones, so they hold the larger divergence";
    ASSERT_LT(mesh.cellWidths().y[0], mesh.cellWidths().y[1]);

    CheckInputs<double> alongX = zeroInputs<double>(config);
    for (const XYZ<int>& face : {XYZ<int>(1, 3, 5), XYZ<int>(1, 2, 7), XYZ<int>(1, 3, 1), XYZ<int>(1, 2, 4)})
        setFace(alongX.solved, 0, face.x, face.y, face.z, 0.5);
    const ConservationReport<double> xReport = measureOnGpu<double>(config, alongX);
    expectCell(xReport, 1, 2, 4);
    expectSameMaximum("Div= of the x faces", 0.5 / mesh.cellWidths().x[0], xReport.largestDivergence, 1e-13);

    CheckInputs<double> alongY = zeroInputs<double>(config);
    for (const XYZ<int>& face : {XYZ<int>(2, 1, 5), XYZ<int>(4, 1, 2), XYZ<int>(2, 1, 7), XYZ<int>(5, 1, 6)})
        setFace(alongY.solved, 1, face.x, face.y, face.z, -0.25);
    const ConservationReport<double> yReport = measureOnGpu<double>(config, alongY);
    expectCell(yReport, 2, 1, 5);
    expectSameMaximum("Div= of the y faces", 0.25 / mesh.cellWidths().y[0], yReport.largestDivergence, 1e-13);

    CheckInputs<double> alongZ = zeroInputs<double>(config);
    ASSERT_LT(mesh.cellWidths().z[0], mesh.cellWidths().z[1]);
    for (const XYZ<int>& face : {XYZ<int>(5, 4, 1), XYZ<int>(3, 4, 1), XYZ<int>(3, 6, 1), XYZ<int>(3, 2, 1)})
        setFace(alongZ.solved, 2, face.x, face.y, face.z, 0.125);
    const ConservationReport<double> zReport = measureOnGpu<double>(config, alongZ);
    expectCell(zReport, 3, 2, 1);
    expectSameMaximum("Div= of the z faces", 0.125 / mesh.cellWidths().z[0], zReport.largestDivergence, 1e-13);
}

/**
 * @brief The cell of the largest divergence is divided by the squared speed of the velocity the step started from only where that
 * exceeds 1, and `Div=` is the divergence itself, unscaled.
 *
 * Three cells at the wall x = 0 hold divergences b, 1.2 b and 0.9 b over the width of their cell. The cell with 1.2 b has a squared
 * speed of 2.25, which scales it below b; the cell with 0.9 b has a squared speed of 0.25, which must not scale it up above b.
 */
TEST(ConservationCheckTest, ScalesTheDivergenceBySpeedOnlyWhereTheSquaredSpeedExceedsOne) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const SimulationConfig config = configurationOf(singleValueCase());
    const Mesh<double> mesh = Mesh<double>::generate(config);
    ASSERT_LT(mesh.cellWidths().x[0], mesh.cellWidths().x[1]);
    const double b = 0.5;
    CheckInputs<double> inputs = zeroInputs<double>(config);
    setFace(inputs.solved, 0, 1, 2, 2, b);
    setFace(inputs.solved, 0, 1, 5, 5, 1.2 * b);
    setFace(inputs.started, 0, 1, 5, 5, 3.0);
    setFace(inputs.solved, 0, 1, 3, 3, 0.9 * b);
    setFace(inputs.started, 0, 1, 3, 3, 1.0);
    const ConservationReport<double> report = measureOnGpu<double>(config, inputs);
    const double perWidth = 1.0 / mesh.cellWidths().x[0];
    expectCell(report, 1, 2, 2);
    expectSameMaximum("Maximum of Div(V)", b * perWidth, report.largestScaledDivergence, 1e-13);
    expectSameMaximum("Div=", 1.2 * b * perWidth, report.largestDivergence, 1e-13);
}

/**
 * @brief A divergence at the first or the last cell of each axis is found, so that no cell of the grid's surface is left out of the search.
 *
 * One face holds a value; of the two cells it joins, the one at the wall is narrower and so holds the larger divergence.
 */
TEST(ConservationCheckTest, FindsTheLargestDivergenceAtTheFirstAndLastCellOfEveryAxis) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const Case c = singleValueCase();
    const SimulationConfig config = configurationOf(c);
    const Mesh<double> mesh = Mesh<double>::generate(config);
    const int nx = c.nx, ny = c.ny, nz = c.nz;
    for (size_t axis = 0; axis < 3; ++axis) {
        const int n = axis == 0 ? nx : axis == 1 ? ny : nz;
        const std::vector<double>& width = mesh.cellWidths()[axis];
        ASSERT_LT(width[0], width[1]) << "axis " << axis;
        ASSERT_LT(width[n], width[n - 1]) << "axis " << axis;

        CheckInputs<double> first = zeroInputs<double>(config);
        setFace(first.solved, axis, 1, 1, 1, 1.0);
        const ConservationReport<double> atFirst = measureOnGpu<double>(config, first);
        expectCell(atFirst, 1, 1, 1);
        expectSameMaximum("Div= at the first cell", 1.0 / width[0], atFirst.largestDivergence, 1e-13);

        CheckInputs<double> last = zeroInputs<double>(config);
        const int i = axis == 0 ? nx : nx + 1, j = axis == 1 ? ny : ny + 1, k = axis == 2 ? nz : nz + 1;
        setFace(last.solved, axis, i, j, k, 1.0);
        const ConservationReport<double> atLast = measureOnGpu<double>(config, last);
        expectCell(atLast, nx + 1, ny + 1, nz + 1);
        expectSameMaximum("Div= at the last cell", 1.0 / width[n], atLast.largestDivergence, 1e-13);
    }
}

/**
 * @brief Where nothing diverges the original's cell is undefined (its variables are never set); the port reports (0, 0, 0) and a largest divergence of 0.
 */
TEST(ConservationCheckTest, ReportsNoCellWhereTheVelocityHasNoDivergence) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const SimulationConfig config = configurationOf(singleValueCase());
    const ConservationReport<double> report = measureOnGpu<double>(config, zeroInputs<double>(config));
    expectCell(report, 0, 0, 0);
    EXPECT_EQ(0.0, report.largestDivergence);
    EXPECT_EQ(0.0, report.largestScaledDivergence);
    EXPECT_EQ(0.0, report.pressureWork);
    EXPECT_EQ(0.0, report.temperatureAdvectionWork);
    EXPECT_EQ(0.0, report.momentumAdvectionWork);
    EXPECT_EQ(0.0, report.kineticEnergyGradientWork);
    EXPECT_EQ(0.0, report.largestMomentumAdvection.x);
    EXPECT_EQ(0.0, report.largestMomentumAdvection.y);
    EXPECT_EQ(0.0, report.largestMomentumAdvection.z);
}

/**
 * @brief The text follows the original's FORMAT statements 540, 550, 510, 520, 530 and 560, line by line.
 *
 * Each line is assembled below from the items of its FORMAT, written out by hand: a `/` is a line end before the line, the quoted
 * texts as they stand, and every number in a G15.8 field of exactly 15 characters.
 */
TEST(ConservationCheckTest, TextFollowsTheOriginalsFormatStatements) {
    const ConservationReport<double> report{1.5e-13, 0.25, XYZ<int>(3, 12, 104), 12345.678, XYZ<double>(-2.5e-7, 0.0, 1e8), -0.5, 1.0,
                                            XYZ<double>(0.054, 18518518.3, 1000.0), XYZ<double>(0.1, 1e-4, 0.0), 2.5e-7};
    const std::string expected =
        std::string(" Div= 1.5e-13\n") +
        "\n  Maximum of Div(V): " + " 0.25000000    " + " in point" + "   3" + "  12" + " 104" + "\n" +
        "\n  Check of <grad(p),V>: =" + "  12345.678    " + "   Sx=" + "-0.25000000E-06" + "  Sy=" + "  0.0000000    " + "  Sz=" + " 0.10000000E+09" + "\n" +
        "\n Check of < (Vgrad)Tmpr,Tmpr>: =" + "-0.50000000    " + "\n" +
        "\n Check of < (Vgrad)V, V>: =" + "  1.0000000    " + "   Sx=" + " 0.54000000E-01" + "  Sy=" + "  18518518.    " + "  Sz=" + "  1000.0000    " + "\n" +
        "\n Maximal values of convective terms:" + "   Px =" + " 0.10000000    " + "   Py=" + " 0.10000000E-03" + "   Pz=" + "  0.0000000    " + "\n" +
        "\n  Check of <grad(V*V),V>: =" + " 0.25000000E-06" + "\n";
    EXPECT_EQ(expected, ConservationCheck<double>::format(report));
}

/**
 * @brief The check that runs inside a step measures that step: the velocity it solved and the pressure it updated, against the
 * level it started from, and running it changes nothing about the step.
 *
 * Two identical flows take one step, one with a check and one without. The text the first prints is compared with the original's
 * Check computed on the host from the flow before the step and the flow after it. Where the projection leaves the divergence at
 * rounding noise, the noise differs between the host and the GPU, so the comparison is within 1e-9 of the size of the velocity
 * per cell width, which is far below the difference between the two time levels that a check of the wrong level would give.
 */
TEST(ConservationCheckTest, TheCheckInsideAStepMeasuresThatStepAndChangesNothing) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const Case c{6, 5, 7, BoundaryKind::Dirichlet, BoundaryKind::Neumann, BoundaryKind::Neumann, 77};
    const SimulationConfig config = configurationOf(c);
    Rig<double> checked(config), plain(config);
    const CheckInputs<double> start = randomInputs<double>(config, c.seed);
    checked.load(start);
    plain.load(start);
    TimeStepper<double> checkedStepper(checked.config, checked.coefficients, checked.meshes, checked.fields);
    TimeStepper<double> plainStepper(plain.config, plain.coefficients, plain.meshes, plain.fields);
    ConservationCheck<double> check(checked.config, checked.meshes, checked.fields);

    testing::internal::CaptureStdout();
    const Residuals<double> withCheck = checkedStepper.advance(check);
    const std::string printed = testing::internal::GetCapturedStdout();
    const Residuals<double> withoutCheck = plainStepper.advance();

    expectSameMaximum("residual of Vx", withoutCheck.velocity.x, withCheck.velocity.x, 1e-12);
    expectSameMaximum("residual of Vy", withoutCheck.velocity.y, withCheck.velocity.y, 1e-12);
    expectSameMaximum("residual of Vz", withoutCheck.velocity.z, withCheck.velocity.z, 1e-12);
    expectSameMaximum("residual of the temperature", withoutCheck.temperature, withCheck.temperature, 1e-12);
    expectSameMaximum("pressure correction", withoutCheck.pressureCorrection, withCheck.pressureCorrection, 1e-12);
    const HostFlow<double> after = checked.fields.downloadCurrent();
    const HostFlow<double> afterPlain = plain.fields.downloadCurrent();
    expectSameCells("temperature after the step", afterPlain.temperature.cells, after.temperature.cells);
    for (size_t axis = 0; axis < 3; ++axis)
        expectSameCells("velocity along axis " + std::to_string(axis) + " after the step", afterPlain.velocity[axis].cells, after.velocity[axis].cells);
    const HostField<double> pressure = checked.fields.pressure.download(checked.fields.pressureCorrection.handle());
    expectSameCells("pressure after the step", plain.fields.pressure.download(plain.fields.pressureCorrection.handle()).cells, pressure.cells);

    const CheckInputs<double> measured{start.started, after, pressure};
    const OriginalResult expected = originalCheck(originalArraysOf(checked.mesh, measured, config.temperatureBoundaries));

    double largestVelocity = 0.0;
    for (size_t axis = 0; axis < 3; ++axis)
        for (double value : after.velocity[axis].cells) largestVelocity = std::max(largestVelocity, std::fabs(value));
    const XYZ<std::vector<double>>& widths = checked.mesh.cellWidths();
    const double smallestWidth = std::min({*std::min_element(widths.x.begin(), widths.x.end()), *std::min_element(widths.y.begin(), widths.y.end()),
                                           *std::min_element(widths.z.begin(), widths.z.end())});
    const double roundingScale = largestVelocity / smallestWidth;

    std::smatch found;
    ASSERT_TRUE(std::regex_search(printed, found, std::regex(" Div= *(\\S+)\n"))) << "no Div= line in:\n" << printed;
    expectNear("Div= printed by the step's check", expected.divergence.largest, std::stod(found[1]), roundingScale, 1e-9);
    ASSERT_TRUE(std::regex_search(printed, found, std::regex("Maximum of Div\\(V\\): *(\\S+) *in point *(\\d+) *(\\d+) *(\\d+)")))
        << "no Maximum of Div(V) line in:\n" << printed;
    const double expectedMaximum = std::sqrt(expected.divergence.largestScaledSquare);
    EXPECT_LE(std::fabs(expectedMaximum - std::stod(found[1])), 1e-9 * roundingScale + 6e-9 * std::fabs(expectedMaximum))
        << "Maximum of Div(V) printed by the step's check: the original gives " << expectedMaximum << ", the port printed " << found[1] << " (printed to 8 digits)";
    EXPECT_GE(std::stoi(found[2]), 1);
    EXPECT_LE(std::stoi(found[2]), c.nx + 1);
    EXPECT_GE(std::stoi(found[3]), 1);
    EXPECT_LE(std::stoi(found[3]), c.ny + 1);
    EXPECT_GE(std::stoi(found[4]), 1);
    EXPECT_LE(std::stoi(found[4]), c.nz + 1);
    EXPECT_NE(std::string::npos, printed.find("Check of <grad(V*V),V>")) << "the last group of the check is missing";
}

/**
 * @brief A simulation checks at the steps the configuration names, and at none if the checks are off.
 *
 * Seven steps are run with a check every third step, then every step, then with the checks off; the checks print one block that
 * begins ` Div=` each.
 */
TEST(ConservationCheckTest, ASimulationChecksEveryGivenNumberOfStepsAndNeverWhenOff) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    const auto directory = std::filesystem::temp_directory_path() / ("cfd_conservation_check_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(directory);
    const auto countBlocksOf = [&](bool checksOn, int every) {
        SimulationConfig config = configurationOf(singleValueCase());
        config.runConservationChecks = checksOn;
        config.conservationCheckEvery = every;
        config.runDuration = 7 * config.timeStep - 0.5 * config.timeStep;
        config.epsConvergence = 0.0;
        config.writeSerieAndHistory = false;
        config.outputDirectory = directory.string();
        testing::internal::CaptureStdout();
        {
            CfdSimulation<double> simulation(config);
            simulation.initialize();
            simulation.run();
        }
        const std::string printed = testing::internal::GetCapturedStdout();
        int blocks = 0;
        for (size_t at = printed.find(" Div="); at != std::string::npos; at = printed.find(" Div=", at + 1)) ++blocks;
        return blocks;
    };
    EXPECT_EQ(2, countBlocksOf(true, 3)) << "steps 3 and 6 of 7";
    EXPECT_EQ(7, countBlocksOf(true, 1)) << "every step";
    EXPECT_EQ(0, countBlocksOf(false, 1)) << "checks off";
    std::filesystem::remove_all(directory);
}
