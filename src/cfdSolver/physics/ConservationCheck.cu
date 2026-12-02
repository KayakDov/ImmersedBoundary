/**
 * @file ConservationCheck.cu
 * @ingroup cfd_solver
 * @brief Implementation of ConservationCheck.
 */

#include "ConservationCheck.h"

#include <cmath>
#include <cstdio>

#include "../output/FortranFormat.h"
#include "Diagnostics.cuh"
#include "KernelLaunch.h"
#include "ThreadIndex.cuh"

namespace {

/// @brief Where each device-side result lives in the results array. Sums and maxima of one kind sit side by side, in axis order.
enum Slot : size_t {
    LargestDivergence, LargestScaledSquare, FoundI, FoundJ, FoundK,
    PressureX, PressureY, PressureZ, TemperatureWork, MomentumX, MomentumY, MomentumZ,
    PeakX, PeakY, PeakZ, KineticGradient, SlotCount
};

/// @brief The location search stores `kLocationBase - index`, so that an index that is not found (nothing stored) reads as 0, below every index.
constexpr int kLocationBase = 1 << 23;

/// @brief Dynamic shared memory a block reduction of `Real` values needs.
template<typename Real>
size_t sharedBytes(const KernelPrep& threads) {
    return (size_t)threads.threadsPerBlock.x * threads.threadsPerBlock.y * threads.threadsPerBlock.z * sizeof(Real);
}

using Operators = FiniteDifferenceOperators;

/**
 * @brief The square of the divergence of the new velocity at one cell, divided by the squared speed where that exceeds 1.
 *
 * Not inlined, so that the kernel that finds the largest value and the kernels that find where it lies run the same machine code
 * and agree to the last bit.
 * @param cell Cell index (x, y, z) of a cell-centred cell.
 * @param solved The new velocity components.
 * @param started The velocity components the step started from.
 * @param spacing Mesh spacing.
 * @return The scaled squared divergence.
 */
template<typename Real>
__device__ __attribute__((noinline))
Real scaledDivergenceSquare(const XYZ<int>& cell, const XYZ<FieldView<Real>>& solved, const XYZ<FieldView<Real>>& started,
                            const Spacing<Real>& spacing) {
    const Real divergence = Operators::divergence(cell, solved, spacing);
    Real square = divergence * divergence;
    const Real vx = Real(0.5) * (BoundaryConditions::readVelocity(started.x, cell) + BoundaryConditions::readVelocity(started.x, shiftedCell(cell, -1, 0, 0)));
    const Real vy = Real(0.5) * (BoundaryConditions::readVelocity(started.y, cell) + BoundaryConditions::readVelocity(started.y, shiftedCell(cell, 0, -1, 0)));
    const Real vz = Real(0.5) * (BoundaryConditions::readVelocity(started.z, cell) + BoundaryConditions::readVelocity(started.z, shiftedCell(cell, 0, 0, -1)));
    const Real speedSquared = vx * vx + vy * vy + vz * vz;
    if (speedSquared > Real(1)) square = square / speedSquared;
    return square;
}

/// @brief Raises results[LargestDivergence] to the largest |divergence| of the new velocity and results[LargestScaledSquare] to the largest scaled square.
template<typename Real>
__global__ void divergenceKernel(XYZ<FieldView<Real>> solved, XYZ<FieldView<Real>> started, Spacing<Real> spacing, XYZ<int> cells, Real* results) {
    const XYZ<int> cell = threadGridIndex();
    const bool inside = cell.x <= cells.x && cell.y <= cells.y && cell.z <= cells.z;
    const Real magnitude = inside ? fabs(Operators::divergence(cell, solved, spacing)) : Real(0);
    const Real scaled = inside ? scaledDivergenceSquare(cell, solved, started, spacing) : Real(0);
    blockMaxInto(magnitude, results + LargestDivergence);
    blockMaxInto(scaled, results + LargestScaledSquare);
}

/**
 * @brief One stage of finding the first cell, in x, then y, then z order, whose scaled squared divergence equals the largest.
 *
 * Stage 0 stores the smallest x index among the cells that match, stage 1 the smallest y index among those on that x, stage 2 the
 * smallest z index among those on that x and y; each is stored as `kLocationBase - index`.
 * @param stage 0, 1 or 2.
 */
template<typename Real>
__global__ void locateKernel(int stage, XYZ<FieldView<Real>> solved, XYZ<FieldView<Real>> started, Spacing<Real> spacing, XYZ<int> cells, Real* results) {
    const XYZ<int> cell = threadGridIndex();
    const bool inside = cell.x <= cells.x && cell.y <= cells.y && cell.z <= cells.z;
    bool matches = inside && scaledDivergenceSquare(cell, solved, started, spacing) == results[LargestScaledSquare];
    if (stage >= 1) matches = matches && cell.x == kLocationBase - (int)results[FoundI];
    if (stage >= 2) matches = matches && cell.y == kLocationBase - (int)results[FoundJ];
    const int index = stage == 0 ? cell.x : stage == 1 ? cell.y : cell.z;
    blockMaxInto(matches ? Real(kLocationBase - index) : Real(0), results + FoundI + stage);
}

/// @brief Adds, per axis, the velocity times the pressure gradient times the control volume of the velocity cell.
template<typename Real>
__global__ void pressureWorkKernel(XYZ<FieldView<Real>> velocity, FieldView<Real> pressure, Spacing<Real> spacing, Real* results) {
    const XYZ<int> cell = threadGridIndex();
    Real x = Real(0), y = Real(0), z = Real(0);
    if (velocity.x.contains(cell))
        x = velocity.x.at(cell) * Operators::pressureGradientX(cell, pressure, spacing) * spacing.centreGap.x[cell.x] * spacing.cellWidth.y[cell.y - 1] * spacing.cellWidth.z[cell.z - 1];
    if (velocity.y.contains(cell))
        y = velocity.y.at(cell) * Operators::pressureGradientY(cell, pressure, spacing) * spacing.cellWidth.x[cell.x - 1] * spacing.centreGap.y[cell.y] * spacing.cellWidth.z[cell.z - 1];
    if (velocity.z.contains(cell))
        z = velocity.z.at(cell) * Operators::pressureGradientZ(cell, pressure, spacing) * spacing.cellWidth.x[cell.x - 1] * spacing.cellWidth.y[cell.y - 1] * spacing.centreGap.z[cell.z];
    blockSumInto(x, results + PressureX);
    blockSumInto(y, results + PressureY);
    blockSumInto(z, results + PressureZ);
}

/// @brief Adds the advection of the total temperature times the total temperature times the cell volume.
template<typename Real>
__global__ void temperatureWorkKernel(FieldView<Real> temperature, const Real* conductionProfile, XYZ<FieldView<Real>> velocity,
                                      Spacing<Real> spacing, WallBoundaries bc, Real* results) {
    const XYZ<int> cell = threadGridIndex();
    Real value = Real(0);
    if (temperature.contains(cell)) {
        const Real advection = Operators::temperatureAdvection(cell, temperature, conductionProfile, velocity, spacing, bc);
        value = advection * (temperature.at(cell) + conductionProfile[cell.x]) * spacing.cellWidth.x[cell.x - 1] * spacing.cellWidth.y[cell.y - 1] * spacing.cellWidth.z[cell.z - 1];
    }
    blockSumInto(value, results + TemperatureWork);
}

/// @brief Adds, per axis, the advection of the velocity component times the component times its control volume, and keeps the largest of 0 and the advection times the component.
template<typename Real>
__global__ void momentumWorkKernel(XYZ<FieldView<Real>> velocity, Spacing<Real> spacing, Real* results) {
    const XYZ<int> cell = threadGridIndex();
    XYZ<Real> sum(Real(0), Real(0), Real(0)), peak(Real(0), Real(0), Real(0));
    if (velocity.x.contains(cell)) {
        const Real expression = Operators::velocityXAdvection(cell, velocity, spacing) * velocity.x.at(cell);
        sum.x = expression * spacing.centreGap.x[cell.x] * spacing.cellWidth.y[cell.y - 1] * spacing.cellWidth.z[cell.z - 1];
        peak.x = expression > Real(0) ? expression : Real(0);
    }
    if (velocity.y.contains(cell)) {
        const Real expression = Operators::velocityYAdvection(cell, velocity, spacing) * velocity.y.at(cell);
        sum.y = expression * spacing.cellWidth.x[cell.x - 1] * spacing.centreGap.y[cell.y] * spacing.cellWidth.z[cell.z - 1];
        peak.y = expression > Real(0) ? expression : Real(0);
    }
    if (velocity.z.contains(cell)) {
        const Real expression = Operators::velocityZAdvection(cell, velocity, spacing) * velocity.z.at(cell);
        sum.z = expression * spacing.cellWidth.x[cell.x - 1] * spacing.cellWidth.y[cell.y - 1] * spacing.centreGap.z[cell.z];
        peak.z = expression > Real(0) ? expression : Real(0);
    }
    for (int axis = 0; axis < 3; ++axis) blockSumInto(sum[axis], results + MomentumX + axis);
    for (int axis = 0; axis < 3; ++axis) blockMaxInto(peak[axis], results + PeakX + axis);
}

/// @return Half the sum of the squares of the six face velocities around a cell-centred cell; the original's DPrs.
template<typename Real>
__device__ __forceinline__ Real halfSquaredSpeed(const XYZ<int>& cell, const XYZ<FieldView<Real>>& v) {
    const Real xHigh = BoundaryConditions::readVelocity(v.x, cell), xLow = BoundaryConditions::readVelocity(v.x, shiftedCell(cell, -1, 0, 0));
    const Real yHigh = BoundaryConditions::readVelocity(v.y, cell), yLow = BoundaryConditions::readVelocity(v.y, shiftedCell(cell, 0, -1, 0));
    const Real zHigh = BoundaryConditions::readVelocity(v.z, cell), zLow = BoundaryConditions::readVelocity(v.z, shiftedCell(cell, 0, 0, -1));
    return Real(0.5) * (xHigh * xHigh + xLow * xLow + yHigh * yHigh + yLow * yLow + zHigh * zHigh + zLow * zLow);
}

/**
 * @brief Adds the velocity times the gradient of half the squared speed times the control volume, over the three axes.
 *
 * The z part sums over y cells 1 to Ny only, not to Ny + 1, as the original's loop does; its z cells to Nz + 1 add nothing because
 * the velocity is zero at the top wall.
 */
template<typename Real>
__global__ void kineticGradientKernel(XYZ<FieldView<Real>> velocity, Spacing<Real> spacing, Real* results) {
    const XYZ<int> cell = threadGridIndex();
    Real total = Real(0);
    if (velocity.x.contains(cell)) {
        const Real gradient = (halfSquaredSpeed(shiftedCell(cell, 1, 0, 0), velocity) - halfSquaredSpeed(cell, velocity)) / spacing.centreGap.x[cell.x];
        total += velocity.x.at(cell) * gradient * spacing.centreGap.x[cell.x] * spacing.cellWidth.y[cell.y - 1] * spacing.cellWidth.z[cell.z - 1];
    }
    if (velocity.y.contains(cell)) {
        const Real gradient = (halfSquaredSpeed(shiftedCell(cell, 0, 1, 0), velocity) - halfSquaredSpeed(cell, velocity)) / spacing.centreGap.y[cell.y];
        total += velocity.y.at(cell) * gradient * spacing.cellWidth.x[cell.x - 1] * spacing.centreGap.y[cell.y] * spacing.cellWidth.z[cell.z - 1];
    }
    if (velocity.z.contains(cell) && cell.y <= velocity.y.extents().y) {
        const Real gradient = (halfSquaredSpeed(shiftedCell(cell, 0, 0, 1), velocity) - halfSquaredSpeed(cell, velocity)) / spacing.centreGap.z[cell.z];
        total += velocity.z.at(cell) * gradient * spacing.cellWidth.x[cell.x - 1] * spacing.cellWidth.y[cell.y - 1] * spacing.centreGap.z[cell.z];
    }
    blockSumInto(total, results + KineticGradient);
}

} // namespace

template<typename Real>
ConservationCheck<Real>::ConservationCheck(const SimulationConfig& config, const DeviceMeshes<Real>& meshes, FlowFields<Real>& fields)
    : meshes_(meshes), fields_(fields), temperatureBoundaries_(config.temperatureBoundaries),
      results_(Vec<Real>::create(SlotCount, fields.temperature.handle())), host_(SlotCount) {
    fields.temperature.handle().synch();
}

template<typename Real>
ConservationReport<Real> ConservationCheck<Real>::measure() {
    Handle& hand = fields_.temperature.handle();
    const DeviceMesh<Real>& mesh = meshes_.on(hand);
    const Spacing<Real> spacing = mesh.spacing();
    fields_.remote.release();
    const XYZ<FieldView<Real>> started = fields_.readableOn(hand, fields_.currentVelocity());
    const XYZ<FieldView<Real>> solved = fields_.readableOn(hand, fields_.solvedVelocity());
    const FieldView<Real> pressure = fields_.readableOn(hand, fields_.pressure.view());
    const FieldView<Real> temperature = fields_.temperature.currentView();
    const XYZ<int> cells = temperature.extents();
    const KernelPrep threads = threadPerCell(cells);
    const size_t shared = sharedBytes<Real>(threads);
    Real* results = results_.data();

    results_.fill(Real(0), hand);
    divergenceKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, shared, hand>>>(solved, started, spacing, cells, results);
    for (int stage = 0; stage < 3; ++stage)
        locateKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, shared, hand>>>(stage, solved, started, spacing, cells, results);
    pressureWorkKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, shared, hand>>>(started, pressure, spacing, results);
    temperatureWorkKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, shared, hand>>>(temperature, mesh.conductionProfile(), started, spacing,
                                                                                               temperatureBoundaries_, results);
    momentumWorkKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, shared, hand>>>(started, spacing, results);
    kineticGradientKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, shared, hand>>>(started, spacing, results);
    results_.get(host_.data(), 1, hand);
    hand.synch();

    const bool located = host_[LargestScaledSquare] > Real(0) && host_[FoundI] > Real(0) && host_[FoundJ] > Real(0) && host_[FoundK] > Real(0);
    const XYZ<int> where = located ? XYZ<int>(kLocationBase - (int)host_[FoundI], kLocationBase - (int)host_[FoundJ], kLocationBase - (int)host_[FoundK])
                                   : XYZ<int>(0, 0, 0);
    const XYZ<Real> pressureParts(host_[PressureX], host_[PressureY], host_[PressureZ]);
    const XYZ<Real> momentumParts(host_[MomentumX], host_[MomentumY], host_[MomentumZ]);
    return ConservationReport<Real>{host_[LargestDivergence], std::sqrt(host_[LargestScaledSquare]), where,
                                    pressureParts.x + pressureParts.y + pressureParts.z, pressureParts,
                                    host_[TemperatureWork],
                                    momentumParts.x + momentumParts.y + momentumParts.z, momentumParts,
                                    XYZ<Real>(host_[PeakX], host_[PeakY], host_[PeakZ]),
                                    host_[KineticGradient] / Real(2)};
}

template<typename Real>
std::string ConservationCheck<Real>::format(const ConservationReport<Real>& report) {
    const auto g = [](Real value) { return fortran_format::general((double)value, 15, 8); };
    char divergenceLine[64];
    std::snprintf(divergenceLine, sizeof divergenceLine, " Div= %.15g\n", (double)report.largestDivergence);
    std::string text = divergenceLine;
    text += "\n  Maximum of Div(V): " + g(report.largestScaledDivergence) + " in point" +
            fortran_format::integer(report.largestScaledDivergenceCell.x, 4) + fortran_format::integer(report.largestScaledDivergenceCell.y, 4) +
            fortran_format::integer(report.largestScaledDivergenceCell.z, 4) + "\n";
    text += "\n  Check of <grad(p),V>: =" + g(report.pressureWork) + "   Sx=" + g(report.pressureWorkByAxis.x) + "  Sy=" +
            g(report.pressureWorkByAxis.y) + "  Sz=" + g(report.pressureWorkByAxis.z) + "\n";
    text += "\n Check of < (Vgrad)Tmpr,Tmpr>: =" + g(report.temperatureAdvectionWork) + "\n";
    text += "\n Check of < (Vgrad)V, V>: =" + g(report.momentumAdvectionWork) + "   Sx=" + g(report.momentumAdvectionWorkByAxis.x) + "  Sy=" +
            g(report.momentumAdvectionWorkByAxis.y) + "  Sz=" + g(report.momentumAdvectionWorkByAxis.z) + "\n";
    text += "\n Maximal values of convective terms:   Px =" + g(report.largestMomentumAdvection.x) + "   Py=" + g(report.largestMomentumAdvection.y) +
            "   Pz=" + g(report.largestMomentumAdvection.z) + "\n";
    text += "\n  Check of <grad(V*V),V>: =" + g(report.kineticEnergyGradientWork) + "\n";
    return text;
}

template<typename Real>
void ConservationCheck<Real>::run() {
    std::fputs(format(measure()).c_str(), stdout);
}

template class ConservationCheck<double>;
template class ConservationCheck<float>;
