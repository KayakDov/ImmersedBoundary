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
    XYZ<Real> work = XYZ<Real>::fill(Real(0));
    if (velocity.x.contains(cell))
        work.x = velocity.x.at(cell) * Operators::pressureGradientX(cell, pressure, spacing) * spacing.centreGap.x[cell.x] * spacing.cellWidth.y[cell.y - 1] * spacing.cellWidth.z[cell.z - 1];
    if (velocity.y.contains(cell))
        work.y = velocity.y.at(cell) * Operators::pressureGradientY(cell, pressure, spacing) * spacing.cellWidth.x[cell.x - 1] * spacing.centreGap.y[cell.y] * spacing.cellWidth.z[cell.z - 1];
    if (velocity.z.contains(cell))
        work.z = velocity.z.at(cell) * Operators::pressureGradientZ(cell, pressure, spacing) * spacing.cellWidth.x[cell.x - 1] * spacing.cellWidth.y[cell.y - 1] * spacing.centreGap.z[cell.z];
    for (int axis = 0; axis < 3; ++axis) blockSumInto(work[axis], results + PressureX + axis);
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
    XYZ<Real> sum = XYZ<Real>::fill(Real(0)), peak = XYZ<Real>::fill(Real(0));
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
typename ConservationCheck<Real>::Views ConservationCheck<Real>::viewsOn(Handle& hand) {
    return Views{fields_.currentVelocityOn(hand), fields_.solvedVelocityOn(hand), fields_.pressureOn(hand), fields_.temperature.currentView()};
}

template<typename Real>
void ConservationCheck<Real>::launchDivergenceKernels(Handle& hand, const Views& views) {
    const Spacing<Real> spacing = meshes_.on(hand).spacing();
    const XYZ<int> cells = views.temperature.extents();
    launchPerCell<Real>(cells, hand, divergenceKernel<Real>, views.solved, views.started, spacing, cells, results_.data());
    for (int stage = 0; stage < 3; ++stage)
        launchPerCell<Real>(cells, hand, locateKernel<Real>, stage, views.solved, views.started, spacing, cells, results_.data());
}

template<typename Real>
void ConservationCheck<Real>::launchWorkKernels(Handle& hand, const Views& views) {
    const DeviceMesh<Real>& mesh = meshes_.on(hand);
    const Spacing<Real> spacing = mesh.spacing();
    const XYZ<int> cells = views.temperature.extents();
    Real* results = results_.data();
    launchPerCell<Real>(cells, hand, pressureWorkKernel<Real>, views.started, views.pressure, spacing, results);
    launchPerCell<Real>(cells, hand, temperatureWorkKernel<Real>, views.temperature, mesh.conductionProfile(), views.started, spacing,
                        temperatureBoundaries_, results);
    launchPerCell<Real>(cells, hand, momentumWorkKernel<Real>, views.started, spacing, results);
    launchPerCell<Real>(cells, hand, kineticGradientKernel<Real>, views.started, spacing, results);
}

namespace {

/// @return The cell, in the original's numbering, where the largest scaled squared divergence lies, as the results say; (0, 0, 0) if the divergence is nowhere above 0.
template<typename Real>
XYZ<int> locatedCell(const std::vector<Real>& results) {
    const bool located = results[LargestScaledSquare] > Real(0) && results[FoundI] > Real(0) && results[FoundJ] > Real(0) && results[FoundK] > Real(0);
    return located ? XYZ<int>(kLocationBase - (int)results[FoundI], kLocationBase - (int)results[FoundJ], kLocationBase - (int)results[FoundK]) : XYZ<int>::fill(0);
}

/// @return The three results that start at the slot `first`, which are the parts of a sum or a maximum along x, y and z.
template<typename Real>
XYZ<Real> alongTheAxesFrom(const std::vector<Real>& results, Slot first) {
    return XYZ<Real>(results[first], results[first + 1], results[first + 2]);
}

/// @return The sum of the three parts.
template<typename Real>
Real sumOfParts(const XYZ<Real>& parts) {
    return parts.x + parts.y + parts.z;
}

} // namespace

template<typename Real>
ConservationReport<Real> ConservationCheck<Real>::reportFromHost() const {
    const XYZ<Real> pressureParts = alongTheAxesFrom(host_, PressureX), momentumParts = alongTheAxesFrom(host_, MomentumX);
    return ConservationReport<Real>{host_[LargestDivergence], std::sqrt(host_[LargestScaledSquare]), locatedCell(host_), sumOfParts(pressureParts), pressureParts,
                                    host_[TemperatureWork], sumOfParts(momentumParts), momentumParts, alongTheAxesFrom(host_, PeakX), host_[KineticGradient] / Real(2)};
}

template<typename Real>
ConservationReport<Real> ConservationCheck<Real>::measure() {
    Handle& hand = fields_.temperature.handle();
    fields_.remote.release();
    const Views views = viewsOn(hand);
    results_.fill(Real(0), hand);
    launchDivergenceKernels(hand, views);
    launchWorkKernels(hand, views);
    results_.get(host_.data(), 1, hand);
    hand.synch();
    return reportFromHost();
}

namespace {

/// @return `value` in the original's G15.8 format.
template<typename Real>
std::string general(Real value) {
    return fortran_format::general((double)value, 15, 8);
}

/// @return The three numbers as the original prints the parts of a sum along x, y and z, after the sum.
template<typename Real>
std::string partsAlongTheAxes(const XYZ<Real>& parts) {
    return "   Sx=" + general(parts.x) + "  Sy=" + general(parts.y) + "  Sz=" + general(parts.z);
}

/// @return The line that gives the largest divergence, with 15 significant digits.
template<typename Real>
std::string divergenceLine(const ConservationReport<Real>& report) {
    char line[64];
    std::snprintf(line, sizeof line, " Div= %.15g\n", (double)report.largestDivergence);
    return line;
}

/// @return The line that gives the largest scaled divergence and the cell where it lies.
template<typename Real>
std::string largestScaledDivergenceLine(const ConservationReport<Real>& report) {
    const XYZ<int>& cell = report.largestScaledDivergenceCell;
    return "\n  Maximum of Div(V): " + general(report.largestScaledDivergence) + " in point" + fortran_format::integer(cell.x, 4) +
           fortran_format::integer(cell.y, 4) + fortran_format::integer(cell.z, 4) + "\n";
}

/// @return The lines that give the work of the pressure gradient, the advection of the temperature and the advection of the velocity.
template<typename Real>
std::string workLines(const ConservationReport<Real>& report) {
    return "\n  Check of <grad(p),V>: =" + general(report.pressureWork) + partsAlongTheAxes(report.pressureWorkByAxis) + "\n" +
           "\n Check of < (Vgrad)Tmpr,Tmpr>: =" + general(report.temperatureAdvectionWork) + "\n" +
           "\n Check of < (Vgrad)V, V>: =" + general(report.momentumAdvectionWork) + partsAlongTheAxes(report.momentumAdvectionWorkByAxis) + "\n";
}

/// @return The lines that give the largest convective terms and the work of the gradient of the kinetic energy.
template<typename Real>
std::string convectiveAndKineticLines(const ConservationReport<Real>& report) {
    const XYZ<Real>& largest = report.largestMomentumAdvection;
    return "\n Maximal values of convective terms:   Px =" + general(largest.x) + "   Py=" + general(largest.y) + "   Pz=" + general(largest.z) + "\n" +
           "\n  Check of <grad(V*V),V>: =" + general(report.kineticEnergyGradientWork) + "\n";
}

} // namespace

template<typename Real>
std::string ConservationCheck<Real>::format(const ConservationReport<Real>& report) {
    return divergenceLine(report) + largestScaledDivergenceLine(report) + workLines(report) + convectiveAndKineticLines(report);
}

template<typename Real>
void ConservationCheck<Real>::run() {
    std::fputs(format(measure()).c_str(), stdout);
}

template class ConservationCheck<double>;
template class ConservationCheck<float>;
