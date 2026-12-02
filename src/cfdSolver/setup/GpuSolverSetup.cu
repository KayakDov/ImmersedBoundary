/**
 * @file GpuSolverSetup.cu
 * @ingroup cfd_solver
 * @brief Implementation of GpuSolverBuilder.
 */

#include "GpuSolverSetup.h"

#include <set>

#include "../MachineResources.h"
#include <algorithm>
#include "../fields/StaggeredGrid.h"
#include "LibraryAxis.h"
#include "deviceArrays/headers/Handles.h"
#include "poisson/BoundaryConfig.cuh"
#include "solvers/EigenDecomp/EigenDecomp3d.cuh"
#include "solvers/EigenDecomp/EigenDecompThomas.cuh"
#include "wrapper/LaplOperatorType.h"

namespace {

/// @brief One field's equation: where the field lives, how it meets the walls and how to solve it.
template<typename Real>
struct FieldEquation {
    XYZ<int> extents;   ///< Cell counts along the physical (x, y, z).
    XYZ<bool> neumannLow;  ///< Per physical axis, whether its wall at the smallest coordinate is Neumann rather than Dirichlet.
    XYZ<bool> neumannHigh; ///< Per physical axis, whether its wall at the largest coordinate is Neumann rather than Dirichlet.
    Real shift;         ///< Helmholtz shift.
    FieldGpuConfig gpu; ///< GPU and algorithm.
};

/**
 * @brief Reorders a physical (x, y, z) triple into the solver's roles.
 *
 * The solver's x, y, z roles are the physical z, x, y: its rows then run along physical x, as
 * FieldView stores them, and its Thomas direction, role z, is physical y.
 */
template<typename T>
XYZ<T> toSolverRoles(const XYZ<T>& physical) { return XYZ<T>(physical.z, physical.x, physical.y); }

/// @brief The solver's grid for a field: rows, columns, layers along physical x, z, y.
GridDim solverGrid(const XYZ<int>& extents) { return GridDim(extents.x, extents.z, extents.y); }

/**
 * @brief Per physical axis, the spacing the operator uses: cell widths where staggered, centre gaps elsewhere.
 *
 * The centre gaps go through centreGapsForTheLibrary, which leaves them as they are in double precision and makes the library accept
 * them in single precision.
 */
template<typename Real>
XYZ<std::vector<Real>> operatorSpacing(const Mesh<Real>& mesh, const XYZ<bool>& staggered) {
    const auto along = [&](size_t axis) {
        return staggered[axis] ? mesh.cellWidths()[axis] : centreGapsForTheLibrary(mesh.cellWidths()[axis], mesh.centreGaps()[axis], "xyz"[axis]);
    };
    return XYZ<std::vector<Real>>(along(0), along(1), along(2));
}

/// @brief Per physical axis, the operator kind: variable-spacing where staggered, flux form elsewhere.
XYZ<eigen::LaplOperatorT> operatorKinds(const XYZ<bool>& staggered) {
    const auto along = [&](size_t axis) { return staggered[axis] ? eigen::VariableDeltaLapl : eigen::FluxLapl; };
    return XYZ<eigen::LaplOperatorT>(along(0), along(1), along(2));
}

/// @brief Constructs the solver the equation asks for, with `workspace` as its scratch memory.
template<typename Real, typename Boundary>
std::unique_ptr<EigenDecompSolver<Real>> makeSolver(const Boundary& boundary, Handles& buildHands,
                                                     SimpleArray<Real> workspace, const FieldEquation<Real>& equation) {
    using ThomasSegment = typename std::decay_t<decltype(boundary.z)>::SegmentType;
    if (equation.gpu.useThomasAlgorithm)
        return std::make_unique<EigenDecompThomas<Real, ThomasSegment>>(boundary, buildHands, workspace, equation.shift);
    return std::make_unique<EigenDecomp3d<Real>>(boundary.forDevice(), buildHands, workspace, equation.shift);
}

/**
 * @brief Builds an equation's solver on three temporary streams, one per axis.
 *
 * The solver's constructor synchronizes those streams, so they can go once it returns.
 */
template<typename Real>
std::unique_ptr<EigenDecompSolver<Real>> buildSolver(const FieldEquation<Real>& equation, const Mesh<Real>& mesh,
                                                      const XYZ<bool>& staggered, SimpleArray<Real> workspace) {
    Handles buildHands(3, GpuIndex(equation.gpu.device));
    const XYZ<bool> neumannLow = toSolverRoles(equation.neumannLow), neumannHigh = toSolverRoles(equation.neumannHigh);
    const XYZ<Real> wallValues(0, 0, 0);
    std::unique_ptr<EigenDecompSolver<Real>> solver;
    buildBoundaryConfigAndLaunch<Real>(solverGrid(equation.extents), toSolverRoles(operatorSpacing(mesh, staggered)),
        neumannLow, neumannHigh, wallValues, wallValues, toSolverRoles(operatorKinds(staggered)), buildHands[0],
        [&](const auto& boundary) { solver = makeSolver(boundary, buildHands, workspace, equation); });
    return solver;
}

/// @return The cells of the largest of the six fields, which is the room that each copy of a field gets.
size_t largestFieldCells(const StaggeredGrid& grid) {
    const auto cells = [](const XYZ<int>& extents) { return (size_t)extents.x * (size_t)extents.y * (size_t)extents.z; };
    size_t largest = std::max(cells(grid.cellCentred()), cells(grid.potential()));
    for (size_t axis = 0; axis < 3; ++axis) largest = std::max(largest, cells(grid.velocity(axis)));
    return largest;
}

/// @brief Allocates a field's two buffers on its GPU and builds its solver around the right-hand-side buffer.
template<typename Real>
SolvedField<Real> buildSolvedField(const FieldEquation<Real>& equation, const Mesh<Real>& mesh, const StaggeredGrid& grid) {
    auto hand = std::make_unique<Handle>(GpuIndex(equation.gpu.device));
    GpuField<Real> rightHandSide = GpuField<Real>::allocate(equation.extents, *hand);
    auto solver = buildSolver(equation, mesh, grid.staggered(equation.extents), rightHandSide.array());
    GpuField<Real> solution = GpuField<Real>::allocate(equation.extents, *hand);
    return SolvedField<Real>(std::move(solution), std::move(rightHandSide), std::move(solver), std::move(hand));
}

/// @brief Builds a solved field plus the buffer for its second time level.
template<typename Real>
TimeDependentField<Real> buildTimeDependentField(const FieldEquation<Real>& equation, const Mesh<Real>& mesh, const StaggeredGrid& grid) {
    SolvedField<Real> solved = buildSolvedField(equation, mesh, grid);
    GpuField<Real> current = GpuField<Real>::allocate(equation.extents, solved.handle());
    return TimeDependentField<Real>(std::move(solved), std::move(current));
}

/// @brief Lets kernels on GPU `user` read memory on GPU `owner`.
void allowPeerAccess(int user, int owner) {
    int possible = 0;
    CHECK_CUDA_ERROR(cudaDeviceCanAccessPeer(&possible, user, owner));
    if (!possible)
        throw std::runtime_error("cfdSolver: GPU " + std::to_string(user) + " cannot access GPU " + std::to_string(owner) +
                                 " as a peer -- this configuration's field-to-GPU assignment is not usable on this hardware. Set gpu.how_gpus_share_fields "
                                 "to \"automatic\" or \"copy\" to have the fields copied between the GPUs instead");
    GpuIndex(user).switchDevice();
    const cudaError_t result = cudaDeviceEnablePeerAccess(owner, 0);
    if (result == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    else CHECK_CUDA_ERROR(result);
}

/// @brief Lets the GPUs that hold fields read each other's memory.
void enablePeerAccess(const SimulationConfig& config) {
    const std::set<int> gpus = config.fieldDevices();
    for (int user : gpus)
        for (int owner : gpus)
            if (user != owner) allowPeerAccess(user, owner);
}

/// @brief Per physical axis, whether a boundary kind is Neumann.
XYZ<bool> isNeumann(const XYZ<BoundaryKind>& kinds) {
    return XYZ<bool>(kinds.x == BoundaryKind::Neumann, kinds.y == BoundaryKind::Neumann, kinds.z == BoundaryKind::Neumann);
}

} // namespace

template<typename Real>
FlowFields<Real> GpuSolverBuilder::build(const SimulationConfig& config, const Coefficients<Real>& coefficients, const Mesh<Real>& mesh) {
    const bool copying = copiesFields(config.fieldSharing, resource_estimate::gpusCanReadEachOther(config.fieldDevices()));
    if (!copying) enablePeerAccess(config);
    const StaggeredGrid grid(config);
    const XYZ<bool> noSlip(false, false, false), insulated(true, true, true);
    const auto velocity = [&](size_t axis, const FieldGpuConfig& gpu) {
        return buildTimeDependentField<Real>({grid.velocity(axis), noSlip, noSlip, coefficients.velocityShift, gpu}, mesh, grid);
    };

    TimeDependentField<Real> temperature = buildTimeDependentField<Real>(
        {grid.cellCentred(), isNeumann(config.temperatureBoundaries.low), isNeumann(config.temperatureBoundaries.high), coefficients.temperatureShift, config.gpuTemperature}, mesh, grid);
    TimeDependentField<Real> velocityX = velocity(0, config.gpuVelocity.x);
    TimeDependentField<Real> velocityY = velocity(1, config.gpuVelocity.y);
    TimeDependentField<Real> velocityZ = velocity(2, config.gpuVelocity.z);
    SolvedField<Real> pressureCorrection = buildSolvedField<Real>({grid.cellCentred(), insulated, insulated, Real(0), config.gpuPressure}, mesh, grid);
    SolvedField<Real> potential = buildSolvedField<Real>(
        {grid.potential(), isNeumann(config.potentialBoundaries.low), isNeumann(config.potentialBoundaries.high), Real(0), config.gpuPotential}, mesh, grid);
    GpuField<Real> pressure = GpuField<Real>::allocate(grid.cellCentred(), pressureCorrection.handle());

    return FlowFields<Real>{std::move(temperature), {std::move(velocityX), std::move(velocityY), std::move(velocityZ)},
                            std::move(potential), std::move(pressureCorrection), std::move(pressure), RemoteCopies<Real>(copying, largestFieldCells(grid))};
}

template FlowFields<double> GpuSolverBuilder::build<double>(const SimulationConfig&, const Coefficients<double>&, const Mesh<double>&);
template FlowFields<float> GpuSolverBuilder::build<float>(const SimulationConfig&, const Coefficients<float>&, const Mesh<float>&);
