/**
 * @file RightHandSides.cuh
 * @ingroup cfd_solver
 * @brief One kernel per equation: each builds a complete right-hand side in a single pass.
 *
 * Port of the right-hand-side assembly of time_step_Q2D.f90. The kernels write straight into
 * the buffer the solver consumes and apply the per-cell terms in the original's order.
 */

#ifndef CFDSOLVER_RIGHTHANDSIDES_CUH
#define CFDSOLVER_RIGHTHANDSIDES_CUH

#include "ElectromagneticForce.cuh"
#include "ElementwiseOps.cuh"
#include "Operators.cuh"
#include "ThreadIndex.cuh"

/**
 * @ingroup cfd_solver
 * @brief What the temperature right-hand side reads.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct TemperatureInputs {
    FieldView<Real> current;          ///< Temperature deviation at the current time level.
    FieldView<Real> old;              ///< Temperature deviation one time level back.
    const Real* conductionProfile;    ///< Conduction profile by x index, 0..Nx+2.
    XYZ<FieldView<Real>> velocity;    ///< Current velocity components (x, y, z).
    Spacing<Real> spacing;            ///< Mesh spacing.
    WallBoundaries boundaries;        ///< Temperature boundary kinds.
    Real timeDerivative;              ///< Coefficient of the explicit time-derivative part.
    Real scale;                       ///< Factor applied to the finished right-hand side.
};

/**
 * @ingroup cfd_solver
 * @brief What every momentum right-hand side reads.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct MomentumInputs {
    XYZ<FieldView<Real>> velocity;    ///< Current velocity components (x, y, z).
    FieldView<Real> old;              ///< The component being advanced, one time level back.
    FieldView<Real> pressure;         ///< Pressure.
    Spacing<Real> spacing;            ///< Mesh spacing.
    Real timeDerivative;              ///< Coefficient of the explicit time-derivative part.
    Real scale;                       ///< Factor applied to the finished right-hand side.
};

/**
 * @ingroup cfd_solver
 * @brief What the Lorentz force reads.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct LorentzInputs {
    FieldView<Real> potential;        ///< Electric potential, already referenced to its first cell.
    WallBoundaries boundaries;        ///< Potential boundary kinds.
    Real coefficient;                 ///< Electromagnetic coefficient.
};

/**
 * @ingroup cfd_solver
 * @brief What the buoyancy force reads.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct BuoyancyInputs {
    FieldView<Real> newTemperature;   ///< Temperature deviation just solved for this step.
    const Real* conductionProfile;    ///< Conduction profile by x index.
    Real coefficient;                 ///< Buoyancy coefficient.
};

#ifdef __CUDACC__

/**
 * @brief Temperature equation: (advection - time derivative) * scale.
 * @param rhs The solver's right-hand-side buffer.
 * @param in What the terms read.
 */
template<typename Real>
__global__ void temperatureRightHandSideKernel(FieldView<Real> rhs, TemperatureInputs<Real> in) {
    const XYZ<int> cell = threadGridIndex();
    if (!rhs.contains(cell)) return;
    rhs.at(cell) = FiniteDifferenceOperators::temperatureAdvection(cell, in.current, in.conductionProfile,
        in.velocity, in.spacing, in.boundaries);
    ElementwiseOps::subtractTimeDerivative(cell, rhs, in.current, in.old, in.timeDerivative);
    ElementwiseOps::scale(cell, rhs, in.scale);
}

/**
 * @brief The part every momentum equation shares: pressure gradient + advection - time derivative.
 * @param axis The component: 0 for x, 1 for y, 2 for z.
 * @param cell The component's cell.
 * @param rhs The right-hand side; its cell is overwritten.
 * @param in What the terms read.
 */
template<typename Real>
__device__ __forceinline__ void momentumBalance(size_t axis, const XYZ<int>& cell, FieldView<Real>& rhs, const MomentumInputs<Real>& in) {
    rhs.at(cell) = FiniteDifferenceOperators::pressureGradient(axis, cell, in.pressure, in.spacing)
                 + FiniteDifferenceOperators::velocityAdvection(axis, cell, in.velocity, in.spacing);
    ElementwiseOps::subtractTimeDerivative(cell, rhs, in.velocity[axis], in.old, in.timeDerivative);
}

/**
 * @brief x-momentum equation: (balance + Lorentz force) * scale.
 * @param rhs The solver's right-hand-side buffer.
 * @param in What the balance reads.
 * @param lorentz What the Lorentz force reads.
 */
template<typename Real>
__global__ void velocityXRightHandSideKernel(FieldView<Real> rhs, MomentumInputs<Real> in, LorentzInputs<Real> lorentz) {
    const XYZ<int> cell = threadGridIndex();
    if (!rhs.contains(cell)) return;
    momentumBalance(0, cell, rhs, in);
    ElectromagneticForce::applyForceX(cell, rhs, in.velocity.x, lorentz.potential, lorentz.boundaries, in.spacing, lorentz.coefficient);
    ElementwiseOps::scale(cell, rhs, in.scale);
}

/**
 * @brief y-momentum equation: balance * scale. The magnetic field lies along y, so no Lorentz force acts here.
 * @param rhs The solver's right-hand-side buffer.
 * @param in What the balance reads.
 */
template<typename Real>
__global__ void velocityYRightHandSideKernel(FieldView<Real> rhs, MomentumInputs<Real> in) {
    const XYZ<int> cell = threadGridIndex();
    if (!rhs.contains(cell)) return;
    momentumBalance(1, cell, rhs, in);
    ElementwiseOps::scale(cell, rhs, in.scale);
}

/**
 * @brief z-momentum equation: (balance - buoyancy + Lorentz force) * scale.
 * @param rhs The solver's right-hand-side buffer.
 * @param in What the balance reads.
 * @param buoyancy What the buoyancy force reads.
 * @param lorentz What the Lorentz force reads.
 */
template<typename Real>
__global__ void velocityZRightHandSideKernel(FieldView<Real> rhs, MomentumInputs<Real> in, BuoyancyInputs<Real> buoyancy, LorentzInputs<Real> lorentz) {
    const XYZ<int> cell = threadGridIndex();
    if (!rhs.contains(cell)) return;
    momentumBalance(2, cell, rhs, in);
    FiniteDifferenceOperators::buoyancyForceZ(cell, rhs, buoyancy.newTemperature, buoyancy.conductionProfile, buoyancy.coefficient);
    ElectromagneticForce::applyForceZ(cell, rhs, in.velocity.z, lorentz.potential, lorentz.boundaries, in.spacing, lorentz.coefficient);
    ElementwiseOps::scale(cell, rhs, in.scale);
}

/**
 * @brief Pressure-correction equation: divergence of the provisional velocity * scale.
 * @param rhs The solver's right-hand-side buffer.
 * @param velocity Provisional velocity components (x, y, z).
 * @param spacing Mesh spacing.
 * @param scale Factor applied to the divergence.
 */
template<typename Real>
__global__ void pressureCorrectionRightHandSideKernel(FieldView<Real> rhs, XYZ<FieldView<Real>> velocity, Spacing<Real> spacing, Real scale) {
    const XYZ<int> cell = threadGridIndex();
    if (!rhs.contains(cell)) return;
    rhs.at(cell) = FiniteDifferenceOperators::divergence(cell, velocity, spacing);
    ElementwiseOps::scale(cell, rhs, scale);
}

/**
 * @brief Projection step: velocity -= gradient of the pressure correction * coefficient.
 * @param velocity The provisional velocity component, corrected in place.
 * @param correction Pressure correction.
 * @param spacing Mesh spacing.
 * @param axis The component: 0 for x, 1 for y, 2 for z.
 * @param coefficient Factor applied to the gradient.
 */
template<typename Real>
__global__ void correctVelocityKernel(FieldView<Real> velocity, FieldView<Real> correction, Spacing<Real> spacing, size_t axis, Real coefficient) {
    const XYZ<int> cell = threadGridIndex();
    if (velocity.contains(cell))
        velocity.at(cell) -= FiniteDifferenceOperators::pressureGradient(axis, cell, correction, spacing) * coefficient;
}

#endif //__CUDACC__

#endif //CFDSOLVER_RIGHTHANDSIDES_CUH
