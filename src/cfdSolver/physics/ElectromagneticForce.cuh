/**
 * @file ElectromagneticForce.cuh
 * @ingroup cfd_solver
 * @brief The electric potential's source term and the Lorentz force it produces.
 *
 * Port of the potential and force blocks of time_step_Q2D.f90, for a magnetic field along y.
 */

#ifndef CFDSOLVER_ELECTROMAGNETICFORCE_CUH
#define CFDSOLVER_ELECTROMAGNETICFORCE_CUH

#include "Operators.cuh"
#include "ThreadIndex.cuh"

/**
 * @ingroup cfd_solver
 * @brief Per-cell electromagnetic terms.
 */
class ElectromagneticForce {
public:
    /**
     * @brief Source of the potential equation at potential cell (x, y, z): dVz/dx - dVx/dz.
     * @param cell The cell, 1-based (x, y, z).
     * @param velocityX Velocity along x.
     * @param velocityZ Velocity along z.
     * @param spacing Mesh spacing.
     * @return The source term.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real potentialRightHandSide(const XYZ<int>& cell, const FieldView<Real>& velocityX, const FieldView<Real>& velocityZ, const Spacing<Real>& spacing) {
        const Real dVxDz = (BoundaryConditions::readVelocity(velocityX, shiftedCell(cell, 0, 0, 1)) - BoundaryConditions::readVelocity(velocityX, cell)) / spacing.centreGap.z[cell.z];
        const Real dVzDx = (BoundaryConditions::readVelocity(velocityZ, shiftedCell(cell, 1, 0, 0)) - BoundaryConditions::readVelocity(velocityZ, cell)) / spacing.centreGap.x[cell.x];
        return dVzDx - dVxDz;
    }

    /// @brief potential -= *referenceValue, fixing the potential's free constant.
    template<typename Real>
    __host__ __device__ __forceinline__
    static void subtractReferenceValue(const XYZ<int>& cell, FieldView<Real>& potential, const Real* referenceValue) {
        potential.at(cell) -= *referenceValue;
    }

    /**
     * @brief Adds the Lorentz force to the x-momentum right-hand side: rhsX += coefficient * (dPhi/dz + Vx).
     * @param cell The cell, 1-based (x, y, z).
     * @param rhsX The x-momentum right-hand side, updated in place.
     * @param velocityX Velocity along x.
     * @param potential Electric potential.
     * @param potentialBc Potential boundary kinds.
     * @param spacing Mesh spacing.
     * @param coefficient Electromagnetic coefficient.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static void applyForceX(const XYZ<int>& cell, FieldView<Real>& rhsX, const FieldView<Real>& velocityX,
                             const FieldView<Real>& potential, WallBoundaries potentialBc,
                             const Spacing<Real>& spacing, Real coefficient) {
        const Real dPotentialDz = (BoundaryConditions::readScalar(potential, cell, potentialBc)
                                  - BoundaryConditions::readScalar(potential, shiftedCell(cell, 0, 0, -1), potentialBc)) / spacing.cellWidth.z[cell.z - 1];
        rhsX.at(cell) += coefficient * (dPotentialDz + BoundaryConditions::readVelocity(velocityX, cell));
    }

    /**
     * @brief Adds the Lorentz force to the z-momentum right-hand side: rhsZ -= coefficient * (dPhi/dx - Vz).
     * @param cell The cell, 1-based (x, y, z).
     * @param rhsZ The z-momentum right-hand side, updated in place.
     * @param velocityZ Velocity along z.
     * @param potential Electric potential.
     * @param potentialBc Potential boundary kinds.
     * @param spacing Mesh spacing.
     * @param coefficient Electromagnetic coefficient.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static void applyForceZ(const XYZ<int>& cell, FieldView<Real>& rhsZ, const FieldView<Real>& velocityZ,
                             const FieldView<Real>& potential, WallBoundaries potentialBc,
                             const Spacing<Real>& spacing, Real coefficient) {
        const Real dPotentialDx = (BoundaryConditions::readScalar(potential, cell, potentialBc)
                                  - BoundaryConditions::readScalar(potential, shiftedCell(cell, -1, 0, 0), potentialBc)) / spacing.cellWidth.x[cell.x - 1];
        rhsZ.at(cell) -= coefficient * (dPotentialDx - BoundaryConditions::readVelocity(velocityZ, cell));
    }
};

#ifdef __CUDACC__

/// @brief Writes ElectromagneticForce::potentialRightHandSide into every cell of `rhs`.
template<typename Real>
__global__ void potentialRightHandSideKernel(FieldView<Real> rhs, FieldView<Real> velocityX, FieldView<Real> velocityZ, Spacing<Real> spacing) {
    const XYZ<int> cell = threadGridIndex();
    if (rhs.contains(cell))
        rhs.at(cell) = ElectromagneticForce::potentialRightHandSide(cell, velocityX, velocityZ, spacing);
}

/// @brief Applies ElectromagneticForce::subtractReferenceValue to every cell of `potential`.
template<typename Real>
__global__ void subtractReferenceValueKernel(FieldView<Real> potential, const Real* referenceValue) {
    const XYZ<int> cell = threadGridIndex();
    if (potential.contains(cell)) ElectromagneticForce::subtractReferenceValue(cell, potential, referenceValue);
}

#endif //__CUDACC__

#endif //CFDSOLVER_ELECTROMAGNETICFORCE_CUH
