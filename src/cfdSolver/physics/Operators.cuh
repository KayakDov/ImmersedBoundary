/**
 * @file Operators.cuh
 * @ingroup cfd_solver
 * @brief Finite-volume advection, gradient, divergence and buoyancy on the staggered grid.
 *
 * Port of VgrTmp, VgrdVx, VgrdVy, VgrdVz, GradPx, GradPy, GradPz and FdDiv from modfv_3D_Q2D.f90.
 * Every function computes one cell and keeps the original's order of arithmetic.
 */

#ifndef CFDSOLVER_OPERATORS_CUH
#define CFDSOLVER_OPERATORS_CUH

#include "../fields/BoundaryConditions.cuh"

/**
 * @ingroup cfd_solver
 * @brief Mesh spacing arrays, as kernels read them.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct Spacing {
    XYZ<const Real*> cellWidth; ///< Per axis, the cell widths, index 0..N for N intervals; the original's Hx12, Hy12, Hz12.
    XYZ<const Real*> centreGap; ///< Per axis, the distances between neighbouring cell centres, index 0..N+1; the original's Hpx, Hpy, Hpz.
};

/**
 * @ingroup cfd_solver
 * @brief Weights of a seven-point stencil: the cell and its two neighbours on each axis.
 *
 * In declaration order these are the original's A1 to A7.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct StencilWeights {
    Real lowY;   ///< Weight of cell (i, j-1, k).
    Real lowX;   ///< Weight of cell (i-1, j, k).
    Real centre; ///< Weight of cell (i, j, k).
    Real highY;  ///< Weight of cell (i, j+1, k).
    Real highX;  ///< Weight of cell (i+1, j, k).
    Real lowZ;   ///< Weight of cell (i, j, k-1).
    Real highZ;  ///< Weight of cell (i, j, k+1).
};

/**
 * @ingroup cfd_solver
 * @brief Per-cell finite-volume operators.
 */
class FiniteDifferenceOperators {
public:
    /**
     * @brief Advection of the total temperature (deviation plus conduction profile) at one cell.
     * @param cell The cell, 1-based (x, y, z).
     * @param temperature Temperature deviation.
     * @param conductionProfile Conduction profile by x index, 0..Nx+2.
     * @param velocity The velocity components (x, y, z).
     * @param spacing Mesh spacing.
     * @param bc Temperature boundary kinds.
     * @return The advection term.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real temperatureAdvection(const XYZ<int>& cell,
                                      const FieldView<Real>& temperature, const Real* conductionProfile,
                                      const XYZ<FieldView<Real>>& velocity,
                                      const Spacing<Real>& spacing, WallBoundaries bc) {
        const Real perX = Real(0.5) / spacing.cellWidth.x[cell.x-1];
        const Real perY = Real(0.5) / spacing.cellWidth.y[cell.y-1];
        const Real perZ = Real(0.5) / spacing.cellWidth.z[cell.z-1];

        StencilWeights<Real> flux;
        flux.lowY  = -BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 0, -1, 0)) * perY;
        flux.highY =  BoundaryConditions::readVelocity(velocity.y, cell) * perY;
        flux.lowX  = -BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, -1, 0, 0)) * perX;
        flux.highX =  BoundaryConditions::readVelocity(velocity.x, cell) * perX;
        flux.lowZ  = -BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 0, 0, -1)) * perZ;
        flux.highZ =  BoundaryConditions::readVelocity(velocity.z, cell)   * perZ;
        flux.centre = -(flux.lowY + flux.lowX + flux.highY + flux.highX + flux.lowZ + flux.highZ);

        return flux.lowY   * total(temperature, conductionProfile, shiftedCell(cell, 0, -1, 0), bc)
             + flux.lowX   * total(temperature, conductionProfile, shiftedCell(cell, -1, 0, 0), bc)
             + flux.centre * total(temperature, conductionProfile, cell, bc)
             + flux.highY  * total(temperature, conductionProfile, shiftedCell(cell, 0, 1, 0), bc)
             + flux.highX  * total(temperature, conductionProfile, shiftedCell(cell, 1, 0, 0), bc)
             + flux.lowZ   * total(temperature, conductionProfile, shiftedCell(cell, 0, 0, -1), bc)
             + flux.highZ  * total(temperature, conductionProfile, shiftedCell(cell, 0, 0, 1), bc);
    }

    /**
     * @brief Advection of the x velocity at one of its cells.
     *
     * The cell spans the temperature cells i and i+1; `back` and `front` weigh those two halves.
     * @param cell The cell, 1-based (x, y, z).
     * @param velocity The velocity components (x, y, z).
     * @param spacing Mesh spacing.
     * @return The advection term.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real velocityXAdvection(const XYZ<int>& cell,
                                    const XYZ<FieldView<Real>>& velocity,
                                    const Spacing<Real>& spacing) {
        const Real perX = Real(0.25) / spacing.centreGap.x[cell.x];
        const Real perY = perX / spacing.cellWidth.y[cell.y-1], backY = spacing.cellWidth.x[cell.x-1]*perY, frontY = spacing.cellWidth.x[cell.x]*perY;
        const Real perZ = perX / spacing.cellWidth.z[cell.z-1], backZ = spacing.cellWidth.x[cell.x-1]*perZ, frontZ = spacing.cellWidth.x[cell.x]*perZ;

        StencilWeights<Real> flux;
        flux.lowY  = -frontY*BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 1, -1, 0)) - backY*BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 0, -1, 0));
        flux.highY =  frontY*BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 1, 0, 0))   + backY*BoundaryConditions::readVelocity(velocity.y, cell);
        flux.lowZ  = -frontZ*BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 1, 0, -1)) - backZ*BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 0, 0, -1));
        flux.highZ =  frontZ*BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 1, 0, 0))   + backZ*BoundaryConditions::readVelocity(velocity.z, cell);
        flux.lowX  = -BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, -1, 0, 0))*perX;
        flux.highX =  BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, 1, 0, 0))*perX;
        flux.centre = -(flux.lowY+flux.highY+flux.lowZ+flux.highZ);

        return weightedVelocity(flux, velocity.x, cell);
    }

    /**
     * @brief Advection of the y velocity at one of its cells.
     *
     * The cell spans the temperature cells j and j+1; `back` and `front` weigh those two halves.
     * @param cell The cell, 1-based (x, y, z).
     * @param velocity The velocity components (x, y, z).
     * @param spacing Mesh spacing.
     * @return The advection term.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real velocityYAdvection(const XYZ<int>& cell,
                                    const XYZ<FieldView<Real>>& velocity,
                                    const Spacing<Real>& spacing) {
        const Real perY = Real(0.25) / spacing.centreGap.y[cell.y];
        const Real perX = perY / spacing.cellWidth.x[cell.x-1], backX = spacing.cellWidth.y[cell.y-1]*perX, frontX = spacing.cellWidth.y[cell.y]*perX;
        const Real perZ = perY / spacing.cellWidth.z[cell.z-1], backZ = spacing.cellWidth.y[cell.y-1]*perZ, frontZ = spacing.cellWidth.y[cell.y]*perZ;

        StencilWeights<Real> flux;
        flux.lowY  = -BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 0, -1, 0))*perY;
        flux.highY =  BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 0, 1, 0))*perY;
        flux.lowX  = -frontX*BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, -1, 1, 0)) - backX*BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, -1, 0, 0));
        flux.highX =  frontX*BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, 0, 1, 0))   + backX*BoundaryConditions::readVelocity(velocity.x, cell);
        flux.lowZ  = -frontZ*BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 0, 1, -1)) - backZ*BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 0, 0, -1));
        flux.highZ =  frontZ*BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 0, 1, 0))   + backZ*BoundaryConditions::readVelocity(velocity.z, cell);
        flux.centre = -(flux.lowX+flux.highX+flux.lowZ+flux.highZ);

        return weightedVelocity(flux, velocity.y, cell);
    }

    /**
     * @brief Advection of the z velocity at one of its cells.
     *
     * The cell spans the temperature cells k and k+1; `back` and `front` weigh those two halves.
     * @param cell The cell, 1-based (x, y, z).
     * @param velocity The velocity components (x, y, z).
     * @param spacing Mesh spacing.
     * @return The advection term.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real velocityZAdvection(const XYZ<int>& cell,
                                    const XYZ<FieldView<Real>>& velocity,
                                    const Spacing<Real>& spacing) {
        const Real perZ = Real(0.25) / spacing.centreGap.z[cell.z];
        const Real perX = perZ / spacing.cellWidth.x[cell.x-1], backX = spacing.cellWidth.z[cell.z-1]*perX, frontX = spacing.cellWidth.z[cell.z]*perX;
        const Real perY = perZ / spacing.cellWidth.y[cell.y-1], backY = spacing.cellWidth.z[cell.z-1]*perY, frontY = spacing.cellWidth.z[cell.z]*perY;

        StencilWeights<Real> flux;
        flux.lowZ  = -BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 0, 0, -1))*perZ;
        flux.highZ =  BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 0, 0, 1))*perZ;
        flux.lowX  = -frontX*BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, -1, 0, 1)) - backX*BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, -1, 0, 0));
        flux.highX =  frontX*BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, 0, 0, 1))   + backX*BoundaryConditions::readVelocity(velocity.x, cell);
        flux.lowY  = -frontY*BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 0, -1, 1)) - backY*BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 0, -1, 0));
        flux.highY =  frontY*BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 0, 0, 1))   + backY*BoundaryConditions::readVelocity(velocity.y, cell);
        flux.centre = -(flux.lowX+flux.highX+flux.lowY+flux.highY);

        return weightedVelocity(flux, velocity.z, cell);
    }

    /**
     * @brief Advection of the velocity component along one axis, at one of its cells.
     * @param axis 0 for x, 1 for y, 2 for z.
     * @param cell The cell, 1-based (x, y, z).
     * @param velocity Velocity components (x, y, z).
     * @param spacing Mesh spacing.
     * @return The advection term.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real velocityAdvection(size_t axis, const XYZ<int>& cell, const XYZ<FieldView<Real>>& velocity, const Spacing<Real>& spacing) {
        if (axis == 0) return velocityXAdvection(cell, velocity, spacing);
        if (axis == 1) return velocityYAdvection(cell, velocity, spacing);
        return velocityZAdvection(cell, velocity, spacing);
    }

    /**
     * @brief Subtracts the buoyancy force from the z-momentum right-hand side at one cell.
     * @param cell The cell, 1-based (x, y, z).
     * @param rhsZ The z-momentum right-hand side, updated in place.
     * @param newTemperature Temperature deviation just solved for this step.
     * @param conductionProfile Conduction profile by x index.
     * @param coefficient Buoyancy coefficient.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static void buoyancyForceZ(const XYZ<int>& cell, FieldView<Real>& rhsZ, const FieldView<Real>& newTemperature,
                                const Real* conductionProfile, Real coefficient) {
        const Real temperatureSum = newTemperature.at(cell) + newTemperature.at(shiftedCell(cell, 0, 0, 1));
        rhsZ.at(cell) -= Real(0.5) * coefficient * temperatureSum + coefficient * conductionProfile[cell.x];
    }

    /// @brief x derivative of a cell-centred field at x-velocity cell (i, j, k).
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real pressureGradientX(const XYZ<int>& cell, const FieldView<Real>& pressure, const Spacing<Real>& spacing) {
        return (pressure.at(shiftedCell(cell, 1, 0, 0)) - pressure.at(cell)) / spacing.centreGap.x[cell.x];
    }

    /// @brief y derivative of a cell-centred field at y-velocity cell (i, j, k).
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real pressureGradientY(const XYZ<int>& cell, const FieldView<Real>& pressure, const Spacing<Real>& spacing) {
        return (pressure.at(shiftedCell(cell, 0, 1, 0)) - pressure.at(cell)) / spacing.centreGap.y[cell.y];
    }

    /// @brief z derivative of a cell-centred field at z-velocity cell (i, j, k).
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real pressureGradientZ(const XYZ<int>& cell, const FieldView<Real>& pressure, const Spacing<Real>& spacing) {
        return (pressure.at(shiftedCell(cell, 0, 0, 1)) - pressure.at(cell)) / spacing.centreGap.z[cell.z];
    }

    /**
     * @brief Derivative of a cell-centred field along one axis, at that axis's velocity cell.
     * @param axis 0 for x, 1 for y, 2 for z.
     * @param cell The cell, 1-based (x, y, z).
     * @param pressure The cell-centred field.
     * @param spacing Mesh spacing.
     * @return The derivative.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real pressureGradient(size_t axis, const XYZ<int>& cell, const FieldView<Real>& pressure, const Spacing<Real>& spacing) {
        if (axis == 0) return pressureGradientX(cell, pressure, spacing);
        if (axis == 1) return pressureGradientY(cell, pressure, spacing);
        return pressureGradientZ(cell, pressure, spacing);
    }

    /**
     * @brief Divergence of the velocity at one cell-centred cell.
     * @param cell The cell, 1-based (x, y, z).
     * @param velocityNew.x Velocity along x.
     * @param velocityNew.y Velocity along y.
     * @param velocityNew.z Velocity along z.
     * @param spacing Mesh spacing.
     * @return The divergence.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real divergence(const XYZ<int>& cell,
                            const XYZ<FieldView<Real>>& velocityNew,
                            const Spacing<Real>& spacing) {
        return (BoundaryConditions::readVelocity(velocityNew.x, cell) - BoundaryConditions::readVelocity(velocityNew.x, shiftedCell(cell, -1, 0, 0))) / spacing.cellWidth.x[cell.x-1]
             + (BoundaryConditions::readVelocity(velocityNew.y, cell) - BoundaryConditions::readVelocity(velocityNew.y, shiftedCell(cell, 0, -1, 0))) / spacing.cellWidth.y[cell.y-1]
             + (BoundaryConditions::readVelocity(velocityNew.z, cell) - BoundaryConditions::readVelocity(velocityNew.z, shiftedCell(cell, 0, 0, -1))) / spacing.cellWidth.z[cell.z-1];
    }

private:
    /// @brief Temperature deviation plus conduction profile, with the wall rules applied.
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real total(const FieldView<Real>& temperature, const Real* conductionProfile, const XYZ<int>& cell, WallBoundaries bc) {
        return BoundaryConditions::readScalar(temperature, cell, bc) + conductionProfile[cell.x];
    }

    /// @brief Sum over the stencil of a velocity component times its weight.
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real weightedVelocity(const StencilWeights<Real>& weight, const FieldView<Real>& velocity, const XYZ<int>& cell) {
        return weight.lowY*BoundaryConditions::readVelocity(velocity, shiftedCell(cell, 0, -1, 0)) + weight.lowX*BoundaryConditions::readVelocity(velocity, shiftedCell(cell, -1, 0, 0))
             + weight.centre*BoundaryConditions::readVelocity(velocity, cell)
             + weight.highY*BoundaryConditions::readVelocity(velocity, shiftedCell(cell, 0, 1, 0)) + weight.highX*BoundaryConditions::readVelocity(velocity, shiftedCell(cell, 1, 0, 0))
             + weight.lowZ*BoundaryConditions::readVelocity(velocity, shiftedCell(cell, 0, 0, -1)) + weight.highZ*BoundaryConditions::readVelocity(velocity, shiftedCell(cell, 0, 0, 1));
    }
};

#endif //CFDSOLVER_OPERATORS_CUH
