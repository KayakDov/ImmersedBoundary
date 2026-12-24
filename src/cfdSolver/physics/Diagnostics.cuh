/**
 * @file Diagnostics.cuh
 * @ingroup cfd_solver
 * @brief Global diagnostics: kinetic energy, Nusselt numbers and convergence residuals.
 *
 * Port of Ekin, Nusselt and Nusselt_Middle (modfv_3D_Q2D.f90) and of the residual loops of
 * time_step_Q2D.f90. Each kernel reduces one value per cell into a single device scalar.
 */

#ifndef CFDSOLVER_DIAGNOSTICS_CUH
#define CFDSOLVER_DIAGNOSTICS_CUH

#include <cmath>

#include "Operators.cuh"
#include "ThreadIndex.cuh"

/**
 * @ingroup cfd_solver
 * @brief Per-cell contributions to the global diagnostics.
 */
class Diagnostics {
public:
    /**
     * @brief Kinetic energy of one cell-centred cell: the squared face-averaged velocity over 2, times the cell volume.
     * @param cell The cell, 1-based (x, y, z).
     * @param velocity The velocity components (x, y, z).
     * @param spacing Mesh spacing.
     * @return The cell's kinetic energy.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real kineticEnergyCell(const XYZ<int>& cell, const XYZ<FieldView<Real>>& velocity, const Spacing<Real>& spacing) {
        const Real sumX = BoundaryConditions::readVelocity(velocity.x, cell) + BoundaryConditions::readVelocity(velocity.x, shiftedCell(cell, -1, 0, 0));
        const Real sumY = BoundaryConditions::readVelocity(velocity.y, cell) + BoundaryConditions::readVelocity(velocity.y, shiftedCell(cell, 0, -1, 0));
        const Real sumZ = BoundaryConditions::readVelocity(velocity.z, cell) + BoundaryConditions::readVelocity(velocity.z, shiftedCell(cell, 0, 0, -1));
        return Real(0.125) * (sumX * sumX + sumY * sumY + sumZ * sumZ) * spacing.cellWidth.x[cell.x - 1] * spacing.cellWidth.y[cell.y - 1] * spacing.cellWidth.z[cell.z - 1];
    }

    /**
     * @brief Heat flux through the x = 0 wall at cell (j, k), from a one-sided three-point x derivative.
     * @param j Cell index along y.
     * @param k Cell index along z.
     * @param temperature Temperature deviation.
     * @param bc Temperature boundary kinds.
     * @param spacing Mesh spacing.
     * @return The wall derivative times the cell's wall area.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real nusseltCell(int j, int k, const FieldView<Real>& temperature, WallBoundaries bc, const Spacing<Real>& spacing) {
        const Real first = spacing.centreGap.x[0], second = spacing.centreGap.x[1];
        const Real divisor = first * second * (first + second);
        const Real weight0 = second * (second + Real(2) * first);
        const Real weight1 = -(second + first) * (second + first);
        const Real weight2 = first * first;
        const Real derivative = (weight0 * BoundaryConditions::readScalar(temperature, XYZ<int>(0, j, k), bc)
                                + weight1 * BoundaryConditions::readScalar(temperature, XYZ<int>(1, j, k), bc)
                                + weight2 * BoundaryConditions::readScalar(temperature, XYZ<int>(2, j, k), bc)) / divisor;
        return derivative * spacing.cellWidth.y[j - 1] * spacing.cellWidth.z[k - 1];
    }

    /// @return The Nusselt number, given the sum of nusseltCell over the wall.
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real nusseltFromSum(Real sum, Real aspectRatio, Real widthRatio) {
        return Real(1) / aspectRatio + sum / widthRatio;
    }

    /**
     * @brief Heat flux through the x = 0 wall at height k on the line y = midplaneY, from a two-point x derivative.
     * @param k Cell index along z.
     * @param midplaneY Cell index of the line along y.
     * @param temperature Temperature deviation.
     * @param bc Temperature boundary kinds.
     * @param spacing Mesh spacing.
     * @return The wall derivative times the cell's height.
     */
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real nusseltMiddleCell(int k, int midplaneY, const FieldView<Real>& temperature, WallBoundaries bc, const Spacing<Real>& spacing) {
        const Real derivative = (BoundaryConditions::readScalar(temperature, XYZ<int>(0, midplaneY, k), bc)
                                - BoundaryConditions::readScalar(temperature, XYZ<int>(1, midplaneY, k), bc)) / spacing.centreGap.x[0];
        return derivative * spacing.cellWidth.z[k - 1];
    }

    /// @return The midplane Nusselt number, given the sum of nusseltMiddleCell over the line.
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real nusseltMiddleFromSum(Real sum, Real aspectRatio) {
        return Real(1) / aspectRatio + sum;
    }

    /// @return |field| at cell (x, y, z); never -0, which blockMaxInto could not order.
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real absoluteValueCell(const XYZ<int>& cell, const FieldView<Real>& field) {
        return fabs(field.at(cell));
    }

    /// @return |a - b| at cell (x, y, z), divided by |b| where |b| exceeds 0.1; never -0.
    template<typename Real>
    __host__ __device__ __forceinline__
    static Real relativeDifferenceCell(const XYZ<int>& cell, const FieldView<Real>& a, const FieldView<Real>& b) {
        const Real difference = fabs(a.at(cell) - b.at(cell));
        const Real denominator = fabs(b.at(cell));
        return denominator > Real(0.1) ? difference / denominator : difference;
    }
};

#ifdef __CUDACC__

/// @brief Combines two values of a block reduction by adding them.
struct AddValues {
    /// @return The sum of `a` and `b`.
    template<typename Value>
    __device__ __forceinline__ Value operator()(Value a, Value b) const { return a + b; }
};

/// @brief Combines two values of a block reduction by keeping the larger.
struct LargerValue {
    /// @return The larger of `a` and `b`.
    template<typename Value>
    __device__ __forceinline__ Value operator()(Value a, Value b) const { return a > b ? a : b; }
};

/**
 * @ingroup cfd_solver
 * @brief Reduces one value per thread to one value per block, by a tree in shared memory.
 *
 * The launch must supply sizeof(Value) bytes of dynamic shared memory per thread, and a block
 * whose thread count is a power of two. Every thread of the block must call this.
 * @param value In: this thread's value. Out, on the thread for which this returns true: the block's value.
 * @param combine How two values merge.
 * @return true on exactly one thread of the block.
 */
template<typename Value, typename Combine>
__device__ __forceinline__ bool reduceBlock(Value& value, Combine combine) {
    extern __shared__ __align__(16) unsigned char sharedBytes[];
    Value* shared = reinterpret_cast<Value*>(sharedBytes);
    const int thread = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    shared[thread] = value;
    __syncthreads();
    for (int stride = blockDim.x * blockDim.y * blockDim.z / 2; stride > 0; stride >>= 1) {
        if (thread < stride) shared[thread] = combine(shared[thread], shared[thread + stride]);
        __syncthreads();
    }
    value = shared[0];
    return thread == 0;
}

/// @brief Adds the block's sum of `value` to `*result`. See reduceBlock for the launch requirements.
template<typename Real>
__device__ __forceinline__ void blockSumInto(Real value, Real* result) {
    if (reduceBlock(value, AddValues())) atomicAdd(result, value);
}

/// @brief Bit pattern of a value; among non-negative values, -0 excluded, it orders as they do, with NaN last.
__device__ __forceinline__ unsigned long long orderedBits(double value) { return (unsigned long long)__double_as_longlong(value); }

/// @copydoc orderedBits(double)
__device__ __forceinline__ unsigned int orderedBits(float value) { return (unsigned int)__float_as_int(value); }

/**
 * @brief Raises `*result` to the block's largest `value`. See reduceBlock for the launch requirements.
 *
 * Values must be non-negative and not -0, as Diagnostics::absoluteValueCell and relativeDifferenceCell
 * return them. A NaN wins, so it reaches the report instead of vanishing.
 */
template<typename Real>
__device__ __forceinline__ void blockMaxInto(Real value, Real* result) {
    auto bits = orderedBits(value);
    if (reduceBlock(bits, LargerValue())) atomicMax(reinterpret_cast<decltype(bits)*>(result), bits);
}

/**
 * @brief Adds the kinetic energy of every cell-centred cell to `*result`.
 * @param velocity Velocity components (x, y, z).
 * @param spacing Mesh spacing.
 * @param extents Cell-centred cell counts (x, y, z).
 * @param result Device scalar, zero before the launch.
 */
template<typename Real>
__global__ void kineticEnergyKernel(XYZ<FieldView<Real>> velocity, Spacing<Real> spacing, XYZ<int> extents, Real* result) {
    const XYZ<int> cell = threadGridIndex();
    const bool inside = cell.x <= extents.x && cell.y <= extents.y && cell.z <= extents.z;
    blockSumInto(inside ? Diagnostics::kineticEnergyCell(cell, velocity, spacing) : Real(0), result);
}

/**
 * @brief Adds Diagnostics::nusseltCell over the x = 0 wall to `*result`.
 *
 * Launch over (1, ny1, nz1) cells; only the first thread along x of each block contributes.
 * @param temperature Temperature deviation.
 * @param bc Temperature boundary kinds.
 * @param spacing Mesh spacing.
 * @param ny1 Wall cells along y.
 * @param nz1 Wall cells along z.
 * @param result Device scalar, zero before the launch.
 */
template<typename Real>
__global__ void nusseltKernel(FieldView<Real> temperature, WallBoundaries bc, Spacing<Real> spacing, int ny1, int nz1, Real* result) {
    const XYZ<int> cell = threadGridIndex();
    const bool onWall = threadIdx.x == 0 && cell.y <= ny1 && cell.z <= nz1;
    blockSumInto(onWall ? Diagnostics::nusseltCell(cell.y, cell.z, temperature, bc, spacing) : Real(0), result);
}

/**
 * @brief Adds Diagnostics::nusseltMiddleCell over the line y = midplaneY to `*result`.
 *
 * Launch over (nz1, 1, 1) cells: the launch's x axis runs along the field's z.
 * @param temperature Temperature deviation.
 * @param bc Temperature boundary kinds.
 * @param spacing Mesh spacing.
 * @param midplaneY Cell index of the line along y.
 * @param nz1 Line cells along z.
 * @param result Device scalar, zero before the launch.
 */
template<typename Real>
__global__ void nusseltMiddleKernel(FieldView<Real> temperature, WallBoundaries bc, Spacing<Real> spacing, int midplaneY, int nz1, Real* result) {
    const int k = threadGridIndex().x;
    const bool onLine = threadIdx.y == 0 && threadIdx.z == 0 && k <= nz1;
    blockSumInto(onLine ? Diagnostics::nusseltMiddleCell(k, midplaneY, temperature, bc, spacing) : Real(0), result);
}

/**
 * @brief Raises `*result` to the largest |field| over all cells.
 * @param field The field.
 * @param result Device scalar, zero before the launch.
 */
template<typename Real>
__global__ void maxAbsoluteValueKernel(FieldView<Real> field, Real* result) {
    const XYZ<int> cell = threadGridIndex();
    blockMaxInto(field.contains(cell) ? Diagnostics::absoluteValueCell(cell, field) : Real(0), result);
}

/**
 * @brief Raises `*result` to the largest Diagnostics::relativeDifferenceCell over all cells.
 * @param a The newer field.
 * @param b The older field, same extents.
 * @param result Device scalar, zero before the launch.
 */
template<typename Real>
__global__ void maxRelativeDifferenceKernel(FieldView<Real> a, FieldView<Real> b, Real* result) {
    const XYZ<int> cell = threadGridIndex();
    blockMaxInto(a.contains(cell) ? Diagnostics::relativeDifferenceCell(cell, a, b) : Real(0), result);
}

#endif //__CUDACC__

#endif //CFDSOLVER_DIAGNOSTICS_CUH
