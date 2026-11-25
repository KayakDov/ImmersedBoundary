/**
 * @file ElementwiseOps.cuh
 * @ingroup cfd_solver
 * @brief Cell-by-cell updates of one field from another: the BLAS-like steps of the time scheme.
 */

#ifndef CFDSOLVER_ELEMENTWISEOPS_CUH
#define CFDSOLVER_ELEMENTWISEOPS_CUH

#include "../fields/BoundaryConditions.cuh"
#include "ThreadIndex.cuh"

/**
 * @ingroup cfd_solver
 * @brief Per-cell updates. Every function changes cell (x, y, z) of its first field argument.
 */
class ElementwiseOps {
public:
    /// @brief rhs -= coefficient * (4 * current - old): the explicit part of the second-order time derivative.
    template<typename Real>
    __host__ __device__ __forceinline__
    static void subtractTimeDerivative(const XYZ<int>& cell, FieldView<Real>& rhs,
                                        const FieldView<Real>& current, const FieldView<Real>& old, Real coefficient) {
        rhs.at(cell) -= coefficient * (Real(4) * current.at(cell) - old.at(cell));
    }

    /// @brief field *= factor.
    template<typename Real>
    __host__ __device__ __forceinline__
    static void scale(const XYZ<int>& cell, FieldView<Real>& field, Real factor) {
        field.at(cell) *= factor;
    }

    /// @brief target += source.
    template<typename Real>
    __host__ __device__ __forceinline__
    static void addInto(const XYZ<int>& cell, FieldView<Real>& target, const FieldView<Real>& source) {
        target.at(cell) += source.at(cell);
    }

    /// @brief target += source * factor.
    template<typename Real>
    __host__ __device__ __forceinline__
    static void accumulateScaled(const XYZ<int>& cell, FieldView<Real>& target, const FieldView<Real>& source, Real factor) {
        target.at(cell) += source.at(cell) * factor;
    }
};

#ifdef __CUDACC__

/// @brief Applies ElementwiseOps::scale to every cell of `field`.
template<typename Real>
__global__ void scaleKernel(FieldView<Real> field, Real factor) {
    const XYZ<int> cell = threadGridIndex();
    if (field.contains(cell)) ElementwiseOps::scale(cell, field, factor);
}

/// @brief Applies ElementwiseOps::addInto to every cell of `target`.
template<typename Real>
__global__ void addIntoKernel(FieldView<Real> target, FieldView<Real> source) {
    const XYZ<int> cell = threadGridIndex();
    if (target.contains(cell)) ElementwiseOps::addInto(cell, target, source);
}

/// @brief Applies ElementwiseOps::accumulateScaled to every cell of `target`.
template<typename Real>
__global__ void accumulateScaledKernel(FieldView<Real> target, FieldView<Real> source, Real factor) {
    const XYZ<int> cell = threadGridIndex();
    if (target.contains(cell)) ElementwiseOps::accumulateScaled(cell, target, source, factor);
}

#endif //__CUDACC__

#endif //CFDSOLVER_ELEMENTWISEOPS_CUH
