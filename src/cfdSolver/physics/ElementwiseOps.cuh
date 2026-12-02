/**
 * @file ElementwiseOps.cuh
 * @ingroup cfd_solver
 * @brief Per-cell steps of the time scheme that are fused into the right-hand-side kernels. Whole-field updates (add, scale, accumulate) use the library's vector operations instead.
 */

#ifndef CFDSOLVER_ELEMENTWISEOPS_CUH
#define CFDSOLVER_ELEMENTWISEOPS_CUH

#include "../fields/BoundaryConditions.cuh"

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
};

#endif //CFDSOLVER_ELEMENTWISEOPS_CUH
