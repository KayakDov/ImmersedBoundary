/**
 * @file RunningTotal.h
 * @ingroup cfd_solver
 * @brief A field that other fields are added into, with the scale each addition carries.
 */

#ifndef CFDSOLVER_RUNNINGTOTAL_H
#define CFDSOLVER_RUNNINGTOTAL_H

#include "../fields/GpuField.h"

/**
 * @ingroup cfd_solver
 * @brief A field on one GPU that grows by scaled copies of other fields and can be scaled itself.
 *
 * Both operations are the library's vector operations, run on the stream the total was made with. The scale is held on the GPU beside
 * the total, because the library reads it there when the stream reaches the operation, so it can change between operations without
 * the stream waiting.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class RunningTotal {
public:
    /**
     * @param like The field whose extents the total takes; the total starts at zero.
     * @param hand The stream and GPU the total lives on; must outlive this object.
     */
    RunningTotal(const GpuField<Real>& like, Handle& hand);

    /**
     * @brief Adds `scale * source` to every cell of the total, without waiting.
     * @param source A field with the total's extents, on the total's GPU.
     * @param scale What `source` is multiplied by.
     */
    void add(const GpuField<Real>& source, Real scale);

    /**
     * @brief Multiplies every cell of the total by `scale`, without waiting.
     * @param scale The factor.
     */
    void multiply(Real scale);

    /// @return The total.
    const GpuField<Real>& cells() const { return cells_; }

    /// @return The stream the total is updated on.
    Handle& handle() const { return *hand_; }

private:
    GpuField<Real> cells_;
    Singleton<Real> scale_;
    Handle* hand_;
};

#endif //CFDSOLVER_RUNNINGTOTAL_H
