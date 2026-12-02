/**
 * @file SolvedField.h
 * @ingroup cfd_solver
 * @brief A field obtained by solving a linear system each time step.
 */

#ifndef CFDSOLVER_SOLVEDFIELD_H
#define CFDSOLVER_SOLVEDFIELD_H

#include <memory>

#include "GpuField.h"
#include "solvers/EigenDecomp/EigenDecompSolver.h"

/**
 * @ingroup cfd_solver
 * @brief A field with its eigendecomposition solver, right-hand-side buffer and CUDA stream.
 *
 * Each step, a kernel builds the right-hand side in rightHandSide() and solve() turns it into
 * the new field. Both run on handle()'s stream, so they execute in order without waiting.
 * The solver uses the right-hand-side buffer as workspace: a solve leaves it undefined.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class SolvedField {
public:
    /**
     * @param solution Where each solve writes the field.
     * @param rightHandSide A separate buffer of the same extents, also registered as the solver's workspace.
     * @param solver The solver for this field's equation.
     * @param hand The field's stream, on the GPU that holds both buffers.
     */
    SolvedField(GpuField<Real> solution, GpuField<Real> rightHandSide,
                std::unique_ptr<EigenDecompSolver<Real>> solver, std::unique_ptr<Handle> hand);

    /// @return The field as last solved; valid once that solve has been synchronized.
    FieldView<Real> view() const { return solution_.view(); }

    /// @return The field as last solved, as a field object.
    const GpuField<Real>& solutionField() const { return solution_; }

    /// @return Where the next right-hand side goes.
    FieldView<Real> rightHandSide() const { return rightHandSide_.view(); }

    /// @brief Launches the solve of the current right-hand side, without waiting for it.
    void solve();

    /// @brief Waits for everything launched on handle()'s stream.
    void synch() const { hand_->synch(); }

    /// @return This field's stream.
    Handle& handle() const { return *hand_; }

    /// @return The field's memory as a library array.
    SimpleArray<Real> array() const { return solution_.array(); }

    /// @return The field's cells, after everything launched on its stream.
    HostField<Real> download() const { return solution_.download(*hand_); }

protected:
    GpuField<Real> solution_;

private:
    GpuField<Real> rightHandSide_;
    std::unique_ptr<EigenDecompSolver<Real>> solver_;
    std::unique_ptr<Handle> hand_;
};

#endif //CFDSOLVER_SOLVEDFIELD_H
