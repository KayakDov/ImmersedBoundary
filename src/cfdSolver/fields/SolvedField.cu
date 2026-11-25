/**
 * @file SolvedField.cu
 * @ingroup cfd_solver
 * @brief Implementation of SolvedField.
 */

#include "SolvedField.h"

#include <stdexcept>

template<typename Real>
SolvedField<Real>::SolvedField(GpuField<Real> solution, GpuField<Real> rightHandSide,
                               std::unique_ptr<EigenDecompSolver<Real>> solver, std::unique_ptr<Handle> hand)
    : solution_(std::move(solution)), rightHandSide_(std::move(rightHandSide)),
      solver_(std::move(solver)), hand_(std::move(hand)) {
    if (rightHandSide_.view().size() != solution_.view().size() || rightHandSide_.view().data() == solution_.view().data())
        throw std::invalid_argument("SolvedField: the right-hand side must be a separate buffer the size of the solution");
}

template<typename Real>
void SolvedField<Real>::solve() {
    SimpleArray<Real> solution = solution_.array();
    solver_->solve(solution, rightHandSide_.array(), *hand_);
}

template class SolvedField<double>;
template class SolvedField<float>;
