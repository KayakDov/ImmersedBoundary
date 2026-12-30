/**
 * @file Residuals.h
 * @ingroup cfd_solver
 * @brief How much one time step changed the flow.
 */

#ifndef CFDSOLVER_RESIDUALS_H
#define CFDSOLVER_RESIDUALS_H

#include <cmath>

#include "math/XYZ.cuh"

/**
 * @ingroup cfd_solver
 * @brief How much one time step changed the flow.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct Residuals {
    XYZ<Real> velocity;      ///< Largest relative change of each velocity component; the original's RNSx, RNSy, RNSz.
    Real temperature;        ///< Largest relative change of the temperature; RTmpr.
    Real pressureCorrection; ///< Largest absolute pressure correction; RDP.

    /// @return The value the convergence test compares with its tolerance; NaN if any residual is NaN, so a broken run never counts as converged.
    Real worst() const { return larger(larger(velocity.x, velocity.y), larger(velocity.z, temperature)); }

    /// @return The larger of worst() and the pressure correction, which is the original's commented-out `max(RDP, RNSx, RNSy, RNSz, RTmpr)`; NaN if any is NaN.
    Real worstWithPressureCorrection() const { return larger(worst(), pressureCorrection); }

    /// @return Whether every residual is a finite number, which a flow whose numbers have turned NaN or infinite does not have.
    bool areFinite() const { return std::isfinite(worstWithPressureCorrection()); }

private:
    /// @return The larger of two values, or NaN if either is NaN.
    static Real larger(Real a, Real b) { return a < b || std::isnan(b) ? b : a; }
};

#endif //CFDSOLVER_RESIDUALS_H
