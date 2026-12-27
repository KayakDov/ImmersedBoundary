/**
 * @file Coefficients.h
 * @ingroup cfd_solver
 * @brief Scalar coefficients of the discretized equations.
 */

#ifndef CFDSOLVER_COEFFICIENTS_H
#define CFDSOLVER_COEFFICIENTS_H

#include <cmath>
#include "../config/SimulationConfig.h"

/**
 * @ingroup cfd_solver
 * @brief The scalar coefficients of the time scheme, derived once from the configuration.
 *
 * The time derivative is second-order backward: (3 new - 4 current + old) / (2 dt).
 * Its implicit part becomes each solver's Helmholtz shift; the rest goes to the right-hand side.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct Coefficients {
    Real gravitationalScale;        ///< g = 1 / sqrt(Gr), or 1 / (Ha sqrt(Gr)) when the configuration divides it by the Hartmann number; the original's DGr.
    Real temperatureScale;          ///< Pr / g, applied to the temperature right-hand side; the original's GrPr.
    Real momentumScale;             ///< 1 / g, applied to each momentum right-hand side.
    Real buoyancy;                  ///< Gr g^2; the original's Bu_Gr.
    Real electromagnetic;           ///< g (Ha WidRa)^2.
    Real velocityTimeDerivative;    ///< 1 / (2 dt).
    Real temperatureTimeDerivative; ///< 1 / (2 dt), or 0 for a stationary temperature.
    Real pressureSourceScale;       ///< 1.5 / dt, applied to the divergence in the pressure-correction equation.
    Real correctionStep;            ///< dt / 1.5, applied to the pressure-correction gradient.
    Real temperatureShift;          ///< Helmholtz shift of the temperature solve.
    Real velocityShift;             ///< Helmholtz shift of each momentum solve.

    /// @param config The run's configuration.
    explicit Coefficients(const SimulationConfig& config) {
        setScales(config);
        setTimeStepCoefficients(config);
    }

    /// @return Whether the Lorentz force has a coefficient other than 0, so that the velocity depends on the electric potential. With no magnetic field, a Hartmann number of 0, it does not.
    bool electricPotentialActs() const { return electromagnetic != Real(0); }

private:
    /// @brief Sets the scales of the equations, from the Grashof, Prandtl and Hartmann numbers.
    void setScales(const SimulationConfig& config) {
        const Real fieldStrength = (Real)(config.hartmann * config.widthRatio);
        gravitationalScale = Real(1) / std::sqrt((Real)config.grashof);
        if (config.divideGravitationalScaleByHartmann) gravitationalScale = gravitationalScale / (Real)config.hartmann;
        temperatureScale = (Real)config.prandtl / gravitationalScale;
        momentumScale = Real(1) / gravitationalScale;
        buoyancy = (Real)config.grashof * gravitationalScale * gravitationalScale;
        electromagnetic = gravitationalScale * fieldStrength * fieldStrength;
    }

    /// @brief Sets the coefficients that depend on the time step. Call after setScales(), whose scales the shifts use.
    void setTimeStepCoefficients(const SimulationConfig& config) {
        const Real timeStep = (Real)config.timeStep;
        const Real doubleTimeStep = Real(2) * timeStep;
        const Real evolving = config.temperatureStationary ? Real(0) : Real(1);
        velocityTimeDerivative = Real(1) / doubleTimeStep;
        temperatureTimeDerivative = evolving / doubleTimeStep;
        pressureSourceScale = Real(1.5) / timeStep;
        correctionStep = timeStep / Real(1.5);
        temperatureShift = Real(1.5) * evolving * shiftDiffusivity(config) / timeStep;
        velocityShift = Real(1.5) / (timeStep * gravitationalScale);
    }

    /// @return Pr / g as the temperature shift uses it: 1 when Pr is 0, unlike temperatureScale.
    Real shiftDiffusivity(const SimulationConfig& config) const {
        return config.prandtl == 0.0 ? Real(1) : temperatureScale;
    }
};

#endif //CFDSOLVER_COEFFICIENTS_H
