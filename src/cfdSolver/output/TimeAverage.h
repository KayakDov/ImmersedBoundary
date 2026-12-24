/**
 * @file TimeAverage.h
 * @ingroup cfd_solver
 * @brief Running time averages and Fourier modes of the flow. Port of Fourier_sum and Plot_Amplitude.
 */

#ifndef CFDSOLVER_TIMEAVERAGE_H
#define CFDSOLVER_TIMEAVERAGE_H

#include <cmath>
#include <vector>

#include "../fields/FlowFields.h"
#include "FieldFiles.h"
#include "RunningTotal.h"

/**
 * @ingroup cfd_solver
 * @brief The angle of a Fourier mode at a time, in the number type of the run.
 *
 * The product of the frequency and the time is formed in double precision. A single precision run then takes it modulo a whole turn
 * before it narrows it: a 32-bit number that is large cannot say where in the turn it is, so the cosine and sine of the narrowed
 * product would be wrong long before the run is. A double precision run keeps the product as it is, which is what the original does.
 *
 * @tparam Real The number type of the run.
 * @param frequency The angular frequency of the mode.
 * @param time The simulated time, in double precision.
 * @return The angle frequency * time, which for single precision is between 0 and a whole turn.
 */
template<typename Real>
Real fourierAngle(double frequency, double time) {
    const double angle = frequency * time;
    if constexpr (sizeof(Real) == 4) return (Real)std::fmod(angle, 6.283185307179586476925286766559);
    else return (Real)angle;
}

/**
 * @ingroup cfd_solver
 * @brief Accumulates the time integral of the velocity, temperature and pressure, and of the
 * temperature times cos(omega t) and sin(omega t) for each configured frequency.
 *
 * Each accumulator lives on its field's GPU and is updated on its field's stream.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class TimeAverage {
public:
    /**
     * @param config Supplies the time step, the run duration and the frequencies; must outlive this object.
     * @param fields The flow; must outlive this object.
     */
    TimeAverage(const SimulationConfig& config, FlowFields<Real>& fields);

    /**
     * @brief Adds one time step's contribution, after the step has completed.
     * @param elapsedTime Simulated time at the end of the step. Always double precision: a single precision clock cannot add a small
     * time step to a large time correctly, and the Fourier angles are worked out from it.
     */
    void accumulate(double elapsedTime);

    /**
     * @brief Ends the averaging: writes Vx_av.dat, Vy_av.dat, Vz_av.dat, Tmpr_av.dat, Amplitudes.dat,
     * Average_velocity.ddd and, if the configuration asks for it, Pres_av.dat, then replaces the current velocity,
     * temperature and pressure by their averages.
     *
     * The three velocity files hold the instantaneous flow, as in the original. Call once, after the run.
     * @param files Writes the files.
     */
    void finalize(const FieldFiles<Real>& files);

private:
    /// @brief Turns the sums into averages: divides them by the configured run duration, as the original does, and the Fourier amplitudes by half of it.
    void scaleAccumulators();

    /// @return The cells of each of `modes`, copied to the host.
    std::vector<HostField<Real>> downloadModes(const std::vector<RunningTotal<Real>>& modes) const;

    /// @brief Overwrites the current level of the velocity and the temperature, and the pressure, with their averages. The old time levels stay as they are.
    void replaceFlowWithAverages();

    const SimulationConfig& config_;
    FlowFields<Real>& fields_;
    XYZ<RunningTotal<Real>> velocity_;
    RunningTotal<Real> temperature_, pressure_;
    std::vector<RunningTotal<Real>> cosines_, sines_;
};

#endif //CFDSOLVER_TIMEAVERAGE_H
