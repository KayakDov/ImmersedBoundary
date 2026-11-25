/**
 * @file TimeAverage.h
 * @ingroup cfd_solver
 * @brief Running time averages and Fourier modes of the flow. Port of Fourier_sum and Plot_Amplitude.
 */

#ifndef CFDSOLVER_TIMEAVERAGE_H
#define CFDSOLVER_TIMEAVERAGE_H

#include <vector>

#include "../fields/FlowFields.h"
#include "FieldFiles.h"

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
     * @param elapsedTime Simulated time at the end of the step.
     */
    void accumulate(Real elapsedTime);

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
    void add(const GpuField<Real>& accumulator, FieldView<Real> source, Handle& hand, Real factor) const;
    void scaleAccumulators() const;
    std::vector<HostField<Real>> downloadModes(const std::vector<GpuField<Real>>& modes) const;
    void replaceFlowWithAverages();

    const SimulationConfig& config_;
    FlowFields<Real>& fields_;
    std::array<GpuField<Real>, 3> velocity_;
    GpuField<Real> temperature_, pressure_;
    std::vector<GpuField<Real>> cosines_, sines_;
};

#endif //CFDSOLVER_TIMEAVERAGE_H
