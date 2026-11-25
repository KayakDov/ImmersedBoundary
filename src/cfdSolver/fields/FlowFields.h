/**
 * @file FlowFields.h
 * @ingroup cfd_solver
 * @brief The set of fields that make up the flow.
 */

#ifndef CFDSOLVER_FLOWFIELDS_H
#define CFDSOLVER_FLOWFIELDS_H

#include <array>

#include "HostField.h"
#include "TimeDependentField.h"

/**
 * @ingroup cfd_solver
 * @brief Every field of the flow, each on the GPU its configuration names.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct FlowFields {
    TimeDependentField<Real> temperature;             ///< Temperature deviation from the conduction profile.
    std::array<TimeDependentField<Real>, 3> velocity; ///< Velocity components along x, y, z.
    SolvedField<Real> potential;                      ///< Electric potential.
    SolvedField<Real> pressureCorrection;             ///< Pressure correction of the projection step.
    GpuField<Real> pressure;                          ///< Pressure, on pressureCorrection's GPU and stream.

    /// @brief Waits for everything launched on any field's stream.
    void synch() const {
        temperature.synch();
        for (size_t axis = 0; axis < 3; ++axis) velocity[axis].synch();
        potential.synch();
        pressureCorrection.synch();
    }

    /// @return The velocity components (x, y, z) the step starts from.
    XYZ<FieldView<Real>> currentVelocity() const {
        return XYZ<FieldView<Real>>(velocity[0].currentView(), velocity[1].currentView(), velocity[2].currentView());
    }

    /// @return The velocity components (x, y, z) solved in this step.
    XYZ<FieldView<Real>> solvedVelocity() const {
        return XYZ<FieldView<Real>>(velocity[0].view(), velocity[1].view(), velocity[2].view());
    }

    /// @return The current level of the temperature and the velocity, in host memory.
    HostFlow<Real> downloadCurrent() const {
        return {temperature.downloadCurrent(),
                {velocity[0].downloadCurrent(), velocity[1].downloadCurrent(), velocity[2].downloadCurrent()}};
    }

    /// @return The old level of the temperature and the velocity, in host memory; call between steps only.
    HostFlow<Real> downloadOld() const {
        return {temperature.downloadOld(), {velocity[0].downloadOld(), velocity[1].downloadOld(), velocity[2].downloadOld()}};
    }

    /// @brief Sets both levels of the temperature and the velocity from host values and waits; call between steps only.
    void uploadLevels(const HostFlow<Real>& current, const HostFlow<Real>& old) {
        temperature.uploadLevels(current.temperature.cells, old.temperature.cells);
        for (size_t axis = 0; axis < 3; ++axis) velocity[axis].uploadLevels(current.velocity[axis].cells, old.velocity[axis].cells);
    }
};

#endif //CFDSOLVER_FLOWFIELDS_H
