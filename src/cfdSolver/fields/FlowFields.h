/**
 * @file FlowFields.h
 * @ingroup cfd_solver
 * @brief The set of fields that make up the flow.
 */

#ifndef CFDSOLVER_FLOWFIELDS_H
#define CFDSOLVER_FLOWFIELDS_H

#include <array>
#include <numeric>
#include <stdexcept>

#include "HostField.h"
#include "RemoteCopies.h"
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
    RemoteCopies<Real> remote;                        ///< Copies of fields for the GPUs that cannot read them where they are; copies nothing when they can.

    /// @brief Waits for everything launched on any field's stream.
    void synch() const {
        temperature.synch();
        for (size_t axis = 0; axis < 3; ++axis) velocity[axis].synch();
        potential.synch();
        pressureCorrection.synch();
    }

    /// @return The level of a field as last solved, readable by the kernels of `reader`'s GPU; see RemoteCopies.
    FieldView<Real> solvedOn(Handle& reader, const SolvedField<Real>& field) { return remote.readableOn(reader, field.solutionField()); }

    /// @return The level of a field that the step starts from, readable by the kernels of `reader`'s GPU; see RemoteCopies.
    FieldView<Real> currentOn(Handle& reader, const TimeDependentField<Real>& field) { return remote.readableOn(reader, field.currentField()); }

    /// @return The pressure, readable by the kernels of `reader`'s GPU; see RemoteCopies.
    FieldView<Real> pressureOn(Handle& reader) { return remote.readableOn(reader, pressure); }

    /// @return The velocity components (x, y, z) the step starts from, each readable by the kernels of `reader`'s GPU.
    XYZ<FieldView<Real>> currentVelocityOn(Handle& reader) {
        return XYZ<FieldView<Real>>(currentOn(reader, velocity[0]), currentOn(reader, velocity[1]), currentOn(reader, velocity[2]));
    }

    /// @return The velocity components (x, y, z) solved in this step, each readable by the kernels of `reader`'s GPU.
    XYZ<FieldView<Real>> solvedVelocityOn(Handle& reader) {
        return XYZ<FieldView<Real>>(solvedOn(reader, velocity[0]), solvedOn(reader, velocity[1]), solvedOn(reader, velocity[2]));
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

    /**
     * @return The nine fields that hold the flow between steps, in the order of a checkpoint's arrays: the current level of the temperature and of the three
     * velocity components, the pressure, then the old level of the temperature and of the velocity components. Call between steps only; a field object shares its memory with its copies.
     */
    std::array<GpuField<Real>, 9> stateFields() const {
        return {temperature.currentField(), velocity[0].currentField(), velocity[1].currentField(), velocity[2].currentField(), pressure,
                temperature.solutionField(), velocity[0].solutionField(), velocity[1].solutionField(), velocity[2].solutionField()};
    }

    /// @return How many numbers the state between steps has: the cells of the nine fields of stateFields().
    size_t stateSize() const {
        size_t size = 0;
        for (const GpuField<Real>& field : stateFields()) size += field.view().size();
        return size;
    }

    /**
     * @param state stateSize() numbers, which may be a state or a deviation from one.
     * @return The part of `state` that holds the pressure, which stateFields() puts after the four current levels, as a view of the same memory.
     * @throws std::invalid_argument if `state` has another length than stateSize().
     */
    Vec<Real> pressureOf(const Vec<Real>& state) const {
        requireStateSize(state);
        const std::array<GpuField<Real>, 9> fields = stateFields();
        const auto cellsBefore = [](size_t sum, const GpuField<Real>& field) { return sum + field.view().size(); };
        return state.subVec(std::accumulate(fields.begin(), fields.begin() + pressureIndex, size_t(0), cellsBefore), pressure.view().size());
    }

    /**
     * @brief Launches the copy of the state into an array, field after field in the order of stateFields(), without waiting.
     * @param state stateSize() numbers on the GPU that holds every field.
     * @param hand Carries the copies; it is on that GPU.
     * @throws std::invalid_argument if `state` has another length than stateSize(), or a field is on another GPU than `hand`.
     */
    void copyStateTo(Vec<Real> state, Handle& hand) const {
        forEachStateSlice(state, [&](const GpuField<Real>& field, Vec<Real> slice) { field.copyTo(slice, hand); });
    }

    /**
     * @brief Launches the copy of an array into the state, field after field in the order of stateFields(), without waiting. Call between steps only.
     * @param state stateSize() numbers on the GPU that holds every field.
     * @param hand Carries the copies; it is on that GPU.
     * @throws std::invalid_argument if `state` has another length than stateSize(), or a field is on another GPU than `hand`.
     */
    void copyStateFrom(const Vec<Real>& state, Handle& hand) {
        forEachStateSlice(state, [&](GpuField<Real> field, Vec<Real> slice) { field.copyFrom(slice, hand); });
    }

private:
    static constexpr size_t pressureIndex = 4; ///< Where stateFields() puts the pressure.

    /// @brief Calls `visit(field, slice)` for each field of stateFields(), with the part of `state` that is that field's.
    template<typename Visit>
    void forEachStateSlice(const Vec<Real>& state, Visit visit) const {
        requireStateSize(state);
        size_t offset = 0;
        for (const GpuField<Real>& field : stateFields()) {
            visit(field, state.subVec(offset, field.view().size()));
            offset += field.view().size();
        }
    }

    /// @throws std::invalid_argument if `state` has another length than stateSize().
    void requireStateSize(const Vec<Real>& state) const {
        if (state.size() != stateSize()) throw std::invalid_argument("FlowFields: the state array does not have one number for each cell of the nine fields");
    }
};

#endif //CFDSOLVER_FLOWFIELDS_H
