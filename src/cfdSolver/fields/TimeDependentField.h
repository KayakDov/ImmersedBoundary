/**
 * @file TimeDependentField.h
 * @ingroup cfd_solver
 * @brief A solved field that keeps the two time levels the second-order scheme needs.
 */

#ifndef CFDSOLVER_TIMEDEPENDENTFIELD_H
#define CFDSOLVER_TIMEDEPENDENTFIELD_H

#include "SolvedField.h"

/**
 * @ingroup cfd_solver
 * @brief A solved field with its current and old time levels, held in two buffers that trade places.
 *
 * Between steps, currentView() is the latest level and oldView() the one before it. Within a
 * step the solve overwrites the old level with the new one, which view() then shows, and
 * advance() makes that the current level. No level is ever copied.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class TimeDependentField : public SolvedField<Real> {
public:
    /**
     * @param solved The field's solver, with the buffer that starts as the old level.
     * @param current The buffer that starts as the current level, on the same GPU.
     */
    TimeDependentField(SolvedField<Real> solved, GpuField<Real> current)
        : SolvedField<Real>(std::move(solved)), current_(std::move(current)) {}

    /// @return The level the step starts from. No kernel writes it during a step.
    FieldView<Real> currentView() const { return current_.view(); }

    /// @return The level the step starts from, as a field object.
    const GpuField<Real>& currentField() const { return current_; }

    /// @return The level before the current one; valid until this step's solve() is launched.
    FieldView<Real> oldView() const { return this->view(); }

    /// @brief Ends the step: the solved level becomes current and the former current level becomes old.
    void advance() { std::swap(current_, this->solution_); }

    /// @return The current level's cells.
    HostField<Real> downloadCurrent() const { return current_.download(this->handle()); }

    /// @return The old level's cells; call between steps only.
    HostField<Real> downloadOld() const { return this->download(); }

    /// @return One cell of the current level.
    Real readCurrent(const XYZ<int>& cell) const { return current_.read(cell, this->handle()); }

    /// @brief Launches a copy of one cell of the current level into a device scalar on this field's GPU, without waiting.
    void copyCurrentCell(const XYZ<int>& cell, Singleton<Real> destination) const {
        current_.copyCell(cell, destination, this->handle());
    }

    /// @brief Launches a fill of both levels, without waiting; call between steps only.
    void fillLevels(Real value) {
        current_.fill(value, this->handle());
        this->solution_.fill(value, this->handle());
    }

    /// @brief Sets both levels from host values and waits; call between steps only.
    void uploadLevels(const std::vector<Real>& current, const std::vector<Real>& old) {
        current_.upload(current, this->handle());
        this->solution_.upload(old, this->handle());
    }

    /// @brief Launches a copy over the current level, without waiting; call between steps only.
    void replaceCurrent(const GpuField<Real>& source) { current_.copyFrom(source, this->handle()); }

private:
    GpuField<Real> current_;
};

#endif //CFDSOLVER_TIMEDEPENDENTFIELD_H
