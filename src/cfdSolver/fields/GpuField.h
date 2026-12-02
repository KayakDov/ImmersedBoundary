/**
 * @file GpuField.h
 * @ingroup cfd_solver
 * @brief Device and host storage for one field.
 */

#ifndef CFDSOLVER_GPUFIELD_H
#define CFDSOLVER_GPUFIELD_H

#include <vector>

#include "BoundaryConditions.cuh"
#include "HostField.h"
#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/Singleton.h"
#include "deviceArrays/headers/Support/GpuPointer.h"
#include "deviceArrays/headers/handle.h"

/**
 * @ingroup cfd_solver
 * @brief Owns one field's device memory and knows its extents.
 *
 * Copies share the memory. Every method that takes a Handle needs one on the field's own GPU.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class GpuField {
public:
    /**
     * @brief Allocates a field on `hand`'s GPU and zero-fills it on `hand`'s stream.
     * @param extents Cell counts along (x, y, z).
     * @param hand Selects the GPU and carries the zero fill.
     * @return The field.
     */
    static GpuField allocate(const XYZ<int>& extents, Handle& hand);

    /// @return A view for kernel launches.
    FieldView<Real> view() const { return FieldView<Real>(buffer_.get(), extents_); }

    /// @return The same memory as a library array, for solvers and array operations.
    SimpleArray<Real> array() const { return SimpleArray<Real>(view().size(), buffer_); }

    /// @return Cell counts along (x, y, z).
    const XYZ<int>& extents() const { return extents_; }

    /// @return The GPU that holds the field.
    GpuIndex gpuIndex() const { return buffer_.gpuIndex(); }

    /// @return Whether `other` is the same memory as this field, as a copy of this field object is.
    bool sharesMemoryWith(const GpuField& other) const { return buffer_.get() == other.buffer_.get(); }

    /**
     * @brief Launches a fill of every cell with one value, without waiting.
     * @param value The value.
     * @param hand Carries the fill.
     */
    void fill(Real value, Handle& hand);

    /**
     * @brief Copies host values into the field and waits for the copy.
     * @param cells One value per cell, x fastest.
     * @param hand Carries the copy.
     */
    void upload(const std::vector<Real>& cells, Handle& hand);

    /**
     * @brief Copies the field to the host, after everything already launched on `hand`.
     * @param hand Carries the copy.
     * @return The field's cells.
     */
    HostField<Real> download(Handle& hand) const;

    /**
     * @brief Launches a device copy of `source` into this field, without waiting.
     * @param source A field of the same extents.
     * @param hand Carries the copy.
     */
    void copyFrom(const GpuField& source, Handle& hand);

    /**
     * @brief Reads one cell, after everything already launched on `hand`.
     * @param cell 1-based cell index (x, y, z).
     * @param hand Carries the read.
     * @return The cell's value.
     */
    Real read(const XYZ<int>& cell, Handle& hand) const;

    /**
     * @brief Launches a device copy of one cell into a device scalar, without waiting.
     * @param cell 1-based cell index (x, y, z).
     * @param destination A scalar on this field's GPU.
     * @param hand Carries the copy.
     */
    void copyCell(const XYZ<int>& cell, Singleton<Real> destination, Handle& hand) const;

private:
    GpuField(GpuPointer<Real> buffer, const XYZ<int>& extents) : buffer_(buffer), extents_(extents) {}

    void requireOwnDevice(const Handle& hand) const;

    GpuPointer<Real> buffer_;
    XYZ<int> extents_;
};

#endif //CFDSOLVER_GPUFIELD_H
