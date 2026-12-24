/**
 * @file GpuField.h
 * @ingroup cfd_solver
 * @brief Device and host storage for one field.
 */

#ifndef CFDSOLVER_GPUFIELD_H
#define CFDSOLVER_GPUFIELD_H

#include <memory>
#include <vector>

#include "BoundaryConditions.cuh"
#include "HostField.h"
#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/Singleton.h"
#include "deviceArrays/headers/Tensor.h"
#include "deviceArrays/headers/handle.h"

/**
 * @ingroup cfd_solver
 * @brief Owns one field's device memory, held as a Tensor, and knows its extents and its GPU.
 *
 * The Tensor has no padding, with the cells along x as its rows, those along y as its layers and those along z as its columns. That is the
 * order that FieldView counts in and that the solvers see the field in. Copies share the memory.
 * The Tensor is held through a pointer to a const Tensor, so that a field can be assigned and swapped, as the two time levels are, while a Tensor
 * itself never changes.
 * Every method that takes a Handle needs one on the field's own GPU.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class GpuField {
public:
    /**
     * @brief Allocates a field on `hand`'s GPU and zero-fills it on `hand`'s stream.
     *
     * The cells are one column of a Mat. That is plain device memory, which another GPU can read and copy from, unlike the stream-ordered pool
     * behind Vec::create and SimpleArray::create, and with one column cudaMallocPitch has no padding to leave gaps in the field.
     * One column of more than the device's largest pitch (cudaDevAttrMaxPitch, 2 GiB on current devices) may be refused by cudaMallocPitch.
     * @param extents Cell counts along (x, y, z).
     * @param hand Selects the GPU and carries the zero fill.
     * @return The field.
     */
    static GpuField allocate(const XYZ<int>& extents, Handle& hand);

    /// @return A view for kernel launches.
    FieldView<Real> view() const { return FieldView<Real>(cells_->toKernel3d().data, extents()); }

    /// @return The same memory as a library array, for solvers and array operations.
    SimpleArray<Real> array() const { return SimpleArray<Real>(cells_->vec(0, 1, cells_->size())); }

    /// @return Cell counts along (x, y, z).
    XYZ<int> extents() const { return XYZ<int>((int)cells_->_rows, (int)cells_->_layers, (int)cells_->_cols); }

    /// @return The GPU that holds the field.
    GpuIndex gpuIndex() const { return gpu_; }

    /// @return Whether `other` is the same memory as this field, as a copy of this field object is.
    bool sharesMemoryWith(const GpuField& other) const { return view().data() == other.view().data(); }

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
     * @brief Launches a device copy of an array into this field, without waiting.
     * @param source As many numbers as the field has cells, x fastest, on this field's GPU.
     * @param hand Carries the copy.
     * @throws std::invalid_argument if `source` has another length than the field, or `hand` is on another GPU.
     */
    void copyFrom(const Vec<Real>& source, Handle& hand);

    /**
     * @brief Launches a device copy of this field into an array, without waiting.
     * @param destination As many numbers as the field has cells, on this field's GPU.
     * @param hand Carries the copy.
     * @throws std::invalid_argument if `destination` has another length than the field, or `hand` is on another GPU.
     */
    void copyTo(Vec<Real> destination, Handle& hand) const;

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
    /// @brief Wraps the cells of a field, laid out as the class comment says, which are on the GPU `gpu`.
    GpuField(Tensor<Real> cells, GpuIndex gpu) : cells_(std::make_shared<const Tensor<Real>>(std::move(cells))), gpu_(gpu) {}

    /// @throws std::invalid_argument if `hand` is on another GPU than the field.
    void requireOwnDevice(const Handle& hand) const;

    /// @throws std::invalid_argument if `count` is not the number of cells of the field.
    void requireCells(size_t count) const;

    std::shared_ptr<const Tensor<Real>> cells_;
    GpuIndex gpu_;
};

#endif //CFDSOLVER_GPUFIELD_H
