/**
 * @file GpuField.cu
 * @ingroup cfd_solver
 * @brief Implementation of GpuField.
 */

#include "GpuField.h"

#include <stdexcept>

#include "deviceArrays/headers/Singleton.h"

/**
 * The memory is plain device memory, not the library's `SimpleArray::create`: that allocates from CUDA's stream-ordered pool, whose memory
 * another GPU can neither copy from nor read (the copy fails with "invalid argument", and the library does not report it), and fields are
 * read and copied across GPUs. The library's classes still own and free it, through `GpuPointer`.
 */
template<typename Real>
GpuField<Real> GpuField<Real>::allocate(const XYZ<int>& extents, Handle& hand) {
    hand.ensureDevice();
    Real* cells = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&cells, FieldView<Real>(nullptr, extents).size() * sizeof(Real)));
    GpuField field(GpuPointer<Real>(cells, hand.gpuIndex()), extents);
    field.fill(Real(0), hand);
    return field;
}

template<typename Real>
void GpuField<Real>::requireOwnDevice(const Handle& hand) const {
    if (hand.gpuIndex() != buffer_.gpuIndex())
        throw std::invalid_argument("GpuField: the handle is on another GPU than the field");
}

template<typename Real>
void GpuField<Real>::fill(Real value, Handle& hand) {
    requireOwnDevice(hand);
    array().fill(value, hand);
}

template<typename Real>
void GpuField<Real>::upload(const std::vector<Real>& cells, Handle& hand) {
    requireOwnDevice(hand);
    if (cells.size() != view().size()) throw std::invalid_argument("GpuField: host data size does not match the field");
    array().set(cells.data(), hand);
    hand.synch();
}

template<typename Real>
HostField<Real> GpuField<Real>::download(Handle& hand) const {
    requireOwnDevice(hand);
    HostField<Real> host = HostField<Real>::zeros(extents_);
    array().get(host.cells.data(), 1, hand);
    hand.synch();
    return host;
}

template<typename Real>
void GpuField<Real>::copyFrom(const GpuField& source, Handle& hand) {
    requireOwnDevice(hand);
    if (source.view().size() != view().size()) throw std::invalid_argument("GpuField: copy between fields of different sizes");
    array().set(source.array(), hand);
}

template<typename Real>
Real GpuField<Real>::read(const XYZ<int>& cell, Handle& hand) const {
    requireOwnDevice(hand);
    const size_t offset = (size_t)(&view().at(cell) - buffer_.get());
    return array().get(offset).get(hand);
}

template<typename Real>
void GpuField<Real>::copyCell(const XYZ<int>& cell, Singleton<Real> destination, Handle& hand) const {
    requireOwnDevice(hand);
    const size_t offset = (size_t)(&view().at(cell) - buffer_.get());
    destination.set(array().get(offset), hand);
}

template class GpuField<double>;
template class GpuField<float>;
