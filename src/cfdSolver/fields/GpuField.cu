/**
 * @file GpuField.cu
 * @ingroup cfd_solver
 * @brief Implementation of GpuField.
 */

#include "GpuField.h"

#include <stdexcept>

#include "deviceArrays/headers/Singleton.h"

template<typename Real>
GpuField<Real> GpuField<Real>::allocate(const XYZ<int>& extents, Handle& hand) {
    GpuField field(Mat<Real>::create(cellCount(extents), 1, hand).col(0).tensor(extents.x, extents.y), hand.gpuIndex());
    field.fill(Real(0), hand);
    return field;
}

template<typename Real>
void GpuField<Real>::requireOwnDevice(const Handle& hand) const {
    if (hand.gpuIndex() != gpuIndex())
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
    HostField<Real> host = HostField<Real>::zeros(extents());
    array().get(host.cells.data(), 1, hand);
    hand.synch();
    return host;
}

template<typename Real>
void GpuField<Real>::requireCells(size_t count) const {
    if (count != view().size()) throw std::invalid_argument("GpuField: copy between arrays of different sizes");
}

template<typename Real>
void GpuField<Real>::copyFrom(const GpuField& source, Handle& hand) {
    copyFrom(source.array(), hand);
}

template<typename Real>
void GpuField<Real>::copyFrom(const Vec<Real>& source, Handle& hand) {
    requireOwnDevice(hand);
    requireCells(source.size());
    array().set(source, hand);
}

template<typename Real>
void GpuField<Real>::copyTo(Vec<Real> destination, Handle& hand) const {
    requireOwnDevice(hand);
    requireCells(destination.size());
    array().get(destination, hand);
}

template<typename Real>
Real GpuField<Real>::read(const XYZ<int>& cell, Handle& hand) const {
    requireOwnDevice(hand);
    return array().get(view().offsetOf(cell)).get(hand);
}

template<typename Real>
void GpuField<Real>::copyCell(const XYZ<int>& cell, Singleton<Real> destination, Handle& hand) const {
    requireOwnDevice(hand);
    destination.set(array().get(view().offsetOf(cell)), hand);
}

template class GpuField<double>;
template class GpuField<float>;
