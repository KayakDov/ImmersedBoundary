/**
 * @file RemoteCopies.cu
 * @ingroup cfd_solver
 * @brief Implementation of RemoteCopies.
 */

#include "RemoteCopies.h"

#include <algorithm>

/// @return The GPU whose memory holds `source`.
template<typename Real>
GpuIndex RemoteCopies<Real>::gpuHolding(const FieldView<Real>& source) const {
    cudaPointerAttributes attributes;
    CHECK_CUDA_ERROR(cudaPointerGetAttributes(&attributes, source.data()));
    return GpuIndex(attributes.device);
}

template<typename Real>
FieldView<Real> RemoteCopies<Real>::readableOn(Handle& reader, const FieldView<Real>& source) {
    if (!copying_ || gpuHolding(source) == reader.gpuIndex()) return source;
    return copyOnto(reader.gpuIndex(), source);
}

/// @return A view of the copy of `source` on `reader`, which is made now unless one is already there.
template<typename Real>
FieldView<Real> RemoteCopies<Real>::copyOnto(GpuIndex reader, const FieldView<Real>& source) {
    Slot* held = copyAlreadyOn(reader, source);
    if (!held) {
        held = &freeSlotOn(reader, source.extents());
        fill(*held, reader, source);
    }
    return FieldView<Real>(held->cells.view().data(), source.extents());
}

/// @return The slot of `reader` that holds a copy of `source`, or null if there is none.
template<typename Real>
typename RemoteCopies<Real>::Slot* RemoteCopies<Real>::copyAlreadyOn(GpuIndex reader, const FieldView<Real>& source) {
    for (Slot& slot : slots_[reader.index()])
        if (slot.copyOf == source.data()) return &slot;
    return nullptr;
}

/// @return A slot of `reader` that is not in use and has room for a field of these extents; one is allocated if none has.
template<typename Real>
typename RemoteCopies<Real>::Slot& RemoteCopies<Real>::freeSlotOn(GpuIndex reader, const XYZ<int>& extents) {
    std::vector<Slot>& slots = slots_[reader.index()];
    const size_t needed = FieldView<Real>(nullptr, extents).size();
    for (Slot& slot : slots)
        if (!slot.copyOf && slot.cells.view().size() >= needed) return slot;
    const XYZ<int> room((int)std::max(needed, slotCells_), 1, 1);
    slots.push_back(Slot{GpuField<Real>::allocate(room, transferTo(reader)), nullptr});
    return slots.back();
}

/// @return The stream that carries the copies to `reader`, made when the first copy goes there.
template<typename Real>
Handle& RemoteCopies<Real>::transferTo(GpuIndex reader) {
    std::unique_ptr<Handle>& transfer = transfers_[reader.index()];
    if (!transfer) transfer = std::make_unique<Handle>(reader);
    return *transfer;
}

/// @brief Copies `source` into `slot` on `reader` and waits for the copy.
template<typename Real>
void RemoteCopies<Real>::fill(Slot& slot, GpuIndex reader, const FieldView<Real>& source) {
    Handle& transfer = transferTo(reader);
    CHECK_CUDA_ERROR(cudaMemcpyPeerAsync(slot.cells.view().data(), (int)reader.index(), source.data(), (int)gpuHolding(source).index(),
                                         source.size() * sizeof(Real), transfer));
    transfer.synch();
    slot.copyOf = source.data();
}

template<typename Real>
void RemoteCopies<Real>::release() {
    for (auto& entry : slots_)
        for (Slot& slot : entry.second) slot.copyOf = nullptr;
}

template class RemoteCopies<double>;
template class RemoteCopies<float>;
