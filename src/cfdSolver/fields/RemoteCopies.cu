/**
 * @file RemoteCopies.cu
 * @ingroup cfd_solver
 * @brief Implementation of RemoteCopies.
 */

#include "RemoteCopies.h"

template<typename Real>
FieldView<Real> RemoteCopies<Real>::readableOn(Handle& reader, const GpuField<Real>& source) {
    if (!copying_ || source.gpuIndex() == reader.gpuIndex()) return source.view();
    return copyOnto(reader.gpuIndex(), source);
}

/// @return A view of the copy of `source` on `reader`, which is made now unless one is already there.
template<typename Real>
FieldView<Real> RemoteCopies<Real>::copyOnto(GpuIndex reader, const GpuField<Real>& source) {
    Slot* held = copyAlreadyOn(reader, source);
    if (!held) {
        held = &freeSlotOn(reader, source.extents());
        fill(*held, reader, source);
    }
    return held->cells.view();
}

/// @return The slot of `reader` that holds a copy of `source`, or null if there is none.
template<typename Real>
typename RemoteCopies<Real>::Slot* RemoteCopies<Real>::copyAlreadyOn(GpuIndex reader, const GpuField<Real>& source) {
    for (Slot& slot : slots_[reader.index()])
        if (slot.copyOf && slot.copyOf->sharesMemoryWith(source)) return &slot;
    return nullptr;
}

/// @return Whether two fields have the same cell counts along every axis.
template<typename Real>
static bool sameExtents(const GpuField<Real>& field, const XYZ<int>& extents) {
    return field.extents().x == extents.x && field.extents().y == extents.y && field.extents().z == extents.z;
}

/// @return A slot of `reader` that is not in use and has exactly these extents; one is allocated if there is none.
template<typename Real>
typename RemoteCopies<Real>::Slot& RemoteCopies<Real>::freeSlotOn(GpuIndex reader, const XYZ<int>& extents) {
    std::vector<Slot>& slots = slots_[reader.index()];
    for (Slot& slot : slots)
        if (!slot.copyOf && sameExtents(slot.cells, extents)) return slot;
    slots.push_back(Slot{GpuField<Real>::allocate(extents, transferTo(reader)), std::nullopt});
    return slots.back();
}

/// @return The stream that carries the copies to `reader`, made when the first copy goes there.
template<typename Real>
Handle& RemoteCopies<Real>::transferTo(GpuIndex reader) {
    std::unique_ptr<Handle>& transfer = transfers_[reader.index()];
    if (!transfer) transfer = std::make_unique<Handle>(reader);
    return *transfer;
}

/// @brief Copies `source` into `slot` on `reader`, with the library's device-to-device copy, and waits for the copy.
template<typename Real>
void RemoteCopies<Real>::fill(Slot& slot, GpuIndex reader, const GpuField<Real>& source) {
    Handle& transfer = transferTo(reader);
    slot.cells.copyFrom(source, transfer);
    transfer.synch();
    slot.copyOf = source;
}

template<typename Real>
void RemoteCopies<Real>::release() {
    for (auto& entry : slots_)
        for (Slot& slot : entry.second) slot.copyOf.reset();
}

template class RemoteCopies<double>;
template class RemoteCopies<float>;
