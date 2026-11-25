/**
 * @file DeviceMesh.cu
 * @ingroup cfd_solver
 * @brief Implementation of DeviceMesh.
 */

#include "DeviceMesh.h"

namespace {

/// @brief Uploads one array per axis (x, y, z) on `hand`'s stream.
template<typename Real>
XYZ<SimpleArray<Real>> uploadPerAxis(const XYZ<std::vector<Real>>& host, Handle& hand) {
    return XYZ<SimpleArray<Real>>(SimpleArray<Real>::create(host.x, hand), SimpleArray<Real>::create(host.y, hand),
                                  SimpleArray<Real>::create(host.z, hand));
}

/// @return The device pointers of one array per axis (x, y, z).
template<typename Real>
XYZ<const Real*> pointersOf(const XYZ<SimpleArray<Real>>& arrays) {
    return XYZ<const Real*>(arrays.x.data(), arrays.y.data(), arrays.z.data());
}

} // namespace

template<typename Real>
DeviceMesh<Real>::DeviceMesh(const Mesh<Real>& mesh, Handle& hand)
    : cellWidths_(uploadPerAxis(mesh.cellWidths(), hand)),
      centreGaps_(uploadPerAxis(mesh.centreGaps(), hand)),
      conductionProfile_(SimpleArray<Real>::create(mesh.conductionProfile(), hand)) {
    hand.synch();
}

template<typename Real>
Spacing<Real> DeviceMesh<Real>::spacing() const {
    return Spacing<Real>{pointersOf(cellWidths_), pointersOf(centreGaps_)};
}

template<typename Real>
DeviceMeshes<Real>::DeviceMeshes(const Mesh<Real>& mesh, const SimulationConfig& config) {
    for (int device : config.fieldDevices()) {
        Handle hand{GpuIndex(device)};
        meshes_.try_emplace(device, mesh, hand);
    }
}

template class DeviceMesh<double>;
template class DeviceMesh<float>;
template class DeviceMeshes<double>;
template class DeviceMeshes<float>;
