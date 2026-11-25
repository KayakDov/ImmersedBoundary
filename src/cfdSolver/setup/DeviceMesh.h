/**
 * @file DeviceMesh.h
 * @ingroup cfd_solver
 * @brief What kernels read besides the fields: the mesh spacing and the conduction profile.
 */

#ifndef CFDSOLVER_DEVICEMESH_H
#define CFDSOLVER_DEVICEMESH_H

#include <map>
#include <vector>

#include "../physics/Operators.cuh"
#include "Mesh.h"
#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/handle.h"

/**
 * @ingroup cfd_solver
 * @brief Device copies of the mesh spacing and the conduction profile, on one GPU.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class DeviceMesh {
public:
    /**
     * @brief Uploads the arrays and waits for the upload.
     * @param mesh The mesh, with its conduction profile.
     * @param hand Selects the GPU and carries the upload.
     */
    DeviceMesh(const Mesh<Real>& mesh, Handle& hand);

    /// @return The spacing arrays, for kernel launches.
    Spacing<Real> spacing() const;

    /// @return The conduction profile by x index, for kernel launches.
    const Real* conductionProfile() const { return conductionProfile_.data(); }

private:
    XYZ<SimpleArray<Real>> cellWidths_, centreGaps_;
    SimpleArray<Real> conductionProfile_;
};

/**
 * @ingroup cfd_solver
 * @brief A DeviceMesh on every GPU that holds a field, so each kernel reads the spacing from its own GPU's memory.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class DeviceMeshes {
public:
    /**
     * @brief Uploads the mesh to each GPU that holds a field, and waits for the uploads.
     * @param mesh The mesh, with its conduction profile.
     * @param config Names the GPUs.
     */
    DeviceMeshes(const Mesh<Real>& mesh, const SimulationConfig& config);

    /**
     * @param hand A handle on a GPU that holds a field.
     * @return The mesh on that GPU.
     * @throws std::out_of_range if no field is on `hand`'s GPU.
     */
    const DeviceMesh<Real>& on(const Handle& hand) const { return meshes_.at(hand.device()); }

private:
    std::map<int, DeviceMesh<Real>> meshes_;
};

#endif //CFDSOLVER_DEVICEMESH_H
