/**
 * @file Mesh.cu
 * @ingroup cfd_solver
 * @brief Implementation of Mesh.
 */

#include "Mesh.h"

template<typename Real>
Mesh<Real>::Mesh(const XYZ<AxisSpacing<Real>>& axis, Real aspectRatio)
    : cellWidths_(axis.x.hFull, axis.y.hFull, axis.z.hFull),
      centreGaps_(axis.x.hHalf, axis.y.hHalf, axis.z.hHalf),
      centres_(axis.x.nodeHalf, axis.y.nodeHalf, axis.z.nodeHalf),
      nodes_(axis.x.node, axis.y.node, axis.z.node),
      conductionProfile_(conductionProfileAlong(axis.x.nodeHalf, aspectRatio)) {}

template<typename Real>
Mesh<Real> Mesh<Real>::generate(const SimulationConfig& config) {
    const auto lawAlong = [&config](size_t axis) {
        return AxisLaw<Real>((Real)config.stretchingAlong(axis), config.meshTanhClusteringEnabled, config.meshSineDistortionEnabled,
                             (Real)config.meshSineAmplitude[axis]);
    };
    return Mesh<Real>(XYZ<AxisSpacing<Real>>(computeAxisSpacing<Real>(config.gridIntervals.x, (Real)config.aspectRatio, lawAlong(0)),
                                             computeAxisSpacing<Real>(config.gridIntervals.y, (Real)config.widthRatio, lawAlong(1)),
                                             computeAxisSpacing<Real>(config.gridIntervals.z, Real(1), lawAlong(2))),
                      (Real)config.aspectRatio);
}

template class Mesh<double>;
template class Mesh<float>;
