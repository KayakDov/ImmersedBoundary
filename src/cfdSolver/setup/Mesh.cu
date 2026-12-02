/**
 * @file Mesh.cu
 * @ingroup cfd_solver
 * @brief Implementation of Mesh.
 */

#include "Mesh.h"

#include "GridLineFile.h"

template<typename Real>
Mesh<Real>::Mesh(const XYZ<AxisSpacing<Real>>& axis, Real aspectRatio)
    : cellWidths_(axis.x.hFull, axis.y.hFull, axis.z.hFull),
      centreGaps_(axis.x.hHalf, axis.y.hHalf, axis.z.hHalf),
      centres_(axis.x.nodeHalf, axis.y.nodeHalf, axis.z.nodeHalf),
      nodes_(axis.x.node, axis.y.node, axis.z.node),
      conductionProfile_(conductionProfileAlong(axis.x.nodeHalf, aspectRatio)) {}

namespace {

/// @return The numbers of `values`, rounded to the number type of the run.
template<typename Real>
std::vector<Real> roundedTo(const std::vector<double>& values) { return std::vector<Real>(values.begin(), values.end()); }

/// @return The positions and spacings of an axis, rounded to the number type of the run.
template<typename Real>
AxisSpacing<Real> roundedTo(const AxisSpacing<double>& axis) {
    AxisSpacing<Real> rounded;
    rounded.hFull = roundedTo<Real>(axis.hFull);
    rounded.hHalf = roundedTo<Real>(axis.hHalf);
    rounded.node = roundedTo<Real>(axis.node);
    rounded.nodeHalf = roundedTo<Real>(axis.nodeHalf);
    return rounded;
}

/**
 * @return The positions and spacings of the three axes in double precision: from the grid lines of the file if the configuration names
 * one, otherwise from the laws of the mesh settings.
 * @throws std::runtime_error if the grid line file is missing or does not fit the grid.
 */
XYZ<AxisSpacing<double>> exactSpacing(const SimulationConfig& config) {
    const XYZ<double> lengths(config.aspectRatio, config.widthRatio, 1.0);
    if (config.meshGridLinesFile) {
        const XYZ<std::vector<double>> lines = grid_line_file::read(*config.meshGridLinesFile, config.gridIntervals, lengths);
        return XYZ<AxisSpacing<double>>(spacingOfNodes<double>(lines.x, lengths.x), spacingOfNodes<double>(lines.y, lengths.y),
                                        spacingOfNodes<double>(lines.z, lengths.z));
    }
    const auto lawAlong = [&config](size_t axis) {
        return AxisLaw<double>(config.stretchingAlong(axis), config.meshTanhClusteringEnabled, config.meshSineDistortionEnabled,
                               config.meshSineAmplitude[axis], config.meshSineWaves[axis]);
    };
    return XYZ<AxisSpacing<double>>(computeAxisSpacing<double>(config.gridIntervals.x, lengths.x, lawAlong(0)),
                                    computeAxisSpacing<double>(config.gridIntervals.y, lengths.y, lawAlong(1)),
                                    computeAxisSpacing<double>(config.gridIntervals.z, lengths.z, lawAlong(2)));
}

}

template<typename Real>
Mesh<Real> Mesh<Real>::generate(const SimulationConfig& config) {
    const XYZ<AxisSpacing<double>> exact = exactSpacing(config);
    return Mesh<Real>(XYZ<AxisSpacing<Real>>(roundedTo<Real>(exact.x), roundedTo<Real>(exact.y), roundedTo<Real>(exact.z)), (Real)config.aspectRatio);
}

template class Mesh<double>;
template class Mesh<float>;
