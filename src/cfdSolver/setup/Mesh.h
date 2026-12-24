/**
 * @file Mesh.h
 * @ingroup cfd_solver
 * @brief The stretched staggered mesh. Port of MeshStretch.f90.
 */

#ifndef CFDSOLVER_MESH_H
#define CFDSOLVER_MESH_H

#include <cmath>
#include <utility>
#include <vector>

#include "../config/SimulationConfig.h"
#include "math/XYZ.cuh"

/**
 * @ingroup cfd_solver
 * @brief Positions and spacings along one axis of n intervals.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct AxisSpacing {
    std::vector<Real> hFull;    ///< Cell widths, index 0..n; the original's Hx12.
    std::vector<Real> hHalf;    ///< Distances between neighbouring cell centres, index 0..n+1; the original's Hpx.
    std::vector<Real> node;     ///< Cell-corner positions, index 0..n+1; the original's X.
    std::vector<Real> nodeHalf; ///< Cell-centre positions with both walls, index 0..n+2; the original's X12.
};

/**
 * @ingroup cfd_solver
 * @brief How the grid lines of one axis are placed: uniformly spaced, then optionally bent by a sine law, then optionally
 * clustered towards both walls by a tanh law. The original's MeshStretch.f90 applies the tanh law and leaves the sine law commented out.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct AxisLaw {
    Real stretchFactor;       ///< Strength of the tanh clustering; delta_x, delta_y or delta_z.
    bool clusterTowardsWalls; ///< Whether the tanh law is applied.
    bool sineDistortion;      ///< Whether the sine law is applied before the tanh law.
    Real sineAmplitude;       ///< Amplitude a, b or c of the sine law, `X = X - a Sin(2 Pi X)`.
    int sineWaves;            ///< Whole waves of the sine law along the axis; 1 is the original's `Sin(2 Pi X)`, and the wavelength is the axis length over this.

    /// @param stretchFactor Strength of the tanh clustering.
    /// @param clusterTowardsWalls Whether the tanh law is applied.
    /// @param sineDistortion Whether the sine law is applied.
    /// @param sineAmplitude Amplitude of the sine law.
    /// @param sineWaves Whole waves of the sine law along the axis.
    AxisLaw(Real stretchFactor, bool clusterTowardsWalls, bool sineDistortion, Real sineAmplitude, int sineWaves)
        : stretchFactor(stretchFactor), clusterTowardsWalls(clusterTowardsWalls), sineDistortion(sineDistortion), sineAmplitude(sineAmplitude),
          sineWaves(sineWaves) {}
};

/// @return The n + 2 positions from 0 to 1 that are the same distance apart, each the sum of the steps before it.
template<typename Real>
std::vector<Real> uniformNodes(int n) {
    std::vector<Real> node((size_t)n + 2, Real(0));
    const Real uniformStep = Real(1) / Real(n + 1);
    for (size_t i = 1; i < node.size(); ++i) node[i] = node[i - 1] + uniformStep;
    return node;
}

/// @brief Bends the positions as the sine distortion of `law` says.
template<typename Real>
void bendBySine(std::vector<Real>& node, const AxisLaw<Real>& law) {
    const Real pi = Real(4) * std::atan(Real(1));
    for (Real& position : node) position = position - law.sineAmplitude * std::sin(Real(2) * pi * Real(law.sineWaves) * position);
}

/// @brief Crowds the positions towards both walls as the tanh law of `law` says, and stretches them to an axis of length `scale`.
template<typename Real>
void crowdTowardsBothWalls(std::vector<Real>& node, Real scale, const AxisLaw<Real>& law) {
    const Real tanhHalfStretch = std::tanh(Real(0.5) * law.stretchFactor);
    for (Real& position : node)
        position = scale * (Real(0.5) + Real(0.5) * std::tanh(law.stretchFactor * (position - Real(0.5))) / tanhHalfStretch);
}

/// @return Cell-corner positions of an axis of length `scale`: uniform, then bent and clustered as `law` says.
template<typename Real>
std::vector<Real> stretchedNodes(int n, Real scale, const AxisLaw<Real>& law) {
    std::vector<Real> node = uniformNodes<Real>(n);
    if (law.sineDistortion) bendBySine(node, law);
    if (law.clusterTowardsWalls) crowdTowardsBothWalls(node, scale, law);
    else for (Real& position : node) position = scale * position;
    return node;
}

/// @return Cell-centre positions: the midpoints of neighbouring nodes, between the walls at 0 and `scale`.
template<typename Real>
std::vector<Real> cellCentres(const std::vector<Real>& node, Real scale) {
    std::vector<Real> centre(node.size() + 1, Real(0));
    centre.back() = scale;
    for (size_t i = 1; i < node.size(); ++i) centre[i] = Real(0.5) * (node[i] + node[i - 1]);
    return centre;
}

/// @return The gaps between neighbouring positions.
template<typename Real>
std::vector<Real> gapsBetween(const std::vector<Real>& position) {
    std::vector<Real> gap(position.size() - 1);
    for (size_t i = 0; i < gap.size(); ++i) gap[i] = position[i + 1] - position[i];
    return gap;
}

/// @return The conduction temperature profile, 1 - x / AspRa at each cell centre along x; the original's Teta.
template<typename Real>
std::vector<Real> conductionProfileAlong(const std::vector<Real>& centres, Real aspectRatio) {
    std::vector<Real> profile = centres;
    for (Real& value : profile) value = Real(1) - value / aspectRatio;
    return profile;
}

/**
 * @ingroup cfd_solver
 * @brief Builds one axis of the mesh from the positions of its grid lines.
 * @param node Cell-corner positions, 0 to `scale`, the original's X.
 * @param scale Length of the axis.
 * @return The axis's positions and spacings.
 */
template<typename Real>
AxisSpacing<Real> spacingOfNodes(std::vector<Real> node, Real scale) {
    AxisSpacing<Real> axis;
    axis.node = std::move(node);
    axis.nodeHalf = cellCentres(axis.node, scale);
    axis.hFull = gapsBetween(axis.node);
    axis.hHalf = gapsBetween(axis.nodeHalf);
    return axis;
}

/**
 * @ingroup cfd_solver
 * @brief Builds one axis of the mesh.
 * @param n Intervals along the axis (Nx, Ny or Nz).
 * @param scale Length of the axis.
 * @param law How the grid lines are placed.
 * @return The axis's positions and spacings.
 */
template<typename Real>
AxisSpacing<Real> computeAxisSpacing(int n, Real scale, const AxisLaw<Real>& law) {
    return spacingOfNodes(stretchedNodes(n, scale, law), scale);
}

/**
 * @ingroup cfd_solver
 * @brief Builds one axis of the mesh with the original's tanh law alone.
 * @param n Intervals along the axis (Nx, Ny or Nz).
 * @param scale Length of the axis.
 * @param stretchFactor Strength of the clustering towards the walls.
 * @return The axis's positions and spacings.
 */
template<typename Real>
AxisSpacing<Real> computeAxisSpacing(int n, Real scale, Real stretchFactor) {
    return computeAxisSpacing(n, scale, AxisLaw<Real>(stretchFactor, true, false, Real(0), 1));
}

/**
 * @ingroup cfd_solver
 * @brief The mesh of a run, on the host: positions and spacings along each axis (x, y, z), and the conduction profile along x.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class Mesh {
public:
    /**
     * @brief Builds the mesh: from the laws of MeshStretch.f90 and the mesh settings, or, if the configuration names a file of grid
     * lines, from the positions in it.
     * @param config Grid size, cavity ratios and mesh settings.
     * @return The mesh.
     * @throws std::runtime_error if the grid line file is missing or does not fit the grid.
     */
    static Mesh generate(const SimulationConfig& config);

    /// @return Per axis, the cell widths; the original's Hx12, Hy12, Hz12.
    const XYZ<std::vector<Real>>& cellWidths() const { return cellWidths_; }

    /// @return Per axis, the distances between neighbouring cell centres; the original's Hpx, Hpy, Hpz.
    const XYZ<std::vector<Real>>& centreGaps() const { return centreGaps_; }

    /// @return Per axis, the cell-centre positions with both walls; the original's X12, Y12, Z12.
    const XYZ<std::vector<Real>>& centres() const { return centres_; }

    /// @return Per axis, the cell-corner positions; the original's X, Y, Z.
    const XYZ<std::vector<Real>>& nodes() const { return nodes_; }

    /// @return The conduction temperature profile by x index, 0 to Nx + 2; the original's Teta.
    const std::vector<Real>& conductionProfile() const { return conductionProfile_; }

private:
    /// @brief Builds the positions, widths and conduction profile from the spacing of each axis and the cavity's aspect ratio.
    Mesh(const XYZ<AxisSpacing<Real>>& axis, Real aspectRatio);

    XYZ<std::vector<Real>> cellWidths_, centreGaps_, centres_, nodes_;
    std::vector<Real> conductionProfile_;
};

#endif //CFDSOLVER_MESH_H
