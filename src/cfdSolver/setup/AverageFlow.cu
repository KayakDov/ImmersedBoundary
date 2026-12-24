/**
 * @file AverageFlow.cu
 * @ingroup cfd_solver
 * @brief Implementation of AverageFlow.
 */

#include "AverageFlow.h"

#include <algorithm>
#include <cmath>

#include "../output/Files.h"

namespace {

/**
 * @brief A plane of values indexed (i, k) from 0 to the given last indices, zero at first.
 *
 * The last indices, not the counts, are given so that loop bounds read as in the original.
 */
template<typename Real>
class Plane {
public:
    /// @brief Makes a plane of zeros with the indices 0 to `lastI` along i and 0 to `lastK` along k.
    Plane(int lastI, int lastK) : lastI_(lastI), lastK_(lastK), values_((size_t)(lastI + 1) * (size_t)(lastK + 1), Real(0)) {}


    /// @return The value at (i, k), which can be changed.
    Real& operator()(int i, int k) { return values_[(size_t)i * (size_t)(lastK_ + 1) + (size_t)k]; }
    /// @return The value at (i, k).
    Real operator()(int i, int k) const { return values_[(size_t)i * (size_t)(lastK_ + 1) + (size_t)k]; }


    /// @return The last index along i.
    int lastI() const { return lastI_; }
    /// @return The last index along k.
    int lastK() const { return lastK_; }
    /// @return Every value, with k varying fastest.
    const std::vector<Real>& values() const { return values_; }

private:
    int lastI_, lastK_;
    std::vector<Real> values_;
};

/**
 * @brief Averages fields along y, weighted by the cell widths.
 */
template<typename Real>
struct YAverage {
    const std::vector<Real>& cellWidths; ///< Cell widths along y.
    int cells;                           ///< Cells along y; cells 1 to `cells` are averaged.
    Real widthRatio;                     ///< The cavity's extent along y.

    /**
     * @param lastI Last x index of the result.
     * @param lastK Last z index of the result.
     * @param read Returns a field's value at a cell index (x, y, z), walls included.
     * @return The average at every (i, k) from 0 to the last indices.
     */
    template<typename Read>
    Plane<Real> operator()(int lastI, int lastK, Read&& read) const {
        Plane<Real> average(lastI, lastK);
        for (int i = 0; i <= lastI; ++i)
            for (int k = 0; k <= lastK; ++k) average(i, k) = along(i, k, read) / widthRatio;
        return average;
    }

private:
    /// @return The sum along y of the values that `read` gives at (i, k), each weighted by the width of its cell.
    template<typename Read>
    Real along(int i, int k, Read&& read) const {
        Real sum = Real(0);
        for (int j = 1; j <= cells; ++j) sum += read(XYZ<int>(i, j, k)) * cellWidths[j - 1];
        return sum;
    }
};

/// @brief The velocity along x, the velocity along z and the temperature, each averaged along y.
template<typename Real>
struct AveragedFlow {
    Plane<Real> vx, vz, temperature;
};

/// @brief Adds the conduction profile, which depends on x alone, to every (i, k) of a plane; the original's commented `Tr = Tr + Teta`.
template<typename Real>
void addConductionProfile(Plane<Real>& temperature, const std::vector<Real>& profileAlongX) {
    for (int i = 0; i <= temperature.lastI(); ++i)
        for (int k = 0; k <= temperature.lastK(); ++k) temperature(i, k) += profileAlongX[i];
}

/**
 * @return The flow averaged along y. The temperature is the deviation from the conduction profile, unless the configuration
 * asks for the profile to be added.
 */
template<typename Real>
AveragedFlow<Real> averageAlongY(const SimulationConfig& config, const Mesh<Real>& mesh, const HostFlow<Real>& flow) {
    const XYZ<int>& cells = flow.temperature.extents;
    const YAverage<Real> average{mesh.cellWidths().y, cells.y, (Real)config.widthRatio};
    const FieldView<const Real> vx = flow.velocity[0].view(), vz = flow.velocity[2].view(), temperature = flow.temperature.view();
    AveragedFlow<Real> averaged{
        average(cells.x, cells.z + 1, [&](const XYZ<int>& cell) { return BoundaryConditions::readVelocity(vx, cell); }),
        average(cells.x + 1, cells.z, [&](const XYZ<int>& cell) { return BoundaryConditions::readVelocity(vz, cell); }),
        average(cells.x + 1, cells.z + 1,
                [&](const XYZ<int>& cell) { return BoundaryConditions::readScalar(temperature, cell, config.temperatureBoundaries); })};
    if (config.addConductionProfileToYAverage) addConductionProfile(averaged.temperature, mesh.conductionProfile());
    return averaged;
}

/// @brief Integrates the averaged vertical velocity along x into a stream function that is zero on all four edges.
template<typename Real>
Plane<Real> streamFunction(const Plane<Real>& vz, const std::vector<Real>& centreGapsX) {
    Plane<Real> psi(vz.lastI(), vz.lastK() + 1);
    for (int k = 1; k < psi.lastK(); ++k)
        for (int i = 1; i < psi.lastI(); ++i)
            psi(i, k) = psi(i - 1, k) + (vz(i, k) + vz(i - 1, k) + vz(i, k - 1) + vz(i - 1, k - 1)) / Real(4) * centreGapsX[i - 1];
    return psi;
}

/// @brief Nusselt number of the averaged temperature: its one-sided x derivative at the x = 0 wall, integrated over z.
template<typename Real>
Real nusselt2D(const Plane<Real>& temperature, const std::vector<Real>& centreGapsX, const std::vector<Real>& cellWidthsZ, Real aspectRatio) {
    Real sum = Real(0);
    for (int k = 1; k < temperature.lastK(); ++k) sum += (temperature(0, k) - temperature(1, k)) / centreGapsX[0] * cellWidthsZ[k - 1];
    return Real(1) / aspectRatio + sum;
}

/// @brief Kinetic energy of the averaged flow.
template<typename Real>
Real kineticEnergy2D(const Plane<Real>& vx, const Plane<Real>& vz, const std::vector<Real>& cellWidthsX, const std::vector<Real>& cellWidthsZ) {
    Real energy = Real(0);
    for (int i = 1; i <= vx.lastI(); ++i)
        for (int k = 1; k <= vz.lastK(); ++k) {
            const Real sumX = vx(i, k) + vx(i - 1, k), sumZ = vz(i, k) + vz(i, k - 1);
            energy += Real(0.25) * (sumX * sumX + sumZ * sumZ) * cellWidthsX[i - 1] * cellWidthsZ[k - 1];
        }
    return energy;
}

/// @return The largest |value| of the plane.
template<typename Real>
Real largestMagnitude(const Plane<Real>& plane) {
    Real largest = Real(0);
    for (Real value : plane.values()) largest = std::max(largest, std::abs(value));
    return largest;
}

/// @brief Writes a plane as Tecplot points. Port of Point_Write_2D.
template<typename Real>
void writeTecplot2D(const std::string& path, const Plane<Real>& plane, const std::vector<Real>& xPositions,
                    const std::vector<Real>& zPositions, const char* name) {
    const FilePtr out = openFile(path, "w");
    std::fprintf(out.get(), " VARIABLES = \"R\",\"Z\",\"%s\"\n", name);
    std::fprintf(out.get(), "ZONE F=POINT, I=%4d, J=%4d\n", plane.lastI() + 1, plane.lastK() + 1);
    for (int k = 0; k <= plane.lastK(); ++k)
        for (int i = 0; i <= plane.lastI(); ++i)
            std::fprintf(out.get(), "%12.5E %12.5E %12.5E\n", (double)xPositions[i], (double)zPositions[k], (double)plane(i, k));
}

} // namespace

template<typename Real>
void AverageFlow::run(const SimulationConfig& config, const Mesh<Real>& mesh, Real gravitationalScale, const HostFlow<Real>& flow,
                      const RunLog& log) {
    const AveragedFlow<Real> averaged = averageAlongY(config, mesh, flow);
    const Plane<Real> psi = streamFunction(averaged.vz, mesh.centreGaps().x);
    log.report("      2D Nusselt number  = %.15g\n",
               (double)nusselt2D(averaged.temperature, mesh.centreGaps().x, mesh.cellWidths().z, (Real)config.aspectRatio));
    log.report("      2D kinetic energy  = %.15g\n",
               (double)kineticEnergy2D(averaged.vx, averaged.vz, mesh.cellWidths().x, mesh.cellWidths().z));
    std::printf(" MaxPsi_average= %.15g\n", (double)(largestMagnitude(psi) / gravitationalScale));
    writeTecplot2D(log.path("Psi_Yaverage.dat"), psi, mesh.centres().x, mesh.centres().z, "Psi");
    writeTecplot2D(log.path("Tmpr_Yaverage.dat"), averaged.temperature, mesh.centres().x, mesh.centres().z, "Tmpr");
}

uint64_t AverageFlow::fileBytes(const XYZ<int>& intervals) {
    const uint64_t points = (uint64_t)(intervals.x + 3) * (uint64_t)(intervals.z + 3);
    const auto textLength = [](auto... arguments) { return (uint64_t)std::snprintf(nullptr, 0, arguments...); };
    const uint64_t zone = textLength("ZONE F=POINT, I=%4d, J=%4d\n", intervals.x + 3, intervals.z + 3);
    const uint64_t onePoint = textLength("%12.5E %12.5E %12.5E\n", 1.0, 1.0, 1.0);
    const auto file = [&](const char* name) { return textLength(" VARIABLES = \"R\",\"Z\",\"%s\"\n", name) + zone + onePoint * points; };
    return file("Psi") + file("Tmpr");
}

template void AverageFlow::run<double>(const SimulationConfig&, const Mesh<double>&, double, const HostFlow<double>&, const RunLog&);
template void AverageFlow::run<float>(const SimulationConfig&, const Mesh<float>&, float, const HostFlow<float>&, const RunLog&);
