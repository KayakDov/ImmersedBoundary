/**
 * @file FieldFiles.cu
 * @ingroup cfd_solver
 * @brief Implementation of FieldFiles.
 */

#include "FieldFiles.h"

#include <filesystem>
#include <stdexcept>

#include "FieldSampling.h"

namespace {

/// @brief Tecplot names of the velocity components (x, y, z).
const XYZ<const char*> velocityLabels("Vx", "Vy", "Vz");

/// @brief Snapshot files of the velocity components (x, y, z).
const XYZ<const char*> velocitySnapshots("Vx.dat", "Vy.dat", "Vz.dat");

} // namespace

template<typename Real>
FieldFiles<Real>::FieldFiles(const RunLog& log, const SimulationConfig& config, const Mesh<Real>& mesh)
    : log_(log), grid_(config), temperatureBoundaries_(config.temperatureBoundaries),
      potentialBoundaries_(config.potentialBoundaries), mesh_(mesh) {}

template<typename Real>
GridAxes<Real> FieldFiles<Real>::axesOf(const HostField<Real>& field) const {
    return axesWithWalls(mesh_, grid_.staggered(field.extents));
}

template<typename Real>
std::vector<Real> FieldFiles<Real>::temperatureWithWalls(const HostField<Real>& deviation) const {
    std::vector<Real> samples = scalarWithWalls(deviation.view(), temperatureBoundaries_);
    addProfileAlongX(samples, mesh_.conductionProfile());
    return samples;
}

template<typename Real>
std::vector<std::vector<Real>> FieldFiles<Real>::modesWithWalls(const std::vector<HostField<Real>>& modes) const {
    std::vector<std::vector<Real>> samples;
    for (const HostField<Real>& mode : modes) samples.push_back(scalarWithWalls(mode.view(), temperatureBoundaries_));
    return samples;
}

template<typename Real>
void FieldFiles<Real>::writeVelocity(const char* fileName, size_t axis, const HostField<Real>& component) const {
    Tecplot::writeScalar(log_.path(fileName), axesOf(component), velocityWithWalls(component.view()), velocityLabels[axis]);
}

template<typename Real>
void FieldFiles<Real>::writeTemperature(const char* fileName, const HostField<Real>& deviation) const {
    Tecplot::writeScalar(log_.path(fileName), axesOf(deviation), temperatureWithWalls(deviation), "Tmpr");
}

template<typename Real>
void FieldFiles<Real>::writePotential(const char* fileName, const HostField<Real>& potential) const {
    Tecplot::writeScalar(log_.path(fileName), axesOf(potential), scalarWithWalls(potential.view(), potentialBoundaries_), "Potential");
}

template<typename Real>
void FieldFiles<Real>::writePressure(const char* fileName, const HostField<Real>& pressure) const {
    Tecplot::writeScalar(log_.path(fileName), cellCentreAxes(mesh_), pressure.cells, "Prs");
}

template<typename Real>
void FieldFiles<Real>::writeSixFiles(const FlowFields<Real>& fields, const std::string& prefix) const {
    writeTemperature((prefix + "Tmpr.dat").c_str(), fields.temperature.downloadCurrent());
    for (size_t axis = 0; axis < 3; ++axis)
        writeVelocity((prefix + velocitySnapshots[axis]).c_str(), axis, fields.velocity[axis].downloadCurrent());
    writePotential((prefix + "Potential.dat").c_str(), fields.potential.download());
    writePressure((prefix + "Pres.dat").c_str(), fields.pressure.download(fields.pressureCorrection.handle()));
}

template<typename Real>
void FieldFiles<Real>::writeSnapshots(const FlowFields<Real>& fields) const {
    writeSixFiles(fields, "");
}

template<typename Real>
void FieldFiles<Real>::writeSnapshotsInto(const FlowFields<Real>& fields, const std::string& folder) const {
    std::error_code error;
    std::filesystem::create_directories(log_.path(folder.c_str()), error);
    if (error) throw std::runtime_error("cfdSolver: could not create the snapshot folder " + log_.path(folder.c_str()) + ": " + error.message());
    writeSixFiles(fields, folder + "/");
}

template<typename Real>
void FieldFiles<Real>::writeAmplitudes(const HostField<Real>& mean, const std::vector<HostField<Real>>& cosines,
                                       const std::vector<HostField<Real>>& sines) const {
    Tecplot::writeAmplitudes(log_.path("Amplitudes.dat"), axesOf(mean), temperatureWithWalls(mean), modesWithWalls(cosines),
                             modesWithWalls(sines));
}

template<typename Real>
void FieldFiles<Real>::writeFiveRecords(const char* fileName, const XYZ<HostField<Real>>& velocity,
                                        const HostField<Real>& temperature, const HostField<Real>& pressure,
                                        bool conductionProfileAdded) const {
    const FilePtr out = openFile(log_.path(fileName), "wb");
    for (size_t axis = 0; axis < 3; ++axis) Tecplot::writeFortranRecord(out.get(), velocityWithWalls(velocity[axis].view()));
    std::vector<Real> temperatureSamples = scalarWithWalls(temperature.view(), temperatureBoundaries_);
    if (conductionProfileAdded) addProfileAlongX(temperatureSamples, mesh_.conductionProfile());
    Tecplot::writeFortranRecord(out.get(), temperatureSamples);
    Tecplot::writeFortranRecord(out.get(), pressure.cells);
}

template<typename Real>
void FieldFiles<Real>::writeBinaryAverages(const XYZ<HostField<Real>>& velocity, const HostField<Real>& temperature,
                                           const HostField<Real>& pressure) const {
    writeFiveRecords("Average_velocity.ddd", velocity, temperature, pressure, false);
}

template<typename Real>
void FieldFiles<Real>::writeSteadyState(const HostFlow<Real>& flow, const HostField<Real>& pressure, bool conductionProfileAdded) const {
    writeFiveRecords("SteadyState.ddd", flow.velocity, flow.temperature, pressure, conductionProfileAdded);
}

template class FieldFiles<double>;
template class FieldFiles<float>;
