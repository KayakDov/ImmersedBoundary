/**
 * @file Tecplot.cu
 * @ingroup cfd_solver
 * @brief Implementation of Tecplot.
 */

#include "Tecplot.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "../fields/BoundaryConditions.cuh"
#include "Files.h"

namespace {

/// @brief Writes the zone line that precedes a block of points.
template<typename Real>
void writeZone(std::FILE* out, const GridAxes<Real>& axes) {
    std::fprintf(out, "ZONE F=POINT, I=%4d, J=%4d, K=%4d\n", (int)axes.x.size(), (int)axes.y.size(), (int)axes.z.size());
}

/// @brief Calls visit(i, j, k) for every point of the block, x fastest.
template<typename Real, typename Visit>
void forEachPoint(const GridAxes<Real>& axes, Visit&& visit) {
    for (size_t k = 0; k < axes.z.size(); ++k)
        for (size_t j = 0; j < axes.y.size(); ++j)
            for (size_t i = 0; i < axes.x.size(); ++i) visit(i, j, k);
}

/// @brief Writes values in the original's 12.5E format, breaking the line after every `perLine` and after the last.
template<typename Real>
void writeWrapped(std::FILE* out, const std::vector<Real>& values, size_t perLine) {
    for (size_t i = 0; i < values.size(); ++i)
        std::fprintf(out, (i + 1) % perLine == 0 || i + 1 == values.size() ? "%12.5E \n" : "%12.5E ", (double)values[i]);
}

/**
 * @brief Throws if some of what was written to `out` did not reach the file.
 *
 * A write to a full disk reports nothing when it is made, because the text waits in a buffer: the failure shows when the buffer is
 * emptied. Without this check a file cut off short would pass for a whole one.
 * @param out The file, still open.
 * @param path Its name, for the message.
 * @throws std::runtime_error if the buffer cannot be emptied or an earlier write failed.
 */
void checkWritten(std::FILE* out, const std::string& path) {
    if (std::fflush(out) != 0 || std::ferror(out))
        throw std::runtime_error("cfdSolver: could not write all of " + path + "; the disk may be full");
}

/// @return The variable names line of an amplitudes file: every sine, the average, every cosine.
std::string amplitudeNames(int frequencies) {
    std::string names = " VARIABLES = \"X\",\"Y\",\"Z\"";
    for (int mode = frequencies; mode >= 1; --mode) names += ",\"Omega" + std::to_string(mode) + "_sin\"";
    names += ",\"Average   \"";
    for (int mode = 1; mode <= frequencies; ++mode) names += ",\"Omega" + std::to_string(mode) + "_cos\"";
    return names + "\n";
}

/// @return The number of characters that printf would write for `format` and the arguments.
template<typename... Arguments>
uint64_t textLength(const char* format, Arguments... arguments) {
    return (uint64_t)std::snprintf(nullptr, 0, format, arguments...);
}

/// @brief The amplitudes of the Fourier modes at every point of the grid, and the mean.
template<typename Real>
struct AmplitudeColumns {
    const std::vector<Real>& mean;                    ///< The time average at each point.
    const std::vector<std::vector<Real>>& cosines;    ///< The cosine amplitude of each mode, from the first to the highest.
    const std::vector<std::vector<Real>>& sines;      ///< The sine amplitude of each mode, from the first to the highest.

    /// @brief Appends to `record` the amplitudes at `point`: the sines from the highest mode to the first, the mean, then the cosines from the first mode to the highest.
    void appendTo(std::vector<Real>& record, size_t point) const {
        for (size_t mode = sines.size(); mode-- > 0;) record.push_back(sines[mode][point]);
        record.push_back(mean[point]);
        for (const std::vector<Real>& cosine : cosines) record.push_back(cosine[point]);
    }
};

} // namespace

template<typename Real>
void Tecplot::writeScalar(const std::string& path, const GridAxes<Real>& axes, const std::vector<Real>& values, const char* label) {
    const FilePtr out = openFile(path, "w");
    std::fprintf(out.get(), " VARIABLES = \"X\",\"Y\",\"Z\",\"%-10s\"\n", label);
    writeZone(out.get(), axes);
    size_t point = 0;
    forEachPoint(axes, [&](size_t i, size_t j, size_t k) {
        std::fprintf(out.get(), "%12.5E %12.5E %12.5E \n%12.5E \n", (double)axes.x[i], (double)axes.y[j], (double)axes.z[k], (double)values[point++]);
    });
    checkWritten(out.get(), path);
}

template<typename Real>
void Tecplot::writeAmplitudes(const std::string& path, const GridAxes<Real>& axes, const std::vector<Real>& mean,
                              const std::vector<std::vector<Real>>& cosines, const std::vector<std::vector<Real>>& sines) {
    const FilePtr out = openFile(path, "w");
    std::fputs(amplitudeNames((int)cosines.size()).c_str(), out.get());
    writeZone(out.get(), axes);
    size_t point = 0;
    std::vector<Real> record;
    const AmplitudeColumns<Real> amplitudes{mean, cosines, sines};
    forEachPoint(axes, [&](size_t i, size_t j, size_t k) {
        record.assign({axes.x[i], axes.y[j], axes.z[k]});
        amplitudes.appendTo(record, point++);
        writeWrapped(out.get(), record, 12);
    });
    checkWritten(out.get(), path);
}

uint64_t Tecplot::scalarFileBytes(const XYZ<size_t>& pointsPerAxis, const char* label) {
    const uint64_t header = textLength(" VARIABLES = \"X\",\"Y\",\"Z\",\"%-10s\"\n", label);
    const uint64_t zone = textLength("ZONE F=POINT, I=%4d, J=%4d, K=%4d\n", (int)pointsPerAxis.x, (int)pointsPerAxis.y, (int)pointsPerAxis.z);
    const uint64_t onePoint = textLength("%12.5E %12.5E %12.5E \n%12.5E \n", 1.0, 1.0, 1.0, 1.0);
    return header + zone + onePoint * cellCount(pointsPerAxis);
}

uint64_t Tecplot::amplitudesFileBytes(const XYZ<size_t>& pointsPerAxis, int frequencies) {
    const uint64_t names = amplitudeNames(frequencies).size();
    const uint64_t zone = textLength("ZONE F=POINT, I=%4d, J=%4d, K=%4d\n", (int)pointsPerAxis.x, (int)pointsPerAxis.y, (int)pointsPerAxis.z);
    const uint64_t valuesOfAPoint = 4 + 2 * (uint64_t)frequencies;
    const uint64_t linesOfAPoint = (valuesOfAPoint + 11) / 12;
    const uint64_t onePoint = valuesOfAPoint * textLength("%12.5E ", 1.0) + linesOfAPoint;
    return names + zone + onePoint * cellCount(pointsPerAxis);
}

uint64_t Tecplot::fortranRecordBytes(uint64_t numbers, uint64_t bytesPerNumber) { return 2 * sizeof(uint32_t) + numbers * bytesPerNumber; }

template<typename Real>
void Tecplot::writeFortranRecord(std::FILE* out, const std::vector<Real>& values) {
    const uint32_t bytes = (uint32_t)(values.size() * sizeof(Real));
    std::fwrite(&bytes, sizeof(bytes), 1, out);
    std::fwrite(values.data(), sizeof(Real), values.size(), out);
    std::fwrite(&bytes, sizeof(bytes), 1, out);
}

template void Tecplot::writeScalar<double>(const std::string&, const GridAxes<double>&, const std::vector<double>&, const char*);
template void Tecplot::writeScalar<float>(const std::string&, const GridAxes<float>&, const std::vector<float>&, const char*);
template void Tecplot::writeAmplitudes<double>(const std::string&, const GridAxes<double>&, const std::vector<double>&,
    const std::vector<std::vector<double>>&, const std::vector<std::vector<double>>&);
template void Tecplot::writeAmplitudes<float>(const std::string&, const GridAxes<float>&, const std::vector<float>&,
    const std::vector<std::vector<float>>&, const std::vector<std::vector<float>>&);
template void Tecplot::writeFortranRecord<double>(std::FILE*, const std::vector<double>&);
template void Tecplot::writeFortranRecord<float>(std::FILE*, const std::vector<float>&);
