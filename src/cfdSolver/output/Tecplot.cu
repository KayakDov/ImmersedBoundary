/**
 * @file Tecplot.cu
 * @ingroup cfd_solver
 * @brief Implementation of Tecplot.
 */

#include "Tecplot.h"

#include <cstdint>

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

/// @brief Writes the variable names of an amplitudes file: every sine, the average, every cosine.
void writeAmplitudeNames(std::FILE* out, int frequencies) {
    std::fprintf(out, " VARIABLES = \"X\",\"Y\",\"Z\"");
    for (int mode = frequencies; mode >= 1; --mode) std::fprintf(out, ",\"Omega%d_sin\"", mode);
    std::fprintf(out, ",\"Average   \"");
    for (int mode = 1; mode <= frequencies; ++mode) std::fprintf(out, ",\"Omega%d_cos\"", mode);
    std::fprintf(out, "\n");
}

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
}

template<typename Real>
void Tecplot::writeAmplitudes(const std::string& path, const GridAxes<Real>& axes, const std::vector<Real>& mean,
                              const std::vector<std::vector<Real>>& cosines, const std::vector<std::vector<Real>>& sines) {
    const FilePtr out = openFile(path, "w");
    writeAmplitudeNames(out.get(), (int)cosines.size());
    writeZone(out.get(), axes);
    size_t point = 0;
    std::vector<Real> record;
    forEachPoint(axes, [&](size_t i, size_t j, size_t k) {
        record.assign({axes.x[i], axes.y[j], axes.z[k]});
        for (size_t mode = sines.size(); mode-- > 0;) record.push_back(sines[mode][point]);
        record.push_back(mean[point]);
        for (const std::vector<Real>& cosine : cosines) record.push_back(cosine[point]);
        writeWrapped(out.get(), record, 12);
        ++point;
    });
}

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
