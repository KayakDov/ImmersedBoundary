/**
 * @file Tecplot.h
 * @ingroup cfd_solver
 * @brief Field files in the original's formats. Port of Point_Write and Plot_Amplitude (outp_3D.f90).
 */

#ifndef CFDSOLVER_TECPLOT_H
#define CFDSOLVER_TECPLOT_H

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "math/XYZ.cuh"

/// @brief Positions along each axis (x, y, z) of a block of grid points.
template<typename Real>
using GridAxes = XYZ<std::vector<Real>>;

/**
 * @ingroup cfd_solver
 * @brief Writers for Tecplot POINT files and Fortran unformatted records.
 */
class Tecplot {
public:
    /**
     * @brief Writes one scalar on a block of grid points.
     * @param path The file to write.
     * @param axes The points' positions along each axis.
     * @param values One value per point, x fastest.
     * @param label The scalar's Tecplot name, padded with spaces to ten characters in the file.
     * @throws std::runtime_error naming the path if the file cannot be opened, or cannot be written completely, as when the disk is full.
     */
    template<typename Real>
    static void writeScalar(const std::string& path, const GridAxes<Real>& axes, const std::vector<Real>& values, const char* label);

    /**
     * @brief Writes a field's mean and Fourier modes on a block of grid points.
     * @param path The file to write.
     * @param axes The points' positions along each axis.
     * @param mean The mean, one value per point, x fastest.
     * @param cosines Per frequency, the cosine amplitude at each point.
     * @param sines Per frequency, the sine amplitude at each point.
     * @throws std::runtime_error naming the path if the file cannot be opened, or cannot be written completely, as when the disk is full.
     */
    template<typename Real>
    static void writeAmplitudes(const std::string& path, const GridAxes<Real>& axes, const std::vector<Real>& mean,
                                const std::vector<std::vector<Real>>& cosines, const std::vector<std::vector<Real>>& sines);

    /**
     * @brief Finds the length of the file that writeScalar() makes for a block of grid points.
     *
     * Each point takes the same number of characters, so the length is known before anything is written. It is exact unless a
     * number is negative and has a three-digit exponent, which makes its text one character longer than the others.
     * @param pointsPerAxis How many points the block has along x, y and z.
     * @param label The scalar's Tecplot name, as writeScalar() is given it.
     * @return The file's length in bytes.
     */
    static uint64_t scalarFileBytes(const XYZ<size_t>& pointsPerAxis, const char* label);

    /**
     * @brief Finds the length of the file that writeAmplitudes() makes for a block of grid points.
     * @param pointsPerAxis How many points the block has along x, y and z.
     * @param frequencies How many frequencies, which is how many cosine and how many sine amplitudes each point has.
     * @return The file's length in bytes, exact under the condition scalarFileBytes() states.
     */
    static uint64_t amplitudesFileBytes(const XYZ<size_t>& pointsPerAxis, int frequencies);

    /**
     * @brief Finds the length of one Fortran unformatted record, which writeFortranRecord() writes.
     * @param numbers How many numbers the record holds.
     * @param bytesPerNumber The size of one number.
     * @return The numbers and the two 4-byte markers around them.
     */
    static uint64_t fortranRecordBytes(uint64_t numbers, uint64_t bytesPerNumber);

    /**
     * @brief Appends an array as one Fortran unformatted sequential record.
     * @param out The open file.
     * @param values The record's contents.
     */
    template<typename Real>
    static void writeFortranRecord(std::FILE* out, const std::vector<Real>& values);
};

#endif //CFDSOLVER_TECPLOT_H
