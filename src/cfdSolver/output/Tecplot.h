/**
 * @file Tecplot.h
 * @ingroup cfd_solver
 * @brief Field files in the original's formats. Port of Point_Write and Plot_Amplitude (outp_3D.f90).
 */

#ifndef CFDSOLVER_TECPLOT_H
#define CFDSOLVER_TECPLOT_H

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
     */
    template<typename Real>
    static void writeAmplitudes(const std::string& path, const GridAxes<Real>& axes, const std::vector<Real>& mean,
                                const std::vector<std::vector<Real>>& cosines, const std::vector<std::vector<Real>>& sines);

    /**
     * @brief Appends an array as one Fortran unformatted sequential record.
     * @param out The open file.
     * @param values The record's contents.
     */
    template<typename Real>
    static void writeFortranRecord(std::FILE* out, const std::vector<Real>& values);
};

#endif //CFDSOLVER_TECPLOT_H
