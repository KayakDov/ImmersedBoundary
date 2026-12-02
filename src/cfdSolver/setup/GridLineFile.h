/**
 * @file GridLineFile.h
 * @ingroup cfd_solver
 * @brief Reads the positions of the grid lines from a text file, in place of the laws of MeshStretch.f90.
 *
 * The file has one section for each axis, which begins with a line holding the axis's letter, x, y or z, in either case. The
 * positions of that axis follow, in increasing order, separated by spaces, tabs, commas or line ends. They are the cell corners
 * of the original's X, Y and Z, including both walls: the first is 0, the last is the length of the axis, and there are
 * intervals + 2 of them, since the original's arrays count one corner beyond each end of the intervals. A `#` begins a comment
 * that runs to the end of the line.
 *
 * @code
 * # a uniform grid of 2 intervals along x, in a cavity 1 long in x
 * x
 * 0  0.3333333333  0.6666666667  1
 * y
 * ...
 * @endcode
 */

#ifndef CFDSOLVER_GRIDLINEFILE_H
#define CFDSOLVER_GRIDLINEFILE_H

#include <string>
#include <vector>

#include "math/XYZ.cuh"

namespace grid_line_file {

/**
 * @brief Reads the grid lines of every axis.
 * @param path The file.
 * @param intervals Intervals along x, y and z; the file must hold intervals + 2 positions for each axis.
 * @param lengths Length of the cavity along x, y and z; each axis must end there.
 * @return Per axis, the cell-corner positions, from 0 to the axis's length.
 * @throws std::runtime_error naming the file, the axis and the line if it cannot be opened or is not what is described above.
 */
XYZ<std::vector<double>> read(const std::string& path, const XYZ<int>& intervals, const XYZ<double>& lengths);

} // namespace grid_line_file

#endif //CFDSOLVER_GRIDLINEFILE_H
