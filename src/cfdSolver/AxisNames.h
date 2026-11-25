/**
 * @file AxisNames.h
 * @ingroup cfd_solver
 * @brief The names of the three axes, for the messages and file names that mention one.
 */

#ifndef CFDSOLVER_AXISNAMES_H
#define CFDSOLVER_AXISNAMES_H

#include "math/XYZ.cuh"

/**
 * @ingroup cfd_solver
 * @brief The letter of each axis, "x", "y" and "z".
 */
inline const XYZ<const char*> axisLetters("x", "y", "z");

#endif //CFDSOLVER_AXISNAMES_H
