/**
 * @file KernelLaunch.h
 * @ingroup cfd_solver
 * @brief Launch geometry for kernels that visit every cell of a field.
 */

#ifndef CFDSOLVER_KERNELLAUNCH_H
#define CFDSOLVER_KERNELLAUNCH_H

#include "deviceArrays/headers/Support/KernelPrep.cuh"
#include "math/XYZ.cuh"

/**
 * @ingroup cfd_solver
 * @brief Blocks and threads for a launch with one thread per cell.
 * @param extents Cell counts along (x, y, z).
 * @return The launch geometry.
 */
inline KernelPrep threadPerCell(const XYZ<int>& extents) {
    return KernelPrep((size_t)extents.x, (size_t)extents.y, (size_t)extents.z);
}

#endif //CFDSOLVER_KERNELLAUNCH_H
