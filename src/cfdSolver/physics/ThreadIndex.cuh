/**
 * @file ThreadIndex.cuh
 * @ingroup cfd_solver
 * @brief Maps a kernel thread to the grid cell it works on.
 */

#ifndef CFDSOLVER_THREADINDEX_CUH
#define CFDSOLVER_THREADINDEX_CUH

#ifdef __CUDACC__

#include "math/XYZ.cuh"

/**
 * @ingroup cfd_solver
 * @brief The calling thread's 1-based cell index (x, y, z) in a launch with one thread per cell.
 *
 * Launches round each axis up to whole blocks, so the index can lie past a field's last cell;
 * kernels check it with FieldView::contains.
 * @return Cell index along (x, y, z).
 */
__device__ __forceinline__ XYZ<int> threadGridIndex() {
    return XYZ<int>(
        (int)(blockIdx.x * blockDim.x + threadIdx.x) + 1,
        (int)(blockIdx.y * blockDim.y + threadIdx.y) + 1,
        (int)(blockIdx.z * blockDim.z + threadIdx.z) + 1
    );
}

#endif //__CUDACC__

#endif //CFDSOLVER_THREADINDEX_CUH
