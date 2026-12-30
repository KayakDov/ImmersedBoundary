/**
 * @file KernelLaunch.h
 * @ingroup cfd_solver
 * @brief Launch geometry for kernels that visit every cell of a field, and the shared memory their block reductions need.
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

/**
 * @ingroup cfd_solver
 * @brief Dynamic shared memory a block reduction of `Real` values needs.
 * @param threads The launch geometry of the reduction.
 * @return The bytes: one `Real` for each thread of a block.
 */
template<typename Real>
size_t sharedBytes(const KernelPrep& threads) {
    return (size_t)threads.threadsPerBlock.x * threads.threadsPerBlock.y * threads.threadsPerBlock.z * sizeof(Real);
}

/**
 * @ingroup cfd_solver
 * @brief Launches a block-reduction kernel with one thread per cell of `extents`, and the shared memory that its reduction needs.
 * @tparam Real The type of the values that the blocks reduce.
 * @param extents Cell counts along (x, y, z).
 * @param stream The stream to launch on.
 * @param kernel The kernel.
 * @param arguments What the kernel takes.
 */
template<typename Real, typename Kernel, typename... Arguments>
void launchPerCell(const XYZ<int>& extents, cudaStream_t stream, Kernel kernel, Arguments... arguments) {
    const KernelPrep threads = threadPerCell(extents);
    kernel<<<threads.numBlocks, threads.threadsPerBlock, sharedBytes<Real>(threads), stream>>>(arguments...);
    CHECK_CUDA_ERROR(cudaGetLastError());
}

#endif //CFDSOLVER_KERNELLAUNCH_H
