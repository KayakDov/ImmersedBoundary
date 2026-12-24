#ifndef LORENZ_CUH
#define LORENZ_CUH

#include "deviceArrays/headers/Mat.h"
#include "ODE/ODE.h"

/**
 * @brief Kernel, launched with one thread: writes the right-hand side of the Lorenz equations at `state + *a * offset` to `dst`.
 * @param state The point x, y, z.
 * @param offset The direction in which the point is moved first.
 * @param dst Receives the derivative.
 * @param a How far along `offset` the point is moved.
 */
template <typename Real>
__global__ void lorenzDerivative(
    DeviceData1d<Real> state,
    DeviceData1d<Real> offset,
    DeviceData1d<Real> dst,
    const Real* a
) {

    const Real x = state[0] + *a * offset[0];
    const Real y = state[1] + *a * offset[1];
    const Real z = state[2] + *a * offset[2];

    dst[0] = 10.0 * (y - x);
    dst[1] = x * (28.0 - z) - y;
    dst[2] = x * y - (8.0 / 3.0) * z;
}

/**
 * @brief Lorenz system with sigma=10, rho=28, and beta=8/3.
 *
 * The three state entries represent x, y, and z.
 * Uses the existing ODE class's RK4 integrator.
 */
template <typename Real>
class Lorenz final : public ODE<Real> {
public:
    /**
     * @param stepSize RK4 timestep.
     * @param handle   Used only during construction; see ODE::ODE().
     */
    explicit Lorenz(Real stepSize, Handle& handle)
        : ODE<Real>(stepSize, handle) {}

    /**
     * @brief Overwrites dst with f(x + scalarForAddToX * addToX).
     *
     * The Lorenz equations have no explicit time dependence.
     * Input vectors and dst must each contain three entries.
     * dst must not overlap either input.
     *
     * @param hand Handle whose stream the kernel is launched on.
     */
    void dxdt(
        Real t,
        const Vec<Real>& x,
        Vec<Real> dst,
        Vec<Real> addToX,
        const Singleton<Real> scalarForAddToX,
        Handle& hand
        ) const override {

        lorenzDerivative<<<1, 1, 0, hand>>>(
            x.toKernel1d(),
            addToX.toKernel1d(),
            dst.toKernel1d(),
            scalarForAddToX.data()
        );

        CHECK_CUDA_ERROR(cudaGetLastError());
        }
};

#endif
