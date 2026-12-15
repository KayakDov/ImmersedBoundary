/**
 * @file AxisDeltas.h
 * @brief Random grid spacings that suit each kind of Laplacian segment, for the tests of the Poisson and eigendecomposition code.
 */
#ifndef CUDABANDED_TESTS_AXISDELTAS_H
#define CUDABANDED_TESTS_AXISDELTAS_H

#include <cstddef>
#include <random>
#include <vector>

#include "poisson/Eigen.cuh"

/**
 * Kind-consistent delta generation.  The deltas MUST match the segment kind:
 *  - uniform kinds: a single spacing (the variable-length arrays would be
 *    ignored past element 0 anyway);
 *  - VariableDeltaLapl: n+1 free random deltas;
 *  - FluxLapl: deltas derived from n random cell WIDTHS (d_0 = W_0/2,
 *    d_i = (W_{i-1}+W_i)/2, d_n = W_{n-1}/2), because FluxLapl requires --
 *    and makeFvmWidths verifies -- that the deltas come from cells tiling
 *    the segment wall-to-wall.  Free random deltas would (correctly) throw.
 */
template <typename Real>
std::vector<Real> generateAxisDeltas(size_t n, eigen::LaplOperatorT kind, std::mt19937& rng) {
    if (!eigen::hasVariableDelta(kind) || n <= 1) return {1.0};
    std::uniform_real_distribution<Real> dist(0.5, 2.0);
    std::vector<Real> d(n + 1);
    if (kind == eigen::FluxLapl) {
        std::vector<Real> w(n);
        for (auto& val : w) val = dist(rng);
        d[0] = w[0] / 2;
        for (size_t i = 1; i < n; ++i) d[i] = (w[i-1] + w[i]) / 2;
        d[n] = w[n-1] / 2;
    } else {
        for (auto& val : d) val = dist(rng);
    }
    return d;
}

#endif // CUDABANDED_TESTS_AXISDELTAS_H
