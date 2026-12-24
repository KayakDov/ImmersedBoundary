
#ifndef CUDABANDED_ATTRACTORDIM_H
#define CUDABANDED_ATTRACTORDIM_H

/**
 * @file AttractorDim.h
 * @brief Computes the Kaplan-Yorke (Lyapunov) dimension of an attractor.
 */

#include "LyapunovExponent.h"
#include "Norm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

/**
 * @brief Computes the Kaplan-Yorke (Lyapunov) dimension of an attractor from
 *        its Lyapunov exponent spectrum.
 *
 * The Kaplan-Yorke dimension $D_{KY}$ estimates the fractal dimension of an
 * attractor using the ordered spectrum of Lyapunov exponents
 * $\lambda_0 \ge \lambda_1 \ge \dots \ge \lambda_{n-1}$:
 *
 * \f[
 *     D_{KY} = k + \frac{\sum_{i=0}^{k-1} \lambda_i}{|\lambda_k|}
 * \f]
 *
 * where $k$ is the maximum number of exponents whose sum remains non-negative
 * ($\sum_{i=0}^{k-1} \lambda_i \ge 0$).
 *
 * If $\lambda_0 < 0$, the dimension is 0 (indicating a stable fixed point).
 * If the sum of all $n$ exponents remains non-negative, the computed dimension
 * saturates at $n$.
 *
 * @tparam Real Floating-point type.
 */
template<typename Real>
class AttractorDim {
public:
    /**
     * @brief Computes the Kaplan-Yorke dimension directly from a spectrum of exponents.
     * @param exponents The Lyapunov exponents, in any order.
     * @return The Kaplan-Yorke dimension: 0 for no exponents or a largest one that is negative, and the number of exponents if their sum never turns negative.
     */
    static Real kaplanYorke(std::vector<Real> exponents) {
        std::sort(exponents.begin(), exponents.end(), std::greater<Real>());
        if (exponents.empty() || exponents[0] < static_cast<Real>(0)) return static_cast<Real>(0);
        const std::vector<Real> sums = runningSums(exponents);
        const size_t k = exponentsBeforeTheSumTurnsNegative(sums);
        if (k == exponents.size()) return static_cast<Real>(k);
        return static_cast<Real>(k) + (sums[k - 1] / std::abs(exponents[k]));
    }

    /**
     * @param lyapunov Reference to the LyapunovExponent solver instance used
     *                 to compute the spectrum. Stored by reference, never copied;
     *                 must outlive this object.
     */
    explicit AttractorDim(const LyapunovExponent<Real>& lyapunov)
        : lyapunov_(lyapunov) {}

    /**
     * @brief Computes the full Lyapunov spectrum and calculates the Kaplan-Yorke dimension.
     * @param initialPoint Baseline state vector.
     * @param numIntervals Number of integration intervals.
     * @param stepsPerInterval Integration steps per interval.
     * @param epsilon Target perturbation magnitude.
     * @param dt Integration step size.
     * @param warmupSteps Trajectory steps taken prior to measurement.
     * @param norm How growth is measured; see LyapunovExponent.
     * @return Calculated Kaplan-Yorke dimension.
     */
    Real compute(const Vec<Real>& initialPoint, size_t numIntervals, size_t stepsPerInterval, Real epsilon, Real dt, size_t warmupSteps, const Norm<Real>& norm) const {
        return kaplanYorke(lyapunov_.compute(initialPoint, numIntervals, stepsPerInterval, epsilon, dt, warmupSteps, norm));
    }

private:
    /// @return The sum of the first exponent, of the first two, of the first three, and so on.
    static std::vector<Real> runningSums(const std::vector<Real>& exponents) {
        std::vector<Real> sums(exponents.size());
        std::partial_sum(exponents.begin(), exponents.end(), sums.begin());
        return sums;
    }

    /// @return How many exponents can be added up before the sum turns negative; all of them if it never does.
    static size_t exponentsBeforeTheSumTurnsNegative(const std::vector<Real>& sums) {
        return static_cast<size_t>(std::find_if(sums.begin(), sums.end(), [](Real sum) { return sum < static_cast<Real>(0); }) - sums.begin());
    }

    const LyapunovExponent<Real>& lyapunov_;
};

#endif //CUDABANDED_ATTRACTORDIM_H
