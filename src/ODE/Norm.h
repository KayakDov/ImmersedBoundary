
#ifndef CUDABANDED_NORM_H
#define CUDABANDED_NORM_H

#include "deviceArrays/headers/Vec.h"
#include <cmath>

/**
 * @brief How the length of a deviation vector is measured when working
 *        out how fast it grew.
 *
 * The default is the Euclidean norm over every entry. A pseudo-norm,
 * which looks at only some entries -- one coordinate, say -- can be
 * substituted. It only decides how growth is measured: Gram-Schmidt and
 * the reset of the perturbed points stay Euclidean, so a pseudo-norm
 * gives a perturbation a length of its own under it, which
 * LyapunovExponent remembers and divides by.
 *
 * A pseudo-norm used this way must not measure any deviation as zero.
 */
template<typename Real>
class Norm {
public:
    /// @brief Lets a norm be deleted through the base class.
    virtual ~Norm() = default;

    /**
     * @brief Writes the length of @p src under this norm to @p result,
     *        on @p handle's stream.
     */
    virtual void measure(
        const Vec<Real>& src,
        Singleton<Real> result,
        Handle& handle
    ) const {
        src.norm(result, handle);
    };
};

/// @return The Euclidean norm over every entry, which is the default.
template<typename Real>
const Norm<Real>& euclideanNorm() {
    static const Norm<Real> instance;
    return instance;
}

/**
 * @param point A vector on the GPU of `hand`.
 * @param scratch A scalar on that GPU that the length passes through.
 * @param hand Carries the work; the call waits for it.
 * @return The Euclidean length of `point` over every entry, read from the GPU: not finite (NaN or infinite) if an entry is not finite. The squares do not overflow on the way: the length of entries that are finite is finite whenever it is representable.
 */
template<typename Real>
Real euclideanLengthOnTheHost(const Vec<Real>& point, Singleton<Real> scratch, Handle& hand) {
    euclideanNorm<Real>().measure(point, scratch, hand);
    return scratch.get(hand);
}

/**
 * @brief The absolute value of one entry, as a pseudo-norm.
 *
 * The one-entry counterpart of NormRows, for measuring growth along a
 * single coordinate.
 */
template<typename Real>
class Norm1d : public Norm<Real> {
public:
    const size_t dim; ///< The index of the entry that is measured.

    /// @param dim The index of the one entry that is measured.
    Norm1d(const size_t dim) : dim(dim) {}

    /// @brief Writes the absolute value of entry `dim` of `src` to `result`, on `handle`'s stream.
    void measure(
        const Vec<Real>& src,
        Singleton<Real> result,
        Handle& handle
    ) const override {
        src.subVec(dim, 1).absSum(result, &handle);
    }
};

/**
 * @brief The Euclidean norm over a window of rows, first through
 *        first + count - 1.
 *
 * The many-row counterpart of Norm1d.
 */
template<typename Real>
class NormRows : public Norm<Real> {
public:
    const size_t first; ///< The first row of the window.
    const size_t count; ///< How many rows the window holds.

    /// @param first The first row of the window.
    /// @param count How many rows the window holds.
    NormRows(const size_t first, const size_t count) : first(first), count(count) {}

    /// @brief Writes the Euclidean length of the window of rows of `src` to `result`, on `handle`'s stream.
    void measure(
        const Vec<Real>& src,
        Singleton<Real> result,
        Handle& handle
    ) const override {
        src.subVec(first, count).norm(result, handle);
    }
};

#endif //CUDABANDED_NORM_H
