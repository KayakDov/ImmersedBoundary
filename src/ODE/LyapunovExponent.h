/**
 * @file LyapunovExponent.h
 * @brief Estimates the top n Lyapunov exponents of a TimeSequence, one handle per exponent.
 */

#ifndef LYAPUNOV_EXPONENT_H
#define LYAPUNOV_EXPONENT_H

#include "TimeSequence.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/Singleton.h"
#include "Norm.h"
#include "deviceArrays/headers/Handles.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "deviceArrays/headers/Support/Streamable.h"

/**
 * @brief Estimates the n largest Lyapunov exponents of a TimeSequence with the deviation-vector method, orthonormalizing the deviations by
 *        Gram-Schmidt after every interval (Hartl, "Lyapunov exponents in constrained and unconstrained ordinary differential equations,"
 *        2003, Sec. II B 4).
 *
 * Each interval starts n + 1 paths: a reference path from x, and one path per exponent from its point y_i = x + epsilon q_i. They advance
 * stepsPerInterval steps together, through TimeSequence::advanceTogether(), so that a sequence which steps its paths on other solvers or GPUs
 * can share them out. The deviations v_i = y_i - x are then orthonormalized left to right. The length v_i has just before it is normalized
 * is how far the i-th axis stretched: ln(length / epsilon) summed over the intervals and divided by the elapsed time estimates the i-th
 * exponent. Each y_i is reset to x + epsilon q_i for the next interval. Column 0 is only rescaled, so it follows the fastest-growing
 * direction; the others follow in decreasing order once the run is long enough, and are not sorted. The class holds the points that the
 * paths start from, and no path between intervals.
 *
 * It takes a Handles group of exactly n handles, one per exponent. Handle i advances the path for y_i; handle 0 also advances the reference
 * path and forms the differences. Each interval has four joins, all through Handles and never through the host: handle 0 waits for the
 * others when stepping is done, the others wait for handle 0 when the differences are in (the entry to Gram-Schmidt, which spreads its
 * columns over the handles), handle 0 waits for the others when their resets are done, and the others wait for handle 0 again before anyone
 * steps. The deviations v_i share their columns with the stepping scratch; they are alive only between the first join and the last, when
 * nothing steps, which is why the last join signals every handle. Nothing is allocated here: the caller supplies the workspace, the handles
 * and the singletons; see bufferColumns() and numSingletons().
 *
 * @par Choice of norm
 * Gram-Schmidt and the reset are always Euclidean, so every perturbation is exactly epsilon long. The norm N changes only how growth is
 * measured: an interval starts with the deviation epsilon q_i, whose length under N is epsilon N(q_i), and ends with r_i q_i', where r_i is
 * the Euclidean length Gram-Schmidt reports, so the growth is ln(r_i N(q_i') / (epsilon N(q_i))). Each axis's N(q_i) is remembered from one
 * interval to the next. Under the Euclidean norm N(q) is 1 and the growth is ln(r_i / epsilon). Over a run the N(q) terms cancel in pairs and
 * leave the first and the last, so the exponents agree with the Euclidean ones up to those end terms.
 *
 * @par Growth stays on the device
 * Nothing in an interval touches the host. On hand[0], each axis's growth ratio (r_i / epsilon)(N(q_i') / N(q_i)) is raised to the power 1/T,
 * where T is the elapsed time of the whole run, and multiplied into a running product, which the host reads once, at the end, and takes the
 * logarithm of. The 1/T is folded in at each interval because the raw ratios do not fit in a double over a long run: Lorenz's third axis
 * shrinks by about e^-1.46 every interval of 0.1. A norm that measures a deviation as zero length turns a product into 0 or NaN, which is
 * noticed at the end, as an exponent that is not finite.
 *
 * @par Required Mat method
 * `void Mat<Real>::gramSchmidt(Mat<Real>& dst, Vec<Real>& lengths, Vec<Real>& inverseLengths, Handles& hands) const` orthonormalizes the
 * columns of this matrix into dst, left to right under the Euclidean inner product, and gives the length that column i had just before it was
 * normalized as lengths[i] and its reciprocal as inverseLengths[i]; dst may be this matrix. It takes one handle per column: the source must be
 * ready on hands[0]'s stream, and column i, lengths[i] and inverseLengths[i] are ready on hands[i]'s stream, so the caller joins before reading
 * across handles. Here lengths is gramSchmidtLengths_, and inverseLengths borrows growthRatios_, which is not used again until the end of the interval.
 *
 * @tparam Real Floating-point type.
 */
template<typename Real>
class LyapunovExponent {
public:
    /**
     * @param sequence The system to measure.
     * @param numExponents How many exponents are to be found.
     * @return The columns the workspace buffer must have: one for x, n for the points y_i, and then one region shared by the n deviations v_i and by the
     *         stepping scratch of the n handles, as wide as the larger of the two.
     */
    static size_t bufferColumns(const TimeSequence<Real>& sequence, size_t numExponents) {
        return 1 + numExponents + std::max(numExponents, numExponents * sequence.scratchColumns());
    }

    /**
     * @param numExponents How many exponents are to be found.
     * @return The scalars the singletons vector must have: n Gram-Schmidt lengths, n measurements under the norm, n start lengths, n growth ratios,
     *         n running products, epsilon, and the exponent 1/T.
     */
    static size_t numSingletons(size_t numExponents) { return 5 * numExponents + 2; }

    /**
     * @param sequence The system to measure. Stored by reference, never copied; must outlive this object.
     * @param buffer Workspace of bufferColumns() columns, each as long as one state vector, laid out as x, then y_0..y_{n-1}, then the shared region:
     *        v_0..v_{n-1} from its first column, overlapped by one scratch block per handle from its first column. The caller keeps ownership.
     * @param singletons numSingletons() contiguous scalars, in the order that numSingletons() lists them; their count also says how many exponents n there are.
     * @param hands Exactly n handles, one per exponent. Must outlive this object.
     * @throws std::invalid_argument if singletons does not have a count of the form 5n + 2 with n at least one, hands does not have exactly n handles, or
     *         buffer does not have bufferColumns() columns. The row count of buffer is not checked against the state length: that stays on the caller.
     */
    LyapunovExponent(TimeSequence<Real>& sequence, Mat<Real> buffer, Vec<Real> singletons, Handles& hands)
        : numExponents(validated(sequence, buffer, singletons, hands)),
          sequence_(sequence),
          hands_(hands),
          referencePoint_(buffer.col(0)),
          deviatedPoints_(buffer.subMat(0, 1, buffer._rows, numExponents)),
          deviations_(buffer.subMat(0, 1 + numExponents, buffer._rows, numExponents)),
          scratch_(buffer.subMat(0, 1 + numExponents, buffer._rows, numExponents * sequence.scratchColumns())),
          gramSchmidtLengths_(singletons.subVec(0, numExponents)),
          measuredUnderNorm_(singletons.subVec(numExponents, numExponents)),
          startLengths_(singletons.subVec(2 * numExponents, numExponents)),
          growthRatios_(singletons.subVec(3 * numExponents, numExponents)),
          runningProducts_(singletons.subVec(4 * numExponents, numExponents)),
          epsilon_(singletons.get(5 * numExponents)),
          inverseTotalTime_(singletons.get(5 * numExponents + 1)) {}

    /**
     * @brief Estimates the top n Lyapunov exponents over many intervals.
     *
     * Starts the reference path at initialPoint, advances it warmupSteps steps, draws random deviations, orthonormalizes them, places each deviated
     * point at x + epsilon q_i (projected through the sequence's projection()), and runs numIntervals intervals. Blocks until every handle is idle.
     * @param initialPoint Baseline state; must already be ready on hand[0]'s stream.
     * @param numIntervals Number of intervals to run; at least one.
     * @param stepsPerInterval Integration steps per interval; at least one.
     * @param epsilon Perturbation size each interval starts from.
     * @param dt Integration step size, which is only the unit conversion in the final division; 1 for a discrete map.
     * @param warmupSteps Steps the reference path takes before the deviations are drawn, so that measurement starts on the attractor; not counted toward the elapsed time.
     * @param norm How growth is measured; see the class comment.
     * @return The n exponents in the order of the deviations: largest first once the run is long enough for them to settle, and not sorted before then.
     * @throws std::invalid_argument if numIntervals or stepsPerInterval is zero.
     * @throws std::runtime_error if an exponent is not finite, which a norm that measures a deviation as zero length produces.
     */
    std::vector<Real> compute(const Vec<Real>& initialPoint, size_t numIntervals, size_t stepsPerInterval, Real epsilon, Real dt, size_t warmupSteps,
                              const Norm<Real>& norm) const {
        requireSomeSteps(numIntervals, stepsPerInterval);
        startReferenceAndDrawDeviations(initialPoint, warmupSteps);
        uploadEpsilonAndInverseTotalTime(epsilon, numIntervals * stepsPerInterval * dt);
        placeStartingPoints();
        measureStartLengths(norm);
        hands_.allWaitFor(0);
        for (size_t intervalIndex = 0; intervalIndex < numIntervals; ++intervalIndex) interval(stepsPerInterval, norm);
        return exponentsOfTheProducts();
    }

private:
    const size_t numExponents;
    TimeSequence<Real>& sequence_;
    Handles& hands_;
    mutable Vec<Real> referencePoint_;                                           ///< x, the reference path's point.
    mutable Mat<Real> deviatedPoints_, deviations_, scratch_;                    ///< The y_i, the v_i and the stepping scratch of the handles.
    mutable Vec<Real> gramSchmidtLengths_, measuredUnderNorm_, startLengths_;    ///< The lengths Gram-Schmidt reports, the lengths under the norm, and those at the start of the interval.
    mutable Vec<Real> growthRatios_, runningProducts_;                           ///< Each axis's growth over the interval, and the product of the growths so far.
    mutable Singleton<Real> epsilon_, inverseTotalTime_;                         ///< Epsilon, and 1/T.

    /**
     * @brief Runs one interval: advances the reference and every deviated path, orthonormalizes the deviations, multiplies each axis's growth into
     *        its running product on the device, and resets the deviated points. Nothing is read back: the host only enqueues work.
     *
     * The state that carries over between intervals is held in the workspace supplied at construction.
     * @param stepsPerInterval Number of integration steps per interval.
     * @param norm How growth is measured; must be the norm the run was started with.
     * @pre x holds the reference state, each y_i holds its Gram-Schmidt point, and epsilon, 1/T, the start lengths and the products are set,
     *      which compute() does before its first interval and this method keeps true at the end of every one.
     */
    void interval(size_t stepsPerInterval, const Norm<Real>& norm) const {
        advanceEveryPath(stepsPerInterval);
        hands_.waitForAll(0);
        takeDeviations();
        orthonormalize();
        resetDeviatedPointsAndMeasure(norm);
        hands_.waitForAll(0);
        accumulateGrowth();
        hands_.allWaitFor(0);
    }

    /// @brief Throws unless there is at least one interval of at least one step.
    static void requireSomeSteps(size_t numIntervals, size_t stepsPerInterval) {
        if (numIntervals == 0 || stepsPerInterval == 0) throw std::invalid_argument("There must be at least one interval of at least one step.");
    }

    /// @brief Starts the reference path at `initialPoint`, advances it `warmupSteps` steps, and draws random deviations and orthonormalizes them.
    void startReferenceAndDrawDeviations(const Vec<Real>& initialPoint, size_t warmupSteps) const {
        referencePoint_.set(initialPoint, hands_[0]);
        referencePath().advance(warmupSteps);
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex) deviations_.col(exponentIndex).fillRandom(&hands_[exponentIndex], exponentIndex);
        orthonormalize();
        hands_.waitForAll(0);
    }

    /// @brief Uploads epsilon, and 1/T for the whole run's elapsed time `totalTime`, which every interval reuses.
    void uploadEpsilonAndInverseTotalTime(Real epsilon, Real totalTime) const {
        epsilon_.set(epsilon, hands_[0]);
        inverseTotalTime_.set(static_cast<Real>(1) / totalTime, hands_[0]);
    }

    /// @brief Puts the deviated point y_i at x + epsilon q_i, on `hand`.
    void placeDeviatedPoint(size_t exponentIndex, Handle& hand) const {
        auto deviated = deviatedPoints_.col(exponentIndex);
        deviated.set(referencePoint_, hand);
        deviated.add(deviations_.col(exponentIndex), &epsilon_, &hand);
    }

    /// @brief Puts every deviated point at x + epsilon q_i, projected through the sequence, on hand[0].
    void placeStartingPoints() const {
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex) {
            placeDeviatedPoint(exponentIndex, hands_[0]);
            auto deviated = deviatedPoints_.col(exponentIndex);
            sequence_.projection(deviated, hands_[0]);
        }
    }

    /// @brief Sets every deviation v_i to the difference y_i - x, on hand[0].
    void takeDeviations() const {
        const Singleton<Real>& one = GPUScalar<Real>::get(1, hands_[0]);
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex)
            deviations_.col(exponentIndex).setDifference(deviatedPoints_.col(exponentIndex), referencePoint_, one, one, &hands_[0]);
    }

    /// @brief Resets every deviated point to x + epsilon q_i, and measures q_i under `norm`, each on its own handle.
    void resetDeviatedPointsAndMeasure(const Norm<Real>& norm) const {
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex) {
            placeDeviatedPoint(exponentIndex, hands_[exponentIndex]);
            norm.measure(deviations_.col(exponentIndex), measuredUnderNorm_.get(exponentIndex), hands_[exponentIndex]);
        }
    }

    /// @brief Orthonormalizes the deviations in place, spread over every handle, leaving their Euclidean lengths in gramSchmidtLengths_; deviation i is then ready on hand[i]'s stream.
    void orthonormalize() const { deviations_.gramSchmidt(deviations_, gramSchmidtLengths_, growthRatios_, hands_); }

    /// @brief Measures every freshly orthonormalized deviation under `norm`, keeps the results as the start lengths of the first interval, and sets the running products to 1, on hand[0].
    void measureStartLengths(const Norm<Real>& norm) const {
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex)
            norm.measure(deviations_.col(exponentIndex), measuredUnderNorm_.get(exponentIndex), hands_[0]);
        startLengths_.set(measuredUnderNorm_, hands_[0]);
        runningProducts_.fill(static_cast<Real>(1), hands_[0]);
    }

    /// @brief Forms each axis's growth ratio (length / epsilon) * (measured / start) on hand[0]; under the Euclidean norm the measurement is 1.
    void formGrowthRatios() const {
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex)
            growthRatios_.get(exponentIndex).setProductOfQuotients(gramSchmidtLengths_.get(exponentIndex), epsilon_, measuredUnderNorm_.get(exponentIndex),
                                                                   startLengths_.get(exponentIndex), hands_[0]);
    }

    /// @brief Raises every growth ratio to the power 1/T and multiplies it into its running product, on hand[0].
    void multiplyGrowthIntoProducts() const {
        const Singleton<Real>& one = GPUScalar<Real>::get(1, hands_[0]);
        growthRatios_.EBEPow(one, inverseTotalTime_, hands_[0]);
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex) {
            Singleton<Real> product = runningProducts_.get(exponentIndex);
            product.setProductOfQuotients(product, one, growthRatios_.get(exponentIndex), one, hands_[0]);
        }
    }

    /// @brief Multiplies the interval just run into every running product, on hand[0], and keeps this interval's measurement as the next one's start length.
    void accumulateGrowth() const {
        formGrowthRatios();
        multiplyGrowthIntoProducts();
        startLengths_.set(measuredUnderNorm_, hands_[0]);
    }

    /// @return The natural logarithm of the running product of exponent `exponentIndex`.
    /// @throws std::runtime_error if it is not finite, which a norm that measured a deviation as zero length produces.
    Real exponentOfTheProduct(Real product, size_t exponentIndex) const {
        const Real exponent = std::log(product);
        if (std::isfinite(exponent)) return exponent;
        throw std::runtime_error("Exponent " + std::to_string(exponentIndex) + " of " + std::to_string(numExponents) + " is not finite: its running product is " +
                                 std::to_string(product) + ". The norm may have measured a deviation as zero length.");
    }

    /// @return The exponents, which are the logarithms of the running products that the host reads, once, after every handle is done.
    std::vector<Real> exponentsOfTheProducts() const {
        std::vector<Real> exponents(numExponents);
        runningProducts_.get(exponents.data(), hands_[0]);
        hands_.synch();
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex) exponents[exponentIndex] = exponentOfTheProduct(exponents[exponentIndex], exponentIndex);
        return exponents;
    }

    /// @brief Advances the reference path and every deviated path by `steps` steps, together, through the sequence's advanceTogether(), the reference path first.
    void advanceEveryPath(size_t steps) const {
        std::vector<typename TimeSequence<Real>::Iterator> paths{referencePath()};
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex) paths.push_back(deviatedPath(exponentIndex));
        sequence_.advanceTogether(paths, steps);
    }

    /// @return A path through the sequence from the reference point x, advanced in place on hand[0].
    typename TimeSequence<Real>::Iterator referencePath() const { return sequence_.iterator(referencePoint_, hands_[0], scratchBlock(0)); }

    /// @return A path through the sequence from the point y_i, advanced in place on hand[i].
    typename TimeSequence<Real>::Iterator deviatedPath(size_t exponentIndex) const {
        return sequence_.iterator(deviatedPoints_.col(exponentIndex), hands_[exponentIndex], scratchBlock(exponentIndex));
    }

    /// @return The block of the stepping scratch that belongs to the handle `handleIndex`, or all of it if the sequence needs none.
    Mat<Real> scratchBlock(size_t handleIndex) const {
        const size_t columns = sequence_.scratchColumns();
        return columns == 0 ? scratch_ : scratch_.subMat(0, handleIndex * columns, scratch_._rows, columns);
    }

    /// @return The number of exponents that `singletonCount` singletons make room for, which is a fifth of two less; throws if they do not make room for a whole number of them.
    static size_t exponentsThatFit(size_t singletonCount) {
        if (singletonCount < 7 || (singletonCount - 2) % 5 != 0) throw std::invalid_argument("LyapunovExponent needs 5n + 2 singletons, for n exponents.");
        return (singletonCount - 2) / 5;
    }

    /// @brief Checks the constructor's arguments, before any view is made from them, and returns the number of exponents.
    static size_t validated(const TimeSequence<Real>& sequence, const Mat<Real>& buffer, const Vec<Real>& singletons, const Handles& hands) {
        const size_t numExponents = exponentsThatFit(singletons.size());
        if (hands.size() != numExponents) throw std::invalid_argument("LyapunovExponent needs exactly one handle per exponent.");
        if (buffer._cols != bufferColumns(sequence, numExponents)) throw std::invalid_argument("LyapunovExponent buffer must have bufferColumns() columns.");
        return numExponents;
    }
};

#endif // LYAPUNOV_EXPONENT_H
