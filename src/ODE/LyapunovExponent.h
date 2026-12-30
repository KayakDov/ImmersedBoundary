/**
 * @file LyapunovExponent.h
 * @brief Estimates the top n Lyapunov exponents of a TimeSequence, one handle per exponent.
 */

#ifndef LYAPUNOV_EXPONENT_H
#define LYAPUNOV_EXPONENT_H

#include "TimeSequence.h"
#include "SettledEstimates.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/Singleton.h"
#include "Norm.h"
#include "deviceArrays/headers/Handles.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "deviceArrays/headers/Support/Streamable.h"

/// The most steps that the reference path takes in the warm-up between two looks at whether it is still finite: a path that has turned NaN or infinite is found within this many steps.
inline constexpr size_t kMostWarmUpStepsBetweenLooks = 10000;

/**
 * @brief What a measurement tells while it goes, so that a person who waits for it can read how far it has got before it is done.
 *
 * The warm-up is told in stretches of as many steps as `everyIntervals` intervals take, and the intervals are told after every `everyIntervals` of them, with the exponents that the
 * intervals done give: each is the average growth rate over those intervals, as the exponents that the measurement returns are over all of them. Telling makes the host wait for the
 * GPUs, so `everyIntervals` should not be 1 for a measurement of many short intervals.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct LyapunovObserver {
    size_t everyIntervals;                                          ///< How many intervals pass between tellings; at least 1.
    std::function<void(size_t)> warmedUp;                           ///< Given the warm-up steps taken so far, after each stretch of the warm-up.
    std::function<void(size_t, const std::vector<Real>&)> measured; ///< Given the intervals done and the exponents that they give, after every `everyIntervals` of them.
};

/**
 * @brief What a measurement found, and how far it went.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct LyapunovEstimate {
    std::vector<Real> exponents; ///< The exponents that the intervals taken give, in the order of the deviations: largest first once the run is long enough for them to settle.
    size_t intervalsDone;        ///< The intervals taken: all that were asked for, or fewer if the estimates settled first.
    std::vector<double> spread;  ///< For each exponent, the largest of the latest estimates less the smallest, as the settling rule compares them; empty without a rule, and before the first estimate.
    std::vector<bool> settled;   ///< For each exponent, whether its latest estimates differ by less than the rule's tolerance; empty without a rule, and before the first estimate.

    /// @return Whether there was a rule and every exponent had settled, which is why the measurement ended where it did if it took fewer intervals than it was asked for.
    bool allSettled() const { return !settled.empty() && std::all_of(settled.begin(), settled.end(), [](bool each) { return each; }); }
};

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
 * shrinks by about e^-1.46 every interval of 0.1. A norm that measures a deviation as zero length turns a product into 0 or NaN, and a path
 * of the flow that becomes infinite or NaN turns it into NaN; either is noticed at the end, as an exponent that is not finite, and the error
 * that says so gives the lengths that the deviations had in the last interval.
 *
 * @par Ending early
 * measure() may be given a SettlingRule. After every `rule.everyIntervals` intervals the exponents that the intervals done give are read, which makes the host wait for the GPUs, and kept
 * with the latest few; the measurement ends as soon as, for every exponent, the latest `rule.estimatesCompared` of them differ by less than `rule.tolerance`. An exponent whose latest
 * estimates differ by more is not settled, and a measurement that takes every interval says which exponents did not. The number of intervals that
 * measure() is given is then the most that it takes, and also the time that 1/T is folded in over, so an estimate after fewer intervals is the product that the device holds, read as the
 * logarithm times the intervals asked for over the intervals done. In single precision the two roundings of each interval, of the growth to the power 1/T and of the product, add to an
 * estimate a noise of about 5e-8 * N / sqrt(K) per unit of time, with N the intervals asked for and K the intervals done: keep the tolerance well above it.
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
     * Starts the reference path at initialPoint, advances it warmupSteps steps, draws random deviations, projects them through the sequence's projection(),
     * orthonormalizes them, places each deviated point at x + epsilon q_i, and runs numIntervals intervals, each of which projects its deviations again. Blocks until every handle is idle.
     * @param initialPoint Baseline state; must already be ready on hand[0]'s stream.
     * @param numIntervals Number of intervals to run; at least one.
     * @param stepsPerInterval Integration steps per interval; at least one.
     * @param epsilon Perturbation size each interval starts from.
     * @param dt Integration step size, which is only the unit conversion in the final division; 1 for a discrete map.
     * @param warmupSteps Steps the reference path takes before the deviations are drawn, so that measurement starts on the attractor; not counted toward the elapsed time.
     * @param norm How growth is measured; see the class comment.
     * @return The n exponents in the order of the deviations: largest first once the run is long enough for them to settle, and not sorted before then.
     * @throws std::invalid_argument if numIntervals or stepsPerInterval is zero.
     * @throws std::runtime_error if the reference path is not finite after a stretch of the warm-up, which is looked at after every kMostWarmUpStepsBetweenLooks steps and sooner where an observer is told; or if an exponent is not finite, which a norm that measures a deviation as zero length produces.
     */
    std::vector<Real> compute(const Vec<Real>& initialPoint, size_t numIntervals, size_t stepsPerInterval, Real epsilon, Real dt, size_t warmupSteps,
                              const Norm<Real>& norm) const {
        return measure(initialPoint, numIntervals, stepsPerInterval, epsilon, dt, warmupSteps, norm, nullptr, nullptr).exponents;
    }

    /**
     * @brief Estimates the top n Lyapunov exponents as the other compute() does, and tells `observer` how far it has got while it goes.
     *
     * The steps, the paths and the exponents that are returned are those of the other compute(): telling adds a wait for the GPUs and a read of the running products to the end of every
     * `observer.everyIntervals` intervals, and splits the warm-up into stretches, and changes nothing else.
     * @param initialPoint,numIntervals,stepsPerInterval,epsilon,dt,warmupSteps,norm As in the other compute().
     * @param observer Told how far the warm-up has got, and the exponents that the intervals done give.
     * @return The exponents, as the other compute() returns them.
     * @throws std::invalid_argument if numIntervals or stepsPerInterval is zero, or observer.everyIntervals is.
     * @throws std::runtime_error if the reference path is not finite after a stretch of the warm-up, which is looked at after every kMostWarmUpStepsBetweenLooks steps and after each telling; or if an exponent is not finite, which a norm that measures a deviation as zero length produces; a telling finds it as soon as it is made.
     * @throws whatever a callback of the observer throws, unchanged.
     */
    std::vector<Real> compute(const Vec<Real>& initialPoint, size_t numIntervals, size_t stepsPerInterval, Real epsilon, Real dt, size_t warmupSteps,
                              const Norm<Real>& norm, const LyapunovObserver<Real>& observer) const {
        return measure(initialPoint, numIntervals, stepsPerInterval, epsilon, dt, warmupSteps, norm, &observer, nullptr).exponents;
    }

    /**
     * @brief Estimates the top n Lyapunov exponents as the other compute() functions do, with what they leave out: whether the measurement may end before its last interval, and how far it went.
     *
     * The steps, the paths and the exponents are those of compute(), told to `observer` if there is one. With a `rule` the estimates are looked at as the class comment says and the
     * measurement ends once they have settled; without one it takes every interval, and the result is what the other compute() functions return, with the intervals taken.
     * @param initialPoint,numIntervals,stepsPerInterval,epsilon,dt,warmupSteps,norm As in the other compute() functions, except that numIntervals is the most intervals that are taken.
     * @param observer Told how far the warm-up has got and the exponents that the intervals done give, or null to tell nobody.
     * @param rule When the estimates have settled, or null to take every interval.
     * @return The exponents that the intervals taken give, how many were taken, and, with a rule, by how much the latest estimates differ and which exponents settled.
     * @throws std::invalid_argument if numIntervals or stepsPerInterval is zero, observer->everyIntervals is, the rule is not usable (SettlingRule::requireUsable()), or the rule needs more
     *         intervals to settle than numIntervals.
     * @throws std::runtime_error as the other compute() functions.
     * @throws whatever a callback of the observer throws, unchanged.
     */
    LyapunovEstimate<Real> measure(const Vec<Real>& initialPoint, size_t numIntervals, size_t stepsPerInterval, Real epsilon, Real dt, size_t warmupSteps, const Norm<Real>& norm,
                                   const LyapunovObserver<Real>* observer, const SettlingRule* rule) const {
        requireSomeSteps(numIntervals, stepsPerInterval, observer);
        std::optional<SettledEstimates<Real>> settling = settlingOf(rule, numIntervals);
        startMeasuring(initialPoint, numIntervals, stepsPerInterval, epsilon, dt, warmupSteps, norm, observer);
        const size_t intervalsDone = runIntervals(numIntervals, stepsPerInterval, norm, observer, settling);
        return estimateAfter(intervalsDone, numIntervals, settling);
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
        projectDeviations();
        orthonormalize();
        resetDeviatedPointsAndMeasure(norm);
        hands_.waitForAll(0);
        accumulateGrowth();
        hands_.allWaitFor(0);
    }

    /// @brief Starts the reference path and the deviations, and sets up what every interval needs: the warm-up, the random deviations, epsilon and 1/T for the `numIntervals` that are asked for at most, and the start lengths.
    void startMeasuring(const Vec<Real>& initialPoint, size_t numIntervals, size_t stepsPerInterval, Real epsilon, Real dt, size_t warmupSteps, const Norm<Real>& norm,
                        const LyapunovObserver<Real>* observer) const {
        startReferenceAndDrawDeviations(initialPoint, warmupSteps, stepsPerInterval, observer);
        uploadEpsilonAndInverseTotalTime(epsilon, numIntervals * stepsPerInterval * dt);
        placeStartingPoints();
        measureStartLengths(norm);
        hands_.allWaitFor(0);
    }

    /// @return The estimates that `rule` compares, which are none if `rule` is null.
    /// @throws std::invalid_argument if the rule is not usable, or needs more intervals to settle than `numIntervals`.
    static std::optional<SettledEstimates<Real>> settlingOf(const SettlingRule* rule, size_t numIntervals) {
        if (!rule) return std::nullopt;
        SettledEstimates<Real> settling(*rule);
        requireTheRuleCanSettle(*rule, numIntervals);
        return settling;
    }

    /// @throws std::invalid_argument if `rule` needs more intervals than `numIntervals` before the estimates that it compares are all there, so that it could never end the measurement.
    static void requireTheRuleCanSettle(const SettlingRule& rule, size_t numIntervals) {
        if (rule.fewestIntervalsToSettle() <= numIntervals) return;
        throw std::invalid_argument("The estimates cannot settle in " + std::to_string(numIntervals) + " intervals: the rule compares " + std::to_string(rule.estimatesCompared) + " estimates " +
                                    std::to_string(rule.everyIntervals) + " intervals apart, which takes " + std::to_string(rule.fewestIntervalsToSettle()) + " intervals.");
    }

    /// @return How many intervals were taken: every one of the `numIntervals`, or the intervals up to the one after which `settling`, if there is any, found the estimates settled.
    size_t runIntervals(size_t numIntervals, size_t stepsPerInterval, const Norm<Real>& norm, const LyapunovObserver<Real>* observer, std::optional<SettledEstimates<Real>>& settling) const {
        for (size_t intervalsDone = 1; intervalsDone <= numIntervals; ++intervalsDone) {
            intervalAndTell(intervalsDone, numIntervals, stepsPerInterval, norm, observer);
            if (lookAndFindSettled(intervalsDone, numIntervals, settling)) return intervalsDone;
        }
        return numIntervals;
    }

    /// @brief Runs the interval that is the `intervalsDone`-th, and tells `observer`, if there is one, the exponents that the intervals done give when that is every `observer->everyIntervals`.
    void intervalAndTell(size_t intervalsDone, size_t numIntervals, size_t stepsPerInterval, const Norm<Real>& norm, const LyapunovObserver<Real>* observer) const {
        interval(stepsPerInterval, norm);
        if (observer && intervalsDone % observer->everyIntervals == 0) observer->measured(intervalsDone, exponentsAfter(intervalsDone, numIntervals));
    }

    /// @return Whether the measurement is to end after `intervalsDone` intervals because the estimates have settled: false if there is no rule, or no estimate is kept after this interval; otherwise the
    /// estimate that these intervals give is kept, and the answer is whether the latest ones have settled.
    bool lookAndFindSettled(size_t intervalsDone, size_t numIntervals, std::optional<SettledEstimates<Real>>& settling) const {
        if (!settling || !settling->looksAfter(intervalsDone)) return false;
        settling->add(exponentsAfter(intervalsDone, numIntervals));
        return settling->settled();
    }

    /// @return What the measurement found after `intervalsDone` of the `numIntervals` intervals, which are the last that it took: the exponents, how many intervals, and, if there is a rule, how much the latest estimates differ and whether each settled.
    LyapunovEstimate<Real> estimateAfter(size_t intervalsDone, size_t numIntervals, const std::optional<SettledEstimates<Real>>& settling) const {
        if (!settling) return {exponentsAfter(intervalsDone, numIntervals), intervalsDone, {}, {}};
        return {exponentsAfter(intervalsDone, numIntervals), intervalsDone, settling->spread(), settling->settledNumbers()};
    }

    /// @brief Throws unless there is at least one interval of at least one step, and an observer, if there is one, is told at least every interval.
    static void requireSomeSteps(size_t numIntervals, size_t stepsPerInterval, const LyapunovObserver<Real>* observer) {
        if (numIntervals == 0 || stepsPerInterval == 0) throw std::invalid_argument("There must be at least one interval of at least one step.");
        if (observer && observer->everyIntervals == 0) throw std::invalid_argument("An observer must be told at least every interval.");
    }

    /// @brief Starts the reference path at `initialPoint`, advances it `warmupSteps` steps, telling `observer` after each stretch of them if there is one, and draws random deviations and orthonormalizes them.
    void startReferenceAndDrawDeviations(const Vec<Real>& initialPoint, size_t warmupSteps, size_t stepsPerInterval, const LyapunovObserver<Real>* observer) const {
        referencePoint_.set(initialPoint, hands_[0]);
        warmUpInStretches(warmupSteps, observer ? observer->everyIntervals * stepsPerInterval : warmupSteps, observer);
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex) drawDeviation(exponentIndex);
        orthonormalize();
        hands_.waitForAll(0);
    }

    /// @brief Advances the reference path `warmupSteps` steps, `stretch` at a time, and tells `observer`, if there is one, the steps taken after each stretch.
    void warmUpInStretches(size_t warmupSteps, size_t stretch, const LyapunovObserver<Real>* observer) const {
        for (size_t taken = 0; taken < warmupSteps;) {
            const size_t steps = std::min(stretch, warmupSteps - taken);
            advanceAndLook(steps, taken);
            taken += steps;
            if (observer) tellTheWarmUp(taken, *observer);
        }
    }

    /// @brief Advances the reference path `steps` steps, which come after the `takenBefore` steps of the warm-up that it has taken, and looks at whether it is finite after every kMostWarmUpStepsBetweenLooks of them.
    void advanceAndLook(size_t steps, size_t takenBefore) const {
        for (size_t done = 0; done < steps;) {
            const size_t some = std::min(kMostWarmUpStepsBetweenLooks, steps - done);
            referencePath().advance(some);
            done += some;
            requireFiniteReferencePath(takenBefore + done);
        }
    }

    /// @throws std::runtime_error if the reference path is not finite after `taken` steps of the warm-up: a flow that blows up does this, and no exponent can be measured from there.
    void requireFiniteReferencePath(size_t taken) const {
        const Real length = euclideanLengthOnTheHost(referencePoint_, measuredUnderNorm_.get(0), hands_[0]);
        if (std::isfinite(length)) return;
        throw std::runtime_error("The reference path is not finite after " + std::to_string(taken) + " steps of the warm-up: its length is " + std::to_string(length) +
                                 ". The measurement is stopped, since nothing computed from here on means anything.");
    }

    /// @brief Waits until the steps taken are done, which enqueued steps are not until the GPU has finished them, and tells `observer` that `taken` steps of the warm-up are done.
    void tellTheWarmUp(size_t taken, const LyapunovObserver<Real>& observer) const {
        hands_[0].synch();
        observer.warmedUp(taken);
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

    /// @brief Puts every deviated point at x + epsilon q_i on hand[0].
    void placeStartingPoints() const {
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex) placeDeviatedPoint(exponentIndex, hands_[0]);
    }

    /// @brief Projects deviation `exponentIndex` through the sequence, in place, on `hand`.
    void projectDeviation(size_t exponentIndex, Handle& hand) const {
        Vec<Real> deviation = deviations_.col(exponentIndex);
        sequence_.projection(deviation, hand);
    }

    /// @brief Fills deviation `exponentIndex` with random numbers and projects it through the sequence, both on its own handle.
    void drawDeviation(size_t exponentIndex) const {
        deviations_.col(exponentIndex).fillRandom(&hands_[exponentIndex], exponentIndex);
        projectDeviation(exponentIndex, hands_[exponentIndex]);
    }

    /// @brief Projects every deviation through the sequence, on hand[0], where takeDeviations() formed them.
    void projectDeviations() const {
        for (size_t exponentIndex = 0; exponentIndex < numExponents; ++exponentIndex) projectDeviation(exponentIndex, hands_[0]);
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
    /// @throws std::runtime_error if it is not finite, which a norm that measured a deviation as zero length produces, and so does a path of the flow that became infinite or NaN; the
    ///         message gives the lengths of the last interval, which say which of the two it was.
    Real exponentOfTheProduct(Real product, size_t exponentIndex) const {
        const Real exponent = std::log(product);
        if (std::isfinite(exponent)) return exponent;
        throw std::runtime_error("Exponent " + std::to_string(exponentIndex) + " of " + std::to_string(numExponents) + " is not finite: its running product is " +
                                 std::to_string(product) + ". " + describeTheLastInterval());
    }

    /// @return A sentence that gives each axis's length in the last interval before Gram-Schmidt made it a unit length, and the length that the norm then measured for the unit deviation.
    /// A length of 0 says that a deviation collapsed; a length that is NaN or infinite says that a path of the flow did, since every deviation is a difference of two paths.
    std::string describeTheLastInterval() const {
        std::vector<Real> lengths(numExponents), measured(numExponents);
        gramSchmidtLengths_.get(lengths.data(), hands_[0]);
        measuredUnderNorm_.get(measured.data(), hands_[0]);
        hands_.synch();
        return "In the last interval the deviations were " + listed(lengths) + " long before they were made unit length, and the norm measured the unit deviations as " +
               listed(measured) + ".";
    }

    /// @return The numbers, separated by commas.
    static std::string listed(const std::vector<Real>& numbers) {
        std::ostringstream text;
        for (size_t index = 0; index < numbers.size(); ++index) text << (index == 0 ? "" : ", ") << numbers[index];
        return text.str();
    }

    /// @return The exponents that the first `intervalsDone` of `numIntervals` intervals give. Each running product holds the growth of the intervals done to the power 1/T, with T the time of all
    /// of them, so the logarithm of it is the exponent of those intervals times intervalsDone / numIntervals; this undoes that. Throws as exponentsOfTheProducts() does.
    std::vector<Real> exponentsAfter(size_t intervalsDone, size_t numIntervals) const {
        std::vector<Real> exponents = exponentsOfTheProducts();
        const Real wholeOverPart = static_cast<Real>(numIntervals) / static_cast<Real>(intervalsDone);
        for (Real& exponent : exponents) exponent *= wholeOverPart;
        return exponents;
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
