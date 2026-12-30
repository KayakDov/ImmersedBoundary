/**
 * @file SettledEstimates.h
 * @brief When the running estimates of some numbers have stopped moving, so that a measurement that gives them as it goes may end before its last interval. Nothing here needs a GPU.
 */

#ifndef SETTLED_ESTIMATES_H
#define SETTLED_ESTIMATES_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * @brief When a measurement may end before its last interval: after every `everyIntervals` intervals the estimates of the numbers are kept, and the measurement ends once the latest
 * `estimatesCompared` of them differ by less than `tolerance`, for every number.
 *
 * An estimate that is an average over the intervals done changes by less and less as the intervals add up, whether or not it has reached its value, and a flow that spends a long time in
 * one part of its attractor makes it look settled for as long as that lasts. So the estimates that are compared should span a good part of the run: for a flow whose growth rates vary
 * without a memory, the error of the last estimate is larger than the spread of the latest ones by about the square root of the intervals done over the intervals that they span.
 */
struct SettlingRule {
    size_t everyIntervals;    ///< The intervals between two estimates that are kept; at least 1.
    size_t estimatesCompared; ///< How many of the latest estimates are compared; at least 2.
    double tolerance;         ///< How little the largest and the smallest of the estimates of each number must differ by for them to have settled; above 0, in the units of the numbers.

    /// @throws std::invalid_argument if estimates are not kept after every interval or more, fewer than two are compared, or the tolerance is not a positive number.
    void requireUsable() const {
        if (everyIntervals < 1) throw std::invalid_argument("estimates must be kept at least every interval");
        if (estimatesCompared < 2) throw std::invalid_argument("at least two estimates must be compared to see whether they differ");
        if (!(tolerance > 0.0) || !std::isfinite(tolerance)) throw std::invalid_argument("the tolerance of the estimates must be a positive number");
    }

    /// @return Whether an estimate is kept after `intervalsDone` intervals, which it is after every multiple of everyIntervals.
    bool looksAfter(size_t intervalsDone) const { return intervalsDone % everyIntervals == 0; }

    /// @return The fewest intervals after which the latest estimates that are compared can all be there: estimatesCompared times everyIntervals. A run shorter than this can never settle.
    size_t fewestIntervalsToSettle() const { return estimatesCompared * everyIntervals; }
};

/**
 * @brief The latest few estimates of some numbers, and whether they have settled.
 * @tparam Real The type of the estimates.
 */
template<typename Real>
class SettledEstimates {
public:
    /**
     * @param rule When the estimates have settled; stored as it is.
     * @throws std::invalid_argument as SettlingRule::requireUsable().
     */
    explicit SettledEstimates(const SettlingRule& rule) : rule_(rule) { rule_.requireUsable(); }

    /// @return Whether an estimate is to be kept after `intervalsDone` intervals.
    bool looksAfter(size_t intervalsDone) const { return rule_.looksAfter(intervalsDone); }

    /**
     * @brief Keeps `estimate`, and forgets the oldest one that is held if there are then more than the rule compares.
     * @param estimate One estimate of each number, in the order of the numbers; as many as the first estimate had.
     * @throws std::invalid_argument if it has another count of numbers than the estimates that are held.
     */
    void add(const std::vector<Real>& estimate) {
        requireTheCountOfNumbers(estimate);
        held_.push_back(estimate);
        if (held_.size() > rule_.estimatesCompared) held_.pop_front();
    }

    /// @return Whether there is a number and every number has settled: see settledNumbers().
    bool settled() const {
        const std::vector<bool> each = settledNumbers();
        return !each.empty() && std::all_of(each.begin(), each.end(), [](bool one) { return one; });
    }

    /// @return For each number, whether every estimate that is compared is held and the largest of the estimates of that number less the smallest is below the tolerance; nothing if no estimate is held.
    std::vector<bool> settledNumbers() const {
        std::vector<bool> each;
        for (const double spreadOfOne : spread()) each.push_back(full() && spreadOfOne < rule_.tolerance);
        return each;
    }

    /// @return For each number, the largest of the estimates that are held less the smallest, which is the spread that settledNumbers() judges; nothing if no estimate is held.
    std::vector<double> spread() const {
        std::vector<double> spreads;
        for (size_t index = 0; !held_.empty() && index < held_.front().size(); ++index) spreads.push_back(spreadOf(index));
        return spreads;
    }

private:
    SettlingRule rule_;                   ///< When the estimates have settled.
    std::deque<std::vector<Real>> held_;  ///< The latest estimates, the oldest first.

    /// @throws std::invalid_argument if `estimate` has another count of numbers than the ones that are held.
    void requireTheCountOfNumbers(const std::vector<Real>& estimate) const {
        if (held_.empty() || held_.front().size() == estimate.size()) return;
        throw std::invalid_argument("an estimate of " + std::to_string(estimate.size()) + " numbers cannot be compared with estimates of " + std::to_string(held_.front().size()));
    }

    /// @return The largest of the estimates of number `index` that are held less the smallest.
    double spreadOf(size_t index) const {
        const auto lower = [index](const std::vector<Real>& first, const std::vector<Real>& second) { return first[index] < second[index]; };
        const auto extremes = std::minmax_element(held_.begin(), held_.end(), lower);
        return static_cast<double>((*extremes.second)[index]) - static_cast<double>((*extremes.first)[index]);
    }

    /// @return Whether every estimate that the rule compares is held.
    bool full() const { return held_.size() == rule_.estimatesCompared; }
};

#endif // SETTLED_ESTIMATES_H
