/**
 * @file ValueRange.h
 * @ingroup cfd_solver
 * @brief A range of numbers that a configuration writes as `range(start, stop, step)`, in place of one number, for a constant of the physics that is to be run at many values.
 */

#ifndef CFDSOLVER_VALUERANGE_H
#define CFDSOLVER_VALUERANGE_H

#include <cstddef>
#include <optional>
#include <string>

/**
 * @brief The numbers that `range(start, stop, step)` counts out: start, then start + step, then start + 2 steps, and so on, for as long as the count has not reached stop. The stop is
 * never one of them, even when the steps land on it.
 *
 * It is written as Python writes its range, except that all three numbers are required, and they may have fractions: `range(1, 10, 2)` is 1, 3, 5, 7, 9, and `range(0.5, 2, 0.5)` is
 * 0.5, 1, 1.5. A negative step counts down: `range(5, 0, -2)` is 5, 3, 1. A configuration writes it in quotes, and its numbers may be written as they are in a file of starting
 * values, such as 1.0D-06.
 */
class ValueRange {
public:
    /// @brief The most numbers that a range may count out: as many as a whole number of runs can be.
    static constexpr size_t kMostValues = 2147483647;

    /**
     * @param start The first number.
     * @param stop Where the count ends: the numbers stop short of it.
     * @param step How much each number is above the one before it; negative to count down.
     * @return The range.
     * @throws std::invalid_argument If a number is not finite, the step is 0, the range has no numbers because the step leads away from the stop or the start is the stop, or the range has more than kMostValues numbers.
     */
    static ValueRange of(double start, double stop, double step);

    /**
     * @param text A string of a configuration.
     * @return The range that the text writes, or nothing if the text is not written as one, which is to say if it does not begin with `range(` in any case of letters.
     * @throws std::invalid_argument With the reason, if the text begins like a range and is not a good one.
     */
    static std::optional<ValueRange> parse(const std::string& text);

    /// @return How many numbers the range counts out; at least one.
    size_t size() const { return size_; }

    /// @return The first number, which is the start.
    double first() const { return start_; }

    /// @return Where the count ends, which is not one of the numbers.
    double stop() const { return stop_; }

    /// @return The distance between neighbours; negative for a range that counts down.
    double step() const { return step_; }

    /**
     * @param index Which number, counting from 0.
     * @return The number: the start plus `index` steps.
     * @throws std::out_of_range If `index` is not below size().
     */
    double at(size_t index) const;

    /// @return The range as a configuration writes it, such as `range(1, 10, 2)`, each number with up to 15 significant digits; parse() reads it back to the same range if the numbers have no more.
    std::string text() const;

    /**
     * @param shown The most numbers to write, at least three.
     * @return The numbers, separated by commas: all of them if there are no more than `shown`, and otherwise the first `shown` - 1, then "..." and the last, such as "1, 2, 3, 4, ..., 100".
     */
    std::string valuesText(size_t shown) const;

    /// @return Whether both are the same three numbers.
    bool operator==(const ValueRange& other) const { return start_ == other.start_ && stop_ == other.stop_ && step_ == other.step_; }

    /// @return Whether they differ.
    bool operator!=(const ValueRange& other) const { return !(*this == other); }

private:
    /// @param start The first number.
    /// @param stop Where the count ends.
    /// @param step The distance between neighbours.
    /// @param size How many numbers there are; the caller has checked it.
    ValueRange(double start, double stop, double step, size_t size) : start_(start), stop_(stop), step_(step), size_(size) {}

    double start_;  ///< The first number.
    double stop_;   ///< Where the count ends; not one of the numbers.
    double step_;   ///< The distance between neighbours.
    size_t size_;   ///< How many numbers there are.
};

#endif //CFDSOLVER_VALUERANGE_H
