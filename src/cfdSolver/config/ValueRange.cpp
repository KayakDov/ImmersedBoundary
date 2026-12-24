/**
 * @file ValueRange.cpp
 * @ingroup cfd_solver
 * @brief Implementation of ValueRange.h.
 */

#include "ValueRange.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "PlainText.h"

namespace {

using plain_text::numberText;

constexpr const char* kForm = "range(start, stop, step)"; ///< How a range is written, for the refusals.

/// What follows the refusal of a range that gives fewer or more than three numbers.
constexpr const char* kAllThreeHint = "Unlike Python's range, this one needs all three: write range(1, 10, 1) to count up by one.";

/// How far above a whole number of steps the distance from the start to the stop may be, and still be counted as that whole number: the steps are not exact, and a range that is
/// meant to stop short of its stop must not reach it for a rounding error.
constexpr double kRoundingSlack = 1e-9;

/// @return The range as it is written, from its three numbers.
std::string writtenAs(double start, double stop, double step) { return "range(" + numberText(start) + ", " + numberText(stop) + ", " + numberText(step) + ")"; }

/// @return How many steps of `step` it is from `start` to `stop`; negative if the steps lead away from the stop.
double stepsBetween(double start, double stop, double step) { return (stop - start) / step; }

/// @return Why the count from `start` by `step` has no number before `stop`, as the words that follow "has no values: ".
std::string whyThereAreNoValues(double start, double stop, double step) {
    if (start == stop) return "the stop is not one of the numbers, so a range that begins at the stop has none";
    if (step > 0.0) return "it counts up from " + numberText(start) + " and " + numberText(stop) + " is below it; give a negative step to count down";
    return "it counts down from " + numberText(start) + " and " + numberText(stop) + " is above it; give a positive step to count up";
}

/// @throws std::invalid_argument if a number of the range is not finite.
void requireFinite(double start, double stop, double step) {
    if (std::isfinite(start) && std::isfinite(stop) && std::isfinite(step)) return;
    throw std::invalid_argument(writtenAs(start, stop, step) + ": the numbers must be finite.");
}

/// @throws std::invalid_argument if the step is 0.
void requireAStep(double start, double stop, double step) {
    if (step == 0.0) throw std::invalid_argument(writtenAs(start, stop, step) + ": the step must not be 0, because the count would never leave the start.");
}

/// @throws std::invalid_argument if the range has no number: the steps lead away from the stop, or the start is the stop.
void requireSomeValues(double start, double stop, double step) {
    if (stepsBetween(start, stop, step) > 0.0) return;
    throw std::invalid_argument(writtenAs(start, stop, step) + " has no values: " + whyThereAreNoValues(start, stop, step) + ".");
}

/// @throws std::invalid_argument if the range has more numbers than ValueRange::kMostValues.
void requireNotTooMany(double start, double stop, double step) {
    if (stepsBetween(start, stop, step) <= (double)ValueRange::kMostValues) return;
    throw std::invalid_argument(writtenAs(start, stop, step) + " has more than " + std::to_string(ValueRange::kMostValues) + " values.");
}

/// @return How many numbers there are when the stop is `steps` steps from the start: the steps that fall short of it, and one at least.
size_t numbersIn(double steps) { return (size_t)std::max(1.0, std::ceil(steps - kRoundingSlack)); }

/// @return The first `count` numbers of the range, each as text.
std::vector<std::string> namesOfTheFirst(const ValueRange& range, size_t count) {
    std::vector<std::string> names;
    for (size_t index = 0; index < count; ++index) names.push_back(numberText(range.at(index)));
    return names;
}

} // namespace

ValueRange ValueRange::of(double start, double stop, double step) {
    requireFinite(start, stop, step);
    requireAStep(start, stop, step);
    requireSomeValues(start, stop, step);
    requireNotTooMany(start, stop, step);
    return ValueRange(start, stop, step, numbersIn(stepsBetween(start, stop, step)));
}

std::optional<ValueRange> ValueRange::parse(const std::string& text) {
    const std::string spelled = plain_text::trimmed(text);
    if (!plain_text::beginsWithWordAndBracket(plain_text::lowerCase(spelled), "range")) return std::nullopt;
    const std::vector<double> numbers = plain_text::numbersInBrackets(spelled, kForm, 3, kAllThreeHint);
    return of(numbers[0], numbers[1], numbers[2]);
}

double ValueRange::at(size_t index) const {
    if (index >= size_) throw std::out_of_range("number " + std::to_string(index + 1) + " of " + text() + ", which has " + std::to_string(size_));
    return start_ + (double)index * step_;
}

std::string ValueRange::text() const { return writtenAs(start_, stop_, step_); }

std::string ValueRange::valuesText(size_t shown) const {
    const size_t head = size_ <= shown ? size_ : std::max<size_t>(shown, 3) - 1;
    std::vector<std::string> names = namesOfTheFirst(*this, head);
    if (head < size_) names.insert(names.end(), {"...", numberText(at(size_ - 1))});
    return plain_text::commaSeparated(names);
}
