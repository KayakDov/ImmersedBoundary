/**
 * @file RandomStart.cpp
 * @ingroup cfd_solver
 * @brief Implementation of RandomStart.h.
 */

#include "RandomStart.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "PlainText.h"

namespace {

using plain_text::lowerCase;
using plain_text::numberText;

/// @brief What a configuration writes for one shape: the word before the bracket and the names of the two numbers inside it.
struct ShapeText {
    RandomStart::Shape shape; ///< The shape that the text is for.
    std::string word;         ///< Such as "uniform".
    std::string firstName;    ///< The name of the first number, such as "low".
    std::string secondName;   ///< The name of the second number, such as "high".

    /// @return The form with the names of its numbers, such as "uniform(low, high)".
    std::string form() const { return word + "(" + firstName + ", " + secondName + ")"; }
};

/// @return The text of each shape.
const std::vector<ShapeText>& shapeTexts() {
    static const std::vector<ShapeText> texts = {{RandomStart::Shape::Uniform, "uniform", "low", "high"},
                                                 {RandomStart::Shape::Gaussian, "gaussian", "mean", "standard_deviation"}};
    return texts;
}

/// @return The text of `shape`.
const ShapeText& shapeTextOf(RandomStart::Shape shape) {
    return *std::find_if(shapeTexts().begin(), shapeTexts().end(), [shape](const ShapeText& each) { return each.shape == shape; });
}

/// @return The shape that the text begins as, or nullptr if it begins as none.
const ShapeText* shapeBeginning(const std::string& text) {
    const std::string lower = lowerCase(text);
    for (const ShapeText& shape : shapeTexts())
        if (plain_text::beginsWithWordAndBracket(lower, shape.word)) return &shape;
    return nullptr;
}

/// @return The two numbers that the text gives, in the order of the form of its shape.
std::pair<double, double> twoNumbersIn(const ShapeText& shape, const std::string& text) {
    const std::vector<double> numbers = plain_text::numbersInBrackets(text, shape.form(), 2, "");
    return {numbers[0], numbers[1]};
}

/// @brief Refuses a start that has a number that is not finite.
void requireFinite(const RandomStart& start) {
    if (!std::isfinite(start.low()) || !std::isfinite(start.high())) throw std::invalid_argument(start.text() + ": the numbers must be finite.");
}

}  // namespace

RandomStart RandomStart::uniform(double low, double high) {
    const RandomStart start(Shape::Uniform, low, high);
    requireFinite(start);
    if (low > high) throw std::invalid_argument(start.text() + ": low must not be above high.");
    if (!std::isfinite(high - low)) throw std::invalid_argument(start.text() + ": the range from low to high is too wide.");
    return start;
}

RandomStart RandomStart::gaussian(double mean, double standardDeviation) {
    const RandomStart start(Shape::Gaussian, mean, standardDeviation);
    requireFinite(start);
    if (standardDeviation < 0.0) throw std::invalid_argument(start.text() + ": standard_deviation must not be negative.");
    return start;
}

std::optional<RandomStart> RandomStart::parse(const std::string& text) {
    const std::string spelled = plain_text::trimmed(text);
    const ShapeText* shape = shapeBeginning(spelled);
    if (!shape) return std::nullopt;
    const std::pair<double, double> numbers = twoNumbersIn(*shape, spelled);
    return shape->shape == Shape::Uniform ? uniform(numbers.first, numbers.second) : gaussian(numbers.first, numbers.second);
}

std::string RandomStart::text() const {
    return shapeTextOf(shape_).word + "(" + numberText(first_) + ", " + numberText(second_) + ")";
}
