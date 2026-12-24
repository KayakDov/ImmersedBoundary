/**
 * @file RandomStart.h
 * @ingroup cfd_solver
 * @brief The distribution that the starting values of a field are drawn from when the field starts at random, and the text that a configuration writes it as.
 */

#ifndef CFDSOLVER_RANDOMSTART_H
#define CFDSOLVER_RANDOMSTART_H

#include <optional>
#include <string>

/**
 * @brief A distribution that each cell of a field draws its starting value from, independently of the other cells: `uniform(low, high)` or `gaussian(mean, standard_deviation)`.
 *
 * A configuration writes it as that text, in quotes. Its numbers may be written as they are in a file of starting values, such as 1.0D-06.
 */
class RandomStart {
public:
    /// @brief The shapes that the distribution of a random start may have.
    enum class Shape { Uniform, Gaussian };

    /**
     * @param low The smallest value that a cell can take.
     * @param high The largest value that a cell can take.
     * @return A start in which every value from `low` to `high` is as likely as any other.
     * @throws std::invalid_argument If a number is not finite, or `low` is larger than `high`.
     */
    static RandomStart uniform(double low, double high);

    /**
     * @param mean The value that the cells are scattered around.
     * @param standardDeviation How far they scatter: about two thirds of them lie within one standard deviation of the mean.
     * @return A start whose values follow the bell curve.
     * @throws std::invalid_argument If a number is not finite, or the standard deviation is negative.
     */
    static RandomStart gaussian(double mean, double standardDeviation);

    /**
     * @param text A string of a configuration.
     * @return The start that the text writes, or nothing if the text is not written as one, which is to say if it does not begin with `uniform(` or `gaussian(` in any case of letters.
     * @throws std::invalid_argument With the reason, if the text begins like a random start and is not a good one.
     */
    static std::optional<RandomStart> parse(const std::string& text);

    /// @return The shape of the distribution.
    Shape shape() const { return shape_; }

    /// @return Whether the distribution is uniform.
    bool isUniform() const { return shape_ == Shape::Uniform; }

    /// @return The smallest value of a uniform start; the same number as mean() for a gaussian one, so ask only a uniform start.
    double low() const { return first_; }

    /// @return The largest value of a uniform start; the same number as standardDeviation() for a gaussian one, so ask only a uniform start.
    double high() const { return second_; }

    /// @return The mean of a gaussian start; the same number as low() for a uniform one, so ask only a gaussian start.
    double mean() const { return first_; }

    /// @return The standard deviation of a gaussian start; the same number as high() for a uniform one, so ask only a gaussian start.
    double standardDeviation() const { return second_; }

    /// @return The start as a configuration writes it, such as `uniform(-1e-06, 1e-06)`, each number with up to 15 significant digits; parse() reads it back to the same start if the numbers have no more.
    std::string text() const;

    /// @return Whether both have the same shape and the same two numbers.
    bool operator==(const RandomStart& other) const { return shape_ == other.shape_ && first_ == other.first_ && second_ == other.second_; }

    /// @return Whether they differ.
    bool operator!=(const RandomStart& other) const { return !(*this == other); }

private:
    /// @param shape The shape of the distribution.
    /// @param first The smallest value of a uniform start, or the mean of a gaussian one.
    /// @param second The largest value of a uniform start, or the standard deviation of a gaussian one.
    RandomStart(Shape shape, double first, double second) : shape_(shape), first_(first), second_(second) {}

    Shape shape_;   ///< Uniform or gaussian.
    double first_;  ///< The smallest value of a uniform start, or the mean of a gaussian one.
    double second_; ///< The largest value of a uniform start, or the standard deviation of a gaussian one.
};

#endif //CFDSOLVER_RANDOMSTART_H
