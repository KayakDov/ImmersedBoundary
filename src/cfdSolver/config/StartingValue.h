/**
 * @file StartingValue.h
 * @ingroup cfd_solver
 * @brief What one field of a fresh run starts from: one number for every cell, a text file that gives each cell its own value, or a distribution that each cell draws its own value from.
 */

#ifndef CFDSOLVER_STARTINGVALUE_H
#define CFDSOLVER_STARTINGVALUE_H

#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "RandomStart.h"

/// @brief What a field starts from: one number that every cell takes, the name of a text file that gives every cell its own value, or a random start that each cell draws its own value from.
class StartingValue {
public:
    /// @param number The value that every cell takes.
    explicit StartingValue(double number) : value_(number) {}

    /**
     * @param fileName The text file that gives each cell its value.
     * @return A start that is read from that file.
     */
    static StartingValue fromFile(std::string fileName) { return StartingValue(Value(std::move(fileName))); }

    /**
     * @param start The distribution that each cell draws its value from.
     * @return A start that is drawn at random.
     */
    static StartingValue fromRandom(RandomStart start) { return StartingValue(Value(std::move(start))); }

    /**
     * @param text What a configuration gives in quotes.
     * @return A random start if the text is written as one, `uniform(low, high)` or `gaussian(mean, standard_deviation)`, and otherwise a start that is read from the file that the text names.
     * @throws std::invalid_argument With the reason, if the text begins like a random start and is not a good one.
     */
    static StartingValue fromText(const std::string& text) {
        if (const std::optional<RandomStart> start = RandomStart::parse(text)) return fromRandom(*start);
        return fromFile(text);
    }

    /// @return Whether every cell takes the same number.
    bool isNumber() const { return std::holds_alternative<double>(value_); }

    /// @return Whether each cell takes its value from a file.
    bool isFile() const { return std::holds_alternative<std::string>(value_); }

    /// @return Whether each cell draws its value at random.
    bool isRandom() const { return std::holds_alternative<RandomStart>(value_); }

    /// @return The value that every cell takes. Only for a start that is a number.
    double number() const { return std::get<double>(value_); }

    /// @return The text file that gives each cell its value. Only for a start that is read from a file.
    const std::string& fileName() const { return std::get<std::string>(value_); }

    /// @return The distribution that each cell draws its value from. Only for a start that is drawn at random.
    const RandomStart& randomStart() const { return std::get<RandomStart>(value_); }

    /// @return What a configuration writes in quotes for a start that is not a number: the name of the file, or the random start as RandomStart::text() writes it.
    std::string text() const { return isFile() ? fileName() : randomStart().text(); }

    /// @return Whether both are the same number, or both name the same file, or both are the same random start.
    bool operator==(const StartingValue& other) const { return value_ == other.value_; }

    /// @return Whether they differ.
    bool operator!=(const StartingValue& other) const { return !(*this == other); }

private:
    using Value = std::variant<double, std::string, RandomStart>;

    /// @param value The number, the file name or the random start.
    explicit StartingValue(Value value) : value_(std::move(value)) {}

    Value value_; ///< The number every cell takes, or the name of the file that gives each cell its value, or the distribution that each cell draws its value from.
};

#endif //CFDSOLVER_STARTINGVALUE_H
