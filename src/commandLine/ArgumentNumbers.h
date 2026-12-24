#ifndef CUDABANDED_COMMANDLINE_ARGUMENTNUMBERS_H
#define CUDABANDED_COMMANDLINE_ARGUMENTNUMBERS_H

/**
 * @file ArgumentNumbers.h
 * @brief Reads the numbers on a command line, and refuses text that is not the number wanted, in a message that names the argument.
 */

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string>

namespace commandLine {

/**
 * @brief The numbers that a program reads from its command line.
 * @tparam Refusal The exception thrown for text that is not the number wanted; it is made from the message, which names the argument.
 */
template<typename Refusal>
struct ArgumentNumbers {
    /**
     * @param name What the number is, for the message: the option or the argument.
     * @param text The text of the number.
     * @return The number in `text`.
     * @throws Refusal if `text` is empty, is not all of it a number, or is infinite or not a number.
     */
    static double numberFrom(const std::string& name, const std::string& text) {
        char* end = nullptr;
        const double value = std::strtod(text.c_str(), &end);
        if (text.empty() || *end != '\0' || !std::isfinite(value)) throw Refusal(name + " needs a number, not \"" + text + "\"");
        return value;
    }

    /**
     * @param name What the number is, for the message.
     * @param text The text of the number; a count may be written as a number such as 5e3.
     * @param least The smallest number that is allowed.
     * @return The whole number in `text`.
     * @throws Refusal if `text` is not a number, or not a whole number of at least `least`.
     */
    static size_t wholeNumberFrom(const std::string& name, const std::string& text, size_t least) {
        const double value = numberFrom(name, text);
        if (value < static_cast<double>(least) || value != std::floor(value))
            throw Refusal(name + " needs a whole number of at least " + std::to_string(least) + ", not \"" + text + "\"");
        return static_cast<size_t>(value);
    }
};

}  // namespace commandLine

#endif //CUDABANDED_COMMANDLINE_ARGUMENTNUMBERS_H
