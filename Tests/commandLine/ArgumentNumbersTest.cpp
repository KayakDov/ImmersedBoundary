/**
 * @file ArgumentNumbersTest.cpp
 * @brief GoogleTest verification of ArgumentNumbers: that it reads the numbers of a command line, and refuses the text that is not the number wanted with the exception
 * that it was given and a message that names the argument. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "commandLine/ArgumentNumbers.h"
#include "common/TextChecks.h"

using test_text::contains;

namespace {

/// @brief What the numbers refuse with in these tests, so that a test can tell it from any other exception.
struct Rejected : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

using Numbers = commandLine::ArgumentNumbers<Rejected>;

/// @return The message that the refusal of `read` carries, or a message that says that the text was accepted.
template<typename Read>
std::string refusalOf(Read read) {
    std::string message = "the text was accepted";
    try { read(); } catch (const Rejected& refusal) { message = refusal.what(); }
    return message;
}

/// @return The message that the refusal of `text` as a whole number of at least `least` carries, or a message that says that the text was accepted.
std::string wholeNumberRefusal(const std::string& text, size_t least) {
    return refusalOf([&] { Numbers::wholeNumberFrom("--windows", text, least); });
}

}  // namespace

/// A number is read whole from the text, with a sign, a fraction and an exponent.
TEST(ArgumentNumbersTest, ANumberIsReadFromItsText) {
    EXPECT_EQ(Numbers::numberFrom("x", "2.5"), 2.5);
    EXPECT_EQ(Numbers::numberFrom("x", "-1e-3"), -1e-3);
    EXPECT_EQ(Numbers::numberFrom("x", "0"), 0.0);
}

/// Text that is not all of it a finite number is refused, and the message gives the name of the argument and the text.
TEST(ArgumentNumbersTest, TextThatIsNotANumberIsRefusedByName) {
    for (const std::string text : {"", "two", "1x", "1 2", "nan", "inf", "-inf"}) {
        const std::string message = refusalOf([&] { Numbers::numberFrom("--delay", text); });
        EXPECT_TRUE(contains(message, "--delay needs a number")) << message;
        EXPECT_TRUE(contains(message, "\"" + text + "\"")) << message;
    }
}

/// A count may be written as a number such as 5e3, and a count at the least that is allowed is accepted.
TEST(ArgumentNumbersTest, AWholeNumberMayBeWrittenAsANumber) {
    EXPECT_EQ(Numbers::wholeNumberFrom("x", "5e3", 1), 5000u);
    EXPECT_EQ(Numbers::wholeNumberFrom("x", "7", 7), 7u);
    EXPECT_EQ(Numbers::wholeNumberFrom("x", "0", 0), 0u);
}

/// A number below the least, or with a fraction, is refused, and the message gives the least.
TEST(ArgumentNumbersTest, ANumberBelowTheLeastOrWithAFractionIsRefused) {
    const std::vector<std::pair<std::string, size_t>> unusable = {{"0", 1}, {"-1", 0}, {"2.5", 0}, {"999", 1000}};
    for (const auto& [text, least] : unusable) {
        const std::string message = wholeNumberRefusal(text, least);
        EXPECT_TRUE(contains(message, "--windows needs a whole number of at least " + std::to_string(least))) << message;
    }
}

/// A count that is not a number at all is refused as a number, which is what it is.
TEST(ArgumentNumbersTest, ACountThatIsNotANumberIsRefusedAsANumber) {
    EXPECT_TRUE(contains(refusalOf([] { Numbers::wholeNumberFrom("--threads", "many", 1); }), "--threads needs a number"));
}

/// The exception that is thrown is the one that the numbers were made for, which the caller can catch as itself.
TEST(ArgumentNumbersTest, TheRefusalIsOfTheTypeThatWasAskedFor) {
    EXPECT_THROW(Numbers::numberFrom("x", "no"), Rejected);
    EXPECT_THROW(Numbers::wholeNumberFrom("x", "-1", 0), Rejected);
}
