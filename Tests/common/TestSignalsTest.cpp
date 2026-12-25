/**
 * @file TestSignalsTest.cpp
 * @brief Checks that the chaotic orbits of TestSignals.h are, to the last digits, the orbits that strict floating point gives.
 *
 * The tests of the series analysis put bounds on what it finds in these orbits, and a bound is only a statement about an orbit if the orbit
 * is the same on every computer. CMakeLists.txt compiles TestSignals.cpp with strict arithmetic to make it so. The rows below were made
 * that way. Arithmetic that rounds differently makes another orbit, so a row far enough along an orbit tells whether the arithmetic was strict.
 */

#include <gtest/gtest.h>

#include "common/TestSignals.h"

using test_signals::lorenzSeries;
using test_signals::roesslerSeries;

namespace {

constexpr double kSameToTheRounding = 1e-9;  ///< A million times the rounding of numbers of this size, and far less than another rounding does to a chaotic orbit.

/// What to say when an orbit is not the one that strict arithmetic gives.
constexpr const char* kWhatToDo =
    "TestSignals.cpp has to be compiled with strict floating point: -ffp-contract=off and no fast math, or -ffp-model=strict for the Clang and Intel compilers. "
    "CMakeLists.txt gives it these options after the others; look at the compile line of TestSignals.cpp. Until it has them, the Lorenz and Roessler orbits "
    "of the series tests are other orbits on this computer than on the others.";

/// Expects row `row` of the series to be (`x`, `y`, `z`), and says what to do about it, once, if it is not.
void expectRow(const RecordedSeries& series, size_t row, double x, double y, double z) {
    ASSERT_NEAR(series.signal(0)[row], x, kSameToTheRounding) << kWhatToDo;
    EXPECT_NEAR(series.signal(1)[row], y, kSameToTheRounding);
    EXPECT_NEAR(series.signal(2)[row], z, kSameToTheRounding);
}

}  // namespace

/// The orbit settles for 50 time units and row 1500 is 15 more; a Lorenz orbit grows a difference of 1e-16 to the size of the attractor in about 40.
TEST(TestSignalsTest, TheLorenzOrbitIsTheOneThatStrictArithmeticGives) {
    expectRow(lorenzSeries(1501, 0.01), 1500, 4.6645091223756774, 6.9968560887292472, 17.02464223412581);
}

/// The orbit settles for 300 time units and row 20000 is 1000 more; a Roessler orbit grows a difference of 1e-16 to the size of the attractor in about 500.
TEST(TestSignalsTest, TheRoesslerOrbitIsTheOneThatStrictArithmeticGives) {
    expectRow(roesslerSeries(20001, 0.05), 20000, 3.4070362762021706, 3.0033318340452069, 0.11840742954714671);
}

/// A series starts its clock at 1000, and its rows are `step` apart.
TEST(TestSignalsTest, TheClockOfASeriesStartsAt1000) {
    const RecordedSeries series = lorenzSeries(1501, 0.01);
    EXPECT_DOUBLE_EQ(series.times().front(), 1000.0);
    EXPECT_NEAR(series.times()[1500], 1015.0, 1e-9);
}
