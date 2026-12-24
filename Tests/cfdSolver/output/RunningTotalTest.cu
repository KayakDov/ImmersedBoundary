/**
 * @file RunningTotalTest.cu
 * @brief GoogleTest verification of RunningTotal and FirstCellZero, the two classes that give the time average and the electric potential their
 * whole-field arithmetic through the library's vector operations, against the same arithmetic done on the host.
 *
 * The values are compared with a small relative tolerance rather than bit for bit: the library's operations may fuse a multiply and an add
 * where the host's arithmetic does not.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "CfdTestHelpers.h"
#include "resources/MachineResources.h"
#include "fields/FirstCellZero.h"
#include "output/RunningTotal.h"

namespace {

/// @return `count` repeatable numbers in (-1, 1), different for each `seed`.
std::vector<double> numbers(size_t count, int seed) {
    std::vector<double> values(count);
    for (size_t i = 0; i < count; ++i) values[i] = std::sin(0.37 * (double)i + 1.9 * seed) * std::cos(0.011 * (double)i * seed + 0.3);
    return values;
}

/// @return The extents and the cell count of the fields these tests use: not a multiple of any block size.
XYZ<int> testExtents() { return XYZ<int>(7, 9, 11); }

/// @return The number of cells of the fields these tests use.
size_t testCount() { return 7 * 9 * 11; }

/// @return A field on `hand`'s GPU that holds `values`, once its upload is done.
GpuField<double> fieldOf(const std::vector<double>& values, Handle& hand) {
    GpuField<double> field = GpuField<double>::allocate(testExtents(), hand);
    field.upload(values, hand);
    return field;
}

/// Expects every cell of `field` to be within a relative 1e-12 of the matching number of `expected`.
void expectCells(const GpuField<double>& field, const std::vector<double>& expected, Handle& hand) {
    const std::vector<double> cells = field.download(hand).cells;
    ASSERT_EQ(cells.size(), expected.size());
    for (size_t i = 0; i < cells.size(); ++i) ASSERT_NEAR(cells[i], expected[i], 1e-12 * (1.0 + std::abs(expected[i]))) << "cell " << i;
}

} // namespace

/// A new total is zero.
TEST(RunningTotalTest, StartsAtZero) {
    Handle hand;
    GpuField<double> like = fieldOf(numbers(testCount(), 1), hand);
    RunningTotal<double> total(like, hand);
    expectCells(total.cells(), std::vector<double>(testCount(), 0.0), hand);
}

/// Each addition brings in its source times its own scale, whatever the scale before it was, and the sources stay as they were.
TEST(RunningTotalTest, AdditionsBringInEachSourceTimesItsOwnScale) {
    Handle hand;
    const std::vector<double> first = numbers(testCount(), 2), second = numbers(testCount(), 3);
    GpuField<double> a = fieldOf(first, hand), b = fieldOf(second, hand);
    RunningTotal<double> total(a, hand);
    total.add(a, 0.25);
    total.add(b, -1.5);
    total.add(a, 3.0);
    std::vector<double> expected(testCount());
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = 0.25 * first[i] - 1.5 * second[i] + 3.0 * first[i];
    expectCells(total.cells(), expected, hand);
    expectCells(a, first, hand);
    expectCells(b, second, hand);
}

/// Multiplying scales the sum so far and later additions are not scaled by it.
TEST(RunningTotalTest, MultiplyingScalesWhatIsThereAndNotWhatComesAfter) {
    Handle hand;
    const std::vector<double> first = numbers(testCount(), 4), second = numbers(testCount(), 5);
    GpuField<double> a = fieldOf(first, hand), b = fieldOf(second, hand);
    RunningTotal<double> total(a, hand);
    total.add(a, 2.0);
    total.multiply(0.5);
    total.add(b, 1.0);
    std::vector<double> expected(testCount());
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = 0.5 * 2.0 * first[i] + second[i];
    expectCells(total.cells(), expected, hand);
}

/// A total updated on the second GPU holds its numbers there and is right.
TEST(RunningTotalTest, ATotalOnTheSecondGpuIsRight) {
    if (resource_estimate::countGpus() < 2) GTEST_SKIP() << "needs two GPUs";
    Handle hand(GpuIndex(1));
    const std::vector<double> values = numbers(testCount(), 6);
    GpuField<double> source = fieldOf(values, hand);
    RunningTotal<double> total(source, hand);
    total.add(source, 4.0);
    total.multiply(0.25);
    EXPECT_EQ(total.cells().gpuIndex(), GpuIndex(1));
    expectCells(total.cells(), values, hand);
}

/// The first cell becomes zero and every other cell moves by the same amount.
TEST(FirstCellZeroTest, TheFirstCellIsZeroAndTheOthersMoveWithIt) {
    Handle hand;
    std::vector<double> values = numbers(testCount(), 7);
    values[0] = 3.25;
    GpuField<double> field = fieldOf(values, hand);
    FirstCellZero<double> shift(hand);
    shift.apply(field);
    std::vector<double> expected(values);
    for (double& value : expected) value -= 3.25;
    expectCells(field, expected, hand);
    EXPECT_EQ(field.download(hand).cells[0], 0.0);
}

/// A second shift changes nothing, because the first cell is already zero.
TEST(FirstCellZeroTest, ShiftingTwiceChangesNothingMore) {
    Handle hand;
    GpuField<double> field = fieldOf(numbers(testCount(), 8), hand);
    FirstCellZero<double> shift(hand);
    shift.apply(field);
    const std::vector<double> once = field.download(hand).cells;
    shift.apply(field);
    expectCells(field, once, hand);
}
