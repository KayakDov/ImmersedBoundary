/**
 * @file GpuFieldTest.cu
 * @brief GoogleTest verification of GpuField (src/cfdSolver/fields/GpuField.h): that it holds its cells in order with x fastest, that copies share the memory, and
 * that fields can be assigned and swapped, as the two time levels of a field are, while the Tensor that holds the cells never changes.
 *
 * The tests need a GPU.
 */
#include <gtest/gtest.h>

#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "fields/GpuField.h"

namespace {

/// @return The cell counts that most of the fields of these tests have. The three differ, so a cell placed along the wrong axis shows.
XYZ<int> tallExtents() {
    return XYZ<int>(3, 4, 5);
}

/// @return The cell counts of the smaller field of the tests that swap or assign fields.
XYZ<int> smallExtents() {
    return XYZ<int>(2, 2, 2);
}

/// @return Numbers counting up from `first`, one for each cell of a field with these extents.
std::vector<double> countingFrom(double first, const XYZ<int>& extents) {
    std::vector<double> values(cellCount(extents));
    std::iota(values.begin(), values.end(), first);
    return values;
}

/// @return A field with these extents whose cells hold the numbers counting up from `first`, x fastest.
GpuField<double> countingField(double first, const XYZ<int>& extents, Handle& hand) {
    GpuField<double> field = GpuField<double>::allocate(extents, hand);
    field.upload(countingFrom(first, extents), hand);
    return field;
}

/// @brief Expects the field to hold the numbers counting up from `first`, x fastest.
void expectCounting(const GpuField<double>& field, double first, Handle& hand) {
    EXPECT_EQ(field.download(hand).cells, countingFrom(first, field.extents()));
}

/// @brief Expects the field to have these cell counts along each axis.
void expectExtents(const GpuField<double>& field, const XYZ<int>& wanted) {
    const XYZ<int> held = field.extents();
    EXPECT_EQ(held.x, wanted.x);
    EXPECT_EQ(held.y, wanted.y);
    EXPECT_EQ(held.z, wanted.z);
}

}

/**
 * @brief A new field is all zeros.
 */
TEST(GpuField, AllocatedFieldHoldsZeros) {
    Handle hand;
    const GpuField<double> field = GpuField<double>::allocate(tallExtents(), hand);
    EXPECT_EQ(field.download(hand).cells, std::vector<double>(cellCount(tallExtents()), 0.0));
}

/**
 * @brief Cells uploaded x fastest come back in the order that they went.
 */
TEST(GpuField, UploadedCellsComeBackInTheOrderTheyWent) {
    Handle hand;
    expectCounting(countingField(1.0, tallExtents(), hand), 1.0, hand);
}

/**
 * @brief The first and the last cell are the first and the last number uploaded.
 */
TEST(GpuField, ReadsTheFirstAndTheLastCell) {
    Handle hand;
    const GpuField<double> field = countingField(1.0, tallExtents(), hand);
    EXPECT_EQ(field.read(XYZ<int>(1, 1, 1), hand), 1.0);
    EXPECT_EQ(field.read(XYZ<int>(3, 4, 5), hand), 60.0);
}

/**
 * @brief Cell (2, 3, 4) of a field with 3 by 4 by 5 cells is number 1 + 43 of the numbers uploaded: 43 cells come before it, x fastest, then y, then z.
 */
TEST(GpuField, ReadsACellWhoseThreeIndicesDiffer) {
    Handle hand;
    const GpuField<double> field = countingField(1.0, tallExtents(), hand);
    EXPECT_EQ(field.read(XYZ<int>(2, 3, 4), hand), 44.0);
}

/**
 * @brief A field knows its cell counts and the GPU of the handle that allocated it.
 */
TEST(GpuField, KnowsItsExtentsAndItsGpu) {
    Handle hand;
    const GpuField<double> field = GpuField<double>::allocate(tallExtents(), hand);
    expectExtents(field, tallExtents());
    EXPECT_TRUE(field.gpuIndex() == hand.gpuIndex());
}

/**
 * @brief A copy of a field object is the same memory.
 */
TEST(GpuField, ACopyOfAFieldSharesItsMemory) {
    Handle hand;
    const GpuField<double> field = countingField(1.0, tallExtents(), hand);
    const GpuField<double> copy = field;
    EXPECT_TRUE(copy.sharesMemoryWith(field));
}

/**
 * @brief Two fields that were allocated one after the other are separate memory.
 */
TEST(GpuField, TwoAllocatedFieldsDoNotShareMemory) {
    Handle hand;
    const GpuField<double> first = GpuField<double>::allocate(tallExtents(), hand);
    const GpuField<double> second = GpuField<double>::allocate(tallExtents(), hand);
    EXPECT_FALSE(first.sharesMemoryWith(second));
}

/**
 * @brief Assigning a field makes the field the other's memory, with the other's cell counts.
 */
TEST(GpuField, AssigningAFieldMakesItTheOthersMemory) {
    Handle hand;
    GpuField<double> first = countingField(1.0, tallExtents(), hand);
    const GpuField<double> second = countingField(100.0, smallExtents(), hand);
    first = second;
    EXPECT_TRUE(first.sharesMemoryWith(second));
    expectExtents(first, smallExtents());
}

/**
 * @brief Swapping two fields of different cell counts exchanges their cell counts and their cells, as the time stepper swaps the two levels of a field.
 */
TEST(GpuField, SwappingExchangesExtentsAndCells) {
    Handle hand;
    GpuField<double> first = countingField(1.0, tallExtents(), hand);
    GpuField<double> second = countingField(100.0, smallExtents(), hand);
    std::swap(first, second);
    expectExtents(first, smallExtents());
    expectCounting(first, 100.0, hand);
    expectCounting(second, 1.0, hand);
}

/**
 * @brief An optional field can be set to a copy of a field and emptied, as the copies of fields on other GPUs are.
 */
TEST(GpuField, AnOptionalFieldHoldsACopyAndIsEmptied) {
    Handle hand;
    const GpuField<double> source = countingField(1.0, tallExtents(), hand);
    std::optional<GpuField<double>> held;
    held = source;
    EXPECT_TRUE(held->sharesMemoryWith(source));
    held.reset();
    EXPECT_FALSE(held.has_value());
}
