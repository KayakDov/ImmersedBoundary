/**
 * @file MatTest.cpp
 * @brief Tests for Mat (src/deviceArrays/headers/Mat.h): transpose and the create methods that take host values.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/MatrixAsserts.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/handle.h"

TEST(CudaWrapper, tranpose) {
    using Real = double;
    Handle hand;
    size_t rows = 2, cols = 3;
    std::vector<Real> host = {1, 2, 3, 4, 5, 6};
    std::vector<Real> tranpose = {1, 3, 5, 2, 4, 6};
    auto a = Mat<Real>::create(rows, cols, hand);
    auto aT = Mat<Real>::create(cols, rows, hand);
    auto aTFromHost = Mat<Real>::create(cols, rows, hand);

    a.set(host.data(), hand);
    aTFromHost.set(tranpose.data(), hand);

    a.transpose(aT, hand);

    expectMatrixNear(aT, aTFromHost, hand);
}

/**
 * @brief create(std::vector, rows, Handle&) takes the values column by column and sets the column count from the length.
 */
TEST(MatCreate, FromVectorIsColumnMajor) {
    Handle hand;
    auto mat = Mat<double>::create(std::vector<double>{1, 2, 3, 4, 5, 6}, 2, hand);
    ASSERT_EQ(mat._rows, 2u);
    ASSERT_EQ(mat._cols, 3u);
    EXPECT_EQ(mat.col(1).toHost(hand), (std::vector<double>{3, 4}));
}

/**
 * @brief The matrix holds the values in the order they were given.
 */
TEST(MatCreate, FromVectorHoldsEveryValueInOrder) {
    Handle hand;
    const std::vector<double> values = {1, 2, 3, 4, 5, 6, 7, 8};
    EXPECT_EQ(Mat<double>::create(values, 4, hand).toHost(hand), values);
}

/**
 * @brief create from a vector gives the same matrix as allocating and then calling set.
 */
TEST(MatCreate, FromVectorMatchesAllocateThenSet) {
    Handle hand;
    const std::vector<double> values = {1, 2, 3, 4, 5, 6};
    auto allocated = Mat<double>::create(3, 2, hand);
    allocated.set(values.data(), hand);
    expectMatrixNear(Mat<double>::create(values, 3, hand), allocated, hand);
}

/**
 * @brief A vector that is one column long makes a matrix with one column.
 */
TEST(MatCreate, FromVectorWithAsManyRowsAsValuesIsOneColumn) {
    Handle hand;
    auto mat = Mat<double>::create(std::vector<double>{1, 2, 3}, 3, hand);
    EXPECT_EQ(mat._cols, 1u);
}

/**
 * @brief The values must fill whole columns: five values do not fit two rows.
 */
TEST(MatCreate, FromVectorThrowsWhenTheLastColumnWouldBePartial) {
    Handle hand;
    const std::vector<double> fiveValues(5, 1.0);
    EXPECT_THROW(Mat<double>::create(fiveValues, 2, hand), std::invalid_argument);
}

/**
 * @brief A matrix cannot have zero rows.
 */
TEST(MatCreate, FromVectorThrowsForZeroRows) {
    Handle hand;
    const std::vector<double> values(4, 1.0);
    EXPECT_THROW(Mat<double>::create(values, 0, hand), std::invalid_argument);
}

/**
 * @brief createFilled with zero makes every entry zero.
 */
TEST(MatCreateFilled, ZeroFillsEveryEntry) {
    Handle hand;
    auto mat = Mat<double>::createFilled(3, 4, 0.0, hand);
    EXPECT_EQ(mat.toHost(hand), std::vector<double>(12, 0.0));
}

/**
 * @brief createFilled with a nonzero value makes every entry that value, including the ones past the padding of each pitched column.
 */
TEST(MatCreateFilled, NonZeroValueFillsEveryEntry) {
    Handle hand;
    auto mat = Mat<double>::createFilled(3, 4, 1.5, hand);
    EXPECT_EQ(mat.toHost(hand), std::vector<double>(12, 1.5));
}

/**
 * @brief createFilled makes a matrix of the requested shape.
 */
TEST(MatCreateFilled, ShapeIsTheRequestedShape) {
    Handle hand;
    auto mat = Mat<float>::createFilled(5, 7, 1.0f, hand);
    EXPECT_EQ(mat._rows, 5u);
    EXPECT_EQ(mat._cols, 7u);
}
