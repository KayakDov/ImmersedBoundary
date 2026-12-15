/**
 * @file GpuArrayTest.cpp
 * @brief Tests for GpuArray (src/deviceArrays/headers/GpuArray.h), the base class of Vec, Mat and the other device arrays.
 *
 * Covers toHost. The arrays are filled with the older create-then-set pair, so a failure here points at toHost
 * and not at the create methods that take host values.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/handle.h"

/**
 * @brief Allocates a Vec and copies host values into it with set.
 *
 * @tparam T The element type.
 * @param values The values to upload.
 * @param hand The handle whose stream carries the allocation and the copy.
 * @return A Vec holding values.
 */
template<typename T>
static Vec<T> uploadedVec(const std::vector<T>& values, Handle& hand) {
    auto vec = Vec<T>::create(values.size(), hand);
    vec.set(values.data(), hand);
    return vec;
}

/**
 * @brief toHost returns every element of a vector, in order.
 */
TEST(GpuArrayToHost, VectorComesBackInOrder) {
    Handle hand;
    const std::vector<double> values = {4.0, -1.5, 0.0, 9.25, 3.0};
    EXPECT_EQ(uploadedVec(values, hand).toHost(hand), values);
}

/**
 * @brief toHost works for an integer element type.
 */
TEST(GpuArrayToHost, IntegerVectorComesBackInOrder) {
    Handle hand;
    const std::vector<int32_t> values = {-7, 0, 12, 99};
    EXPECT_EQ(uploadedVec(values, hand).toHost(hand), values);
}

/**
 * @brief toHost on a matrix returns rows * cols values, column by column, without the padding that pitched allocation adds.
 */
TEST(GpuArrayToHost, MatrixComesBackColumnMajorWithoutPadding) {
    Handle hand;
    const std::vector<double> values = {1, 2, 3, 4, 5, 6};
    auto mat = Mat<double>::create(3, 2, hand);
    mat.set(values.data(), hand);
    EXPECT_EQ(mat.toHost(hand), values);
}

/**
 * @brief toHost on one column of a matrix returns just that column.
 */
TEST(GpuArrayToHost, ColumnOfAMatrixComesBackAlone) {
    Handle hand;
    const std::vector<double> values = {1, 2, 3, 4, 5, 6};
    auto mat = Mat<double>::create(3, 2, hand);
    mat.set(values.data(), hand);
    EXPECT_EQ(mat.col(1).toHost(hand), (std::vector<double>{4, 5, 6}));
}

/**
 * @brief The vector toHost returns has size() entries.
 */
TEST(GpuArrayToHost, LengthIsSize) {
    Handle hand;
    auto mat = Mat<float>::create(5, 7, hand);
    EXPECT_EQ(mat.toHost(hand).size(), mat.size());
}
