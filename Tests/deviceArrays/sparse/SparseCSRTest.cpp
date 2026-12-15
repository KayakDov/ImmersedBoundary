/**
 * @file SparseCSRTest.cpp
 * @brief Tests for SparseCSR (src/deviceArrays/headers/sparse/SparseCSR.h): creating a matrix from host arrays.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/MatrixAsserts.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/handle.h"
#include "deviceArrays/headers/sparse/SparseCSR.h"

using Csr = SparseCSR<double, int32_t>;

/**
 * @brief Copies a sparse matrix into a new dense matrix.
 *
 * @param csr The sparse matrix.
 * @param hand The handle whose stream carries the copy.
 * @return A dense matrix with the shape and the entries of csr.
 */
static Mat<double> densified(const Csr& csr, Handle& hand) {
    auto dense = Mat<double>::create(csr.rows, csr.cols, hand);
    csr.getDense(dense, hand);
    return dense;
}

/**
 * @brief The 2 by 3 matrix
 *
 *     1 0 2
 *     0 3 0
 *
 * as CSR host arrays, with the same matrix written out column by column.
 */
struct TwoByThree {
    size_t cols = 3;
    std::vector<double> values = {1.0, 2.0, 3.0};
    std::vector<int32_t> rowOffsets = {0, 2, 3};
    std::vector<int32_t> colInds = {0, 2, 1};
    std::vector<double> denseColumnMajor = {1.0, 0.0, 0.0, 3.0, 2.0, 0.0};
};

/**
 * @brief create from host arrays takes the row count from rowOffsets and the entry count from values.
 */
TEST(SparseCSRCreate, FromHostArraysHasTheShapeOfTheArrays) {
    Handle hand;
    TwoByThree m;
    auto csr = Csr::create(m.cols, m.values, m.rowOffsets, m.colInds, hand);
    EXPECT_EQ(csr.rows, 2u);
    EXPECT_EQ(csr.cols, 3u);
    EXPECT_EQ(csr.values.size(), 3u);
}

/**
 * @brief The device arrays hold the host arrays.
 */
TEST(SparseCSRCreate, FromHostArraysCopiesEveryArray) {
    Handle hand;
    TwoByThree m;
    auto csr = Csr::create(m.cols, m.values, m.rowOffsets, m.colInds, hand);
    EXPECT_EQ(csr.values.toHost(hand), m.values);
    EXPECT_EQ(csr.offsets.toHost(hand), m.rowOffsets);
    EXPECT_EQ(csr.inds.toHost(hand), m.colInds);
}

/**
 * @brief The matrix that comes back out as a dense matrix is the one the arrays describe.
 */
TEST(SparseCSRCreate, FromHostArraysDensifiesToTheSameMatrix) {
    Handle hand;
    TwoByThree m;
    auto csr = Csr::create(m.cols, m.values, m.rowOffsets, m.colInds, hand);
    EXPECT_EQ(densified(csr, hand).toHost(hand), m.denseColumnMajor);
}

/**
 * @brief create from host arrays gives the same matrix as allocating with create(nnz, rows, cols) and then calling set.
 */
TEST(SparseCSRCreate, FromHostArraysMatchesAllocateThenSet) {
    Handle hand;
    TwoByThree m;
    auto allocated = Csr::create(m.values.size(), 2, m.cols, hand);
    allocated.set(m.rowOffsets.data(), m.colInds.data(), m.values.data(), hand);
    auto fromHost = Csr::create(m.cols, m.values, m.rowOffsets, m.colInds, hand);
    expectMatrixNear(densified(fromHost, hand), densified(allocated, hand), hand);
}

/**
 * @brief rowOffsets has rows + 1 entries, so an empty one cannot describe a matrix.
 */
TEST(SparseCSRCreate, FromHostArraysThrowsWhenRowOffsetsIsEmpty) {
    Handle hand;
    TwoByThree m;
    const std::vector<int32_t> noOffsets;
    EXPECT_THROW(Csr::create(m.cols, m.values, noOffsets, m.colInds, hand), std::invalid_argument);
}

/**
 * @brief Every value needs a column index, so arrays of different lengths are rejected.
 */
TEST(SparseCSRCreate, FromHostArraysThrowsWhenColIndsAndValuesDifferInLength) {
    Handle hand;
    TwoByThree m;
    const std::vector<int32_t> twoColInds = {0, 2};
    EXPECT_THROW(Csr::create(m.cols, m.values, m.rowOffsets, twoColInds, hand), std::invalid_argument);
}
