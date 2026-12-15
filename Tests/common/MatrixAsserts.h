/**
 * @file MatrixAsserts.h
 * @brief Assertions that compare device matrices, shared by the tests of the matrix classes.
 */
#ifndef CUDABANDED_TESTS_MATRIXASSERTS_H
#define CUDABANDED_TESTS_MATRIXASSERTS_H

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <vector>

#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/handle.h"

/**
 * @brief Asserts that two device matrices have the same shape and that every entry of A is within tol of the matching entry of B.
 *
 * Copies both matrices to the host and waits for the copies. A failure names the row and column of the first entry that differs.
 *
 * @tparam T The element type.
 * @param A The matrix under test.
 * @param B The expected matrix.
 * @param hand The handle whose stream carries the copies.
 * @param tol The largest allowed absolute difference.
 */
template<typename T>
void expectMatrixNear(const Mat<T>& A, const Mat<T>& B, Handle& hand, T tol = 1e-6) {
    ASSERT_EQ(A._rows, B._rows);
    ASSERT_EQ(A._cols, B._cols);

    std::vector<T> aCpu(A.size(), 0), bCpu(B.size(), 0);
    A.get(aCpu.data(), hand);
    B.get(bCpu.data(), hand);

    cudaStreamSynchronize(hand);

    for (size_t i = 0; i < aCpu.size(); i++)
        ASSERT_NEAR(aCpu[i], bCpu[i], tol) << "Mismatch at (" << i % A._rows << "," << i / A._rows << ")";
}

#endif // CUDABANDED_TESTS_MATRIXASSERTS_H
