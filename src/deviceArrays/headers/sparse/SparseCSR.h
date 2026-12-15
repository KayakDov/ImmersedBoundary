/**
 * @file SparseCSR.h
 * @brief Defines CSR sparse-matrix storage and operations.
 * @ingroup sparse_matrices
 */

#ifndef CUDABANDED_SPARSECSR_H
#define CUDABANDED_SPARSECSR_H
#include "SparseMat.h"
#include <vector>

template <typename Real, typename Int>
class SparseCSR : public SparseMat<Real, Int> {
    //Reminder, in CSR offsets are for rows and inds are for cols.
protected:
    void setDescriptor() override;

public:

    SparseCSR(size_t rows, size_t cols, SimpleArray<Real>& vals, SimpleArray<Int>& rowOffsets, SimpleArray<Int>& colInds);

    static SparseCSR create(size_t nnz, size_t rows, size_t cols, Handle &stream);

    static SparseCSR create(size_t cols, SimpleArray<Real> values, SimpleArray<Int> rowOffsets, SimpleArray<Int> colInds);

    /**
     * @brief Creates a CSR matrix holding a copy of host arrays.
     *
     * @param cols Number of columns.
     * @param values The nonzero values, row by row.
     * @param rowOffsets rows + 1 offsets into values. The row count is rowOffsets.size() - 1.
     * @param colInds The column of each nonzero; the same length as values.
     * @param handle The handle whose stream carries the allocations and copies.
     * @throws std::invalid_argument if rowOffsets is empty or colInds and values differ in length.
     */
    static SparseCSR create(size_t cols, const std::vector<Real>& values, const std::vector<Int>& rowOffsets, const std::vector<Int>& colInds, Handle& handle);

    std::unique_ptr<SparseMat<Real, Int>> createWithPointer(SimpleArray<Real> vals, SimpleArray<Int> offsets, SimpleArray<Int> inds) const override;
};


#endif //CUDABANDED_SPARSECSR_H
