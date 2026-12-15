/**
 * @file Mat.h
 * @brief Defines the GPU-backed matrix abstraction and matrix operations.
 * @ingroup device_arrays
 */


#ifndef CUDABANDED_MAT_H
#define CUDABANDED_MAT_H

#include "deviceArrays/headers/GpuArray.h"
#include <memory>
#include <cuda_runtime.h>
#include <cusparse.h>

class Handles;

template<typename T>
void eigenDecompSolver(const T* frontBack, size_t fbLd,
                       const T* leftRight, size_t lrLd,
                       const T* topBottom, size_t tbLd,
                       T* f,               size_t fStride,
                       T* x,               size_t xStride,
                       size_t height,
                       size_t width,
                       size_t depth);

using DnMatDescrPtr = std::shared_ptr<std::remove_pointer<cusparseDnMatDescr_t>::type>;
/**
 * @brief Abstract base class for GPU-backed matrices.
 *
 * Inherits from GpuArray<T> and provides additional matrix operations:
 * multiplication, addition/subtraction, transposition, submatrix extraction,
 * column/row access, and normalization. Designed to work with CUDA streams and
 * optional Handle objects.
 *
 * @tparam T Type of elements in the matrix (e.g., float, double, int).
 */
template <typename T>
class Mat : public GpuArray<T> {
    friend Tensor<T>;
    friend void eigenDecompSolver<T>(const T* frontBack,  size_t fbLd,
                       const T* leftRight,  size_t lrLd,
                       const T* topBottom,  size_t tbLd,
                       T* f,                size_t fStride,
                       T* x,                size_t xStride,
                       size_t height,
                       size_t width,
                       size_t depth);
    friend Vec<T>;

    mutable DnMatDescrPtr dnMatDescr;
protected:

    /**
     * A pointer to the desired element.
     * @param row
     * @param col
     * @return a pointer to the desired element.
     */
    GpuPointer<T> offset(size_t row, size_t col);

    GpuPointer<T> offset(size_t row, size_t col) const;

public:
    using GpuArray<T>::mult;
    using GpuArray<T>::row;
    using GpuArray<T>::col;
    using GpuArray<T>::add;
    using GpuArray<T>::set;
    using GpuArray<T>::get;

    /**
     * @brief Protected constructor. Use static create() method or derived classes.
     * @param rows Number of rows in the matrix.
     * @param cols Number of columns in the matrix.
     * @param ld Leading dimension of the matrix.
     * @param _ptr Shared pointer to device memory for the matrix.
     */
    Mat(size_t rows, size_t cols, size_t ld, GpuPointer<T> _ptr, bool initDescr = false);

    /**
     * @brief Retrieves or creates a target matrix with the specified dimensions.
     *
     * This method either uses an existing `Mat<T>` pointer if provided or creates
     * a new `Mat<T>` instance with the given dimensions. The newly created
     * `Mat<T>` instance is managed through a unique pointer and returned to the caller.
     *
     * @param rows The number of rows for the target matrix.
     * @param cols The number of columns for the target matrix.
     * @param result A pointer to an existing `Mat<T>` instance. If not null, this
     *               instance will be used directly.
     * @param out_ptr_unique A unique pointer to manage the newly created `Mat<T>` instance,
     *                       if no existing matrix (`result`) is provided.
     *
     * @return A pointer to the target `Mat<T>` matrix, either an existing instance
     *         (`result`) or a newly created one.
     */
    static Mat<T> *_get_or_create_target(size_t rows, size_t cols, Mat<T> *result, Handle& hand, std::unique_ptr<Mat<T>> &out_ptr_unique);

    /**
     * @copydoc GpuArray::size
     */
    [[nodiscard]] size_t size() const override;
    /**
     * @copydoc GpuArray::bytes
     */
    [[nodiscard]] size_t bytes() const override;
    /**
     * @copydoc GpuArray::set
     */
    void set(const T *src, size_t srcLd, Handle &handle) override;
    /**
     * @copydoc GpuArray::get
     */
    void get(T * dst, size_t ld, Handle &handle) const override;
    /**
     * @copydoc GpuArray::set
     */
    void set(const GpuArray<T>& src, Handle& hand) override;
    /**
     * @copydoc GpuArray::get
     */
    void get(GpuArray<T>& dst, Handle& hand) const override;
    /**
     * @copydoc GpuArray::set
     */
    void set(std::istream &input_stream, bool isText, bool isColMjr, Handle *hand) override;
    /**
     * @copydoc GpuArray::get
     */
    std::ostream &get(std::ostream &output_stream, bool isText, bool printColMajor, Handle &hand) const override;
    /**
     * @brief Access an element of the matrix as a Singleton.
     * @param row Row index.
     * @param col Column index.
     * @return Singleton wrapping the element at (row, col).
     */
    Singleton<T> get(size_t row, size_t col);
    /**
     * @brief Multiply this matrix with another matrix (result in new matrix or optional output).
     * @param other Matrix to multiply with.
     * @param result Optional pre-allocated matrix to add to and store the result.
     * @param handle Optional Handle object for GPU streams.
     * @param alpha Optional scalar multiplier for this matrix.
     * @param beta Optional scalar multiplier for the result matrix.
     * @param transposeA Whether to transpose this matrix.
     * @param transposeB Whether to transpose the other matrix.
     * @return New matrix representing the result of multiplication.
     */
    virtual Mat<T> mult(const Mat<T>& other, Mat<T>* result, Handle* handle, const Singleton<T> *alpha, const
                        Singleton<T> *beta, bool transposeA, bool transposeB) const;

    /**
     * default alpha = 1, beta = 0.
     * @copydoc GpuArray::mult
     */
    virtual Mat<T> mult(const Mat<T>& other, Mat<T>* result, Handle* handle,  bool transposeA, bool transposeB) const;
    /**
     * @brief Multiply this matrix with a vector.
     * @copydoc GpuArray::mult
     */
    virtual void mult(const Vec<T> &other, Vec<T> &result, Handle *handle, const Singleton<T> *alpha, const Singleton<T> *beta, bool
                      transpose) const;
    /**
     * @brief Multiply this matrix with a vector (operator overload).
     * @copydoc Mat::mult(const Vec<T>&, Vec<T>*, Handle*, const Singleton<T>*, const Singleton<T>*, bool) const
     */
    virtual Vec<T> operator*(const Vec<T>& other) const;

    /**
     * @brief Multiply this matrix with another matrix (operator overload).
     * @copydoc Mat::mult
     */
    virtual Mat<T> operator*(const Mat<T>& other) const;

    /**
     * @brief Add another matrix to this one.
     */
    virtual Mat<T> plus(const Mat<T>& x, Mat<T>* result, const Singleton<T>* alpha, const Singleton<T>* beta, bool transposeA, bool transposeB, Handle* handle);

    /**
     * @brief Subtract another matrix from this one.
     */
    virtual Mat<T> minus(const Mat<T>& x, Mat<T>* result, const Singleton<T>* alpha, const Singleton<T>* beta , bool transposeA, bool transposeB, Handle* handle);

    /**
     * @brief Multiply this matrix by a scalar in-place.
     */
    virtual void mult(const Singleton<T>& alpha, Handle* handle);

    /**
     * Writes the transpose of this matrix into result.
     * @param result The matrix that receives the transpose.  It must already be allocated with this
     * matrix's columns as its rows and this matrix's rows as its columns.
     * @param handle The CUDA handle to run on.
     */
    void transpose(Mat<T>& result, Handle &handle) const;

    /**
     * @brief Transposes this matrix in place, optionally using pre-allocated memory.
     * @note Only square matrices are supported; other shapes throw std::runtime_error.
     *       For non-square matrices use transpose(Mat&, Handle&).
     */
    virtual void transpose(Handle* handle, Mat<T>* preAllocatedMem);

    /**
     * @brief Static factory method to create a new matrix.
     * @param rows Number of rows.
     * @param cols Number of columns.
     * @return New Mat<T> instance with allocated GPU memory.
     */
    static Mat<T> create(size_t rows, size_t cols, Handle& hand, bool initDescr = false);

    /**
     * @brief Creates a matrix holding a copy of host values.
     *
     * The values are column-major: the first rows values are the first column,
     * the next rows values are the second, and so on, which is the layout
     * set(const T*, Handle&) reads. The column count is
     * columnMajorValues.size() / rows. Allocates, then copies on hand's
     * stream; the vector may be destroyed as soon as this returns, provided it
     * is in pageable host memory, as a std::vector's is by default.
     *
     * @param columnMajorValues The entries, column by column.
     * @param rows Number of rows.
     * @param hand The handle whose stream carries the allocation and the copy.
     * @return A new Mat<T> that owns its memory.
     * @throws std::invalid_argument if rows is zero or does not divide
     *         columnMajorValues.size().
     */
    static Mat<T> create(const std::vector<T>& columnMajorValues, size_t rows, Handle& hand);

    /**
     * @brief Creates a matrix with every entry set to one value.
     *
     * @param rows Number of rows.
     * @param cols Number of columns.
     * @param value The value of every entry.
     * @param hand The handle whose stream carries the allocation and the fill.
     * @return A new Mat<T> that owns its memory.
     */
    static Mat<T> createFilled(size_t rows, size_t cols, T value, Handle& hand);

    /**
     * @brief Static factory method to create a new matrix.
     * @param rows Number of rows.
     * @param cols Number of columns.
     * @param ld The distance between the first elements of each column.
     * @param devicePointer The created matrix will not handle memory management if created with this pointer.
     * @return New Mat<T> instance with allocated GPU memory.
     */
    static Mat<T> create(size_t rows, size_t cols, size_t ld, Handle &hand, GpuPointer<T> devicePointer);

    /**
     * @brief Static factory method to create an empty matrix.
     *
     * @return A Mat<T> with zero rows, zero columns, zero leading dimension,
     *         and a null device pointer.
     *
     * @note No GPU memory is allocated.
     */
    static Mat<T> empty();


    /**
     * @brief Extract a submatrix from this matrix.
     * @param startRow Row index of top-left corner.
     * @param startCol Column index of top-left corner.
     * @param height Number of rows in the submatrix.
     * @param width Number of columns in the submatrix.
     * @return Submatrix as a new Mat<T>.
     */
    [[nodiscard]] virtual Mat<T> subMat(size_t startRow, size_t startCol, size_t height, size_t width) const;

    /**
     * A square submatrix of this matrix.
     * @param startRow The starting row.
     * @param startCol The starting column.
     * @param dim The height and width.
     * @return A window into this matrix that is a square sub matrix.
     */
    [[nodiscard]] SquareMat<T> sqSubMat(size_t startRow, size_t startCol, size_t dim) const;

    /**
     * Returns the largest square matrix with start indices (0, 0).
     * @return The largest square matrix with start indices (0, 0).
     */
    SquareMat<T> sqSubMatFirstBiggest() const;


    /**
     * @brief Normalize the columns of the matrix, setting a specific row to 1.
     * @param setRowTo1 Index of the row that should be set to 1.
     * @param handle Optional Handle object for GPU streams.
     */
    virtual void normalizeCols(size_t setRowTo1, Handle* handle);

    /**
     * @brief Performs a strided batched matrix–matrix multiplication on the GPU using cuBLAS.
     *
     * Computes, for each batch index i = 0, ..., batchCount-1:
     *
     *      C_i = alpha * op(A_i) * op(B_i) + beta * C_i
     *
     * where:
     *   - op(A_i) = A_i            if transposeA == false
     *               A_i^T          if transposeA == true
     *   - op(B_i) = B_i            if transposeB == false
     *               B_i^T          if transposeB == true
     *
     * The matrices are assumed to be stored in column-major layout (cuBLAS convention).
     * Each successive matrix in the batch is separated in memory by the provided stride.
     *
     * This method dispatches to:
     *   - cublasSgemmStridedBatched  if T = float
     *   - cublasDgemmStridedBatched  if T = double
     *
     * @tparam T Scalar type. Must be float or double.
     *
     * @param a1         Matrix A containing the first matrix in the batch.
     * @param strideA    Distance (in elements, not bytes) between successive A matrices.
     * @param b1         Matrix B containing the first matrix in the batch.
     * @param strideB    Distance (in elements) between successive B matrices.
     * @param c1         Matrix C containing the first output matrix in the batch.
     * @param strideC    Distance (in elements) between successive C matrices.
     * @param transposeA If true, op(A) = A^T; otherwise op(A) = A.
     * @param transposeB If true, op(B) = B^T; otherwise op(B) = B.
     * @param hand       cuBLAS handle wrapper used for dispatch.
     * @param batchCount Number of matrices in the batch.
     * @param alpha      Scalar multiplier applied to A*B.
     * @param beta       Scalar multiplier applied to C.
     *
     * @pre
     *  - All matrices must reside in device memory.
     *  - Leading dimensions (_ld) of a1, b1, and c1 must satisfy cuBLAS requirements.
     *  - Dimensions must satisfy:
     *        op(A): m × k
     *        op(B): k × n
     *        C:     m × n
     *
     *    where:
     *        m = (transposeA ? a1._cols : a1._rows)
     *        n = (transposeB ? b1._rows : b1._cols)
     *        k = (transposeA ? a1._rows : a1._cols)
     *
     * @throws std::invalid_argument if T is not float or double.
     *
     * @note
     *  - Uses column-major ordering (cuBLAS default).
     *  - Strides are expressed in number of elements, not bytes.
     *  - This is more efficient than launching batchCount individual GEMM calls.
     */
    static void batchMult(const Mat &a1, size_t strideA, const Mat &b1,
                          size_t strideB, Mat &c1, size_t strideC,
                          bool transposeA, bool transposeB,
                          Handle &hand, size_t batchCount,
                          const Singleton<T> &alpha, const Singleton<T> &beta);

    /**
     * @brief Retrieves a pointer to the underlying GPU memory data.
     *
     * This method provides access to the raw pointer of the memory allocated in the GPU
     * for the current array instance. The returned pointer can be used for direct read
     * or write operations on the GPU memory.
     *
     * @return A pointer to the GPU memory holding the array's data.
     * The pointer is valid as long as the GpuArray instance remains valid.
     */
    DeviceData2d<T> toKernel2d();
    DeviceData2d<T> toKernel2d() const;

    /**
     * @brief Orthonormalizes the columns of this matrix into @p dst by modified Gram-Schmidt, running one
     *        column per handle so independent work overlaps on the GPU.
     *
     * Column @c j of @p dst is column @c j of this matrix with its components along columns @c 0 .. @c j-1 removed,
     * scaled to length 1.  Column 0 keeps its direction.  The span of the first @c j+1 columns is unchanged for every
     * @c j.
     *
     * @par Buffers
     * @p lengths and @p inverseLengths are caller-allocated device vectors, one entry per column.  They are
     * workspace that this method fills, not inputs, and they are overwritten on every call:
     * - @p lengths: on return, entry @c j is the Euclidean length of column @c j after it was made orthogonal to the
     *   earlier columns and before it was scaled to length 1.  These are the "r" diagonal of a QR factorization, so
     *   they are the numbers to read if you want to know how much each direction stretched.  While the method runs,
     *   entry @c j is also used to hold intermediate dot products.
     * - @p inverseLengths: on return, entry @c j is 1 / @c lengths[j].  It is the scale factor that normalizes the
     *   column, kept so that the final scaling needs no host round trip.
     *
     * Both vectors may be views into a larger buffer (a sub-vector of a Singleton pool, say).  Nothing else in them is
     * touched.  No memory is allocated.
     *
     * @par Aliasing
     * @p dst may be the same matrix as this one, which orthonormalizes in place.  Otherwise @p dst must not overlap
     * this matrix.  @p lengths and @p inverseLengths must not overlap each other or the matrices.
     *
     * @par Handles and ordering
     * Column @c j is processed on @c hands[j].  Nothing blocks the host.
     * - On entry: this matrix must be ready on @c hands[0], meaning everything that produced it was enqueued on
     *   @c hands[0] or already waited for there.  Every other handle waits for @c hands[0] inside this method.
     * - On return: column @c j of @p dst, @c lengths[j] and @c inverseLengths[j] are ready on @c hands[j] only.  A
     *   caller that reads them on another handle must make that handle wait for @c hands[j] first, and one that
     *   reads them on the host must call @c hands[j].synch().  @c hands.waitForAll(0) makes handle 0 wait for all of
     *   them.
     *
     * @par Cost
     * @c cols * (cols - 1) / 2 projections, each a dot product and an axpy, plus @c cols norms and scalings.
     * Different columns' projections overlap only where the order allows it: column @c j must wait for each earlier
     * column's finished length.
     *
     * @param[out] dst            Receives the orthonormal columns.  Same dimensions as this matrix.
     * @param[out] lengths        Buffer for the pre-normalization column lengths; see above.  At least @c cols
     *                            entries.
     * @param[out] inverseLengths Buffer for the reciprocals of @p lengths; see above.  At least @c cols entries.
     * @param      hands          The handles to run on.  At least @c cols of them.  Column @c j uses @c hands[j].
     *
     * @throws std::invalid_argument if @p dst's dimensions differ from this matrix's, if @p lengths or
     *         @p inverseLengths has fewer than @c cols entries, or if @p hands has fewer than @c cols handles.
     *
     * @note A column that is a linear combination of the earlier ones has length 0 after projection, so its
     *       @p inverseLengths entry is infinite and the scaled column contains NaN.  The method does not check for
     *       this, because that would force a host synchronization.
     *
     * @warning Columns are orthogonalized against the earlier columns' unnormalized versions, and scaling to length 1
     *          is deferred to the end of the method.  If you read @p dst columns while the method is still enqueued
     *          on other handles, you may see an unscaled column.  Follow the "On return" rule above.
     */
    void gramSchmidt(Mat<T>& dst, Vec<T>& lengths, Vec<T>& inverseLengths, Handles& hands) const;


    /**
     * Calculates the size of the buffer ofr LU decomposition.  This is the number of elements of type T.
     * @param hand
     * @return
     */
    template<class Int>
    size_t factorLUBufferSize(Handle &hand);

    /**
     * @brief Performs the in-place LU factorization ($A=LU$) of the current matrix using cuSOLVER's cusolverDnDgetrf.
     * @warning Automatic Memory Management (Leak-Free): If any pointer parameter (hand, reorderRecord, info, or
     *
     * workSpace) is nullptr, the necessary resource is automatically allocated on the device (or handle created),
     * used, and then safely freed upon exit. Pre-allocate parameters to persist or reuse the results.
     * @tparam T The element type (e.g., float, double).
     * @param hand Input/Output Handle: A pointer to an existing Handle (cuSOLVER/cuBLAS handle).
     * @param rowSwaps Input/Output Pivot Array: A device Vec<int32_t> of size N (rows) to store the pivot indices.
     * @param info Input/Output Status Flag: A device Singleton<int32_t> for the status. $0$ is success; $i>0$ means the matrix is singular (zero pivot at index $i$).
     * @param workSpace Input/Output Workspace: A device Vec<T> used as scratch space, sized dynamically via cusolverDnDgetrf_bufferSize.
     * @pre The current matrix (this) must be square ($\text{rows} = \text{cols}$).
     * @post The internal data of the matrix object (this) is overwritten with the L and U factors.
     *
     */
    template<class Int>
    void factorLU(Handle &hand, SimpleArray<Int> &rowSwaps, Singleton<int32_t> &info, SimpleArray<T> &workSpace);

    void initDescr() const;

    cusparseDnMatDescr_t getDescr() const;

    __host__ __device__ operator DeviceData2d<T>();
    __host__ __device__ operator DeviceData2d<T>() const;

    void mult(const BandedMat<T> &banded, Mat<T> &result, Handle& handle, const Singleton<T> alpha, const Singleton<T> beta) const;
};
#endif //CUDABANDED_MAT_H