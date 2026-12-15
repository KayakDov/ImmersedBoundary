/**
 * @file Vec.h
 * @brief Defines the Vec class for 1D GPU-stored arrays.
 *
 * This class represents a vector stored in GPU memory and provides methods
 * for element-wise access, arithmetic operations, and multiplication with
 * Mat or Vec objects. It inherits from GpuArray<T>.
 * @ingroup device_arrays
 */

#ifndef CUDABANDED_VEC_H
#define CUDABANDED_VEC_H

#include "deviceArrays/headers/GpuArray.h"


template <typename T> class Mat;
template <typename T> class Tensor;
template<typename T> void eigenDecompSolver(const T* frontBack,  size_t fbLd,
                       const T* leftRight,  size_t lrLd,
                       const T* topBottom,  size_t tbLd,
                       T* f,                size_t fStride,
                       T* x,                size_t xStride,
                       size_t height,
                       size_t width,
                       size_t depth);


/**
 * @class Vec
 * @brief Represents a 1D vector stored on GPU.
 *
 * Vec provides access to vector elements, supports arithmetic operations,
 * and can multiply with matrices or other vectors. It inherits from GpuArray<T>.
 *
 * @tparam T The type of elements (e.g., float, double, int32_t).
 */
template <typename T>
class Vec : public GpuArray<T> {

    using GpuArray<T>::mult;
    using GpuArray<T>::kernelPrep;

    friend Mat<T>;
    friend Tensor<T>;
    friend GpuArray<T>;
    friend void eigenDecompSolver<T>(const T* frontBack,  const size_t fbLd,
                       const T* leftRight,  const size_t lrLd,
                       const T* topBottom,  const size_t tbLd,
                       T* f,                const size_t fStride,
                       T* x,                const size_t xStride,
                       const size_t height,
                       const size_t width,
                       const size_t depth);

protected:
    /**
     * @brief Protected constructor for internal use or friend classes.
     *
     * @param size Length of the vector.
     * @param _ptr Shared pointer to underlying GPU memory.
     * @param stride Stride for elements (for views/subvectors).
     */
    Vec(size_t size, GpuPointer<T> _ptr, size_t stride);

public:

    using GpuArray<T>::col;
    using GpuArray<T>::add;
    using GpuArray<T>::set;
    using GpuArray<T>::get;
    /**
     * @brief Factory method to create a new vector of given length.
     *
     * @param length Number of elements.
     * @param handle Optional CUDA stream.
     * @return Vec<T> instance.
     */
    static Vec<T> create(size_t length, Handle& handle);

    /**
     * @brief Creates a vector holding a copy of host values.
     *
     * Allocates, then copies on handle's stream. values may be destroyed as
     * soon as this returns, provided it is in pageable host memory, as a
     * std::vector's is by default.
     *
     * @param values The entries, in order. The length is values.size().
     * @param handle The handle whose stream carries the allocation and the copy.
     * @return A new Vec<T> that owns its memory.
     */
    static Vec<T> create(const std::vector<T>& values, Handle& handle);

    /**
     * @brief Creates a vector with every entry set to one value.
     *
     * @param length Number of elements.
     * @param value The value of every entry.
     * @param handle The handle whose stream carries the allocation and the fill.
     * @return A new Vec<T> that owns its memory.
     */
    static Vec<T> createFilled(size_t length, T value, Handle& handle);

    /**
     * @brief Factory method to create a new vector of given length.
     *
     * @param length Number of elements.
     * @param stride Stride, in elements, between consecutive logical entries.
     * @param pointer Pointer to device memory. Memory management must be handled externally for vecs created here.
     * @param stream Optional CUDA stream.
     * @return Vec<T> instance.
     */
    static Vec<T> create(size_t length, size_t stride, T* pointer);

    template<typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
    static Vec<const U> create(size_t length, size_t stride, const U* pointer);

    /**
     * @brief Returns a subvector view of this vector.
     *
     * @param offset Starting index.
     * @param length Length of the subvector.
     * @param stride Optional stride between elements.
     * @return Vec<T> representing the subvector.
     */
    Vec<T> subVec(size_t offset, size_t length, size_t stride = 1) const;

    /// @copydoc GpuArray::size
    [[nodiscard]] size_t size() const override;

    /// @copydoc GpuArray::bytes
    [[nodiscard]] size_t bytes() const override;

    /// @copydoc GpuArray::set(const T*, cudaStream_t)
    void set(const T *hostData, size_t stride, Handle &hand) override;

    /// @copydoc GpuArray::get(T*, cudaStream_t) const
    void get(T * hostData, size_t  stride, Handle &hand) const override;

    /// @copydoc GpuArray::set(const GpuArray<T>&, cudaStream_t)
    void set(const GpuArray<T>& src, Handle& hand) override;

    /// @copydoc GpuArray::get(GpuArray<T>&, cudaStream_t) const
    void get(GpuArray<T>& dst, Handle& hand) const override;

    /// @copydoc GpuArray::set(std::istream&, bool, bool, cudaStream_t)
    void set(std::istream &input_stream, bool isText, bool isColMjr, Handle *hand) override;

    /// @copydoc GpuArray::get(std::ostream&, bool, bool, cudaStream_t) const
    std::ostream &get(std::ostream &output_stream, bool isText, bool printColMajor, Handle &hand) const override;

    /// @copydoc GpuArray::fill
    void fill(T val, Handle& stream) override;

    /**
     * @brief Fills this vector with a scalar stored on the device.
     * @param val Device scalar whose value is assigned to each entry.
     * @param stream CUDA stream used for the fill operation.
     */
    void fill(Singleton<T> val, Handle& stream);

    /**
     * @brief Returns a single element as Singleton<T>.
     *
     * @param i Index of the element.
     * @return Singleton<T> representing the element.
     */
    Singleton<T> get(size_t i) const;

    /**
     * @see get(size_t i)
     */
    Singleton<T> operator[](size_t i) const;

    /**
     * @brief Multiply this vector by a matrix and optionally store result.
     *
     * @param other Matrix to multiply with.
     * @param result Optional pointer to store result.
     * @param handle Optional GPU handle for operations.
     * @param alpha Optional scalar multiplier.
     * @param beta Optional scalar addition.
     * @param transpose Whether to transpose this vector.
     * @return Vec<T> result of the multiplication.
     */
    void mult(const Mat<T> &other, Vec &result, Handle *handle = nullptr, const Singleton<T> *alpha = nullptr, const Singleton<T> *beta = nullptr, bool transpose = false) const;

    /**
     * @brief Dot product with another vector.
     *
     * @param other Vector to dot with.
     * @param result Output Singleton<T> for result.
     * @param handle Optional GPU handle.
     * @return Dot product value.
     */
    void mult(const Vec<T>& other, Singleton<T> &result, Handle* handle = nullptr) const;

    /**
     * @brief Computes the Euclidean norm.
     * @param result Device scalar receiving the norm.
     * @param hand CUDA/cuBLAS handle used for the operation.
     */
    void norm(Singleton<T> result, Handle& hand) const;

    /**
     * @brief Operator overload for multiplication with a matrix.
     *
     * @param other Matrix to multiply with.
     * @return Vec<T> result of multiplication.
     */
    Vec<T> operator*(const Mat<T>& other) const;

    /**
     * @brief Adds a scaled vector to this vector.
     *
     * @param x Vector to add.
     * @param alpha Scales x.
     * @param handle Optional GPU handle.
     */
    void add(const Vec<T>& x, const Singleton<T> *alpha, Handle* handle);

    void add(const Vec &other, const Singleton<T> &timesOther, const Singleton<T> &timesThis, cudaStream_t &stream);

    /**
     * @brief Subtracts a scaled vector from this vector.
     *
     * @param x Vector to subtract.
     * @param alpha Scaling factor.
     * @param buffer
     * @param handle Optional GPU handle.
     * @param optionalBuffer
     */
    void subtract(const Vec &x, const Singleton<T> *alpha, Singleton<T> buffer, Handle *handle);

    /**
     * @brief Multiply this vector by a scalar.
     *
     * @param alpha Scalar multiplier.
     * @param handle Optional GPU handle.
     */
    void mult(const Singleton<T>& alpha, Handle* handle = nullptr);

    /**
     * @brief Fills the vector with uniform random values in (0, 1].
     *
     * The values depend only on @p seed and the vector length. The same seed
     * always gives the same values, so two vectors filled with the same seed
     * are identical; use different seeds for independent vectors.
     *
     * @param handle GPU handle to run on; nullptr uses a temporary one.
     * @param seed   Seed of the generator. There is deliberately no default.
     */
    void fillRandom(Handle* handle, uint64_t seed);

    /**
     * @brief Element-wise exponential/beta power operation.
     *
     * @param t Singleton<T> exponent base.
     * @param n Singleton<T> power exponent.
     * @param hand CUDA stream to use.
     */
    void EBEPow(const Singleton<T>& t, const Singleton<T>& n, Handle& hand);


    /**
     * @brief Retrieves an existing GPU vector or creates a new one with the specified length.
     *
     * This method checks whether the given result pointer is valid. If it is, the existing
     * vector is returned. Otherwise, a new GPU vector is created with the specified length
     * and stream, and the unique pointer is updated to manage the new vector's lifetime.
     *
     * @param length The length of the GPU vector to be created if no valid result is provided.
     * @param result A pointer to an existing GPU vector; if valid, it will be returned.
     * @param out_ptr_unique A unique pointer that will be initialized with a new GPU vector
     *                       if the result pointer is null.
     * @param hand The CUDA stream used for creating the GPU vector.
     * @return A pointer to the existing or newly created GPU vector.
     */
    static Vec<T>* _get_or_create_target(size_t length, Vec<T> *result, std::unique_ptr<Vec<T>> &out_ptr_unique, Handle& hand);

    /**
     * @brief Set this vector to a sum of two scaled vectors.
     *
     * Performs: this = alpha * a + beta * B
     *
     * @param a First vector.
     * @param b Second vector.
     * @param alpha Scaling factor for a.
     * @param beta Scaling factor for B.
     * @param handle Optional GPU handle.
     */
    void setSum(const Vec<T> &a, const Vec<T> &b, const Singleton<T> &alpha, const Singleton<T> &beta, Handle *handle);
    void setDifference(const Vec<T>& a, const Vec<T>& b, const Singleton<T>& alpha, const Singleton<T>& beta, Handle* handle);


    [[nodiscard]] DeviceData1d<T> toKernel1d();

    [[nodiscard]] DeviceData1d<T> toKernel1d() const;

    operator DeviceData1d<T>();
    operator DeviceData1d<T>() const;

    KernelPrep kernelPrep();

    /**
     * The sum of all the elements in this vector.
     * @param result
     * @param handle
     */
    void absSum(Singleton<T> result, Handle* handle);

    operator Mat<T>();
    operator Mat<T>() const;

    void mult(const BandedMat<T> &banded, Vec<T> &result, Handle &handle, Singleton<T> alpha, Singleton<T> beta) const;

    /**
     * @brief Initializes the vector with a sequence of its own indices.
     * Performs the operation: this[i] = i for all elements in the vector.
     * Typically used to create an initial identity permutation before sorting.
     * @param hand CUDA handle for stream synchronization and execution.
     */
    void setValsToIndecies(Handle& hand);

    /**
     * @brief Reorders vector elements into a destination vector using a gather permutation.
     * Performs the operation: dst[i] = this[permutation[i]].
     * @tparam Int   Integer type used for indices (e.g., int, size_t).
     * @param permutation A vector containing source indices (gather map).
     * @param dst         Destination vector to store reordered elements.
     * @param hand        CUDA handle for stream synchronization and execution.
     */
    template<class Int>
    void permute(Vec<Int> permutation, Vec<T> dst, Handle &hand);

    /**
     * Finds the product of all elements in this array.  This will not be efficient if the number of blocks from kernel
     * Prep is very large.  If that is the case, a more efficient method should be written.
     * @param bufferNumBlocksSize An array the size of the number of blocks.
     * @param hand
     * @return The product of all the elements in this vector.
     */
    double productAllElements(SimpleArray<T> bufferNumBlocksSize, Handle& hand) const;

    /**
     * The product of all the elements in this array.  This will allocate memory.
     * @param hand
     * @return
     */
    double productAllElements( Handle& hand) const ;

};

#endif //CUDABANDED_VEC_H
