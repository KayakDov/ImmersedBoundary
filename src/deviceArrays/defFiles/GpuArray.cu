/**
 * @file GpuArray.cu
 * @brief Templated classes for managing 1D and 2D arrays on a CUDA device in column-major order.
 */
#include "deviceArrays/headers/GpuArray.h"
#include "deviceArrays/headers/handle.h"
#include "deviceArrays/headers/Singleton.h"
#include <string>
#include "deviceArrays/headers/Mat.h"

template<typename T>
GpuArray<T>::GpuArray(size_t rows, size_t cols, size_t ld, GpuPointer<T> _ptr):_rows(rows), _cols(cols), _ld(ld), _ptr(_ptr) {
}

template <typename T>
GpuArray<T>::~GpuArray() = default;

template<typename T>
size_t GpuArray<T>::bytes() const {
    return sizeof(T) * size();
}

template<typename T>
void GpuArray<T>::set(const T *hostData, Handle &stream) {
    set(hostData, this->_rows, stream);
}

template<typename T>
void GpuArray<T>::get(T *hostData, Handle &hand) const{
    get(hostData, _rows, hand);
}

template<typename T>
std::vector<T> GpuArray<T>::toHost(Handle& hand) const {
    std::vector<T> host(size());
    get(host.data(), hand);
    hand.synch();
    return host;
}

template <typename T>
__global__ void fill2dKernel(DeviceData2d<T> a, const T val){
    if (const GridInd2d ind; ind < a) a[ind] = val;
}

template <typename T>
__global__ void fill2dKernelT(DeviceData2d<T> a, const T val){
    if (const GridInd2dT ind; ind < a) a[ind] = val;
}

template <typename T>
__global__ void addKernel(const DeviceData2d<T> src, DeviceData2d<T> dst, const T* val) {
    if (const GridInd2d ind; ind < src) dst[ind] = src[ind] + *val;
}

template <typename T>
void GpuArray<T>::add(const Singleton<T>& val, GpuArray<T>& dst, cudaStream_t stream) const{
    KernelPrep kp = kernelPrep();
    addKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, stream>>>(this->toKernel2d(), dst.toKernel2d(), val.data());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

template<typename T>
void GpuArray<T>::add(GpuArray<T> &other, GpuArray<T> &dst, const Singleton<T> &alpha, const Singleton<T> &beta,
    bool transposeThis, bool transposeOther, Handle &hand) const {

    cublasOperation_t transA = transposeThis ? CUBLAS_OP_T : CUBLAS_OP_N,
            transB = transposeOther ? CUBLAS_OP_T : CUBLAS_OP_N;

    if constexpr (std::is_same_v<T, float>)
        CHECK_CUBLAS_ERROR(cublasSgeam(hand,
        transA, transB,
        dst._rows, dst._cols,
        alpha.toKernel1d(), this->data(), this->_ld,
        other.data(),  beta.toKernel1d(), other._ld,
        dst.data(), dst._ld));
    else if constexpr (std::is_same_v<T, double>)
        CHECK_CUBLAS_ERROR(cublasDgeam(hand,
        transA, transB,
        dst._rows, dst._cols,
        alpha.toKernel1d(), this->data(), this->_ld,
        beta.data(), other.data(), other._ld,
        dst.data(), dst._ld));
    else throw std::invalid_argument("Unsupported type.");
}

template<typename T>
void GpuArray<T>::fill(T val, Handle& stream) {

    if (val == static_cast<T>(0) || sizeof(T) == 1)
        CHECK_CUDA_ERROR(cudaMemset2DAsync(data(), _ld * sizeof(T), val, this->_rows * sizeof(T), this->_cols, stream));
    else {
        KernelPrep kp = _rows > _cols? kernelPrepTransposed() : kernelPrep();

        if (_rows > _cols) fill2dKernelT<<<kp.numBlocks, kp.threadsPerBlock, 0, stream>>>(this->toKernel2d(), val);
        else fill2dKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, stream>>>(this->toKernel2d(), val);
        CHECK_CUDA_ERROR(cudaGetLastError());
    }
}

template<typename T>
GpuPointer<T> GpuArray<T>::ptr() const{
    return this->_ptr;
}

template<typename T>
void GpuArray<T>::freeMem() {
    this->_ptr.freeMem();
}

template <typename T>
void GpuArray<T>::mult(
    const GpuArray<T>& other,
    GpuArray<T>* result,
    Handle* handle,
    const Singleton<T> *alpha,
    const Singleton<T> *beta,
    bool transposeA,
    bool transposeB
) const {

    std::unique_ptr<Handle> temp_hand_ptr;
    Handle* h = Handle::_get_or_create_handle(handle, temp_hand_ptr);
    std::unique_ptr<Singleton<T>> temp_a_ptr;
    const Singleton<T>* a = Singleton<T>::_get_or_create_target(static_cast<T>(1), *h, alpha, temp_a_ptr);
    std::unique_ptr<Singleton<T>> temp_b_ptr;
    const Singleton<T>* b = Singleton<T>::_get_or_create_target(static_cast<T>(0), *h, beta, temp_b_ptr);


    cublasOperation_t transA = transposeA ? CUBLAS_OP_T : CUBLAS_OP_N,
            transB = transposeB ? CUBLAS_OP_T : CUBLAS_OP_N;

    size_t opACols = transposeA? this->_rows : this->_cols;

    if constexpr (std::is_same_v<T, float>)
        CHECK_CUBLAS_ERROR(cublasSgemm(*h,
        transA, transB,
        result->_rows, result->_cols, opACols,
        a->toKernel1d(),
        this->data(), this->_ld,
        other.data(), other._ld,
        b->toKernel1d(),
        result->data(), result->_ld));
    else if constexpr (std::is_same_v<T, double>)
        CHECK_CUBLAS_ERROR(cublasDgemm(*h,
        transA, transB,
        result->_rows, result->_cols, opACols,
        a->toKernel1d(),
        this->data(), this->_ld, other.data(), other._ld,
        b->toKernel1d(), result->data(), result->_ld));
    else throw std::invalid_argument("Unsupported type.");
}

// --- kronecker_kernel.cu (or part of deviceArrays.cu) ---

#include <cuda_runtime.h>
// Include the deviceArrays.h header here to get GpuArray class definition

/**
 * @brief CUDA kernel for computing the Kronecker product C = A (x) B using a 2D block grid.
 *
 * This kernel assigns one thread to each element of the resulting matrix C by
 * mapping the thread's 2D global index (row, col) directly to the element's
 * position in C.
 *
 * The dimensions are:
 * - A: (heightA x widthA)
 * - B: (heightB x widthB)
 * - C: (heightA * heightB) x (widthA * widthB)
 *
 * @tparam T The data type of the matrix elements (e.g., float, double).
 * @param A Pointer to matrix A data on the device.
 * @param B Pointer to matrix B data on the device.
 * @param result Pointer to result matrix C data on the device.
 */
template <typename T>
__global__ void kroneckerKernel(const DeviceData2d<T> a, const DeviceData2d<T> b, DeviceData2d<T> result) {

    if (const GridInd2d indR; indR < result)
        result[indR] += a(indR.row / b.rows, indR.col / b.cols) * b(indR.row % b.rows, indR.col % b.cols);

}

template<typename T>
void GpuArray<T>::multKronecker(const GpuArray<T>& other, GpuArray<T>& result, cudaStream_t stream) const {

    KernelPrep kp = result.kernelPrep();

    kroneckerKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, stream>>>(
        this->toKernel2d(),
        other.toKernel2d(),
        result.toKernel2d()
    );

    CHECK_CUDA_ERROR(cudaGetLastError());
}

template<typename T>
T* GpuArray<T>::data() {
    return this->_ptr.get();
}

template<typename T>
const T* GpuArray<T>::data() const {
    return this->_ptr.get();
}

template<typename T>
KernelPrep GpuArray<T>::kernelPrepTransposed() const {
    return {this->_cols, this->_rows, true};
}

template<typename T>
Mat<T> GpuArray<T>::everyNthCol(size_t n, bool initDescr) {
    return Mat(_rows, (_cols + n - 1)/n, n * _ld, _ptr, initDescr);
}

template<typename T>
KernelPrep GpuArray<T>::kernelPrep() const {
    return {this->_cols, this->_rows, false};
}

template <typename T>
GpuArray<T>::operator T*() {
    return data();
}

template <typename T>
GpuArray<T>::operator const T*() const {
    return data();
}

template<typename T>
GpuArray<T>::operator DeviceData2d<T>() {
    return toKernel2d();
}

template<typename T>
GpuArray<T>::operator DeviceData2d<T>() const {
    return toKernel2d();
}


template<typename T>
void GpuArray<T>::add(GpuArray<T> &other, GpuArray<T> &dst, Handle &hand, bool transposeThis,
    bool transposeOther) const {
    add(other, dst, GPUScalar<T>::get(1, hand), GPUScalar<T>::get(1, hand), transposeThis, transposeOther, hand);
}

template <typename T>
DeviceData2d<T> GpuArray<T>::toKernel2d() { return DeviceData2d<T>(this->_rows, this->_cols, this->_ld, this->_ptr.get()); }

template <typename T>
DeviceData2d<T> GpuArray<T>::toKernel2d() const { return DeviceData2d<T>(this->_rows, this->_cols, this->_ld, this->_ptr.get()); }



template <typename T>
SimpleArray<T> GpuArray<T>::col(const size_t index, bool initDescr){
    if (index >= this->_cols) throw std::out_of_range(
            "GpuArray::col access out of bounds: requested index " + std::to_string(index) +
            " but the matrix, with " + std::to_string(this->_rows) + " rows has only has " + std::to_string(this->_cols) + " columns."
        );
    return SimpleArray<T>(this->_rows, _ptr.window(index * this->_ld), initDescr);
}

template <typename T>
SimpleArray<T> GpuArray<T>::lastCol(bool initDescr){
    return col(this->_cols - 1, initDescr);
}

template <typename T>
SimpleArray<T> GpuArray<T>::col(const size_t index, bool initDescr) const {
    return SimpleArray<T>((const_cast<GpuArray<T>*>(this))->col(index, initDescr));
}

template class GpuArray<float>;
template class GpuArray<double>;
template class GpuArray<int32_t>;
template class GpuArray<int64_t>;
template class GpuArray<size_t>;
template class GpuArray<unsigned char>;
template class GpuArray<uint32_t>;
