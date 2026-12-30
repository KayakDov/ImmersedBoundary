#include <utility>

#include "../headers/Vec.h"
#include "../headers/Singleton.h"
#include <curand_kernel.h> // For curandState
#include "../headers/DeviceMemory.h"

#include "deviceArrays/headers/deviceArraySupport.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/sparse/BandedMat.h"
#include "deviceArrays/headers/sparse/BandedKernels.cuh"


template<typename T>
Vec<T>::Vec(const size_t size, const GpuPointer<T> ptr, const size_t stride) : GpuArray<T>(1, size, stride, ptr) {
}

template<typename T>
Vec<T> Vec<T>::create(size_t length, Handle& handle) {
    handle.ensureDevice();
    T *rawPtr = nullptr;
    if (length > 0) CHECK_CUDA_ERROR(cudaMallocAsync(&rawPtr, length * sizeof(T), handle));

    return {length, GpuPointer<T>(rawPtr), 1};
}

template<typename T>
Vec<T> Vec<T>::create(const std::vector<T>& values, Handle& handle) {
    Vec<T> result = create(values.size(), handle);
    result.set(values.data(), handle);
    return result;
}

template<typename T>
Vec<T> Vec<T>::createFilled(size_t length, T value, Handle& handle) {
    Vec<T> result = create(length, handle);
    result.fill(value, handle);
    return result;
}

template<typename T>
Vec<T> Vec<T>::create(size_t length, size_t stride, T *pointer) {
    return Vec<T>(length, GpuPointer<T>(pointer, false), stride);
}

template<typename T>
Vec<T> Vec<T>::subVec(const size_t offset, const size_t length, const size_t stride) const {
    return Vec<T>(
        length,
        this->_ptr.window(offset * this->_ld * stride),
        stride * this->_ld
    );
}

template <typename T>
Vec<T>* Vec<T>::_get_or_create_target(size_t length, Vec<T>* result, std::unique_ptr<Vec<T>>& out_ptr_unique, Handle& hand) {
    if (result) return result;
    else {
        out_ptr_unique = std::make_unique<Vec<T>>(Vec<T>::create(length, hand));
        return out_ptr_unique.get();
    }
}

template<typename T>
void Vec<T>::mult(
    const Vec<T> &other,
    Singleton<T> &result,
    Handle *handle
) const {
    if (this->_cols != other._cols)
        throw std::invalid_argument("Vector lengths do not match for dot product.");

    std::unique_ptr<Handle> temp_hand_ptr;
    Handle *h = Handle::_get_or_create_handle(handle, temp_hand_ptr);


    if constexpr (std::is_same_v<T, float>)
        CHECK_CUBLAS_ERROR(cublasSdot(*h, this->_cols, this->toKernel1d(), this->_ld, other.toKernel1d(), other._ld, result.toKernel1d()));
    else if constexpr (std::is_same_v<T, double>)
        CHECK_CUBLAS_ERROR(cublasDdot(*h, this->_cols, this->toKernel1d(), this->_ld, other.toKernel1d(), other._ld, result.toKernel1d()));
    else static_assert(!std::is_same_v<T, float> && !std::is_same_v<T, double>, "Vec::add unsupported type.");
}

template<typename T>
void Vec<T>::norm(Singleton<T> result, Handle &hand) const {
    if constexpr (std::is_same_v<T, float>)
        CHECK_CUBLAS_ERROR(cublasSnrm2(hand, this->_cols, this->toKernel1d(), this->_ld,  result.toKernel1d()));
    else if constexpr (std::is_same_v<T, double>)
        CHECK_CUBLAS_ERROR(cublasDnrm2(hand, this->_cols, this->toKernel1d(), this->_ld, result.toKernel1d()));
    else static_assert(!std::is_same_v<T, float> && !std::is_same_v<T, double>, "Vec::add unsupported type.");
}


template<typename T>
Vec<T> Vec<T>::operator*(const Mat<T> &other) const {
    Handle hand;
    Vec<T> result = Vec<T>::create(this->_cols, hand);
    this->mult(other, result);
    return result;
}

template<typename T>
size_t Vec<T>::size() const {
    return this->_cols;
}

template<typename T>
size_t Vec<T>::bytes() const {
    return this->_cols * this->_ld * sizeof(T);
}

template<typename T>
void Vec<T>::set(const T *hostData, size_t stride, Handle &hand) {
    if (this->_ld == 1) CHECK_CUDA_ERROR(cudaMemcpyAsync(this->_ptr.get(), hostData, bytes(), cudaMemcpyHostToDevice, hand));
    else
        CHECK_CUDA_ERROR(cudaMemcpy2DAsync(
            this->_ptr.get(), this->_ld * sizeof(T),
            hostData, stride * sizeof(T),
            sizeof(T), this->_cols,
            cudaMemcpyHostToDevice, hand
        ));
}

template<typename T>
void Vec<T>::get(T *hostData, size_t stride, Handle &hand) const {
    if (this->_ld == 1)
        CHECK_CUDA_ERROR(cudaMemcpyAsync(hostData, this->_ptr.get(), bytes(), cudaMemcpyDeviceToHost, hand));
    else
        CHECK_CUDA_ERROR(cudaMemcpy2DAsync(
            hostData, stride * sizeof(T),
            this->_ptr.get(), this->_ld * sizeof(T),
            sizeof(T), this->_cols,
            cudaMemcpyDeviceToHost, hand
        ));
}

/**
 * Copying a vector onto itself, the same view of the same memory, does
 * nothing: a device-to-device copy may not overlap, and there is nothing to
 * copy. Views that overlap only partly are not supported.
 */
template<typename T>
void Vec<T>::set(const GpuArray<T> &src, Handle& hand) {
    if (src == *this) return;

    if (this->_ld == 1 && src._ld == 1) {
        CHECK_CUDA_ERROR(cudaMemcpyAsync(this->data(), src.data(), bytes(), cudaMemcpyDeviceToDevice, hand));
    } else {
        CHECK_CUDA_ERROR(cudaMemcpy2DAsync(
            this->data(), this->_ld * sizeof(T),
            src.data(), src._ld * sizeof(T),
            sizeof(T), this->_cols,
            cudaMemcpyDeviceToDevice, hand
        ));
    }
}

template<typename T>
void Vec<T>::get(GpuArray<T> &dst, Handle& hand) const {
    if (this->_ld == 1 && dst._ld == 1) {
        CHECK_CUDA_ERROR(cudaMemcpyAsync(dst.data(), this->data(), bytes(), cudaMemcpyDeviceToDevice, hand));
    } else {
        CHECK_CUDA_ERROR(cudaMemcpy2DAsync(
            dst.data(), dst._ld * sizeof(T),
            this->data(), this->_ld * sizeof(T),
            sizeof(T), this->_cols,
            cudaMemcpyDeviceToDevice, hand
        ));
    }
}

template<typename T>
void Vec<T>::set(std::istream &input_stream, bool isText, bool isColMjr, Handle* hand) {

    std::unique_ptr<Handle> temp_hand_ptr;
    Handle* h = Handle::_get_or_create_handle(hand, temp_hand_ptr);

    StreamSet<T> helper(this->_rows, this->_cols, input_stream);
    while (helper.hasNext()) {
        helper.readChunk(isText);
        Vec<T> subVec = this->subVec(
            helper.getColsProcessed(),
            helper.getChunkWidth(),
            1
        );
        subVec.set(helper.getBuffer().data(), *h);
        helper.updateProgress();
    }
}

template<typename T>
std::ostream &Vec<T>::get(std::ostream &output_stream, bool isText, bool printColMajor, Handle &hand) const {
    StreamGet<T> helper(this->_rows, this->_cols, output_stream);
    while (helper.hasNext()) {
        Vec<T> subArray = this->subVec(
            helper.getColsProcessed(),
            helper.getChunkWidth(),
            1
        );
        subArray.get(helper.getBuffer().data(), hand);
        helper.writeChunk(isText);
        helper.updateProgress();
    }
    return output_stream;
}

template<typename T>
__global__ void fill1dKernel(DeviceData1d<T> a, const T val) {
    if (const size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < a.cols) a[idx] = val;
}

template<typename T>
__global__ void fill1dKernel(DeviceData1d<T> a, const T* val) {
    if (const size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < a.cols) a[idx] = *val;
}


template<typename T>
void Vec<T>::fill(T val, Handle& stream) {
    if (this->_ld == 1 && (val == static_cast<T>(0) || sizeof(T) == 1))
        CHECK_CUDA_ERROR(cudaMemsetAsync(this->toKernel1d(), val, size() * sizeof(T), stream));
    else {
        KernelPrep kp = kernelPrep();
        fill1dKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, stream>>>(this->toKernel1d(), val);
    }
    CHECK_CUDA_ERROR(cudaGetLastError());
}

template<typename T>
void Vec<T>::fill(Singleton<T> val, Handle& stream) {

        KernelPrep kp = kernelPrep();
        fill1dKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, stream>>>(this->toKernel1d(), val.data());

    CHECK_CUDA_ERROR(cudaGetLastError());
}


/**
 * @brief Fused Multiply-Add kernel: A <- *a * A + *b * B
 */
template<typename T>
__global__ void addWithScalarMultKernel(DeviceData1d<T> A, const DeviceData1d<T> B, const T* a, const T* b) {

    if (const size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < A.cols) A[idx] = (*a) * A[idx] + (*b) * B[idx];
}

template<typename T>
void Vec<T>::add(const Vec<T>& other, const Singleton<T>& timesOther, const Singleton<T> &timesThis, cudaStream_t& stream) {
    KernelPrep kp = this->kernelPrep();
    addWithScalarMultKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, stream>>>(
        this->toKernel1d(),
        other.toKernel1d(),
        timesThis.data(),
        timesOther.data()
    );
    CHECK_CUDA_ERROR(cudaGetLastError());
}

template<typename T>
void Vec<T>::subtract(const Vec<T> &x, const Singleton<T> *alpha, Singleton<T> buffer, Handle *handle) {
    std::unique_ptr<Handle> temp_hand_ptr;
    Handle *h = Handle::_get_or_create_handle(handle, temp_hand_ptr);

    buffer.set(static_cast<T>(-1), *h);
    buffer.mult(*alpha, h);
    this->add(x, &buffer, h);
}

template<typename T>
void Vec<T>::mult(const Singleton<T> &alpha, Handle *handle) {
    std::unique_ptr<Handle> temp_hand_ptr;
    Handle *h = Handle::_get_or_create_handle(handle, temp_hand_ptr);

    if constexpr (std::is_same_v<T, float>)
        CHECK_CUBLAS_ERROR(cublasSscal(*h, this->_cols, alpha.toKernel1d(), this->toKernel1d(), this->_ld));
    else if constexpr (std::is_same_v<T, double>)
        CHECK_CUBLAS_ERROR(cublasDscal(*h, this->_cols, alpha.toKernel1d(), this->toKernel1d(), this->_ld));
    else throw std::invalid_argument("Unsupported type.");
}


namespace {

/// @return The next uniform number in (0, 1] of `state`, as a float; the unnamed argument picks the type.
__device__ float uniformDraw(curandState *state, float) { return curand_uniform(state); }

/// @return The next uniform number in (0, 1] of `state`, as a double; the unnamed argument picks the type.
__device__ double uniformDraw(curandState *state, double) { return curand_uniform_double(state); }

/**
 * @brief Sets each number of `array` to the first uniform number of a generator that is started from `seed` with the number's index as its sequence.
 * The generator lives in registers, so no array of 48 bytes for each number is needed.
 */
template<typename T>
__global__ void fillRandomKernel(DeviceData1d<T> array, uint64_t seed) {
    if (const size_t id = blockIdx.x * blockDim.x + threadIdx.x; id < array.cols) {
        curandState state;
        curand_init(seed, id, 0, &state);
        array[id] = uniformDraw(&state, T());
    }
}

} // namespace

template<typename T>
void Vec<T>::fillRandom(Handle *handle, uint64_t seed) {
    std::unique_ptr<Handle> temp_hand_ptr;
    Handle *h = Handle::_get_or_create_handle(handle, temp_hand_ptr);

    dim3 threadsPerBlock(256);
    dim3 numBlocks((this->_cols + threadsPerBlock.x - 1) / threadsPerBlock.x);

    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
        fillRandomKernel<T><<<numBlocks, threadsPerBlock, 0, *h>>>(this->toKernel1d(), seed);
    else throw std::invalid_argument("Unsupported type.");
    CHECK_CUDA_ERROR(cudaGetLastError());
    h->synch();
}


template<typename T>
__global__ void EBEPowKernel(DeviceData1d<T> data, const T *t, const T *n) {
    if (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < data.cols)
        data[idx] = (*t) * pow(data[idx], *n);
}

template<typename T>
__global__ void EBEInvertKernel(DeviceData1d<T> data, const T *t) {
    if (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < data.cols)
        data[idx] = (*t) / data[idx];
}

template<typename T>
void Vec<T>::EBEPow(const Singleton<T> &t, const Singleton<T> &n, Handle& hand) {
    if (this->_cols == 0) return;

    KernelPrep kp = this->kernelPrep();

    if (n.data() == GPUScalar<T>::get(-1, hand).data())
        EBEInvertKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, hand>>>(this->toKernel1d(), t.data());
    else EBEPowKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, hand>>>(
            this->toKernel1d(),
            t.data(), n.data()
         );

    CHECK_CUDA_ERROR(cudaGetLastError());
}


template<typename T>
__global__ void setSumKernel(DeviceData1d<T> result, const DeviceData1d<T> a, const DeviceData1d<T> b, const T *alpha, const T *beta) {
    if (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < result.cols)
        result[idx] = *alpha * a[idx] + *beta * b[idx];
}

template<typename T>
void Vec<T>::setSum(const Vec<T> &a, const Vec<T> &b, const Singleton<T> &alpha, const Singleton<T> &beta,
                    Handle *handle) {
    std::unique_ptr<Handle> temp_hand_ptr;
    Handle *h = Handle::_get_or_create_handle(handle, temp_hand_ptr);

    KernelPrep kp = this->kernelPrep();

    setSumKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, *h>>>(
        this->toKernel1d(), // Destination: 'this' vector
        a.toKernel1d(), // Input 1: 'a' vector
        b.toKernel1d(), // Input 2: 'b' vector
        alpha.data(), // Scalar alpha (passed by value)
        beta.data() // Scalar beta (passed by value)
    );
    CHECK_CUDA_ERROR(cudaGetLastError());
}


template<typename T>
__global__ void setDifferenceKernel(DeviceData1d<T> d_result, const DeviceData1d<T> d_a, const DeviceData1d<T> d_b, const T* alpha, const T *beta
                                    ) {
    if (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < d_result.cols)
        d_result[idx] = *alpha * d_a[idx] - *beta * d_b[idx];
}

template<typename T>
void Vec<T>::setDifference(const Vec<T> &a, const Vec<T> &b, const Singleton<T> &alpha, const Singleton<T> &beta, Handle *handle) {
    std::unique_ptr<Handle> temp_hand_ptr;
    Handle *h = Handle::_get_or_create_handle(handle, temp_hand_ptr);

    KernelPrep kp = this->kernelPrep();
    setDifferenceKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, *h>>>(
        this->toKernel1d(), // Destination: 'this' vector
        a.toKernel1d(), // Input 1: 'a' vector
        b.toKernel1d(), // Input 2: 'b' vector
        alpha.data(), // Scalar alpha (passed by value)
        beta.data()
    );
    CHECK_CUDA_ERROR(cudaGetLastError());
}




template<typename T>
DeviceData1d<T> Vec<T>::toKernel1d() {
    return DeviceData1d<T>(this->size(), this->_ld, this->_ptr.get());
}

template<typename T>
DeviceData1d<T> Vec<T>::toKernel1d() const {
    return DeviceData1d<T>(this->size(), this->_ld, this->_ptr.get());
}

template<typename T>
Vec<T>::operator DeviceData1d<T>() {
    return toKernel1d();
}

template<typename T>
Vec<T>::operator DeviceData1d<T>() const {
    return toKernel1d();
}

template<typename T>
KernelPrep Vec<T>::kernelPrep() {
    return KernelPrep(this->size());
}

template<typename T>
void Vec<T>::absSum(Singleton<T> result, Handle *handle) {
    std::unique_ptr<Handle> temp_hand_ptr;
    Handle *h = Handle::_get_or_create_handle(handle, temp_hand_ptr);

    if constexpr (std::is_same_v<T, float>)
        CHECK_CUBLAS_ERROR(cublasSasum(*h, size(), this->toKernel1d(), this->_ld, result.toKernel1d()));
    else if constexpr (std::is_same_v<T, double>)
        CHECK_CUBLAS_ERROR(cublasDasum(*h, size(), this->toKernel1d(), this->_ld, result.toKernel1d()));
    else throw std::invalid_argument("Vec::add unsupported type.");
}

template<typename T>
Vec<T> GpuArray<T>::vec(size_t offset, size_t ld, size_t size) {
    return Vec<T>(size, this->_ptr.window(offset), ld);
}

/**
 * Const overload of vec().
 *
 * vec(), row() and diag() are defined in this file but called from others (ODE/Norm.h,
 * ODE/LyapunovExponent.h, SquareMat.cu, Eigen.cu, Tensor.cu), so INSTANTIATE_VEC_CORE at the
 * bottom of this file explicitly instantiates both overloads of each. An implicit instantiation is
 * not enough: an optimized build may inline it into its callers here and keep no copy for other
 * files, which then fail to link.
 */
template<typename T>
Vec<T> GpuArray<T>::vec(size_t offset, size_t ld, size_t size) const {
    return (const_cast<GpuArray<T>*>(this))->vec(offset, ld, size);
}

template <typename T>
Vec<T> GpuArray<T>::row(const size_t index){
    if (index >= this->_rows) throw std::out_of_range("Out of range");
    return this->vec(index, this->_ld, this->_cols);
}
template <typename T>
Vec<T> GpuArray<T>::row(const size_t index) const{
    return (const_cast<GpuArray<T>*>(this))->row(index);
}
template<typename T>
Vec<T> GpuArray<T>::diag(int32_t index) {

    const size_t size = std::min(this->_rows, this->_cols - std::abs(index));
    size_t ld = this->_ld + 1;

    if (index >= 0) return this->vec(index * this->_ld, ld, size);

    return this->vec(-index, ld, size);
}
template<typename T>
Vec<T> GpuArray<T>::diag(int32_t index) const {
    return (const_cast<GpuArray<T>*>(this))->diag(index);
}

template<typename T>
__global__ void valsToIndsKernel(DeviceData1d<T> src) {
    if (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < src.cols) src[idx] = idx;
}

template<typename T>
void Vec<T>::setValsToIndecies(Handle& hand) {
    KernelPrep kp = kernelPrep();
    valsToIndsKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, hand>>>(this->toKernel1d());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

template<typename Real, typename Int>
__global__ void permuteKernel(DeviceData1d<Int> permutation, DeviceData1d<Real> src, DeviceData1d<Real> dst) {
    if (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < src.cols)
        dst[idx] = src[permutation[idx]];
}

template<typename T>
template<typename Int>
void Vec<T>::permute(Vec<Int> permutation, Vec<T> dst, Handle& hand) {
    KernelPrep kp = kernelPrep();
    permuteKernel<<<kp.numBlocks, kp.threadsPerBlock, 0, hand>>>(permutation.toKernel1d(), this->toKernel1d(), dst.toKernel1d());
    CHECK_CUDA_ERROR(cudaGetLastError());
}

__host__ void AdjacencyPatern::loadMapRowToDiag(Vec<int32_t> &diags, Handle& handle) const{
    std::vector<AdjacencyInd> adjacencies = {here, y.left, y.right, x.left, x.right};
    if (is3d) {
        adjacencies.push_back(z.left);
        adjacencies.push_back(z.right);
    }
    loadMapRowToDiag(diags, adjacencies, handle);
}

__host__ void AdjacencyPatern::loadMapRowToDiag(Vec<int32_t> &diags, std::vector<AdjacencyInd> &indices, Handle& hand){
    std::vector<int32_t> diagsCpu(diags.size(), 0);
    for (AdjacencyInd ind : indices) diagsCpu[ind.colInBanded] = ind.diag;
    diags.set(diagsCpu.data(), hand);
    hand.synch();//Don't want diagsCpu to be destroyed before the memory is passed.
}


template<typename T>
Singleton<T> Vec<T>::get(size_t i) const {
    return Singleton<T>(this->_ptr.window(i * this->_ld));
}

template<typename T>
Singleton<T> Vec<T>::operator[](size_t i) const{
    return get(i);
}

template<typename T>
void Vec<T>::add(const Vec<T> &x, const Singleton<T> *alpha, Handle *handle) {
    if (this->_cols != x._cols)
        throw std::invalid_argument("Vector lengths do not match for add.");

    std::unique_ptr<Handle> temp_hand_ptr;
    Handle *h = Handle::_get_or_create_handle(handle, temp_hand_ptr);
    std::unique_ptr<Singleton<T> > temp_a_ptr;
    const Singleton<T> *a = Singleton<T>::_get_or_create_target(static_cast<T>(1), *h, alpha, temp_a_ptr);

    if constexpr (std::is_same_v<T, float>)
        CHECK_CUBLAS_ERROR(cublasSaxpy(*h, this->_cols, a->toKernel1d(), x.toKernel1d(), x._ld, this->toKernel1d(), this->_ld));
    else if constexpr (std::is_same_v<T, double>)
        CHECK_CUBLAS_ERROR(cublasDaxpy(*h, this->_cols, a->toKernel1d(), x.toKernel1d(), x._ld, this->toKernel1d(), this->_ld));
    else throw std::invalid_argument("Vec::add unsupported type.");
}


template<typename T>
__global__ void block_product_kernel(const DeviceData1d<T> src, DeviceData1d<T> dst) {
    extern __shared__ unsigned char sharedRaw[];
    T* sdata = reinterpret_cast<T*>(sharedRaw);

    unsigned int tid = threadIdx.x;
    size_t gid = idx();

    if (gid < src.cols) sdata[tid] = src[gid];
    else sdata[tid] = 1;

    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] *= sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) dst[blockIdx.x] = sdata[0];
}

template<typename T>
double Vec<T>::productAllElements( Handle& hand) const {

    auto kp = this->kernelPrep();
    auto blockProds = SimpleArray<T>::create(kp.numBlocks.x, hand);
    return productAllElements(blockProds, hand);
}

template<typename T>
double Vec<T>::productAllElements(SimpleArray<T> bufferNumBlocksSize, Handle& hand) const {

    KernelPrep kp = kernelPrep();

    block_product_kernel<<<kp.numBlocks, kp.threadsPerBlock, kp.threadsPerBlock.x * sizeof(T), hand>>>(
        toKernel1d(), bufferNumBlocksSize.toKernel1d()
    );
    CHECK_CUDA_ERROR(cudaGetLastError());

    double final_product = 1.0f;

    std::vector<T> prods(kp.numBlocks.x, 0);

    bufferNumBlocksSize.get(prods.data(), hand);

    for (int i = 0; i < kp.numBlocks.x; i++) final_product *= prods[i];

    return final_product;
}

template<typename T>
Vec<T>::operator Mat<T>() {
    return Mat<T>(this->_rows, this->_cols, this->_ld, this->_ptr);
}
template<typename T>
Vec<T>::operator Mat<T>() const{
    return Mat<T>(this->_rows, this->_cols, this->_ld, this->_ptr);
}

template<typename T>
void Vec<T>::mult(
    const BandedMat<T> &banded,
    Vec<T> &result,
    Handle& handle,
    const Singleton<T> alpha,
    const Singleton<T> beta
) const {
     auto kp = result.kernelPrep();

    productVecBanded<<<kp.numBlocks, kp.threadsPerBlock, 0, handle>>>(
        this->toKernel1d(),
        banded.toKernel2d(),
        banded._indices.toKernel1d(),
        result.toKernel1d(),
        alpha.data(),
        beta.data()
    );

    CHECK_CUDA_ERROR(cudaGetLastError());
}

// =========================================================================
// Explicit Template Instantiations
// =========================================================================

#define INSTANTIATE_VEC_CORE(T) \
template class Vec<T>; \
template Vec<T> GpuArray<T>::row(size_t); \
template Vec<T> GpuArray<T>::row(size_t) const; \
template Vec<T> GpuArray<T>::diag(int32_t); \
template Vec<T> GpuArray<T>::diag(int32_t) const; \
template Vec<T> GpuArray<T>::vec(size_t, size_t, size_t); \
template Vec<T> GpuArray<T>::vec(size_t, size_t, size_t) const;

INSTANTIATE_VEC_CORE(float)
INSTANTIATE_VEC_CORE(double)
INSTANTIATE_VEC_CORE(int32_t)
INSTANTIATE_VEC_CORE(uint32_t)
INSTANTIATE_VEC_CORE(int64_t)
INSTANTIATE_VEC_CORE(size_t)
INSTANTIATE_VEC_CORE(unsigned char)

#undef INSTANTIATE_VEC_CORE

// Specialized permute combinations
#define INSTANTIATE_VEC_PERMUTE(T, INDEX_T) \
template void Vec<T>::permute<INDEX_T>(Vec<INDEX_T>, Vec<T>, Handle&);

INSTANTIATE_VEC_PERMUTE(int32_t, int32_t)
INSTANTIATE_VEC_PERMUTE(double,  int32_t)
INSTANTIATE_VEC_PERMUTE(float,   int32_t)
INSTANTIATE_VEC_PERMUTE(int64_t, int32_t)

#undef INSTANTIATE_VEC_PERMUTE