/*
 * Added in this repository; NOT part of upstream FuseLSE.
 *
 * Upstream's kernel (fused_fp32_kernel.cu, generated from third_party/fuselse)
 * takes a float32 tensor. In an LLM training step the logits are bfloat16, so
 * calling it means materializing a float32 copy of the logits first, and that
 * cast costs more than the logsumexp itself. This file reuses upstream's
 * single-pass design (one block per row, 256 threads, 16-byte vector loads,
 * the pairwise merge max(x, y) + log(1 + exp(min - max)), warp-shuffle and
 * shared-memory reduction) for two additions:
 *
 *   - lse_forward_ext:   row-wise logsumexp of a float32 or bfloat16 tensor,
 *                        accumulated and returned in float32. Optionally also
 *                        returns the cross-entropy row loss lse - x[target].
 *   - lse_backward_ext:  grad * exp(x - lse), minus grad at the target column
 *                        when a target is given (the cross-entropy gradient),
 *                        written in the input dtype in one pass.
 *
 * Rows whose target equals ignore_index get loss 0 and gradient 0.
 */

#include <torch/all.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <climits>
#include <optional>
#include <tuple>

namespace fuselse_ext {

constexpr int kThreads = 256;

__device__ __forceinline__ float lse_pair(float x, float y) {
    float x_max = (x > y) ? x : y;
    float x_min = (x > y) ? y : x;
    return x_max + __logf(1.0f + __expf(x_min - x_max));
}

// Same special-value handling as upstream's compute_lse_pair_robust.
__device__ __forceinline__ float lse_pair_robust(float x, float y) {
    if (isnan(x) || isnan(y)) return CUDART_NAN_F;
    if (x == CUDART_INF_F || y == CUDART_INF_F) return CUDART_INF_F;
    if (x == -CUDART_INF_F) return y;
    if (y == -CUDART_INF_F) return x;
    return lse_pair(x, y);
}

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ void from_float(float v, float* out) { *out = v; }
__device__ __forceinline__ void from_float(float v, __nv_bfloat16* out) { *out = __float2bfloat16(v); }

// Elements per 16-byte vector.
template <typename T> struct Vec { static constexpr int n = 16 / sizeof(T); };

// Number of leading elements before the row reaches a 16-byte boundary.
template <typename T>
__device__ __forceinline__ int align_prefix(const T* p, int N) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    int prefix = (int)(((16 - (addr & 15)) & 15) / sizeof(T));
    return prefix > N ? N : prefix;
}

template <typename T>
__device__ __forceinline__ void load_vec(const T* p, float (&v)[Vec<T>::n]) {
    uint4 raw = *reinterpret_cast<const uint4*>(p);
    const T* e = reinterpret_cast<const T*>(&raw);
#pragma unroll
    for (int j = 0; j < Vec<T>::n; ++j) v[j] = to_float(e[j]);
}

template <typename T>
__device__ __forceinline__ void store_vec(T* p, const float (&v)[Vec<T>::n]) {
    uint4 raw;
    T* e = reinterpret_cast<T*>(&raw);
#pragma unroll
    for (int j = 0; j < Vec<T>::n; ++j) from_float(v[j], e + j);
    *reinterpret_cast<uint4*>(p) = raw;
}

template <bool ROBUST>
__device__ __forceinline__ float merge(float acc, float v, bool& has_any) {
    if (!has_any) { has_any = true; return v; }
    return ROBUST ? lse_pair_robust(acc, v) : lse_pair(acc, v);
}

template <typename T, bool ROBUST>
__global__ void lse_forward_kernel(const T* __restrict__ input, float* __restrict__ lse_out,
                                   const int64_t* __restrict__ target, float* __restrict__ loss_out,
                                   int64_t ignore_index, int N, int B) {
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x, lane = tid & 31, warp_id = tid / 32;
    constexpr int n_warps = kThreads / 32;
    constexpr int V = Vec<T>::n;
    __shared__ float smem[n_warps];

    const T* row_in = input + (int64_t)row * N;
    const float NEG_INF = ROBUST ? -CUDART_INF_F : -1.0e30f;
    bool has_any = false;
    float acc = NEG_INF;

    int prefix = align_prefix(row_in, N);
    for (int i = tid; i < prefix; i += kThreads) acc = merge<ROBUST>(acc, to_float(row_in[i]), has_any);

    int nvec = (N - prefix) / V;
    const T* body = row_in + prefix;
    for (int i = tid; i < nvec; i += kThreads) {
        float v[V];
        load_vec(body + (int64_t)i * V, v);
#pragma unroll
        for (int j = 0; j < V; ++j) acc = merge<ROBUST>(acc, v[j], has_any);
    }
    for (int i = prefix + nvec * V + tid; i < N; i += kThreads) acc = merge<ROBUST>(acc, to_float(row_in[i]), has_any);
    if (!has_any) acc = NEG_INF;

    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, acc, off);
        acc = ROBUST ? lse_pair_robust(acc, other) : lse_pair(acc, other);
    }
    if (lane == 0) smem[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < n_warps) ? smem[lane] : NEG_INF;
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_xor_sync(0xffffffff, v, off);
            v = ROBUST ? lse_pair_robust(v, other) : lse_pair(v, other);
        }
        if (lane == 0) {
            lse_out[row] = v;
            if (target != nullptr) {
                int64_t t = target[row];
                loss_out[row] = (t == ignore_index) ? 0.0f
                              : (t < 0 || t >= N) ? CUDART_NAN_F  // out-of-range target
                              : v - to_float(row_in[t]);
            }
        }
    }
}

template <typename T>
__global__ void lse_backward_kernel(const float* __restrict__ grad_rows, const T* __restrict__ input,
                                    const float* __restrict__ lse, const int64_t* __restrict__ target,
                                    int64_t ignore_index, T* __restrict__ grad_input, int N, int B,
                                    bool same_alignment) {
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    constexpr int V = Vec<T>::n;
    const T* row_in = input + (int64_t)row * N;
    T* row_out = grad_input + (int64_t)row * N;

    float g = grad_rows[row];
    float l = lse[row];
    int64_t t = -1;
    if (target != nullptr) {
        t = target[row];
        if (t == ignore_index) { g = 0.0f; t = -1; }
    }

    // Vector loads and stores need the input and output rows at the same offset from a
    // 16-byte boundary; otherwise the whole row takes the scalar path.
    int prefix = same_alignment ? align_prefix(row_in, N) : N;
    for (int i = tid; i < prefix; i += kThreads) {
        float r = g * __expf(to_float(row_in[i]) - l) - (i == t ? g : 0.0f);
        from_float(r, row_out + i);
    }
    int nvec = (N - prefix) / V;
    for (int i = tid; i < nvec; i += kThreads) {
        int64_t base = prefix + (int64_t)i * V;
        float v[V];
        load_vec(row_in + base, v);
#pragma unroll
        for (int j = 0; j < V; ++j) v[j] = g * __expf(v[j] - l) - (base + j == t ? g : 0.0f);
        store_vec(row_out + base, v);
    }
    for (int i = prefix + nvec * (int)V + tid; i < N; i += kThreads) {
        float r = g * __expf(to_float(row_in[i]) - l) - (i == t ? g : 0.0f);
        from_float(r, row_out + i);
    }
}

void check_rows(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kBFloat16,
                "x must be float32 or bfloat16");
    TORCH_CHECK(x.dim() == 2, "x must be 2D (B, N)");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.size(1) >= 1 && x.size(1) <= INT_MAX, "row length out of range");
    TORCH_CHECK(x.size(0) <= INT_MAX, "too many rows");
}

void check_vec(const torch::Tensor& v, const torch::Tensor& x, torch::ScalarType dtype, const char* name) {
    TORCH_CHECK(v.is_cuda() && v.device() == x.device(), name, " must be on x's device");
    TORCH_CHECK(v.scalar_type() == dtype, name, " has the wrong dtype");
    TORCH_CHECK(v.dim() == 1 && v.size(0) == x.size(0), name, " must be 1D with one entry per row");
    TORCH_CHECK(v.is_contiguous(), name, " must be contiguous");
}

}  // namespace fuselse_ext

using namespace fuselse_ext;

// Returns (lse, loss). loss is an empty tensor when target is not given.
std::tuple<torch::Tensor, torch::Tensor> lse_forward_ext(torch::Tensor x, std::optional<torch::Tensor> target,
                                                         int64_t ignore_index, bool robust) {
    check_rows(x);
    int B = (int)x.size(0), N = (int)x.size(1);
    auto fopts = x.options().dtype(torch::kFloat32);
    auto lse = torch::empty({B}, fopts);
    auto loss = target.has_value() ? torch::empty({B}, fopts) : torch::empty({0}, fopts);
    if (target.has_value()) check_vec(*target, x, torch::kInt64, "target");
    if (B == 0) return {lse, loss};
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int64_t* t = target.has_value() ? target->data_ptr<int64_t>() : nullptr;
    float* l = target.has_value() ? loss.data_ptr<float>() : nullptr;
#define LAUNCH_FWD(T, PTR, R) \
    lse_forward_kernel<T, R><<<B, kThreads, 0, stream>>>(PTR, lse.data_ptr<float>(), t, l, ignore_index, N, B)
    if (x.scalar_type() == torch::kFloat32) {
        const float* p = x.data_ptr<float>();
        if (robust) LAUNCH_FWD(float, p, true); else LAUNCH_FWD(float, p, false);
    } else {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        if (robust) LAUNCH_FWD(__nv_bfloat16, p, true); else LAUNCH_FWD(__nv_bfloat16, p, false);
    }
#undef LAUNCH_FWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {lse, loss};
}

torch::Tensor lse_backward_ext(torch::Tensor grad_rows, torch::Tensor x, torch::Tensor lse,
                               std::optional<torch::Tensor> target, int64_t ignore_index) {
    check_rows(x);
    check_vec(grad_rows, x, torch::kFloat32, "grad_rows");
    check_vec(lse, x, torch::kFloat32, "lse");
    if (target.has_value()) check_vec(*target, x, torch::kInt64, "target");
    int B = (int)x.size(0), N = (int)x.size(1);
    auto grad = torch::empty_like(x);
    if (B == 0) return grad;
    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int64_t* t = target.has_value() ? target->data_ptr<int64_t>() : nullptr;
    bool same = (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == (reinterpret_cast<uintptr_t>(grad.data_ptr()) & 15);
    if (x.scalar_type() == torch::kFloat32) {
        lse_backward_kernel<float><<<B, kThreads, 0, stream>>>(
            grad_rows.data_ptr<float>(), x.data_ptr<float>(), lse.data_ptr<float>(), t, ignore_index,
            grad.data_ptr<float>(), N, B, same);
    } else {
        lse_backward_kernel<__nv_bfloat16><<<B, kThreads, 0, stream>>>(
            grad_rows.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            lse.data_ptr<float>(), t, ignore_index,
            reinterpret_cast<__nv_bfloat16*>(grad.data_ptr<at::BFloat16>()), N, B, same);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad;
}
