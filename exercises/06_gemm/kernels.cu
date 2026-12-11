// =============================================================================
//  Exercise 06 — matrix multiplication:   C = A * B   (m x k) * (k x n)
//
//  All matrices are row-major: A[i * k + p], B[p * n + j], C[i * n + j].
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k);
//  Register with REGISTER_GEMM("name", my_impl).  Add as many as you like.
// =============================================================================
#include "problem.cuh"

#include <cuda/std/mdspan>

using matrix_view = cuda::std::mdspan<float, cuda::std::dextents<std::size_t, 2>>;  // row-major 2D view
using const_matrix_view = cuda::std::mdspan<const float, cuda::std::dextents<std::size_t, 2>>;

// ---------------------------------------------------------------------------
//  naive: one thread per element of C, each computes a dot product of length k
//  straight from global memory
// ---------------------------------------------------------------------------
struct gemm_naive_kernel {
  // classic CUDA:  __global__ void gemm_naive_kernel(const float* a, const float* b, float* c, int m, int n, int k)
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a_span, cuda::std::span<const float> b_span,
                             cuda::std::span<float> c_span, int m, int n, int k) {
    const_matrix_view a(a_span.data(), m, k);  // a(i, p)
    const_matrix_view b(b_span.data(), k, n);  // b(p, j)
    matrix_view c(c_span.data(), m, n);        // c(i, j)

    auto idx = cuda::gpu_thread.index(cuda::grid, config);  // 3D index of this thread in the grid
    int j = idx.x;  // column of C   classic CUDA: int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx.y;  // row of C      classic CUDA: int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < m && j < n) {
      float sum = 0.f;
      for (int p = 0; p < k; ++p) sum += a(i, p) * b(p, j);
      c(i, j) = sum;
    }
  }
};

void gemm_naive(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k) {
  constexpr int bx = 16, by = 16;
  dim3 grid((n + bx - 1) / bx, (m + by - 1) / by);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<bx, by>());
  cuda::launch(ctx.stream, config, gemm_naive_kernel{}, a, b, c, m, n, k);
  // classic CUDA: gemm_naive_kernel<<<grid, dim3(bx, by), 0, stream>>>(a_ptr, b_ptr, c_ptr, m, n, k);
}
REGISTER_GEMM("naive", gemm_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
