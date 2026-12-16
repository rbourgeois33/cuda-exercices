// =============================================================================
//  Exercise 01 — vector addition:   c[i] = a[i] + b[i]
//
//  This is YOUR file.  Each implementation is a host function with signature
//
//      void my_impl(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c);
//
//  registered with REGISTER_VECTOR_ADD("name", my_impl).  Register as many as
//  you like (here or in any new .cu file in this folder): they are all tested
//  and benchmarked.
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: one thread per element
// ---------------------------------------------------------------------------
struct vector_add_naive_kernel {
  // classic CUDA:  __global__ void vector_add_naive_kernel(const float* a, const float* b, float* c, int n)
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c) {
    // classic CUDA: int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    // classic CUDA: if (tid_g < n) c[tid_g] = a[tid_g] + b[tid_g];
    if (tid_g < c.size()) c[tid_g] = a[tid_g] + b[tid_g];
  }
};

void vector_add_naive(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int block_dim = 256;  // threads per block
  auto config = cuda::distribute<block_dim>(int(c.size()));
  // classic CUDA: int num_blocks = (n + block_dim - 1) / block_dim;

  cuda::launch(ctx.stream, config, vector_add_naive_kernel{}, a, b, c);
  // classic CUDA: vector_add_naive_kernel<<<num_blocks, block_dim, 0, stream>>>(a_ptr, b_ptr, c_ptr, n);
}
REGISTER_VECTOR_ADD("naive", vector_add_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
