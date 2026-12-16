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
// slow
// REGISTER_VECTOR_ADD("naive", vector_add_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------

void vector_add_correct_block_size(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  // Better block size
  constexpr int block_dim = 256;
  auto config = cuda::distribute<block_dim>(int(c.size()));

  cuda::launch(ctx.stream, config, vector_add_naive_kernel{}, a, b, c);
}
REGISTER_VECTOR_ADD("+correct block size", vector_add_correct_block_size);

// --
// grid-stride-loop. The grid is not necesseraly as big as size, so each thread does more work
struct vector_add_grid_stride_loop_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c) {
    auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);

    const auto nthreads_g = cuda::gpu_thread.count(cuda::grid, config);
    const float* __restrict__ a_ptr = a.data();
    const float* __restrict__ b_ptr = b.data();
    float* __restrict__ c_ptr = c.data();
    for (auto i = tid_g; i < c.size(); i += nthreads_g) c_ptr[i] = a_ptr[i] + b_ptr[i];
  }
};

// Smart grid: multiple of numbers of SM at full occupancy
void vector_add_grid_stride_loop(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int block_dim = 256;

  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;

  // Full occupancy
  const int blocks_per_sm = max_threads_per_sm / block_dim;

  const int num_sms = ctx.num_sms;

  static auto config = cuda::make_config(cuda::grid_dims(num_sms * blocks_per_sm), cuda::block_dims<block_dim>());

  cuda::launch(ctx.stream, config, vector_add_grid_stride_loop_kernel{}, a, b, c);
}
REGISTER_VECTOR_ADD("+grid stride loop", vector_add_grid_stride_loop);

//--

// Vecto: we work on float4 instead to have few large loads/stores

template <bool REMAINDER>
struct vector_add_vecto_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c, const int n, const int n_vec4) {
    const auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    const auto nthreads_g = cuda::gpu_thread.count(cuda::grid, config);

    const float* __restrict__ a_ptr = a.data();
    const float* __restrict__ b_ptr = b.data();
    float* __restrict__ c_ptr = c.data();
    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(a_ptr);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(b_ptr);
    float4* __restrict__ c4 = reinterpret_cast<float4*>(c_ptr);

    // 128 bit load/stores. The vectorized vectors are smaller. Limit is n_vec4=n/4
    for (auto i = tid_g; i < n_vec4; i += nthreads_g) {
      // looks complicated but it's just float4 FMA
      const float4 x = a4[i];
      const float4 y = b4[i];
      c4[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }

    // Tricky there might be a remainder if n%4 !=0.
    // for instance, with n=19, n/4=4. Vecto treaded scalal elements up to 15. 16 17 18 are still to be done (scalar
    // way) We finish with a classical grid stride-loop starting at the remainder
    if constexpr (REMAINDER) {
      for (auto i = n_vec4 * 4 + tid_g; i < n; i += nthreads_g) c_ptr[i] = a_ptr[i] + b_ptr[i];
    }
  }
};

void vector_add_vecto(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int block_dim = 256;
  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;
  const int blocks_per_sm = max_threads_per_sm / block_dim;
  const int num_sms = ctx.num_sms;

  static auto config = cuda::make_config(cuda::grid_dims(num_sms * blocks_per_sm), cuda::block_dims<block_dim>());

  const int n = c.size();
  const int n_vec4 = n / 4;  // size of the vectorized version
  const bool remainder = (n % 4 != 0);

  // Compile time version, for benching no remainder test. Math is also done before.
  if (remainder) {
    cuda::launch(ctx.stream, config, vector_add_vecto_kernel<true>{}, a, b, c, n, n_vec4);
  } else {
    cuda::launch(ctx.stream, config, vector_add_vecto_kernel<false>{}, a, b, c, n, n_vec4);
  }
}
REGISTER_VECTOR_ADD("+vecto", vector_add_vecto);

//--

// ILP: instruction-level paralellism. Each thread does more independant work that can be overlapping
template <bool REMAINDER, size_t ILP>
struct vector_add_ILP_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c, const int n, const int n_vec4) {
    const auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    const auto nthreads_g = cuda::gpu_thread.count(cuda::grid, config);

    const float* __restrict__ a_ptr = a.data();
    const float* __restrict__ b_ptr = b.data();
    float* __restrict__ c_ptr = c.data();
    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(a_ptr);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(b_ptr);
    float4* __restrict__ c4 = reinterpret_cast<float4*>(c_ptr);

    // Registers in which we store data so that there is more ILP
    float4 a_ilp[ILP];
    float4 b_ilp[ILP];

    // Important, we separate load and store so that dependancy does not kill ILP
    // Stride is bigger, each thread does ILP more work
    for (auto i = tid_g; i < n_vec4; i += nthreads_g * ILP) {
#pragma unroll
      for (auto ilp = 0; ilp < ILP; ilp++) {
        const auto index = i + ilp * nthreads_g;
        if (index < n_vec4) {
          a_ilp[ilp] = a4[index];
          b_ilp[ilp] = b4[index];
        }
      }

#pragma unroll
      for (auto ilp = 0; ilp < ILP; ilp++) {
        const auto index = i + ilp * nthreads_g;
        if (index < n_vec4) {
          const float4 x = a_ilp[ilp];
          const float4 y = b_ilp[ilp];
          c4[index] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
        }
      }
    }

    if constexpr (REMAINDER) {
      for (auto i = n_vec4 * 4 + tid_g; i < n; i += nthreads_g) c_ptr[i] = a_ptr[i] + b_ptr[i];
    }
  }
};

int constexpr ILP = 8;

void vector_add_ILP(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int block_dim = 256;
  // Static: evaluated once
  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;
  const int blocks_per_sm = max_threads_per_sm / block_dim;

  const int num_sms = ctx.num_sms;

  static auto config = cuda::make_config(cuda::grid_dims(num_sms * blocks_per_sm), cuda::block_dims<block_dim>());

  const int n = c.size();

  const int n_vec4 = n / 4;
  // remainder is only for vecto issues/
  const bool remainder = (n % 4 != 0);

  // std::cout<<remainder<<std::endl;
  if (remainder) {
    cuda::launch(ctx.stream, config, vector_add_ILP_kernel<true, ILP>{}, a, b, c, n, n_vec4);
  } else {
    cuda::launch(ctx.stream, config, vector_add_ILP_kernel<false, ILP>{}, a, b, c, n, n_vec4);
  }
}
REGISTER_VECTOR_ADD("+ILP", vector_add_ILP);
