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
  constexpr int threads_per_block = 256;
  auto config = cuda::distribute<threads_per_block>(int(c.size()));

  cuda::launch(ctx.stream, config, vector_add_naive_kernel{}, a, b, c);
}
REGISTER_VECTOR_ADD("+correct block size", vector_add_correct_block_size);

// --
// grid-stride-loop. The grid is not necesseraly as big as size, so each thread does more work
struct vector_add_grid_stride_loop_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);

    const auto stride = cuda::gpu_thread.count(cuda::grid, config);
    for (auto t = i; t < c.size(); t += stride) c[t] = a[t] + b[t];
  }
};

// Smart grid: multiple of numbers of SM at full occupancy
void vector_add_grid_stride_loop(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  int constexpr threads_per_block = 256;

  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;

  // Full occupancy
  const int block_per_sm = max_threads_per_sm / threads_per_block;

  const int num_sms = ctx.num_sms;

  static auto config =
      cuda::make_config(cuda::grid_dims(num_sms * block_per_sm), cuda::block_dims<threads_per_block>());

  cuda::launch(ctx.stream, config, vector_add_grid_stride_loop_kernel{}, a, b, c);
}
REGISTER_VECTOR_ADD("+grid stride loop", vector_add_grid_stride_loop);

//--

// Vecto: we work on float4 instead to have few large loads/stores

template <bool REMAINDER>
struct vector_add_vecto_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c, const int n, const int nVecto) {
    const auto i = cuda::gpu_thread.rank(cuda::grid, config);
    const auto stride = cuda::gpu_thread.count(cuda::grid, config);

    const float4* a4 = reinterpret_cast<const float4*>(a.data());
    const float4* b4 = reinterpret_cast<const float4*>(b.data());
    float4* c4 = reinterpret_cast<float4*>(c.data());

    // 128 bit load/stores. The vectorized vectors are smaller. Limit is nVecto=n/4
    for (auto t = i; t < nVecto; t += stride) {
      // looks complicated but it's just float4 FMA
      const float4 x = a4[t];
      const float4 y = b4[t];
      c4[t] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }

    // Tricky there might be a remainder if n%4 !=0.
    // for instance, with n=19, n/4=4. Vecto treaded scalal elements up to 15. 16 17 18 are still to be done (scalar
    // way) We finish with a classical grid stride-loop starting at the remainder
    if constexpr (REMAINDER) {
      for (auto t = nVecto * 4 + i; t < n; t += stride) c[t] = a[t] + b[t];
    }
  }
};

void vector_add_vecto(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  int constexpr threads_per_block = 256;
  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;
  const int block_per_sm = max_threads_per_sm / threads_per_block;
  const int num_sms = ctx.num_sms;

  static auto config =
      cuda::make_config(cuda::grid_dims(num_sms * block_per_sm), cuda::block_dims<threads_per_block>());

  const int n = c.size();
  const int nVecto = n / 4;  // size of the vectorized version
  const bool remainder = (n % 4 != 0);

  // Compile time version, for benching no remainder test. Math is also done before.
  if (remainder) {
    cuda::launch(ctx.stream, config, vector_add_vecto_kernel<true>{}, a, b, c, n, nVecto);
  } else {
    cuda::launch(ctx.stream, config, vector_add_vecto_kernel<false>{}, a, b, c, n, nVecto);
  }
}
REGISTER_VECTOR_ADD("+vecto", vector_add_vecto);

//--

// ILP: instruction-level paralellism. Each thread does more independant work that can be overlapping
template <bool REMAINDER, size_t ILP>
struct vector_add_ILP_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c, const int n, const int nVecto) {
    const auto i = cuda::gpu_thread.rank(cuda::grid, config);
    const auto stride = cuda::gpu_thread.count(cuda::grid, config);

    const float4* a4 = reinterpret_cast<const float4*>(a.data());
    const float4* b4 = reinterpret_cast<const float4*>(b.data());
    float4* c4 = reinterpret_cast<float4*>(c.data());

    // Registers in which we store data so that there is more ILP
    float4 aILP[ILP];
    float4 bILP[ILP];

    // Important, we separate load and store so that dependancy does not kill ILP
    // Stride is bigger, each thread does ILP more work
    for (auto t = i; t < nVecto; t += stride * ILP) {
#pragma unroll
      for (auto ilp = 0; ilp < ILP; ilp++) {
        const auto index = t + ilp * stride;
        if (index < nVecto) {
          aILP[ilp] = a4[index];
          bILP[ilp] = b4[index];
        }
      }

#pragma unroll
      for (auto ilp = 0; ilp < ILP; ilp++) {
        const auto index = t + ilp * stride;
        if (index < nVecto) {
          const float4 x = aILP[ilp];
          const float4 y = bILP[ilp];
          c4[index] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
        }
      }
    }

    if constexpr (REMAINDER) {
      for (auto t = nVecto * 4 + i; t < n; t += stride) c[t] = a[t] + b[t];
    }
  }
};

int constexpr ILP = 8;

void vector_add_ILP(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  int constexpr threads_per_block = 256;
  // Static: evaluated once
  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;
  const int block_per_sm = max_threads_per_sm / threads_per_block;

  const int num_sms = ctx.num_sms;

  static auto config =
      cuda::make_config(cuda::grid_dims(num_sms * block_per_sm), cuda::block_dims<threads_per_block>());

  const int n = c.size();

  const int nVecto = n / 4;
  // remainder is only for vecto issues/
  const bool remainder = (n % 4 != 0);

  // std::cout<<remainder<<std::endl;
  if (remainder) {
    cuda::launch(ctx.stream, config, vector_add_ILP_kernel<true, ILP>{}, a, b, c, n, nVecto);
  } else {
    cuda::launch(ctx.stream, config, vector_add_ILP_kernel<false, ILP>{}, a, b, c, n, nVecto);
  }
}
REGISTER_VECTOR_ADD("+ILP", vector_add_ILP);
