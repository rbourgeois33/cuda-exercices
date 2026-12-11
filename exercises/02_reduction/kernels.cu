// =============================================================================
//  Exercise 02 — reduction:   out[0] = sum(in)
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out);   // out.size() == 1
//  Register with REGISTER_REDUCE("name", my_impl).  Add as many as you like.
//
//  Need temporary device memory?  Use the persistent scratch pad (see README):
//      auto& tmp = ctx.scratch<float>(count);
//  It is NOT cleared between calls: re-initialise what you need yourself.
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: every thread atomically adds its element to out[0]
// ---------------------------------------------------------------------------
struct reduce_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    if (i < in.size()) cuda::atomic_ref<float, cuda::thread_scope_device>(out[0]).fetch_add(in[i]);
  }
};

void reduce_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)
  auto config = cuda::distribute<13>(int(in.size()));
  cuda::launch(ctx.stream, config, reduce_naive_kernel{}, in, out);
}
// REGISTER_REDUCE("naive", reduce_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------

// Grid stride loop + accumulate in reg: threads_per_block times less gmem atomics
struct reduce_grid_stride_loop_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    const auto stride = cuda::gpu_thread.count(cuda::grid, config);

    float thread_sum = 0.0f;

    for (auto t = i; t < in.size(); t += stride) {
      thread_sum += in[t];
    }

    cuda::atomic_ref<float, cuda::thread_scope_device>(out[0]).fetch_add(thread_sum);
  }
};

void reduce_grid_stride_loop(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)

  int constexpr threads_per_block = 512;

  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;
  const int block_per_sm = max_threads_per_sm / threads_per_block;
  const int num_sms = ctx.num_sms;

  static auto config =
      cuda::make_config(cuda::grid_dims(num_sms * block_per_sm), cuda::block_dims<threads_per_block>());

  cuda::launch(ctx.stream, config, reduce_grid_stride_loop_kernel{}, in, out);
}

REGISTER_REDUCE("+ grid stride loop", reduce_grid_stride_loop);

//--

// smem: block size times less atomics in GMEM, traded against smem atomics
struct reduce_smem_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    auto bi = cuda::gpu_thread.rank(cuda::block, config);
    const auto stride = cuda::gpu_thread.count(cuda::grid, config);
    float thread_sum = 0.0f;

    auto smem = cuda::dynamic_shared_memory(config);

    if (bi == 0) smem[0] = 0.0f;
    __syncthreads();

    for (auto t = i; t < in.size(); t += stride) {
      thread_sum += in[t];
    }

    cuda::atomic_ref<float, cuda::thread_scope_block>(smem[0]).fetch_add(thread_sum);
    __syncthreads();

    if (bi == 0) cuda::atomic_ref<float, cuda::thread_scope_device>(out[0]).fetch_add(smem[0]);
  }
};

void reduce_smem(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)

  int constexpr threads_per_block = 512;

  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;
  const int block_per_sm = max_threads_per_sm / threads_per_block;
  const int num_sms = ctx.num_sms;

  static auto config = cuda::make_config(cuda::grid_dims(num_sms * block_per_sm), cuda::block_dims<threads_per_block>(),
                                         cuda::dynamic_shared_memory<float[]>(1));

  cuda::launch(ctx.stream, config, reduce_smem_kernel{}, in, out);
}

REGISTER_REDUCE("+ smem", reduce_smem);

//--

// Sum of `v` over the 32 lanes of the warp; every lane gets the result.
// All 32 lanes of the warp must call it (full mask).
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    v += __shfl_xor_sync(0xffffffffu, v, offset);  // add the value of lane (lane ^ offset)
  return v;
}

// warp_shuffle: do reduction in warps, less smem atomics
struct reduce_warp_shuffle_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    auto bi = cuda::gpu_thread.rank(cuda::block, config);
    auto wi = cuda::gpu_thread.rank(cuda::warp);

    const auto stride = cuda::gpu_thread.count(cuda::grid, config);
    float thread_sum = 0.0f;

    auto smem = cuda::dynamic_shared_memory(config);

    if (bi == 0) smem[0] = 0.0f;
    __syncthreads();

    for (auto t = i; t < in.size(); t += stride) {
      thread_sum += in[t];
    }

    thread_sum = warp_reduce_sum(thread_sum);

    if (wi == 0) cuda::atomic_ref<float, cuda::thread_scope_block>(smem[0]).fetch_add(thread_sum);

    __syncthreads();

    if (bi == 0) cuda::atomic_ref<float, cuda::thread_scope_device>(out[0]).fetch_add(smem[0]);
  }
};

void reduce_warp_shuffle(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)

  int constexpr threads_per_block = 512;

  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;
  const int block_per_sm = max_threads_per_sm / threads_per_block;
  const int num_sms = ctx.num_sms;

  static auto config = cuda::make_config(cuda::grid_dims(num_sms * block_per_sm), cuda::block_dims<threads_per_block>(),
                                         cuda::dynamic_shared_memory<float[]>(1));

  cuda::launch(ctx.stream, config, reduce_warp_shuffle_kernel{}, in, out);
}

REGISTER_REDUCE("+ warp shuffle", reduce_warp_shuffle);

//-

// no_smem: remove reduction in smem. No smem sync or writes. More Gmem atomics.
struct reduce_no_smem_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    auto wi = cuda::gpu_thread.rank(cuda::warp);

    const auto stride = cuda::gpu_thread.count(cuda::grid, config);
    float thread_sum = 0.0f;

    for (auto t = i; t < in.size(); t += stride) {
      thread_sum += in[t];
    }

    thread_sum = warp_reduce_sum(thread_sum);

    if (wi == 0) cuda::atomic_ref<float, cuda::thread_scope_device>(out[0]).fetch_add(thread_sum);
  }
};

void reduce_no_smem(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)

  int constexpr threads_per_block = 512;

  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;
  const int block_per_sm = max_threads_per_sm / threads_per_block;
  const int num_sms = ctx.num_sms;

  static auto config =
      cuda::make_config(cuda::grid_dims(num_sms * block_per_sm), cuda::block_dims<threads_per_block>());

  cuda::launch(ctx.stream, config, reduce_no_smem_kernel{}, in, out);
}

REGISTER_REDUCE("+ no smem", reduce_no_smem);
