#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: one thread per sample, one global atomic per sample.
// ---------------------------------------------------------------------------
struct histogram_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<unsigned> hist) {
    auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    if (tid_g >= in.size()) return;
    float x = in[tid_g];
    if (x >= 0.f && x < 1.f) {
      int b = int(x * hist.size());
      cuda::atomic_ref<unsigned, cuda::thread_scope_device>(hist[b]).fetch_add(1, cuda::memory_order_relaxed);
    }
  }
};

void histogram_naive(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist) {
  cuda::fill_bytes(ctx.stream, hist, 0);  // hist holds garbage on entry
  constexpr int block_dim = 256;
  auto config = cuda::distribute<block_dim>(int(in.size()));
  cuda::launch(ctx.stream, config, histogram_naive_kernel{}, in, hist);
}
REGISTER_HISTOGRAM("naive", histogram_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------

struct histogram_smem_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<unsigned> hist) {
    auto smem = cuda::dynamic_shared_memory(config);

    auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    auto tid_b = cuda::gpu_thread.rank(cuda::block, config);
    auto block_size = cuda::gpu_thread.count(cuda::block, config);

    const float* __restrict__ in_ptr = in.data();
    bool valid = tid_g < in.size();
    float x = valid ? in_ptr[tid_g] : -1.0f;
    valid = valid && (x >= 0.f && x < 1.f);

    int hist_idx = int(x * hist.size());

    // stride loop to init smem. In case block_size<hist.size()
    for (auto i = tid_b; i < hist.size(); i += block_size) {
      smem[i] = 0.0f;
    }
    __syncthreads();

    if (valid)
      cuda::atomic_ref<unsigned, cuda::thread_scope_block>(smem[hist_idx]).fetch_add(1, cuda::memory_order_relaxed);

    __syncthreads();
    // stride loop to write from
    for (auto i = tid_b; i < hist.size(); i += block_size) {
      cuda::atomic_ref<unsigned, cuda::thread_scope_device>(hist[i]).fetch_add(smem[i], cuda::memory_order_relaxed);
    }
  }
};

void histogram_smem(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist) {
  cuda::fill_bytes(ctx.stream, hist, 0);

  constexpr int block_dim = 256;

  auto config =
      cuda::make_config(cuda::block_dims<block_dim>(), cuda::grid_dims((in.size() + block_dim - 1) / block_dim),
                        cuda::dynamic_shared_memory<unsigned[]>(hist.size()));

  cuda::launch(ctx.stream, config, histogram_smem_kernel{}, in, hist);
}
REGISTER_HISTOGRAM("smem", histogram_smem);

// Grid stride loop. Less operations in GMEM

struct histogram_grid_stride_loop_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<unsigned> hist) {
    auto smem = cuda::dynamic_shared_memory(config);

    auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    auto tid_b = cuda::gpu_thread.rank(cuda::block, config);
    auto block_size = cuda::gpu_thread.count(cuda::block, config);
    auto nthreads_g = cuda::gpu_thread.count(cuda::grid, config);

    // stride loop to init smem. In case block_size<hist.size()
    for (auto i = tid_b; i < hist.size(); i += block_size) {
      smem[i] = 0.0f;
    }
    __syncthreads();

    // grid stride loop, less blocks in total
    const float* __restrict__ in_ptr = in.data();
    for (auto i = tid_g; i < in.size(); i += nthreads_g) {
      const auto x = in_ptr[i];
      bool valid = (x >= 0.f && x < 1.f);
      int hist_idx = int(x * hist.size());
      if (valid)
        cuda::atomic_ref<unsigned, cuda::thread_scope_block>(smem[hist_idx]).fetch_add(1, cuda::memory_order_relaxed);
    }

    __syncthreads();
    // stride loop to write from
    for (auto i = tid_b; i < hist.size(); i += block_size) {
      cuda::atomic_ref<unsigned, cuda::thread_scope_device>(hist[i]).fetch_add(smem[i], cuda::memory_order_relaxed);
    }
  }
};

void histogram_grid_stride_loop(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist) {
  cuda::fill_bytes(ctx.stream, hist, 0);

  constexpr int block_dim = 768;
  const int max_threads_per_sm = ctx.max_threads_per_multiprocessor;
  const int blocks_per_sm = max_threads_per_sm / block_dim;
  const int num_sms = ctx.num_sms;

  auto config = cuda::make_config(cuda::block_dims<block_dim>(), cuda::grid_dims(num_sms * blocks_per_sm),
                                  cuda::dynamic_shared_memory<unsigned[]>(hist.size()));

  cuda::launch(ctx.stream, config, histogram_grid_stride_loop_kernel{}, in, hist);
}
REGISTER_HISTOGRAM("+ grid stride loop", histogram_grid_stride_loop);
