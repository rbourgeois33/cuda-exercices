// =============================================================================
//  Exercise 04 — histogram:   hist[int(x * nbins)]++  for every x in [0,1)
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist);
//  nbins = hist.size().  Samples outside [0, 1) are ignored.
//  Register with REGISTER_HISTOGRAM("name", my_impl).  Add as many as you like.
//
//  Need temporary device memory?  Use the persistent scratch pad (see README):
//      auto& tmp = ctx.scratch<unsigned>(count);
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: one thread per sample, one global atomic per sample.
// ---------------------------------------------------------------------------
struct histogram_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<unsigned> hist) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    if (i >= in.size()) return;
    float x = in[i];
    if (x >= 0.f && x < 1.f) {
      int b = int(x * hist.size());
      cuda::atomic_ref<unsigned, cuda::thread_scope_device>(hist[b]).fetch_add(1, cuda::memory_order_relaxed);
    }
  }
};

void histogram_naive(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist) {
  cuda::fill_bytes(ctx.stream, hist, 0);  // hist holds garbage on entry
  auto config = cuda::distribute<13>(int(in.size()));
  cuda::launch(ctx.stream, config, histogram_naive_kernel{}, in, hist);
}
REGISTER_HISTOGRAM("naive", histogram_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
struct histogram_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<unsigned> hist) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    if (i >= in.size()) return;
    float x = in[i];
    if (x >= 0.f && x < 1.f) {
      int b = int(x * hist.size());
      cuda::atomic_ref<unsigned, cuda::thread_scope_device>(hist[b]).fetch_add(1, cuda::memory_order_relaxed);
    }
  }
};

void histogram(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist) {
  cuda::fill_bytes(ctx.stream, hist, 0);  // hist holds garbage on entry
  auto config = cuda::distribute<256>(int(in.size()));
  cuda::launch(ctx.stream, config, histogram_naive_kernel{}, in, hist);
}
REGISTER_HISTOGRAM("dyhia", histogram);