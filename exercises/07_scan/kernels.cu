// =============================================================================
//  Exercise 07 — inclusive scan:   out[i] = in[0] + ... + in[i]
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out);
//  Register with REGISTER_SCAN("name", my_impl).  Add as many as you like.
//
//  Need temporary device memory?  Use the persistent scratch pad (see README):
//      auto& tmp = ctx.scratch<float>(count);
//  It is NOT cleared between calls: re-initialise what you need yourself.
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: thread i computes in[0] + ... + in[i] on its own
// ---------------------------------------------------------------------------
struct scan_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    if (i >= in.size()) return;
    float sum = 0.f;
    for (std::size_t j = 0; j <= i; ++j) sum += in[j];
    out[i] = sum;
  }
};

void scan_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  auto config = cuda::distribute<13>(int(in.size()));
  cuda::launch(ctx.stream, config, scan_naive_kernel{}, in, out);
}
REGISTER_SCAN("naive", scan_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
