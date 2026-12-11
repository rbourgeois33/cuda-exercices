// =============================================================================
//  Exercise 04 — 3D transpose:   out[i2][i1][i0] = in[i0][i1][i2]
//
//  `in` is n0 x n1 x n2 (row-major), `out` is n2 x n1 x n0 (row-major).
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int n0, int n1, int n2);
//  Register with REGISTER_TRANSPOSE3D("name", my_impl).  Add as many as you like.
// =============================================================================
#include "problem.cuh"

#include <cuda/std/mdspan>

// ---------------------------------------------------------------------------
//  naive: one thread per element, 3D grid over the input (x along i2)
// ---------------------------------------------------------------------------
using cube_view = cuda::std::mdspan<float, cuda::std::dextents<std::size_t, 3>>;  // row-major 3D view
using const_cube_view = cuda::std::mdspan<const float, cuda::std::dextents<std::size_t, 3>>;

struct transpose3d_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in_span, cuda::std::span<float> out_span,
                             int n0, int n1, int n2) {
    const_cube_view in(in_span.data(), n0, n1, n2);  // in(i0, i1, i2)
    cube_view out(out_span.data(), n2, n1, n0);      // out(i2, i1, i0)

    auto idx = cuda::gpu_thread.index(cuda::grid, config);  // 3D index of this thread in the grid
    const int i0 = idx.z, i1 = idx.y, i2 = idx.x;
    if (i0 < n0 && i1 < n1 && i2 < n2) out(i2, i1, i0) = in(i0, i1, i2);
  }
};

void transpose3d_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int n0, int n1, int n2) {
  constexpr int bx = 13, by = 13;
  dim3 grid((n2 + bx - 1) / bx, (n1 + by - 1) / by, n0);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<bx, by>());
  cuda::launch(ctx.stream, config, transpose3d_naive_kernel{}, in, out, n0, n1, n2);
}
REGISTER_TRANSPOSE3D("naive", transpose3d_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
