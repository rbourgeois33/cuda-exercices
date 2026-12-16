// =============================================================================
//  Exercise 03 — matrix transpose:   out[ix][iy] = in[iy][ix]
//
//  `in` is ny x nx (row-major), `out` is nx x ny (row-major).
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx);
//  Register with REGISTER_TRANSPOSE("name", my_impl).  Add as many as you like.
// =============================================================================
#include "problem.cuh"

#include <cuda/std/mdspan>

using matrix_view = cuda::std::mdspan<float, cuda::std::dextents<std::size_t, 2>>;  // row-major 2D view
using const_matrix_view = cuda::std::mdspan<const float, cuda::std::dextents<std::size_t, 2>>;

// ---------------------------------------------------------------------------
//  naive: one thread per element, 2D grid
// ---------------------------------------------------------------------------
struct transpose_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in_span, cuda::std::span<float> out_span,
                             int ny, int nx) {
    const_matrix_view in(in_span.data(), ny, nx);  // in(iy, ix)
    matrix_view out(out_span.data(), nx, ny);      // out(ix, iy)

    auto tid_g = cuda::gpu_thread.index(cuda::grid, config);  // 3D index of this thread in the grid
    int ix = tid_g.x, iy = tid_g.y;
    if (iy < ny && ix < nx) out(ix, iy) = in(iy, ix);
  }
};

void transpose_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx) {
  constexpr int block_dim_x = 32, block_dim_y = 8;
  dim3 grid((nx + block_dim_x - 1) / block_dim_x, (ny + block_dim_y - 1) / block_dim_y);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<block_dim_x, block_dim_y>());
  cuda::launch(ctx.stream, config, transpose_naive_kernel{}, in, out, ny, nx);
}
REGISTER_TRANSPOSE("naive", transpose_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
