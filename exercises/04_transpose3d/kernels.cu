// =============================================================================
//  Exercise 04 — 3D transpose:   out[ix][iy][iz] = in[iz][iy][ix]
//
//  `in` is nz x ny x nx (row-major), `out` is nx x ny x nz (row-major).
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int nz, int ny, int nx);
//  Register with REGISTER_TRANSPOSE3D("name", my_impl).  Add as many as you like.
// =============================================================================
#include "problem.cuh"

#include <cuda/std/mdspan>

using cube_view = cuda::std::mdspan<float, cuda::std::dextents<std::size_t, 3>>;  // row-major 3D view
using const_cube_view = cuda::std::mdspan<const float, cuda::std::dextents<std::size_t, 3>>;

// ---------------------------------------------------------------------------
//  naive: one thread per element, 3D grid over the input (x along ix)
// ---------------------------------------------------------------------------
struct transpose3d_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in_span, cuda::std::span<float> out_span,
                             int nz, int ny, int nx) {
    const_cube_view in(in_span.data(), nz, ny, nx);  // in(iz, iy, ix)
    cube_view out(out_span.data(), nx, ny, nz);      // out(ix, iy, iz)

    auto tid_g = cuda::gpu_thread.index(cuda::grid, config);  // 3D index of this thread in the grid
    const int ix = tid_g.x, iy = tid_g.y, iz = tid_g.z;
    if (iz < nz && iy < ny && ix < nx) out(ix, iy, iz) = in(iz, iy, ix);
  }
};

void transpose3d_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int nz, int ny, int nx) {
  constexpr int block_dim_x = 32, block_dim_y = 8;
  dim3 grid((nx + block_dim_x - 1) / block_dim_x, (ny + block_dim_y - 1) / block_dim_y, nz);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<block_dim_x, block_dim_y>());
  cuda::launch(ctx.stream, config, transpose3d_naive_kernel{}, in, out, nz, ny, nx);
}
REGISTER_TRANSPOSE3D("naive", transpose3d_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
