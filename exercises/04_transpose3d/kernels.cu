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
#include <cuda/mdspan>  // cuda::restrict_mdspan: mdspan whose accessor is __restrict__

using restrict_cube_view = cuda::restrict_mdspan<float, cuda::std::dextents<std::size_t, 3>>;
using restrict_const_cube_view = cuda::restrict_mdspan<const float, cuda::std::dextents<std::size_t, 3>>;

template <int PADDING>
struct transpose3d_smem_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in_span, cuda::std::span<float> out_span,
                             int nz, int ny, int nx) {
    restrict_const_cube_view in(in_span.data(), nz, ny, nx);
    restrict_cube_view out(out_span.data(), nx, ny, nz);

    constexpr int block_dim = cuda::gpu_thread.static_dims(cuda::block, config).x;

    static_assert(block_dim == cuda::gpu_thread.static_dims(cuda::block, config).y);
    static_assert(block_dim == cuda::gpu_thread.static_dims(cuda::block, config).z);

    // Static shared memory
    // padding on nx: row lenght, stride between row.
    __shared__ float smem_tile[block_dim][block_dim][block_dim + PADDING];

    auto tid_g = cuda::gpu_thread.index(cuda::grid, config);   // 3D index of this thread in the grid
    auto tid_b = cuda::gpu_thread.index(cuda::block, config);  // 3D index of this thread in the block
    auto bid = cuda::block.index(cuda::grid, config);          // 3D index of this block in the grid

    const auto ix_r = tid_g.x;
    const auto iy_r = tid_g.y;
    const auto iz_r = tid_g.z;

    const auto ix_w = bid.z * block_dim + tid_b.x;
    const auto iy_w = bid.y * block_dim + tid_b.y;
    const auto iz_w = bid.x * block_dim + tid_b.z;

    // LR: contiguous gmem reads.
    if (iz_r < nz && iy_r < ny && ix_r < nx) smem_tile[tid_b.z][tid_b.y][tid_b.x] = in(iz_r, iy_r, ix_r);

    __syncthreads();

    // LR: continous gmem writes. Swap bound checks !!!!
    if (iz_w < nx && iy_w < ny && ix_w < nz) out(iz_w, iy_w, ix_w) = smem_tile[tid_b.x][tid_b.y][tid_b.z];
  }
};

constexpr int block_dim = 8;

void transpose3d_smem(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int nz, int ny, int nx) {
  dim3 grid((nx + block_dim - 1) / block_dim, (ny + block_dim - 1) / block_dim, (nz + block_dim - 1) / block_dim);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<block_dim, block_dim, block_dim>());
  cuda::launch(ctx.stream, config, transpose3d_smem_kernel<0>{}, in, out, nz, ny, nx);
}
REGISTER_TRANSPOSE3D("+ smem", transpose3d_smem);

void transpose3d_no_bank_conflicts(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int nz, int ny, int nx) {
  dim3 grid((nx + block_dim - 1) / block_dim, (ny + block_dim - 1) / block_dim, (nz + block_dim - 1) / block_dim);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<block_dim, block_dim, block_dim>());
  cuda::launch(ctx.stream, config, transpose3d_smem_kernel<1>{}, in, out, nz, ny, nx);
}
REGISTER_TRANSPOSE3D("+ no bank conflicts ", transpose3d_no_bank_conflicts);
