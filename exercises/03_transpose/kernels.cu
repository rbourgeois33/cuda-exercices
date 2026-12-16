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
#include <cuda/mdspan>  // cuda::restrict_mdspan: mdspan whose accessor is __restrict__

using restrict_matrix_view = cuda::restrict_mdspan<float, cuda::std::dextents<std::size_t, 2>>;
using restrict_const_matrix_view = cuda::restrict_mdspan<const float, cuda::std::dextents<std::size_t, 2>>;

template <int PADDING>
struct transpose_smem_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in_span, cuda::std::span<float> out_span,
                             int ny, int nx) {
    restrict_const_matrix_view in(in_span.data(), ny, nx);
    restrict_matrix_view out(out_span.data(), nx, ny);

    constexpr int block_dim = cuda::gpu_thread.static_dims(cuda::block, config).x;

    static_assert(block_dim == cuda::gpu_thread.static_dims(cuda::block, config).y);

    // Static shared memory
    // padding on nx: row lenght, stride between row.
    __shared__ float smem_tile[block_dim][block_dim + PADDING];

    auto tid_g = cuda::gpu_thread.index(cuda::grid, config);   // 3D index of this thread in the grid
    auto tid_b = cuda::gpu_thread.index(cuda::block, config);  // 3D index of this thread in the block
    auto bid = cuda::block.index(cuda::grid, config);          // 3D index of this block in the grid

    assert(tid_b.x < block_dim);
    assert(tid_b.y < block_dim);
    assert(bid.y < (ny + block_dim - 1) / block_dim);
    assert(bid.x < (nx + block_dim - 1) / block_dim);

    const auto ix_r = tid_g.x;
    const auto iy_r = tid_g.y;

    const auto ix_w = bid.y * block_dim + tid_b.x;
    const auto iy_w = bid.x * block_dim + tid_b.y;

    // LR: contiguous gmem reads.
    if (iy_r < ny && ix_r < nx) smem_tile[tid_b.y][tid_b.x] = in(iy_r, ix_r);

    __syncthreads();

    // LR: continous gmem writes. Swap bound checks !!!!
    if (iy_w < nx && ix_w < ny) out(iy_w, ix_w) = smem_tile[tid_b.x][tid_b.y];
  }
};

constexpr int block_dim = 32;

void transpose_smem(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx) {
  dim3 grid((nx + block_dim - 1) / block_dim, (ny + block_dim - 1) / block_dim);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<block_dim, block_dim>());
  cuda::launch(ctx.stream, config, transpose_smem_kernel<0>{}, in, out, ny, nx);
}
REGISTER_TRANSPOSE("+ smem", transpose_smem);

void transpose_no_bank_conflicts(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx) {
  dim3 grid((nx + block_dim - 1) / block_dim, (ny + block_dim - 1) / block_dim);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<block_dim, block_dim>());
  cuda::launch(ctx.stream, config, transpose_smem_kernel<1>{}, in, out, ny, nx);
}
REGISTER_TRANSPOSE("+ no bank conflicts", transpose_no_bank_conflicts);
