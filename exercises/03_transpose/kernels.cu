// =============================================================================
//  Exercise 03 — matrix transpose:   out[c][r] = in[r][c]
//
//  `in` is rows x cols (row-major), `out` is cols x rows (row-major).
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int rows, int cols);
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
                             int rows, int cols) {
    const_matrix_view in(in_span.data(), rows, cols);  // in(r, c)
    matrix_view out(out_span.data(), cols, rows);      // out(c, r)

    auto idx = cuda::gpu_thread.index(cuda::grid, config);  // 3D index of this thread in the grid
    int c = idx.x, r = idx.y;
    if (r < rows && c < cols) out(c, r) = in(r, c);
  }
};

void transpose_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int rows, int cols) {
  constexpr int bx = 13, by = 13;
  dim3 grid((cols + bx - 1) / bx, (rows + by - 1) / by);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<bx, by>());
  cuda::launch(ctx.stream, config, transpose_naive_kernel{}, in, out, rows, cols);
}
REGISTER_TRANSPOSE("naive", transpose_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
