
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

int constexpr TILE_DIM_X = 64;
int constexpr TILE_DIM_Y = 16;

template <int TILE_DIM_ARG_X, int TILE_DIM_ARG_Y, typename T>
inline __tile__ auto tile_view(T* ptr, int nx, int ny) {
  ptr = ct::assume_aligned(ptr, 16_ic);
  return ct::partition_view{ct::tensor_span{ptr, ct::extents{nx, ny}}, ct::shape<TILE_DIM_ARG_X, TILE_DIM_ARG_Y>{}};
}

__tile_global__ void transpose_tile_kernel(float* __restrict__ in, float* __restrict__ out, int ny, int nx) {
  auto in_view = tile_view<TILE_DIM_Y, TILE_DIM_X>(in, ny, nx);
  auto out_view = tile_view<TILE_DIM_X, TILE_DIM_Y>(out, nx, ny);

  const auto bid = ct::bid();
  const auto num_blocks = ct::num_blocks();

  const bool bound_check = ((bid.x == num_blocks.x - 1) || (bid.y == num_blocks.y - 1));

  auto tile_in = (bound_check) ? in_view.load_masked(bid.y, bid.x) : in_view.load(bid.y, bid.x);

  auto tile_in_tr = ct::transpose(tile_in);

  if (bound_check) {
    out_view.store_masked(tile_in_tr, bid.x, bid.y);
  } else {
    out_view.store(tile_in_tr, bid.x, bid.y);
  }
}

inline void transpose_tile(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx) {
  int num_blocks_x = (nx + TILE_DIM_X - 1) / TILE_DIM_X;
  int num_blocks_y = (ny + TILE_DIM_Y - 1) / TILE_DIM_Y;

  dim3 grid(num_blocks_x, num_blocks_y);
  transpose_tile_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), ny, nx);
}
REGISTER_TRANSPOSE("tile", transpose_tile);
