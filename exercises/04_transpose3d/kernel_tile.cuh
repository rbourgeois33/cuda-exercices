
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

int constexpr TILE_DIM_X = 32;
int constexpr TILE_DIM_Y = 16;
int constexpr TILE_DIM_Z = 16;

template <int TILE_DIM_ARG_X, int TILE_DIM_ARG_Y, int TILE_DIM_ARG_Z, typename T>
inline __tile__ auto tile_view(T* ptr, int nx, int ny, int nz) {
  ptr = ct::assume_aligned(ptr, 16_ic);
  return ct::partition_view{ct::tensor_span{ptr, ct::extents{nx, ny, nz}},
                            ct::shape<TILE_DIM_ARG_X, TILE_DIM_ARG_Y, TILE_DIM_ARG_Z>{}};
}

// ---------------------------------------------------------------------------
//  tile: placeholder that computes nothing (fails the check). Write it!
// ---------------------------------------------------------------------------
__tile_global__ void transpose3d_tile_kernel(float* __restrict__ in, float* __restrict__ out, int nz, int ny, int nx) {
  auto in_view = tile_view<TILE_DIM_Z, TILE_DIM_Y, TILE_DIM_X>(in, nz, ny, nx);
  auto out_view = tile_view<TILE_DIM_X, TILE_DIM_Y, TILE_DIM_Z>(out, nx, ny, nz);

  const auto bid = ct::bid();
  const auto num_blocks = ct::num_blocks();

  const bool bound_check = ((bid.x == num_blocks.x - 1) || (bid.y == num_blocks.y - 1) || (bid.z == num_blocks.z - 1));

  auto tile_in = (bound_check) ? in_view.load_masked(bid.z, bid.y, bid.x) : in_view.load(bid.z, bid.y, bid.x);

  auto tile_in_tr = ct::permute(tile_in, ct::dimension_map{2_ic, 1_ic, 0_ic});

  if (bound_check) {
    out_view.store_masked(tile_in_tr, bid.x, bid.y, bid.z);
  } else {
    out_view.store(tile_in_tr, bid.x, bid.y, bid.z);
  }
}

inline void transpose3d_tile(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int nz, int ny, int nx) {
  int num_blocks_x = (nx + TILE_DIM_X - 1) / TILE_DIM_X;
  int num_blocks_y = (ny + TILE_DIM_Y - 1) / TILE_DIM_Y;
  int num_blocks_z = (nz + TILE_DIM_Z - 1) / TILE_DIM_Z;

  dim3 grid(num_blocks_x, num_blocks_y, num_blocks_z);
  transpose3d_tile_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), nz, ny, nx);
}

REGISTER_TRANSPOSE3D("tile", transpose3d_tile);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
