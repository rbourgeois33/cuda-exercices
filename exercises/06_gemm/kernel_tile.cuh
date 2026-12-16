#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

template <int TILE_DIM_ARG_X, int TILE_DIM_ARG_Y, typename T>
inline __tile__ auto tile_view(T* ptr, int nx, int ny) {
  ptr = ct::assume_aligned(ptr, 16_ic);
  return ct::partition_view{ct::tensor_span{ptr, ct::extents{nx, ny}}, ct::shape<TILE_DIM_ARG_X, TILE_DIM_ARG_Y>{}};
}
template <int TILE_DIM_M, int TILE_DIM_N, int TILE_DIM_K>
__tile_global__ void gemm_tile_kernel(float* __restrict__ a, float* __restrict__ b, float* __restrict__ c, int m, int n,
                                      int k) {
  auto a_view = tile_view<TILE_DIM_M, TILE_DIM_K>(a, m, k);
  auto b_view = tile_view<TILE_DIM_K, TILE_DIM_N>(b, k, n);
  auto c_view = tile_view<TILE_DIM_M, TILE_DIM_N>(c, m, n);

  const auto bid = ct::bid();
  const auto num_blocks = ct::num_blocks();

  auto acc = ct::zeros<ct::tile<float, ct::shape<TILE_DIM_M, TILE_DIM_N>>>();

  auto K = (k + TILE_DIM_K - 1) / TILE_DIM_K;

  for (auto p : ct::irange(0, K, 1)) {
    bool bound_a = (bid.y == num_blocks.y - 1 || p == K - 1);
    bool bound_b = (p == K - 1 || bid.x == num_blocks.x - 1);

    auto tile_a = (bound_a) ? a_view.load_masked(bid.y, p) : a_view.load(bid.y, p);
    auto tile_b = (bound_b) ? b_view.load_masked(p, bid.x) : b_view.load(p, bid.x);

    acc = ct::mma(tile_a, tile_b, acc);
  }

  bool bound = (bid.y == num_blocks.y - 1 || bid.x == num_blocks.x - 1);

  if (bound) {
    c_view.store_masked(acc, bid.y, bid.x);
  } else {
    c_view.store(acc, bid.y, bid.x);
  }
}

template <int TILE_DIM_M, int TILE_DIM_N, int TILE_DIM_K>
inline void gemm_tile(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k) {
  int num_blocks_x = (n + TILE_DIM_N - 1) / TILE_DIM_N;
  int num_blocks_y = (m + TILE_DIM_M - 1) / TILE_DIM_M;

  dim3 grid(num_blocks_x, num_blocks_y);

  gemm_tile_kernel<TILE_DIM_M, TILE_DIM_N, TILE_DIM_K>
      <<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()), const_cast<float*>(b.data()), c.data(), m, n, k);
}

// REGISTER_GEMM("tile 16x16x16", (gemm_tile<16, 16, 16>));
// REGISTER_GEMM("tile 16x16x32", (gemm_tile<16, 16, 32>));
// REGISTER_GEMM("tile 16x16x64", (gemm_tile<16, 16, 64>));
// REGISTER_GEMM("tile 16x16x128", (gemm_tile<16, 16, 128>));
// REGISTER_GEMM("tile 16x32x16", (gemm_tile<16, 32, 16>));
// REGISTER_GEMM("tile 16x32x32", (gemm_tile<16, 32, 32>));
// REGISTER_GEMM("tile 16x32x64", (gemm_tile<16, 32, 64>));
// REGISTER_GEMM("tile 16x32x128", (gemm_tile<16, 32, 128>));
// REGISTER_GEMM("tile 16x64x16", (gemm_tile<16, 64, 16>));
// REGISTER_GEMM("tile 16x64x32", (gemm_tile<16, 64, 32>));
// REGISTER_GEMM("tile 16x64x64", (gemm_tile<16, 64, 64>));
// REGISTER_GEMM("tile 16x64x128", (gemm_tile<16, 64, 128>));
// REGISTER_GEMM("tile 16x128x16", (gemm_tile<16, 128, 16>));
// REGISTER_GEMM("tile 16x128x32", (gemm_tile<16, 128, 32>));
// REGISTER_GEMM("tile 16x128x64", (gemm_tile<16, 128, 64>));
// REGISTER_GEMM("tile 16x128x128", (gemm_tile<16, 128, 128>));
// REGISTER_GEMM("tile 32x16x16", (gemm_tile<32, 16, 16>));
// REGISTER_GEMM("tile 32x16x32", (gemm_tile<32, 16, 32>));
// REGISTER_GEMM("tile 32x16x64", (gemm_tile<32, 16, 64>));
// REGISTER_GEMM("tile 32x16x128", (gemm_tile<32, 16, 128>));
// REGISTER_GEMM("tile 32x32x16", (gemm_tile<32, 32, 16>));
// REGISTER_GEMM("tile 32x32x32", (gemm_tile<32, 32, 32>));
// REGISTER_GEMM("tile 32x32x64", (gemm_tile<32, 32, 64>));
// REGISTER_GEMM("tile 32x32x128", (gemm_tile<32, 32, 128>));
// REGISTER_GEMM("tile 32x64x16", (gemm_tile<32, 64, 16>));
// REGISTER_GEMM("tile 32x64x32", (gemm_tile<32, 64, 32>));
// REGISTER_GEMM("tile 32x64x64", (gemm_tile<32, 64, 64>));
// REGISTER_GEMM("tile 32x64x128", (gemm_tile<32, 64, 128>));
REGISTER_GEMM("tile 32x128x16", (gemm_tile<32, 128, 16>));
// REGISTER_GEMM("tile 32x128x32", (gemm_tile<32, 128, 32>));
// REGISTER_GEMM("tile 32x128x64", (gemm_tile<32, 128, 64>));
// REGISTER_GEMM("tile 32x128x128", (gemm_tile<32, 128, 128>));
// REGISTER_GEMM("tile 64x16x16", (gemm_tile<64, 16, 16>));
// REGISTER_GEMM("tile 64x16x32", (gemm_tile<64, 16, 32>));
// REGISTER_GEMM("tile 64x16x64", (gemm_tile<64, 16, 64>));
// REGISTER_GEMM("tile 64x16x128", (gemm_tile<64, 16, 128>));
// REGISTER_GEMM("tile 64x32x16", (gemm_tile<64, 32, 16>));
// REGISTER_GEMM("tile 64x32x32", (gemm_tile<64, 32, 32>));
// REGISTER_GEMM("tile 64x32x64", (gemm_tile<64, 32, 64>));
// REGISTER_GEMM("tile 64x32x128", (gemm_tile<64, 32, 128>));
// REGISTER_GEMM("tile 64x64x16", (gemm_tile<64, 64, 16>));
// REGISTER_GEMM("tile 64x64x32", (gemm_tile<64, 64, 32>));
// REGISTER_GEMM("tile 64x64x64", (gemm_tile<64, 64, 64>));
// REGISTER_GEMM("tile 64x64x128", (gemm_tile<64, 64, 128>));
// REGISTER_GEMM("tile 64x128x16", (gemm_tile<64, 128, 16>));
// REGISTER_GEMM("tile 64x128x32", (gemm_tile<64, 128, 32>));
// REGISTER_GEMM("tile 64x128x64", (gemm_tile<64, 128, 64>));
// REGISTER_GEMM("tile 64x128x128", (gemm_tile<64, 128, 128>));
// REGISTER_GEMM("tile 128x16x16", (gemm_tile<128, 16, 16>));
// REGISTER_GEMM("tile 128x16x32", (gemm_tile<128, 16, 32>));
// REGISTER_GEMM("tile 128x16x64", (gemm_tile<128, 16, 64>));
// REGISTER_GEMM("tile 128x16x128", (gemm_tile<128, 16, 128>));
// REGISTER_GEMM("tile 128x32x16", (gemm_tile<128, 32, 16>));
// REGISTER_GEMM("tile 128x32x32", (gemm_tile<128, 32, 32>));
// REGISTER_GEMM("tile 128x32x64", (gemm_tile<128, 32, 64>));
// REGISTER_GEMM("tile 128x32x128", (gemm_tile<128, 32, 128>));
// REGISTER_GEMM("tile 128x64x16", (gemm_tile<128, 64, 16>));
// REGISTER_GEMM("tile 128x64x32", (gemm_tile<128, 64, 32>));
// REGISTER_GEMM("tile 128x64x64", (gemm_tile<128, 64, 64>));
// REGISTER_GEMM("tile 128x64x128", (gemm_tile<128, 64, 128>));
// REGISTER_GEMM("tile 128x128x16", (gemm_tile<128, 128, 16>));
// REGISTER_GEMM("tile 128x128x32", (gemm_tile<128, 128, 32>));
// REGISTER_GEMM("tile 128x128x64", (gemm_tile<128, 128, 64>));
// REGISTER_GEMM("tile 128x128x128", (gemm_tile<128, 128, 128>));
