#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

template <int TILE_DIM_ARG_N, int TILE_DIM_ARG_M, typename T>
inline __tile__ auto tile_view(T* ptr, int nx, int ny) {
  ptr = ct::assume_aligned(ptr, 16_ic);
  return ct::partition_view{ct::tensor_span{ptr, ct::extents{nx, ny}}, ct::shape<TILE_DIM_ARG_N, TILE_DIM_ARG_M>{}};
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
  int num_blocks_n = (n + TILE_DIM_N - 1) / TILE_DIM_N;
  int num_blocks_m = (m + TILE_DIM_M - 1) / TILE_DIM_M;

  dim3 grid(num_blocks_n, num_blocks_m);

  gemm_tile_kernel<TILE_DIM_M, TILE_DIM_N, TILE_DIM_K>
      <<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()), const_cast<float*>(b.data()), c.data(), m, n, k);
}

REGISTER_GEMM("tile 16x128x16", (gemm_tile<16, 128, 16>));
REGISTER_GEMM("tile 32x128x16", (gemm_tile<32, 128, 16>));
REGISTER_GEMM("tile 64x32x16", (gemm_tile<64, 32, 16>));
REGISTER_GEMM("tile 64x64x16", (gemm_tile<64, 64, 16>));
REGISTER_GEMM("tile 128x64x16", (gemm_tile<128, 64, 16>));

template <int TILE_DIM_M, int TILE_DIM_N, int TILE_DIM_K, int GROUP_M>
[[using cutile: hint(0, occupancy = 2)]]
__tile_global__ void gemm_tile_swizzle_kernel(float* __restrict__ a, float* __restrict__ b, float* __restrict__ c,
                                              int m, int n, int k, int num_blocks_m, int num_blocks_n) {
  auto a_view = tile_view<TILE_DIM_M, TILE_DIM_K>(a, m, k);
  auto b_view = tile_view<TILE_DIM_K, TILE_DIM_N>(b, k, n);
  auto c_view = tile_view<TILE_DIM_M, TILE_DIM_N>(c, m, n);

  const int pid = ct::bid().x;
  const int num_pid_in_group = GROUP_M * num_blocks_n;
  const int group_id = pid / num_pid_in_group;
  const int first_bid_m = group_id * GROUP_M;
  const int rows_left = num_blocks_m - first_bid_m;
  const int group_size_m = (rows_left < GROUP_M) ? rows_left : GROUP_M;
  const int bid_m = first_bid_m + (pid % num_pid_in_group) % group_size_m;
  const int bid_n = (pid % num_pid_in_group) / group_size_m;

  auto acc = ct::zeros<ct::tile<float, ct::shape<TILE_DIM_M, TILE_DIM_N>>>();

  auto K = (k + TILE_DIM_K - 1) / TILE_DIM_K;

  for (auto p : ct::irange(0, K, 1)) {
    bool bound_a = (bid_m == num_blocks_m - 1 || p == K - 1);
    bool bound_b = (p == K - 1 || bid_n == num_blocks_n - 1);

    auto tile_a = (bound_a) ? a_view.load_masked(bid_m, p) : a_view.load(bid_m, p);
    auto tile_b = (bound_b) ? b_view.load_masked(p, bid_n) : b_view.load(p, bid_n);

    acc = ct::mma(tile_a, tile_b, acc);
  }

  bool bound = (bid_m == num_blocks_m - 1 || bid_n == num_blocks_n - 1);

  if (bound) {
    c_view.store_masked(acc, bid_m, bid_n);
  } else {
    c_view.store(acc, bid_m, bid_n);
  }
}

template <int TILE_DIM_M, int TILE_DIM_N, int TILE_DIM_K, int GROUP_M>
inline void gemm_tile_swizzle(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n,
                              int k) {
  int num_blocks_m = (m + TILE_DIM_M - 1) / TILE_DIM_M;
  int num_blocks_n = (n + TILE_DIM_N - 1) / TILE_DIM_N;

  dim3 grid(num_blocks_m * num_blocks_n);

  gemm_tile_swizzle_kernel<TILE_DIM_M, TILE_DIM_N, TILE_DIM_K, GROUP_M><<<grid, 1, 0, ctx.stream.get()>>>(
      const_cast<float*>(a.data()), const_cast<float*>(b.data()), c.data(), m, n, k, num_blocks_m, num_blocks_n);
}

REGISTER_GEMM("tile + swizzle 16x128x16 g4", (gemm_tile_swizzle<16, 128, 16, 4>));
REGISTER_GEMM("tile + swizzle 16x128x16 g8", (gemm_tile_swizzle<16, 128, 16, 8>));
REGISTER_GEMM("tile + swizzle 16x128x16 g16", (gemm_tile_swizzle<16, 128, 16, 16>));
REGISTER_GEMM("tile + swizzle 16x128x16 g32", (gemm_tile_swizzle<16, 128, 16, 32>));
REGISTER_GEMM("tile + swizzle 16x128x16 g64", (gemm_tile_swizzle<16, 128, 16, 64>));
REGISTER_GEMM("tile + swizzle 32x128x16 g4", (gemm_tile_swizzle<32, 128, 16, 4>));
REGISTER_GEMM("tile + swizzle 32x128x16 g8", (gemm_tile_swizzle<32, 128, 16, 8>));
REGISTER_GEMM("tile + swizzle 32x128x16 g16", (gemm_tile_swizzle<32, 128, 16, 16>));
REGISTER_GEMM("tile + swizzle 32x128x16 g32", (gemm_tile_swizzle<32, 128, 16, 32>));
REGISTER_GEMM("tile + swizzle 32x128x16 g64", (gemm_tile_swizzle<32, 128, 16, 64>));
REGISTER_GEMM("tile + swizzle 64x32x16 g4", (gemm_tile_swizzle<64, 32, 16, 4>));
REGISTER_GEMM("tile + swizzle 64x32x16 g8", (gemm_tile_swizzle<64, 32, 16, 8>));
REGISTER_GEMM("tile + swizzle 64x32x16 g16", (gemm_tile_swizzle<64, 32, 16, 16>));
REGISTER_GEMM("tile + swizzle 64x32x16 g32", (gemm_tile_swizzle<64, 32, 16, 32>));
REGISTER_GEMM("tile + swizzle 64x32x16 g64", (gemm_tile_swizzle<64, 32, 16, 64>));
REGISTER_GEMM("tile + swizzle 64x64x16 g4", (gemm_tile_swizzle<64, 64, 16, 4>));
REGISTER_GEMM("tile + swizzle 64x64x16 g8", (gemm_tile_swizzle<64, 64, 16, 8>));
REGISTER_GEMM("tile + swizzle 64x64x16 g16", (gemm_tile_swizzle<64, 64, 16, 16>));
REGISTER_GEMM("tile + swizzle 64x64x16 g32", (gemm_tile_swizzle<64, 64, 16, 32>));
REGISTER_GEMM("tile + swizzle 64x64x16 g64", (gemm_tile_swizzle<64, 64, 16, 64>));
REGISTER_GEMM("tile + swizzle 128x64x16 g4", (gemm_tile_swizzle<128, 64, 16, 4>));
REGISTER_GEMM("tile + swizzle 128x64x16 g8", (gemm_tile_swizzle<128, 64, 16, 8>));
REGISTER_GEMM("tile + swizzle 128x64x16 g16", (gemm_tile_swizzle<128, 64, 16, 16>));
REGISTER_GEMM("tile + swizzle 128x64x16 g32", (gemm_tile_swizzle<128, 64, 16, 32>));
REGISTER_GEMM("tile + swizzle 128x64x16 g64", (gemm_tile_swizzle<128, 64, 16, 64>));
