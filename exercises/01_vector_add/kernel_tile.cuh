// =============================================================================
//  Exercise 01 — vector addition with CUDA Tile C++:   c[i] = a[i] + b[i]
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//
//  A tile kernel is written for a whole block: you load / compute / store
//  tiles (small arrays whose dimensions are powers of two), the compiler maps
//  them to threads.  Launch it with  <<<num_blocks, 1>>>  (block size must be 1).
//
//  Same signature and registration as in kernels.cu:
//      void my_impl(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c);
//      REGISTER_VECTOR_ADD("name", my_impl);
// =============================================================================
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

// ---------------------------------------------------------------------------
//  tile naive: one tile of 1024 elements per block, masked load / store
// ---------------------------------------------------------------------------
__tile_global__ void vector_add_tile_naive_kernel(float* __restrict__ a, float* __restrict__ b, float* __restrict__ c,
                                                  int n) {
  // views of the arrays (n elements) cut into tiles of 1024 elements
  auto av = ct::partition_view{ct::tensor_span{a, ct::extents{n}}, ct::shape{1024_ic}};
  auto bv = ct::partition_view{ct::tensor_span{b, ct::extents{n}}, ct::shape{1024_ic}};
  auto cv = ct::partition_view{ct::tensor_span{c, ct::extents{n}}, ct::shape{1024_ic}};

  int t = ct::bid().x;  // tile index of this block

  // masked load / store: elements past n are not read / written
  cv.store_masked(av.load_masked(t) + bv.load_masked(t), t);
}

inline void vector_add_tile_naive(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int tile = 1024;
  int n = int(c.size());
  int num_blocks = (n + tile - 1) / tile;
  // tile kernels take plain pointers and are launched with <<<grid, 1>>>
  vector_add_tile_naive_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()),
                                                                       const_cast<float*>(b.data()), c.data(), n);
}
REGISTER_VECTOR_ADD("tile naive", vector_add_tile_naive);

// ---------------------------------------------------------------------------
//  tile +mask optim: only the last tile (possibly partial) is masked, all the
//  full tiles use plain load / store.  The branch is uniform over the block.
// ---------------------------------------------------------------------------
__tile_global__ void vector_add_tile_mask_kernel(float* __restrict__ a, float* __restrict__ b, float* __restrict__ c,
                                                 int n) {
  auto av = ct::partition_view{ct::tensor_span{a, ct::extents{n}}, ct::shape{1024_ic}};
  auto bv = ct::partition_view{ct::tensor_span{b, ct::extents{n}}, ct::shape{1024_ic}};
  auto cv = ct::partition_view{ct::tensor_span{c, ct::extents{n}}, ct::shape{1024_ic}};

  int t = ct::bid().x;
  int last = (n - 1) / 1024;  // index of the last tile

  if (t == last && n % 1024 != 0)
    cv.store_masked(av.load_masked(t) + bv.load_masked(t), t);  // partial last tile
  else
    cv.store(av.load(t) + bv.load(t), t);  // full tile
}

inline void vector_add_tile_mask(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int tile = 1024;
  int n = int(c.size());
  int num_blocks = (n + tile - 1) / tile;
  vector_add_tile_mask_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()),
                                                                      const_cast<float*>(b.data()), c.data(), n);
}
REGISTER_VECTOR_ADD("tile +mask optim", vector_add_tile_mask);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
