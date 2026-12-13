// =============================================================================
//  Exercise 01 — vector addition with CUDA Tile C++:   c[i] = a[i] + b[i]
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//  A tile kernel is written for a whole block: you load / compute / store
//  tiles (small arrays whose dimensions are powers of two), the compiler maps
//  them to threads.  Launch it with  <<<num_blocks, 1>>>  (block size must be 1).
//  Tile kernels take plain pointers (const_cast the inputs).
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
//  tile: placeholder that computes nothing (fails the check). Write it!
// ---------------------------------------------------------------------------
__tile_global__ void vector_add_tile_kernel(float* a, float* b, float* c, int n) {}

inline void vector_add_tile(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  dim3 grid(1);  // choose the grid
  vector_add_tile_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()), const_cast<float*>(b.data()),
                                                           c.data(), int(c.size()));
}
// placeholder, solved below
// REGISTER_VECTOR_ADD("tile", vector_add_tile);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------

// Dont apply the mask all the time, assume align and restrict

__tile_global__ void vector_add_tile_mask_kernel(float* __restrict__ a, float* __restrict__ b, float* __restrict__ c,
                                                 int n) {
  a = ct::assume_aligned(a, 16_ic);
  b = ct::assume_aligned(b, 16_ic);
  c = ct::assume_aligned(c, 16_ic);

  auto a_view = ct::partition_view{ct::tensor_span{a, ct::extents{n}}, ct::shape{1024_ic}};
  auto b_view = ct::partition_view{ct::tensor_span{b, ct::extents{n}}, ct::shape{1024_ic}};
  auto c_view = ct::partition_view{ct::tensor_span{c, ct::extents{n}}, ct::shape{1024_ic}};

  int bid = ct::bid().x;      // block index = tile index
  int last = (n - 1) / 1024;  // index of the last tile

  if (bid == last && n % 1024 != 0)
    c_view.store_masked(a_view.load_masked(bid) + b_view.load_masked(bid), bid);  // partial last tile
  else
    c_view.store(a_view.load(bid) + b_view.load(bid), bid);  // full tile
}

inline void vector_add_tile_mask(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int tile_dim = 1024;  // must match the tile shape in the kernel
  int n = int(c.size());
  int num_blocks = (n + tile_dim - 1) / tile_dim;
  vector_add_tile_mask_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()),
                                                                      const_cast<float*>(b.data()), c.data(), n);
}
REGISTER_VECTOR_ADD("tile +mask optim", vector_add_tile_mask);
