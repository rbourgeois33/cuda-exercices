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

int constexpr TILE_DIM = 128;
using tile_shape = ct::shape<TILE_DIM>;

__tile_global__ void vector_add_tile_kernel(float* a, float* b, float* c, int n) {
  auto a_view = ct::partition_view{ct::tensor_span{a, ct::extents{n}}, tile_shape{}};
  auto b_view = ct::partition_view{ct::tensor_span{b, ct::extents{n}}, tile_shape{}};
  auto c_view = ct::partition_view{ct::tensor_span{c, ct::extents{n}}, tile_shape{}};

  int bid = ct::bid().x;

  c_view.store_masked(a_view.load_masked(bid) + b_view.load_masked(bid), bid);
}

inline void vector_add_tile(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  int n = int(c.size());
  int num_blocks = (n + TILE_DIM - 1) / TILE_DIM;

  vector_add_tile_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()),
                                                                 const_cast<float*>(b.data()), c.data(), int(c.size()));
}

REGISTER_VECTOR_ADD("tile", vector_add_tile);

// Apply  https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-tile-kernels.html#c-performance-tips

template <int TILE_DIM_ARG, typename T>
inline __tile__ auto tile_view(T* ptr, int n) {
  ptr = ct::assume_aligned(ptr, 16_ic);
  return ct::partition_view{ct::tensor_span{ptr, ct::extents{n}}, ct::shape<TILE_DIM_ARG>{}};
}

__tile_global__ void vector_add_tile_perf_tips_kernel(float* __restrict__ a, float* __restrict__ b,
                                                      float* __restrict__ c, int n) {
  auto a_view = tile_view<TILE_DIM>(a, n);
  auto b_view = tile_view<TILE_DIM>(b, n);
  auto c_view = tile_view<TILE_DIM>(c, n);

  int bid = ct::bid().x;

  c_view.store_masked(a_view.load_masked(bid) + b_view.load_masked(bid), bid);
}

inline void vector_add_tile_perf_tips(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  int n = int(c.size());
  int num_blocks = (n + TILE_DIM - 1) / TILE_DIM;

  vector_add_tile_perf_tips_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(
      const_cast<float*>(a.data()), const_cast<float*>(b.data()), c.data(), int(c.size()));
}

REGISTER_VECTOR_ADD("tile + perf tips", vector_add_tile_perf_tips);

// Dont apply the mask all the time, assume align and restrict

__tile_global__ void vector_add_tile_mask_kernel(float* __restrict__ a, float* __restrict__ b, float* __restrict__ c,
                                                 int n) {
  auto a_view = tile_view<TILE_DIM>(a, n);
  auto b_view = tile_view<TILE_DIM>(b, n);
  auto c_view = tile_view<TILE_DIM>(c, n);

  int bid = ct::bid().x;
  const int num_blocks = ct::num_blocks().x;

  if (bid == num_blocks - 1)
    c_view.store_masked(a_view.load_masked(bid) + b_view.load_masked(bid), bid);
  else
    c_view.store(a_view.load(bid) + b_view.load(bid), bid);
}

inline void vector_add_tile_mask(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  int n = int(c.size());
  int num_blocks = (n + TILE_DIM - 1) / TILE_DIM;
  vector_add_tile_mask_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()),
                                                                      const_cast<float*>(b.data()), c.data(), n);
}
REGISTER_VECTOR_ADD("tile + mask optim", vector_add_tile_mask);
