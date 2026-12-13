
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

int constexpr TILE_DIM = 1024;

template <int TILE_DIM_ARG, typename T>
inline __tile__ auto tile_view(T* ptr, int n) {
  ptr = ct::assume_aligned(ptr, 16_ic);
  return ct::partition_view{ct::tensor_span{ptr, ct::extents{n}}, ct::shape<TILE_DIM_ARG>{}};
}

__tile_global__ void reduce_tile_kernel(const float* __restrict__ in, float* __restrict__ out, const int n) {
  auto in_view = tile_view<TILE_DIM>(in, n);
  out = ct::assume_aligned(out, 16_ic);

  const int bid = ct::bid().x;
  const int num_blocks = ct::num_blocks().x;

  const auto tile_in = (bid == num_blocks - 1) ? in_view.load_masked(bid) : in_view.load(bid);

  auto sum_tile = ct::sum(tile_in, 0_ic);

  ct::atomic_add(out, (float)sum_tile,          // accumulate the scalar into out[0]
                 ct::memory_order_relaxed_t{},  // single-location accumulator -> relaxed suffices
                 ct::thread_scope_device_t{});  // visible across the device
}

inline void reduce_tile(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);

  int n = int(in.size());

  int num_blocks = (n + TILE_DIM - 1) / TILE_DIM;
  reduce_tile_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), int(in.size()));
}
REGISTER_REDUCE("tile", reduce_tile);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
