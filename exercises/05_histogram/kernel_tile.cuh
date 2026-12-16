#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

// bool tile of which entry is valid: select(C condition, T lhs, T rhs)
// Performs an elementwise selection of the values from lhs where condition is true and rhs where condition is false.
// ct::zero:
// Actually no need, we mask the write
// auto tile_in_safe = ct::select(safe, tile_in, ct::zeros<decltype(tile_in)>());
// auto tile_hist_idx = ct::element_cast<int>(tile_in_safe * float(nbins));

namespace ct = cuda::tiles;
using namespace ct::literals;

int constexpr TILE_DIM = 2048;

template <int TILE_DIM_ARG, typename T>
inline __tile__ auto tile_view(T* ptr, int n) {
  ptr = ct::assume_aligned(ptr, 16_ic);
  return ct::partition_view{ct::tensor_span{ptr, ct::extents{n}}, ct::shape<TILE_DIM_ARG>{}};
}

__tile_global__ void histogram_tile_kernel(float* __restrict__ in, unsigned* __restrict__ hist, int n, int nbins) {
  auto in_view = tile_view<TILE_DIM>(in, n);

  auto bid = ct::bid().x;
  auto num_blocks = ct::num_blocks().x;

  bool last_block = bid == num_blocks - 1;

  // Nan for out of bound
  auto tile_in = last_block ? in_view.load_masked(ct::view_padding_nan_t{}, bid) : in_view.load(bid);

  auto safe = (tile_in >= 0.f) & (tile_in < 1.f);  // false for NaN, out of range

  auto tile_hist_idx = ct::element_cast<int>(tile_in * float(nbins));

  ct::atomic_add_masked(hist + tile_hist_idx,                                      // ptrs
                        ct::element_cast<unsigned>(safe),                          // values
                        safe,                                                      // maskÒ
                        ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{}  // gmem atomics
  );
}

inline void histogram_tile(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist) {
  cuda::fill_bytes(ctx.stream, hist, 0);

  int n = int(in.size());

  int num_blocks = (n + TILE_DIM - 1) / TILE_DIM;

  histogram_tile_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), hist.data(),
                                                                int(in.size()), int(hist.size()));
}

REGISTER_HISTOGRAM("tile", histogram_tile);
