// Exercise 05 — histogram (medium)
//
//   nbins = hist.size()
//   for every sample x in `in`:
//       if 0 <= x < 1:  hist[int(x * nbins)] += 1      (samples outside [0,1) are ignored)
//
// `hist` contains garbage when you are called: you must zero it yourself.
// Test cases include 1 bin, a few thousand bins, out-of-range samples, and
// "all samples in the same bin".
#pragma once
#include "harness.cuh"

#include <cuda/atomic>

using HistogramFn = std::function<void(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist)>;

#define REGISTER_HISTOGRAM(name, fn) EX_REGISTER(HistogramFn, name, fn)
