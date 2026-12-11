// Exercise 02 — reduction (medium)
//
//   out[0] = in[0] + in[1] + ... + in[n-1]       n = in.size() >= 1,  out.size() == 1
//
// The test data are small integers stored as floats, so the result is exact
// whatever the order of the additions: the check is bit-exact.
// `out` contains garbage when you are called: you must overwrite it.
#pragma once
#include "harness.cuh"

#include <cuda/atomic>

using ReduceFn = std::function<void(ex::Context& ctx, const ex::fvec& in, ex::fvec& out)>;

#define REGISTER_REDUCE(name, fn) EX_REGISTER(ReduceFn, name, fn)
