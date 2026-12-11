// Exercise 07 — inclusive scan / prefix sum (extra hard)
//
//   out[i] = in[0] + in[1] + ... + in[i]        for i in [0, n),   n = in.size() >= 1
//
// The test data are small integers stored as floats, so the result is exact
// whatever the order of the additions: the check is bit-exact.
#pragma once
#include "harness.cuh"

#include <cuda/atomic>

using ScanFn = std::function<void(ex::Context& ctx, const ex::fvec& in, ex::fvec& out)>;

#define REGISTER_SCAN(name, fn) EX_REGISTER(ScanFn, name, fn)
