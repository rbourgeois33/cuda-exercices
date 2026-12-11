// Exercise 04 — 3D transpose (medium)
//
//   in  : n0 x n1 x n2 array, row-major     in[(i0 * n1 + i1) * n2 + i2]
//   out : n2 x n1 x n0 array, row-major     out[(i2 * n1 + i1) * n0 + i0] = in[(i0 * n1 + i1) * n2 + i2]
//
//   i.e.  out[i2][i1][i0] = in[i0][i1][i2]   (axes 0 and 2 swapped)
//
// n0, n1, n2 can be anything >= 1.
#pragma once
#include "harness.cuh"

using Transpose3dFn = std::function<void(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int n0, int n1, int n2)>;

#define REGISTER_TRANSPOSE3D(name, fn) EX_REGISTER(Transpose3dFn, name, fn)
