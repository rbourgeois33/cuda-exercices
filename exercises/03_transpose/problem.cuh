// Exercise 03 — matrix transpose (medium)
//
//   in  : rows x cols matrix, row-major     in[r * cols + c]
//   out : cols x rows matrix, row-major     out[c * rows + r] = in[r * cols + c]
//
// rows and cols can be anything >= 1 (not multiples of 32, 1 x N, N x 1, ...).
#pragma once
#include "harness.cuh"

using TransposeFn = std::function<void(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int rows, int cols)>;

#define REGISTER_TRANSPOSE(name, fn) EX_REGISTER(TransposeFn, name, fn)
