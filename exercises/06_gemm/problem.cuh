// Exercise 06 — matrix multiplication, SGEMM (hard)
//
//   A : m x k matrix, row-major     A[i * k + p]
//   B : k x n matrix, row-major     B[p * n + j]
//   C : m x n matrix, row-major     C[i * n + j] = sum over p of A[i][p] * B[p][j]
//
// m, n and k can be anything >= 1 (not multiples of the tile size, 1 x N, N x 1, ...).
//
// The data are random floats in [-1, 1].  Each element is checked against a
// double-precision reference (a cuBLAS result for the big benchmark case) with
//
//   |C[i][j] - ref[i][j]|  <=  1e-5 * sum over p of |A[i][p]| * |B[p][j]|
//
// Any fp32 summation order passes; TF32 tensor cores do not (stay in fp32).
#pragma once
#include "harness.cuh"

using GemmFn =
    std::function<void(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k)>;

#define REGISTER_GEMM(name, fn) EX_REGISTER(GemmFn, name, fn)
