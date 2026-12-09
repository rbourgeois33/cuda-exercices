// Test bed for exercise 06 (you do not need to edit this file).
#include "problem.cuh"

#include <cublas_v2.h>

namespace {

void cublas_check(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": " + cublasGetStatusString(s));
}

// cuBLAS is column-major, and a row-major matrix is its column-major transpose:
// row-major C = A * B is column-major C^T = B^T * A^T.
void cublas_gemm(cublasHandle_t h, cuda::stream_ref s, const float* a, const float* b, float* c, int m, int n, int k) {
  const float one = 1.f, zero = 0.f;
  cublas_check(cublasSetStream(h, s.get()), "cublasSetStream");
  cublas_check(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, b, n, a, k, &zero, c, n), "cublasSgemm");
}

}  // namespace

struct Gemm {
  using Fn = GemmFn;
  struct Case {
    int m, n, k;
    std::string label() const {
      return "m=" + std::to_string(m) + " n=" + std::to_string(n) + " k=" + std::to_string(k);
    }
    double bytes() const { return (double(m) * k + double(k) * n + double(m) * n) * sizeof(float); }
    double flops() const { return 2.0 * m * n * k; }  // one multiply + one add per (i, j, p)
  };
  static const char* name() { return "06 matrix multiplication (SGEMM)"; }
  static const char* reference_name() { return "cublasSgemm"; }

  static constexpr double tol = 1e-5;
  // Above this many multiply-adds, the reference is computed with cuBLAS
  // instead of on the CPU (the CPU would take about a minute for 4096^3).
  static constexpr double cpu_ref_max = 1e9;

  cublasHandle_t handle{};
  Gemm() {
    cublas_check(cublasCreate(&handle), "cublasCreate");
    cublas_check(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");  // true fp32, no TF32
  }
  ~Gemm() { cublasDestroy(handle); }
  Gemm(const Gemm&) = delete;
  Gemm& operator=(const Gemm&) = delete;

  std::vector<Case> check_cases() {
    return {{1, 1, 1},       {1, 1, 1000},  {1, 1000, 1},  {1000, 1, 1},     {2, 3, 4},
            {31, 33, 17},    {32, 32, 32},  {33, 31, 65},  {64, 64, 64},     {100, 257, 33},
            {257, 100, 129}, {1, 4097, 63}, {4097, 1, 63}, {127, 129, 1025}, {1023, 1025, 513}};
  }
  Case bench_case(const ex::Args& a) { return {int(a.get("m", 4096)), int(a.get("n", 4096)), int(a.get("k", 4096))}; }

  Case cs{};
  std::vector<double> ref, bound;  // expected C, and sum_p |A[i][p]| * |B[p][j]|
  std::unique_ptr<ex::fvec> a, b, c;

  void setup(ex::Context& ctx, const Case& x) {
    cs = x;
    const std::size_t m = x.m, n = x.n, k = x.k;
    auto ha = ex::random_floats(m * k), hb = ex::random_floats(k * n);
    c.reset();
    a = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, ha));
    b = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, hb));
    c = std::make_unique<ex::fvec>(ctx.alloc<float>(m * n));
    ref.assign(m * n, 0.0);
    bound.assign(m * n, 0.0);
    if (double(m) * n * k <= cpu_ref_max) {
      for (std::size_t i = 0; i < m; ++i)
        for (std::size_t p = 0; p < k; ++p) {
          double aip = ha[i * k + p];
          for (std::size_t j = 0; j < n; ++j) {
            ref[i * n + j] += aip * hb[p * n + j];
            bound[i * n + j] += std::fabs(aip * hb[p * n + j]);
          }
        }
    } else {
      // Big case: the result of cuBLAS is the truth, and the bound is |A| * |B|.
      ctx.stream.sync();  // the uploads of ha and hb are done before we modify them
      for (auto& v : ha) v = std::fabs(v);
      for (auto& v : hb) v = std::fabs(v);
      auto abs_a = cuda::make_buffer<float>(ctx.stream, ctx.pool, ha);
      auto abs_b = cuda::make_buffer<float>(ctx.stream, ctx.pool, hb);
      auto tmp = ctx.alloc<float>(m * n);
      cublas_gemm(handle, ctx.stream, a->data(), b->data(), tmp.data(), x.m, x.n, x.k);
      auto h = ex::to_host(ctx.stream, tmp);
      ref.assign(h.begin(), h.end());
      cublas_gemm(handle, ctx.stream, abs_a.data(), abs_b.data(), tmp.data(), x.m, x.n, x.k);
      h = ex::to_host(ctx.stream, tmp);
      bound.assign(h.begin(), h.end());
    }
  }
  void poison(ex::Context& ctx) { cuda::fill_bytes(ctx.stream, *c, 0xFF); }
  void run(ex::Context& ctx, const Fn& f) { f(ctx, *a, *b, *c, cs.m, cs.n, cs.k); }
  std::string verify(ex::Context& ctx) {
    auto h = ex::to_host(ctx.stream, *c);
    for (std::size_t i = 0; i < h.size(); ++i) {
      double err = std::fabs(double(h[i]) - ref[i]);
      if (!(err <= tol * bound[i])) {  // also catches NaN
        char buf[256];
        std::snprintf(buf, sizeof buf, "C[%zu][%zu] = %.8g, expected %.8g (error %.3g > tolerance %.3g)", i / cs.n,
                      i % cs.n, h[i], ref[i], err, tol * bound[i]);
        return buf;
      }
    }
    return "";
  }

  Fn reference() {
    return [this](ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k) {
      cublas_gemm(handle, ctx.stream, a.data(), b.data(), c.data(), m, n, k);
    };
  }
};

int main(int argc, char** argv) { return ex::run_exercise<Gemm>(argc, argv); }
