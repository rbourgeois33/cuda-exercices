// Test bed for exercise 07 (you do not need to edit this file).
#include "problem.cuh"

#include <cub/device/device_scan.cuh>

struct Scan {
  using Fn = ScanFn;
  struct Case {
    std::size_t n;
    std::string label() const { return "n=" + std::to_string(n); }
    double bytes() const { return 2.0 * n * sizeof(float); }
  };
  static const char* name() { return "07 inclusive scan (prefix sum)"; }
  static const char* reference_name() { return "cub InclusiveSum"; }

  // Sizes are kept moderate so that the naive version finishes quickly.
  std::vector<Case> check_cases() {
    return {{1},    {2},    {3},    {31},   {32},    {33},    {255},           {256},          {257},
            {1023}, {1024}, {1025}, {4097}, {65535}, {65537}, {256 * 256 + 1}, {(1 << 20) + 3}};
  }
  Case bench_case(const ex::Args& a) { return {std::size_t(a.get("n", 1 << 24))}; }

  std::vector<float> ref;
  std::unique_ptr<ex::fvec> in, out;

  void setup(ex::Context& ctx, const Case& cs) {
    auto h = ex::random_small_ints(cs.n);
    ref.resize(cs.n);
    double s = 0;
    for (std::size_t i = 0; i < cs.n; ++i) ref[i] = float(s += h[i]);
    out.reset();
    in = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, h));
    out = std::make_unique<ex::fvec>(ctx.alloc<float>(cs.n));
  }
  void poison(ex::Context& ctx) { cuda::fill_bytes(ctx.stream, *out, 0xFF); }
  void run(ex::Context& ctx, const Fn& f) { f(ctx, *in, *out); }
  std::string verify(ex::Context& ctx) {
    auto h = ex::to_host(ctx.stream, *out);
    for (std::size_t i = 0; i < h.size(); ++i)
      if (!(h[i] == ref[i]))
        return "out[" + std::to_string(i) + "] = " + std::to_string(h[i]) + ", expected " + std::to_string(ref[i]);
    return "";
  }

  Fn reference() {
    return [](ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
      std::size_t bytes = 0;
      cub::DeviceScan::InclusiveSum(nullptr, bytes, in.data(), out.data(), in.size(), ctx.stream.get());
      auto& tmp = ctx.scratch<std::byte>(bytes);
      auto err = cub::DeviceScan::InclusiveSum(tmp.data(), bytes, in.data(), out.data(), in.size(), ctx.stream.get());
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
  }
};

int main(int argc, char** argv) { return ex::run_exercise<Scan>(argc, argv); }
