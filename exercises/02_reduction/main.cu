// Test bed for exercise 02 (you do not need to edit this file).
#include "problem.cuh"

#include <cub/device/device_reduce.cuh>

struct Reduce {
  using Fn = ReduceFn;
  struct Case {
    std::size_t n;
    std::string label() const { return "n=" + std::to_string(n); }
    double bytes() const { return 1.0 * n * sizeof(float); }
  };
  static const char* name() { return "02 reduction: out = sum(in)"; }
  static const char* reference_name() { return "cub Reduce::Sum"; }

  std::vector<Case> check_cases() {
    return {{1},
            {2},
            {3},
            {31},
            {32},
            {33},
            {255},
            {256},
            {257},
            {1023},
            {1024},
            {1025},
            {4097},
            {65537},
            {(1 << 20) + 3},
            {10'000'019},
            {(1 << 24) + 1}};
  }
  Case bench_case(const ex::Args& a) { return {std::size_t(a.get("n", 1 << 27))}; }

  float ref = 0;
  std::unique_ptr<ex::fvec> in, out;

  void setup(ex::Context& ctx, const Case& cs) {
    auto h = ex::random_small_ints(cs.n);
    double s = 0;
    for (float x : h) s += x;
    ref = float(s);
    in = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, h));
    out = std::make_unique<ex::fvec>(ctx.alloc<float>(1));
  }
  void poison(ex::Context& ctx) { cuda::fill_bytes(ctx.stream, *out, 0xFF); }
  void run(ex::Context& ctx, const Fn& f) { f(ctx, *in, *out); }
  std::string verify(ex::Context& ctx) {
    auto h = ex::to_host(ctx.stream, *out);
    if (!(h[0] == ref)) return "got " + std::to_string(h[0]) + ", expected " + std::to_string(ref);
    return "";
  }

  Fn reference() {
    return [](ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
      std::size_t bytes = 0;
      cub::DeviceReduce::Sum(nullptr, bytes, in.data(), out.data(), in.size(), ctx.stream.get());
      auto& tmp = ctx.scratch<std::byte>(bytes);  // persistent temp storage
      auto err = cub::DeviceReduce::Sum(tmp.data(), bytes, in.data(), out.data(), in.size(), ctx.stream.get());
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
  }
};

int main(int argc, char** argv) { return ex::run_exercise<Reduce>(argc, argv); }
