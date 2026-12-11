// Test bed for exercise 05 (you do not need to edit this file).
#include "problem.cuh"

#include <cub/device/device_histogram.cuh>

struct Histogram {
  using Fn = HistogramFn;
  // skew: fraction of the samples that all land in bin 0 (0 = uniform)
  struct Case {
    std::size_t n;
    int nbins;
    double skew = 0;
    std::string label() const {
      return "n=" + std::to_string(n) + " bins=" + std::to_string(nbins) +
             (skew > 0 ? " skew=" + std::to_string(int(skew * 100)) + "%" : "");
    }
    double bytes() const { return 1.0 * n * sizeof(float); }
  };
  static const char* name() { return "05 histogram of samples in [0,1)"; }
  static const char* reference_name() { return "cub HistogramEven"; }

  std::vector<Case> check_cases() {
    return {{1, 256},
            {33, 256},
            {1000, 1},
            {1025, 7},
            {4097, 100},
            {100000, 256},
            {(1 << 20) + 3, 1000},
            {(1 << 20), 4096},
            {10'000'019, 256},
            {(1 << 20) + 1, 256, 1.0},
            {(1 << 20), 33, 0.9}};
  }
  // --n N  --bins B  --skew S (fraction in [0,1] of samples falling in bin 0)
  Case bench_case(const ex::Args& a) {
    return {std::size_t(a.get("n", 1 << 27)), int(a.get("bins", 256)), std::stod(a.str("skew", "0"))};
  }

  std::vector<unsigned> ref;
  std::unique_ptr<ex::fvec> in;
  std::unique_ptr<ex::dvec<unsigned>> hist;

  void setup(ex::Context& ctx, const Case& cs) {
    // Samples are placed away from bin edges so any reasonable float
    // computation of the bin index gives the same answer.
    auto& g = ex::rng();
    std::uniform_real_distribution<float> u(0.05f, 0.95f), p(0.f, 1.f);
    std::uniform_int_distribution<int> bin(0, cs.nbins - 1);
    std::vector<float> h(cs.n);
    ref.assign(cs.nbins, 0);
    for (auto& x : h) {
      float r = p(g);
      if (r < 0.01f) {  // ~1% out of range samples
        x = (r < 0.005f) ? -0.5f - u(g) : 1.0f + u(g);
        continue;
      }
      int b = (p(g) < cs.skew) ? 0 : bin(g);
      x = (float(b) + u(g)) / float(cs.nbins);
      ref[b]++;
    }
    hist.reset();
    in = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, h));
    hist = std::make_unique<ex::dvec<unsigned>>(ctx.alloc<unsigned>(cs.nbins));
  }
  void poison(ex::Context& ctx) { cuda::fill_bytes(ctx.stream, *hist, 0xFF); }
  void run(ex::Context& ctx, const Fn& f) { f(ctx, *in, *hist); }
  std::string verify(ex::Context& ctx) {
    auto h = ex::to_host(ctx.stream, *hist);
    for (std::size_t i = 0; i < h.size(); ++i)
      if (h[i] != ref[i])
        return "hist[" + std::to_string(i) + "] = " + std::to_string(h[i]) + ", expected " + std::to_string(ref[i]);
    return "";
  }

  Fn reference() {
    return [](ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist) {
      int levels = int(hist.size()) + 1;
      std::size_t bytes = 0;
      cub::DeviceHistogram::HistogramEven(nullptr, bytes, in.data(), hist.data(), levels, 0.f, 1.f,
                                          (long long)in.size(), ctx.stream.get());
      auto& tmp = ctx.scratch<std::byte>(bytes);
      auto err = cub::DeviceHistogram::HistogramEven(tmp.data(), bytes, in.data(), hist.data(), levels, 0.f, 1.f,
                                                     (long long)in.size(), ctx.stream.get());
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
  }
};

int main(int argc, char** argv) { return ex::run_exercise<Histogram>(argc, argv); }
