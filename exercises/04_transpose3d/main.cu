// Test bed for exercise 04 (you do not need to edit this file).
#include "problem.cuh"

struct Transpose3d {
  using Fn = Transpose3dFn;
  struct Case {
    int n0, n1, n2;
    std::string label() const { return std::to_string(n0) + "x" + std::to_string(n1) + "x" + std::to_string(n2); }
    double bytes() const { return 2.0 * n0 * n1 * n2 * sizeof(float); }
  };
  // There is no transpose in CUB: no reference, compare to %SOL only.
  static const char* name() { return "04 3D transpose"; }

  std::vector<Case> check_cases() {
    return {{1, 1, 1},    {1, 1, 1000}, {1000, 1, 1}, {1, 1000, 1},   {2, 3, 5},     {31, 33, 35},
            {32, 32, 32}, {17, 1, 513}, {513, 1, 17}, {100, 70, 129}, {3, 257, 255}, {255, 3, 257}};
  }
  Case bench_case(const ex::Args& a) { return {int(a.get("n0", 512)), int(a.get("n1", 512)), int(a.get("n2", 512))}; }

  Case cs{};
  std::vector<float> ref;
  std::unique_ptr<ex::fvec> in, out;

  void setup(ex::Context& ctx, const Case& c) {
    cs = c;
    auto h = ex::random_floats(std::size_t(c.n0) * c.n1 * c.n2);
    ref.resize(h.size());
    for (int i0 = 0; i0 < c.n0; ++i0)
      for (int i1 = 0; i1 < c.n1; ++i1)
        for (int i2 = 0; i2 < c.n2; ++i2)
          ref[(std::size_t(i2) * c.n1 + i1) * c.n0 + i0] = h[(std::size_t(i0) * c.n1 + i1) * c.n2 + i2];
    out.reset();
    in = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, h));
    out = std::make_unique<ex::fvec>(ctx.alloc<float>(h.size()));
  }
  void poison(ex::Context& ctx) { cuda::fill_bytes(ctx.stream, *out, 0xFF); }
  void run(ex::Context& ctx, const Fn& f) { f(ctx, *in, *out, cs.n0, cs.n1, cs.n2); }
  std::string verify(ex::Context& ctx) {
    auto h = ex::to_host(ctx.stream, *out);
    for (std::size_t k = 0; k < h.size(); ++k)
      if (!(h[k] == ref[k]))
        return "out[" + std::to_string(k / (std::size_t(cs.n1) * cs.n0)) + "][" + std::to_string(k / cs.n0 % cs.n1) +
               "][" + std::to_string(k % cs.n0) + "] = " + std::to_string(h[k]) + ", expected " +
               std::to_string(ref[k]);
    return "";
  }
};

int main(int argc, char** argv) { return ex::run_exercise<Transpose3d>(argc, argv); }
