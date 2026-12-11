# CUDA kernel exercises

Seven classic GPU patterns, written in modern CUDA C++ (CCCL runtime: `cuda::launch`,
`cuda::device_buffer`, `cuda::std::span`, no raw `cudaMalloc`), each with a test bed
that checks your kernels on awkward sizes and benchmarks them against the GPU's
speed of light (SOL) and against CUB (cuBLAS for the matrix multiplication).

| # | exercise | level | file to edit |
|---|----------|-------|--------------|
| 01 | vector add `c = a + b` | easy | `exercises/01_vector_add/kernels.cu` |
| 02 | reduction (sum) | medium | `exercises/02_reduction/kernels.cu` |
| 03 | 2D matrix transpose | medium | `exercises/03_transpose/kernels.cu` |
| 04 | 3D transpose `out[k][j][i] = in[i][j][k]` | medium | `exercises/04_transpose3d/kernels.cu` |
| 05 | histogram | medium | `exercises/05_histogram/kernels.cu` |
| 06 | matrix multiplication (SGEMM) `C = A * B` | hard | `exercises/06_gemm/kernels.cu` |
| 07 | inclusive scan (prefix sum) | extra hard | `exercises/07_scan/kernels.cu` |

For the scan, the reference paper is D. Merrill and M. Garland,
[*Single-pass Parallel Prefix Scan with Decoupled Look-back*](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back)
(NVIDIA, 2016): the algorithm behind CUB's scan.

## Build

Requirements: an NVIDIA GPU, CMake >= 3.24 and the CUDA Toolkit >= 13.2. With an
older toolkit (12.x), CMake downloads CCCL 3.2 from GitHub instead.

```bash
cmake -B build            # builds for the GPU of this machine
cmake --build build -j
```

CUDA Tile kernels (CUDA Toolkit >= 13.3, GPU >= sm_80): `cmake -B build -DENABLE_TILE=ON`.
Put them in any file named `*tile*.cuh` in an exercise folder (see
`exercises/01_vector_add/kernel_tile.cuh`), with the same signature and `REGISTER_...` macro as
the other versions: they are checked and compared the same way. Re-run `cmake -B build` after
adding such a file.

No GPU on the machine where you build? Give the architecture: `-DCMAKE_CUDA_ARCHITECTURES=90`
(H100), `80` (A100), `89` (RTX 40xx), ...

## Run

```bash
./build/bin/vector_add            # check + benchmark every implementation
./build/bin/reduction --impl v2   # only some implementations (comma separated)
./build/bin/scan --impl v1,v2     # skip the (very slow) naive version
./build/bin/histogram --skew 0.9  # 90% of the samples in one bin
./build/bin/gemm --m 2048 --n 2048 --k 2048
./build/bin/transpose3d --n0 256 --n1 256 --n2 1024
```

Other options: `--n N` (problem size), `--rows R --cols C` (transpose), `--bins B` (histogram),
`--m M --n N --k K` (gemm, default 4096 each),
`--n0 --n1 --n2` (3D transpose, default 512 each),
`--iters N`, `--warmup N`, `--no-ref`.

Example output:

```
Correctness (17 cases, each run twice):
  [ref] cub Reduce::Sum          PASS
  naive                          PASS

Benchmark: n=134217728, 536.87 MB moved, median of 20 runs
  impl                             time(us)       GB/s     %SOL   vs ref  check
  [SOL] DRAM roofline                 160.1       3352     100%
  [ref] cub Reduce::Sum               188.6       2846      85%    1.00x  ok
  naive                              1013.5        530      16%    0.19x  ok
```

* **%SOL**: achieved bandwidth / theoretical DRAM bandwidth. All exercises except 06 are memory bound.
  The matrix multiplication is compute bound: it is measured in GFLOP/s, and its %SOL is relative
  to the FP32 peak of the CUDA cores (SMs x FP32 units per SM x 2 x clock, no tensor cores).
* **vs ref**: speed relative to the CUB (cuBLAS for the gemm) reference. The transposes have no
  reference (CUB has none): compare it to %SOL only.

## Where to start

1. Open `exercises/01_vector_add/kernels.cu`: it contains the naive version, with the
   classic CUDA equivalent of each line in comments.
2. Write your own version in the same file and register it:

```cpp
void vector_add_v1(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  auto config = cuda::distribute<256>(int(c.size()));
  cuda::launch(ctx.stream, config, my_kernel{}, a, b, c);   // buffers become spans in the kernel
}
REGISTER_VECTOR_ADD("v1", vector_add_v1);
```

3. Rebuild and run: every registered version is checked and benchmarked side by side.
   Keep your old versions to see your progress. You can also add new `.cu` files to the
   exercise folder (re-run `cmake -B build` once so they are picked up).
4. Then move on to 02, 03, ... The `problem.cuh` of each exercise states exactly what
   must be computed.

## What the test bed checks

* Many sizes: 1, 2, 31, 33, 257, 1025, 10 000 019, non-square and 1xN matrices, 1 bin,
  out-of-range samples, all samples in one bin...
* Outputs are filled with garbage before each call: you must write (or zero) all of it.
* Each case is run **twice**, and the result is checked again after the benchmark loop:
  this catches scratch buffers that are not re-initialised between calls.
* Reductions and scans use small integers as data, so results must be **bit-exact**
  in any summation order.
* The matrix multiplication uses random floats in [-1, 1] and is checked against a
  double-precision reference (cuBLAS for the big benchmark case) with the tolerance
  `|C - ref| <= 1e-5 * sum_p |A[i][p]| * |B[p][j]|`: any fp32 summation order passes,
  TF32 tensor cores do not.

## The context `ctx`

Every implementation gets an `ex::Context& ctx` besides its inputs and outputs
(defined in `common/harness.cuh`):

| member | what it is |
|---|---|
| `ctx.stream` | the stream to launch on: always use it (`cuda::launch(ctx.stream, ...)`) |
| `ctx.device` | the device (`cuda::device_ref`) |
| `ctx.pool` | the device memory pool used by `ctx.alloc` |
| `ctx.num_sms` | number of SMs (132 on H100, 108 on A100) |
| `ctx.max_threads_per_multiprocessor` | max resident threads per SM (2048 on A100 / H100) |
| `ctx.alloc<T>(n)` | a fresh device vector of `n` elements, not initialised (stream ordered) |
| `ctx.scratch<T>(n, slot)` | a persistent scratch buffer, see [Scratch pad](#scratch-pad) |

For example, a grid that fills the GPU exactly once, for a grid-stride loop:

```cpp
constexpr int threads_per_block = 256;
const int blocks = ctx.num_sms * (ctx.max_threads_per_multiprocessor / threads_per_block);
auto config = cuda::make_config(cuda::grid_dims(blocks), cuda::block_dims<threads_per_block>());
```

Any other device property can be queried from `ctx.device`, e.g.
`ctx.device.attribute(cuda::device_attributes::max_shared_memory_per_block)`. Each query is
a driver call and your function is timed: query once (e.g. in a `static` variable), not on
every call.

## Scratch pad

For multi-pass algorithms (block partial sums, look-back flags, per-block histograms):

```cpp
auto& partials = ctx.scratch<float>(num_blocks);      // slot 0
auto& flags    = ctx.scratch<unsigned>(num_blocks, 1); // slot 1
cuda::fill_bytes(ctx.stream, flags, 0);                // YOU re-initialise it
```

It is allocated once and kept between calls and benchmark iterations (it is reallocated
only if you ask for another size). It starts filled with `0xFF` bytes and is never
cleared for you.

## Debugging

Use a separate debug build: kernels are compiled with `-G` and `assert()` is active
on the device (timings of this build are meaningless).

```bash
cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug && cmake --build build-debug -j
```

* Put `assert(i < in.size());` in your kernels to check your assumptions
  (`#include <cassert>`); a failed assert stops the program with file and line.
* Run on one small case first: `--check-only --impl v1`. The first failing case,
  index, expected and obtained values are printed.
* `compute-sanitizer ./build-debug/bin/transpose --check-only --impl v1` finds
  out-of-bounds accesses (memcheck) and shared-memory races (`--tool racecheck`).
* `printf` works in kernels; guard it (`if (i == 0)`) to keep the output readable.

## Performance

Always measure with the default (Release) build, `./build/bin/...`.
To understand *why* a kernel is slow, profile it with Nsight Compute:

```bash
ncu --set full -o v1 ./build/bin/reduction --bench-only --impl v1 --iters 1 --warmup 0
ncu-ui v1.ncu-rep     # or: ncu --import v1.ncu-rep --page details
```

Look at the memory throughput (% of peak DRAM), occupancy and warp stall reasons.

## pre-commit

```bash
pip install pre-commit
pre-commit install            # runs the hooks on every git commit from now on
pre-commit run --all-files    # optional: clean up the existing files once
```
