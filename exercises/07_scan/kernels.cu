// =============================================================================
//  Exercise 07 — inclusive scan:   out[i] = in[0] + ... + in[i]
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out);
//  Register with REGISTER_SCAN("name", my_impl).  Add as many as you like.
//
//  Need temporary device memory?  Use the persistent scratch pad (see README):
//      auto& tmp = ctx.scratch<float>(count);
//  It is NOT cleared between calls: re-initialise what you need yourself.
// =============================================================================
#include "problem.cuh"

#include <cassert>

// ---------------------------------------------------------------------------
//  naive: thread i computes in[0] + ... + in[i] on its own
// ---------------------------------------------------------------------------
struct scan_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    if (tid_g >= in.size()) return;
    float sum = 0.f;
    for (std::size_t i = 0; i <= tid_g; ++i) sum += in[i];
    out[tid_g] = sum;
  }
};

void scan_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  constexpr int block_dim = 256;
  auto config = cuda::distribute<block_dim>(int(in.size()));
  cuda::launch(ctx.stream, config, scan_naive_kernel{}, in, out);
}
REGISTER_SCAN("naive", scan_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
//  DLB: single-pass decoupled look-back scan.
//  Translated from https://github.com/rbourgeois33/SoL-scan-cuda (src/to_bench.cu)
//  to the harness (float, in -> out, cuda::launch, scratch pad); same algorithm.
//  see https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf
//  The checks that assume an input of all ones are compiled with -DDLB_CHECK_ALL_ONES only.
// ---------------------------------------------------------------------------

constexpr int next_power_of_two(int n) {
  if (n <= 0) return 1;

  // If already a power of two, return as-is
  if ((n & (n - 1)) == 0) return n;

  n--;
  n |= n >> 1;
  n |= n >> 2;
  n |= n >> 4;
  n |= n >> 8;
  n |= n >> 16;
  n++;
  return n;
}

// Launch params
constexpr int WARP_SIZE = 32;   // Nvidia constant
constexpr int BLOCK_DIM = 768;  // Optimized for occupancy
constexpr int WPT = 12;         // Work per thread, each thread deals with WPT elements
constexpr int WPT_WARPS_PER_BLOCK =
    WPT * BLOCK_DIM / WARP_SIZE;  // WARPS PER BLOCK AS IF the block was WPT*BLOCK_DIM wide
constexpr int WARPS_PER_BLOCK = BLOCK_DIM / WARP_SIZE;
constexpr int SIZE_BLOCK_SCAN = next_power_of_two(WPT_WARPS_PER_BLOCK);

// State constant for Decoupled Lookback (DLB)
using state_type = int;
constexpr state_type X = 0;
constexpr state_type A = 1;
constexpr state_type P = 2;

// Descriptor struct
template <typename T>
struct descriptor {
  T aggregate;             // Holds an accumulated or aggregate value (of type T)
  T inclusive_prefix;      // Holds an inclusive prefix value (of type T)
  state_type status_flag;  // state indicator
};

// Warp level primitives with human readable name
template <typename T>
__inline__ __device__ T warpReduceSum(T val) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) val += __shfl_down_sync(0xffffffff, val, offset);
  return val;
}

__inline__ __device__ bool warpAllTrue(bool predicate) { return __all_sync(0xffffffff, predicate); }

__inline__ __device__ unsigned warpWhichAreTrue(bool predicate) { return __ballot_sync(0xffffffff, predicate); }

__inline__ __device__ int warpMaxIndexTrue(bool predicate) {
  unsigned mask = warpWhichAreTrue(predicate);
  return (mask != 0) ? (31 - __clz(mask)) : -1;
}

// Fig 1.b of https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf
template <typename T>
__device__ __forceinline__ T warp_scan_kogge_stone(T val) {
  const int tid_w = cuda::gpu_thread.rank(cuda::warp);
#pragma unroll
  for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
    T temp = __shfl_up_sync(0xFFFFFFFF, val, offset);
    // Use predicate instead of if
    val += (tid_w >= offset) ? temp : 0;
  }
  return val;
}

// compute prefix via warp parrallel lookback (only thread 0-32 do it). Prefix must be shared.
// Algo 4.1.4 de
// https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf With
// parallel optimisation (section 4.4)
template <typename T>
__inline__ __device__ void warp_parallel_lookback(T& prefix, T* smem_warp_sums, int dlb_bid,
                                                  cuda::std::span<descriptor<T>> descriptors) {
  const int tid_b = cuda::gpu_thread.rank(cuda::block);

  // Parallel SIMD lookback
  if ((tid_b < WARP_SIZE) && (dlb_bid != 0)) {
    auto& block_descriptor = descriptors[dlb_bid];
    cuda::atomic_ref<state_type, cuda::thread_scope_device> ref_status_flag(block_descriptor.status_flag);
    cuda::atomic_ref<T, cuda::thread_scope_device> ref_inclusive_prefix(block_descriptor.inclusive_prefix);

    int previous_index = dlb_bid - WARP_SIZE + tid_b;

    state_type s;

    while ((true)) {
      int avoid_OOB = max(0, previous_index);
      cuda::atomic_ref<state_type, cuda::thread_scope_device> ref_prev_status_flag(descriptors[avoid_OOB].status_flag);
      cuda::atomic_ref<T, cuda::thread_scope_device> ref_prev_inclusive_prefix(descriptors[avoid_OOB].inclusive_prefix);
      cuda::atomic_ref<T, cuda::thread_scope_device> ref_prev_aggregate(descriptors[avoid_OOB].aggregate);

      ref_prev_status_flag.wait(X);

      s = ((previous_index < 0) ? A : ref_prev_status_flag.load());

      bool AllA = warpAllTrue((s == A));

      assert(s != X);

      if (AllA) {
        assert(s == A);
        assert(previous_index > 0);  // block 0 is never A
        T thread_agg = ref_prev_aggregate.load();
        T warp_agg = warpReduceSum<T>(thread_agg);  // Thread 0 gets the result
        if (tid_b == 0) prefix += warp_agg;         // only Thread 0 gets the result
      } else {
        int lane_maxP = warpMaxIndexTrue(s == P);
        // tid_b = lane
        assert(lane_maxP != -1);
        assert(lane_maxP >= 0);
        assert(lane_maxP < 32);
        if (s == P) {
          assert(tid_b <= lane_maxP);
        }
        T thread_prefix;
        if (tid_b == lane_maxP) {
          thread_prefix = ref_prev_inclusive_prefix.load();
        } else if (tid_b > lane_maxP) {
          thread_prefix = ref_prev_aggregate.load();
        } else {
          thread_prefix = 0;
        }
        T warp_prefix = warpReduceSum<T>(thread_prefix);  // Thread 0 gets the result
        if (tid_b == 0) prefix += warp_prefix;            // only Thread 0 gets the resul
        break;
      }
      __syncwarp();
      previous_index -= WARP_SIZE;
    }

    if (tid_b == 0) {
      ref_inclusive_prefix.store(smem_warp_sums[WPT_WARPS_PER_BLOCK - 1] + prefix);
      ref_status_flag.store(P);
    }
  }
  __syncthreads();  // Crucial, all threads must know the prefix value
}

// Load WPT elements per threads into registers in a coalescing way
template <typename T>
inline __device__ void load_from_gmem_to_registers(int dlb_bid, cuda::std::span<const T> in, T* thread_value,
                                                   int size) {
  const int tid_b = cuda::gpu_thread.rank(cuda::block);
  const T* __restrict__ in_ptr = in.data();
  int global_thread_base = dlb_bid * WPT * BLOCK_DIM + tid_b;  // No stride between threads !!!
#pragma unroll
  for (int k = 0; k < WPT; k++) {
    const int thread_offset = k * BLOCK_DIM;
    const int i_global = global_thread_base + thread_offset;
    thread_value[k] = (i_global < size) ? in_ptr[i_global] : 0;
  }
  __syncthreads();
}

// Store back to gmem in the same way
template <typename T>
inline __device__ void store_from_registers_to_gmem(int dlb_bid, cuda::std::span<T> out, T* thread_value, int size,
                                                    T prefix) {
  const int tid_b = cuda::gpu_thread.rank(cuda::block);
  T* __restrict__ out_ptr = out.data();
  int global_thread_base = dlb_bid * WPT * BLOCK_DIM + tid_b;  // No stride between threads !!!
#pragma unroll
  for (int k = 0; k < WPT; k++) {
    const int thread_offset = k * BLOCK_DIM;
    const int i = global_thread_base + thread_offset;
    if (i < size) out_ptr[i] = thread_value[k] + prefix;
  }
}

// Algo from fig2 (a) of
// https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf
template <typename T>
__inline__ __device__ void block_scan_kogge_stone(T* thread_value, T* smem_warp_sums,
                                                  /*for debug only*/ int global_thread_base, int size, int dlb_bid) {
  // Indexes
  const int tid_b = cuda::gpu_thread.rank(cuda::block);
  const int tid_w = cuda::gpu_thread.rank(cuda::warp);  // Same as threadIdx.x % 32
  const int wid_b = cuda::warp.rank(cuda::block);       // Same as threadIdx.x / 32

  //(top of the drawing)
  // First, each warp scans it's WPT*WARP_SIZE elements with warp primitives
  // Perform warp-scan, values in thread_value are now scanned
#pragma unroll
  for (int k = 0; k < WPT; k++) {
    thread_value[k] = warp_scan_kogge_stone(thread_value[k]);
  }

  // Debug check warp-scan
#ifdef DLB_CHECK_ALL_ONES
  for (int k = 0; k < WPT; k++) {
    const int thread_offset = k * BLOCK_DIM;
    const int i_global = global_thread_base + thread_offset;
    if (i_global < size) {
      assert(thread_value[k] == tid_w + 1);
    }
  }
#endif

  //(middle of the drawing)
  // The block now needs to scan WPT*BLOCK_DIM/WARP_SIZE = WPT*WARP_PER_BLOCK = WPT_WARP_PER_BLOCK values
  // We index these values with warp_idx, starting with the current warp id, strided by WARPS_PER_BLOCK.
  int warp_idx[WPT];
#pragma unroll
  for (int k = 0; k < WPT; k++) {
    warp_idx[k] = wid_b + k * WARPS_PER_BLOCK;
  }

  // Store the aggregate of each warp into shared memory to be scanned lower.
  // Done by one thread per warp, the last because it is the one who holds the aggregate in it's thread_value
  if (tid_w == WARP_SIZE - 1) {
#pragma unroll
    for (int k = 0; k < WPT; k++) {
      smem_warp_sums[warp_idx[k]] = thread_value[k];
    }
  }
  __syncthreads();  // sync since we touch shared memory

  // Debug check store warp aggregate in smem_warp_sums
#ifdef DLB_CHECK_ALL_ONES
  int base_block = dlb_bid * WPT * BLOCK_DIM;
  if (tid_b == 0) {
    for (int warp = 0; warp < WPT_WARPS_PER_BLOCK; warp++) {
      // Check the bound of the warp window
      int begin = min(base_block + warp * WARP_SIZE, size - 1);
      int end = min(base_block + (warp + 1) * WARP_SIZE - 1, size - 1);

      // expected result
      int expected_result = end - begin + 1;
      // Inf the window is out of scope, 0
      if (begin == size - 1) {
        expected_result = 0;
      }
      assert(smem_warp_sums[warp] == expected_result);
    }
  }
#endif

  // Scan the values in shared memory

  // Compute the next power of two so that the drawing works

#ifndef NDEBUG
  assert(SIZE_BLOCK_SCAN < BLOCK_DIM);
  assert(SIZE_BLOCK_SCAN >= WPT_WARPS_PER_BLOCK);
  assert((SIZE_BLOCK_SCAN & (SIZE_BLOCK_SCAN - 1)) == 0);
  if ((WPT_WARPS_PER_BLOCK & (WPT_WARPS_PER_BLOCK - 1)) == 0) {
    assert(SIZE_BLOCK_SCAN == WPT_WARPS_PER_BLOCK);
  }
#endif

  // Scan the WPT_WARPS_PER_BLOCK values in shared memory
  // using WPT_WARPS_PER_BLOCK threads, rounded up to SIZE_BLOCK_SCAN so
  // that the drawing works
#pragma unroll
  for (int s = 1; s < SIZE_BLOCK_SCAN; s *= 2) {
    T tmp = 0;

    // Read phase: only threads that need data from offset s
    if (tid_b < WPT_WARPS_PER_BLOCK && tid_b >= s) {
      tmp = smem_warp_sums[tid_b - s];
    }

    __syncthreads();  // Avoid RAW (Read-After-Write) hazard

    // Write phase: only update valid elements
    if (tid_b < WPT_WARPS_PER_BLOCK && tid_b >= s) {
      smem_warp_sums[tid_b] += tmp;
    }
    __syncthreads();  // Avoid WAR (Write-After-Read) hazard
  }

#ifdef DLB_CHECK_ALL_ONES
  // Debug scan shared memory
  if (tid_b == 0) {
    for (int warp = 0; warp < WPT_WARPS_PER_BLOCK; warp++) {
      // Check the bound of the warp window
      int begin = min(base_block + warp * WARP_SIZE, size - 1);

      // In the window is out of scope, DONT CHECK
      if (begin < size - 1) {
        assert(smem_warp_sums[warp] == (warp + 1) * WARP_SIZE);
      }
    }
  }
#endif

  //(low part of the drawing)
  // Propagate aggregates from shared memory into registers
  for (int k = 0; k < WPT; k++) {
    if (warp_idx[k] > 0) thread_value[k] += smem_warp_sums[warp_idx[k] - 1];
  }

#ifdef DLB_CHECK_ALL_ONES
  // Debug check on Propagate aggregates from shared memory into registers
  // at this point, threads should hold block-wide scanned data
  for (int k = 0; k < WPT; k++) {
    const int thread_offset = k * BLOCK_DIM;
    const int i_global = global_thread_base + thread_offset;
    if (i_global < size) {
      assert(thread_value[k] == tid_b + thread_offset + 1);
    }
  }
#endif
}

template <typename T>
struct scan_dlb_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const T> in, cuda::std::span<T> out,
                             cuda::std::span<descriptor<T>> descriptors, cuda::std::span<int> dlb_counter, int size) {
    const int tid_b = cuda::gpu_thread.rank(cuda::block, config);
    assert(BLOCK_DIM == cuda::gpu_thread.count(cuda::block, config));

    __shared__ unsigned int smem_dlb_bid;

    // Compute the dynamic block index
    cuda::atomic_ref<int, cuda::thread_scope_device> ref_dlb_counter(dlb_counter[0]);
    // Only thread 0 of the block reads and increment the global counter
    if (tid_b == 0) {
      smem_dlb_bid = ref_dlb_counter.fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();  // Sync since dlb_bid is shared

    // Atomic references, 1 per group of WPT blocks
    auto& block_descriptor = descriptors[smem_dlb_bid];
    cuda::atomic_ref<state_type, cuda::thread_scope_device> ref_status_flag(block_descriptor.status_flag);
    cuda::atomic_ref<T, cuda::thread_scope_device> ref_inclusive_prefix(block_descriptor.inclusive_prefix);
    cuda::atomic_ref<T, cuda::thread_scope_device> ref_aggregate(block_descriptor.aggregate);

    // WPT * WARP_PER_BLOCK smem_warp_sums allocation, will be filled and scanned according to fig.2(a)
    T* smem_warp_sums = cuda::dynamic_shared_memory(config).data();
    // Load elems in smem
    T thread_value[WPT];

    load_from_gmem_to_registers(smem_dlb_bid, in, thread_value, size);

    // //Debug check on data loaded into registers
    int global_thread_base = smem_dlb_bid * WPT * BLOCK_DIM + tid_b;

#ifdef DLB_CHECK_ALL_ONES
    for (int k = 0; k < WPT; k++) {
      const int thread_offset = k * BLOCK_DIM;
      const int i_global = global_thread_base + thread_offset;
      if (i_global < size) {
        assert(thread_value[k] == 1);
      } else {
        assert(thread_value[k] == 0);
      }
    }
#endif

    // Scan the values in thread_values using smem_warp_sums (fig 2.a)
    block_scan_kogge_stone(thread_value, smem_warp_sums, /*for debug only*/ global_thread_base, size, smem_dlb_bid);

    __shared__ T smem_prefix;
    // Update the descriptor’s status_flag to A (or P if first block)
    // And storing aggregate (prefix if first block)
    // Chaque bloc a fait son scan, le dernoer thread du block connais le prefix, c'est son dernier thread_value.
    if (tid_b == BLOCK_DIM - 1) {
      smem_prefix = 0;
      auto ref = ((smem_dlb_bid == 0) ? ref_inclusive_prefix : ref_aggregate);
      ref.store(thread_value[WPT - 1]);
      ref_status_flag.store(((smem_dlb_bid == 0) ? P : A));
      ref_status_flag.notify_all();
    }
    __syncthreads();  // Sync since we touched prefix

    // compute prefix via parallel lookback (only thread 0-31 do it). Prefix must be shared.
    warp_parallel_lookback(smem_prefix, smem_warp_sums, smem_dlb_bid, descriptors);

#ifdef DLB_CHECK_ALL_ONES
    // Debug check on lookback
    // at this point, threads should hold buffer-wide scanned data
    for (int k = 0; k < WPT; k++) {
      const int thread_offset = k * BLOCK_DIM;
      const int i_global = global_thread_base + thread_offset;
      if (i_global < size) {
        assert(thread_value[k] + smem_prefix == i_global + 1);
      }
    }
#endif

    store_from_registers_to_gmem(smem_dlb_bid, out, thread_value, size, smem_prefix);
  }
};

void scan_dlb(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  int size = in.size();

  assert(BLOCK_DIM <= 1024);
  assert(BLOCK_DIM % WARP_SIZE == 0);
  assert(BLOCK_DIM >= WARP_SIZE);
  // assert((BLOCK_DIM & (BLOCK_DIM - 1)) == 0);

  // Number of blocks - less since each block handles WPT*BLOCK_DIM elements
  unsigned int num_blocks = (size + WPT * BLOCK_DIM - 1) / (WPT * BLOCK_DIM);
  auto& dlb_counter = ctx.scratch<int>(1, 0);
  auto& descriptors = ctx.scratch<descriptor<float>>(num_blocks, 1);

  // global sync on flags so that they all start with X: descriptor{0, 0, X} is all zero bytes (X == 0)
  cuda::fill_bytes(ctx.stream, dlb_counter, 0);
  cuda::fill_bytes(ctx.stream, descriptors, 0);

  // Shared memory needs WPT_WARPS_PER_BLOCK elements
  auto config = cuda::make_config(cuda::grid_dims(num_blocks), cuda::block_dims<BLOCK_DIM>(),
                                  cuda::dynamic_shared_memory<float[]>(WPT_WARPS_PER_BLOCK));
  cuda::launch(ctx.stream, config, scan_dlb_kernel<float>{}, in, out, descriptors, dlb_counter, size);
}
REGISTER_SCAN("DLB", scan_dlb);
