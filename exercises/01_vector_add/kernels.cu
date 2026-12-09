// =============================================================================
//  Exercise 01 — vector addition:   c[i] = a[i] + b[i]
//
//  This is YOUR file.  Each implementation is a host function with signature
//
//      void my_impl(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c);
//
//  registered with REGISTER_VECTOR_ADD("name", my_impl).  Register as many as
//  you like (here or in any new .cu file in this folder): they are all tested
//  and benchmarked.
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: one thread per element
// ---------------------------------------------------------------------------
struct vector_add_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);  
    if (i < c.size()) c[i] = a[i] + b[i];                
  }
};

void vector_add_naive(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int threads_per_block = 13;
  auto config = cuda::distribute<threads_per_block>(int(c.size()));

  cuda::launch(ctx.stream, config, vector_add_naive_kernel{}, a, b, c);
}
REGISTER_VECTOR_ADD("naive", vector_add_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------

void vector_add_correct_block_size(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  //Better block size
  constexpr int threads_per_block = 256;
  auto config = cuda::distribute<threads_per_block>(int(c.size()));

  cuda::launch(ctx.stream, config, vector_add_naive_kernel{}, a, b, c);
}
REGISTER_VECTOR_ADD("+correct block size", vector_add_correct_block_size);

// --
struct vector_add_grid_stride_loop_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c) {

    auto i = cuda::gpu_thread.rank(cuda::grid, config);  
    const auto stride = cuda::gpu_thread.count(cuda::grid, config);
    
    //if (i>=c.size()) return;
    for (auto t = i; t<c.size(); t+=stride ) c[t] = a[t] + b[t];             
  }
};

void vector_add_grid_stride_loop(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  
  int constexpr threads_per_block = 256;
  //Static: evaluated once
  static int const max_threads_per_sm = ctx.device.attribute(cuda::device_attributes::max_threads_per_multiprocessor);
  static const int block_per_sm = max_threads_per_sm/threads_per_block;

  static const int num_sms=ctx.num_sms;

  static auto config = cuda::make_config(cuda::grid_dims(num_sms * block_per_sm), cuda::block_dims<threads_per_block>());

  cuda::launch(ctx.stream, config, vector_add_grid_stride_loop_kernel{}, a, b, c);
}
REGISTER_VECTOR_ADD("+grid stride loop", vector_add_grid_stride_loop);

//-- 

template<bool REMAINDER>
struct vector_add_vecto_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c, const int n, const int n4) {

    const auto i      = cuda::gpu_thread.rank(cuda::grid, config);
    const auto stride = cuda::gpu_thread.count(cuda::grid, config);

    const float4* a4 = reinterpret_cast<const float4*>(a.data());
    const float4* b4 = reinterpret_cast<const float4*>(b.data());
    float4*       c4 = reinterpret_cast<float4*>(c.data());

    //128 bit load/stores
    for (auto t = i; t < n4; t += stride) {
      const float4 x = a4[t];
      const float4 y = b4[t];
      c4[t] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }

    if constexpr(REMAINDER) {
      for (auto t=n4*4+i; t<n; t+=stride) c[t] = a[t] + b[t];
    }
  }
};

void vector_add_vecto(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  
  int constexpr threads_per_block = 256;
  //Static: evaluated once
  static int const max_threads_per_sm = ctx.device.attribute(cuda::device_attributes::max_threads_per_multiprocessor);
  static const int block_per_sm = max_threads_per_sm/threads_per_block;

  static const int num_sms=ctx.num_sms;

  static auto config = cuda::make_config(cuda::grid_dims(num_sms * block_per_sm), cuda::block_dims<threads_per_block>());

  const int n=c.size();
  const int n4=n/4;
  const bool remainder = (n%4!=0);

  if (remainder){
  cuda::launch(ctx.stream, config, vector_add_vecto_kernel<true>{}, a, b, c, n, n4);
  }else{
  cuda::launch(ctx.stream, config, vector_add_vecto_kernel<false>{}, a, b, c, n, n4);
  }
  
}
REGISTER_VECTOR_ADD("+add vecto", vector_add_vecto);