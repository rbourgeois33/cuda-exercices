cmake_minimum_required(VERSION 3.24)

# Default: build for the GPU present on this machine. Override with e.g.
#   cmake -B build -DCMAKE_CUDA_ARCHITECTURES=90
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

project(cuda_exercises LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# The CCCL runtime (cuda::launch, cuda::device_buffer, ...) needs CCCL >= 3.2,
# shipped with the CUDA Toolkit >= 13.2.  With an older toolkit, CCCL is
# downloaded from GitHub (or force it with -DCUDA_EX_FETCH_CCCL=ON).
find_package(CUDAToolkit REQUIRED)
option(CUDA_EX_FETCH_CCCL "Download CCCL instead of using the toolkit's" OFF)
if(NOT CUDA_EX_FETCH_CCCL)
  find_package(CCCL 3.2 CONFIG QUIET HINTS "${CUDAToolkit_LIBRARY_DIR}/cmake")
endif()
if(NOT CCCL_FOUND)
  message(STATUS "CCCL >= 3.2 not found in the CUDA toolkit: fetching it from GitHub")
  include(FetchContent)
  FetchContent_Declare(CCCL GIT_REPOSITORY https://github.com/NVIDIA/cccl.git GIT_TAG v3.2.0 GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(CCCL)
endif()

# CUDA Tile C++ (__tile_global__ kernels): needs the CUDA Toolkit >= 13.3 and
# a GPU >= sm_80.  Tile kernels go in files named *tile*.cuh inside an
# exercise folder (e.g. exercises/02_reduction/kernel_tile.cuh).
option(ENABLE_TILE "Also build the CUDA Tile kernels (CUDA >= 13.3)" OFF)
if(ENABLE_TILE)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.3)
    message(FATAL_ERROR "ENABLE_TILE needs the CUDA Toolkit >= 13.3 (found ${CMAKE_CUDA_COMPILER_VERSION})")
  endif()
  foreach(arch ${CMAKE_CUDA_ARCHITECTURES})
    if(arch MATCHES "^([0-9]+)" AND CMAKE_MATCH_1 LESS 80)
      message(FATAL_ERROR "ENABLE_TILE needs CMAKE_CUDA_ARCHITECTURES >= 80 (got ${arch})")
    endif()
  endforeach()
  message(STATUS "CUDA Tile enabled (CUDA ${CMAKE_CUDA_COMPILER_VERSION})")
endif()

# Compile without CPATH / C_INCLUDE_PATH / CPLUS_INCLUDE_PATH: GCC searches them
# before the toolkit's CCCL (which nvcc passes with -isystem), so a CPATH that
# points at another CUDA (e.g. 12.x) would mix two versions of CCCL.
set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE
  "${CMAKE_COMMAND} -E env --unset=CPATH --unset=C_INCLUDE_PATH --unset=CPLUS_INCLUDE_PATH")

add_compile_options(
  "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--expt-relaxed-constexpr>"
  # Debug: device debug info (-G), assert() enabled in kernels
  "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G>"
  # Release: source line info for the profiler (ncu)
  "$<$<AND:$<NOT:$<CONFIG:Debug>>,$<COMPILE_LANGUAGE:CUDA>>:-lineinfo>")

# One executable per exercise folder; every .cu file in the folder is compiled
# in, so you can add your own files next to kernels.cu.
file(GLOB EXERCISES LIST_DIRECTORIES true "${CMAKE_SOURCE_DIR}/exercises/*")
foreach(dir ${EXERCISES})
  if(IS_DIRECTORY ${dir})
    get_filename_component(name ${dir} NAME)       # e.g. 02_reduction
    string(REGEX REPLACE "^[0-9]+_" "" exe ${name}) # e.g. reduction
    file(GLOB srcs CONFIGURE_DEPENDS "${dir}/*.cu")
    if(NOT srcs)
      continue()
    endif()
    add_executable(${exe} ${srcs})
    target_include_directories(${exe} PRIVATE ${CMAKE_SOURCE_DIR}/common ${dir})
    target_link_libraries(${exe} PRIVATE CCCL::CCCL CUDA::cudart_static CUDA::cuda_driver)
    # BUILD_RPATH: find the toolkit's shared libraries (cuBLAS) at run time
    # without LD_LIBRARY_PATH
    set_target_properties(${exe} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
                                            BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
    # Tile kernels: every *tile*.cuh of the folder is compiled through its own
    # generated .cu with -enable-tile (only those translation units get tile
    # codegen; the other files are untouched).
    if(ENABLE_TILE)
      file(GLOB tile_srcs CONFIGURE_DEPENDS "${dir}/*tile*.cuh")
      foreach(tile_src ${tile_srcs})
        get_filename_component(tile_name ${tile_src} NAME_WE)
        set(tile_tu "${CMAKE_BINARY_DIR}/tile/${exe}/${tile_name}.cu")
        file(CONFIGURE OUTPUT "${tile_tu}" CONTENT "#include \"${tile_src}\"\n")
        target_sources(${exe} PRIVATE "${tile_tu}")
        set_source_files_properties("${tile_tu}" PROPERTIES COMPILE_OPTIONS "-enable-tile")
      endforeach()
    endif()
    if(exe STREQUAL "gemm")
      target_link_libraries(${exe} PRIVATE CUDA::cublas)  # cublasSgemm reference
    endif()
  endif()
endforeach()
