// The system BLAS, when the build found one (MENSURFLOW_HAS_CBLAS): Accelerate on macOS, OpenBLAS or another
// library with cblas.h elsewhere. A CPU gemm that leaves threads and simd unset runs it, like the GPUs run
// MPS and cuBLAS; setting either, or passing a view it cannot read, runs our OpenMP kernel instead. (dot
// keeps ours: see blas/dot.cpp.)
#pragma once

#if MENSURFLOW_HAS_CBLAS
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h> // with ACCELERATE_NEW_LAPACK, set by the build
#else
#include <cblas.h>
#endif
#endif
