// Device-side packing for the CUDA BLAS kernels; see pack.hpp. Moved here from level2.cpp so that
// the level-1 kernels (level1.cpp) share it.
#include "backends/cuda/pack.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/cuda/strided_dims.hpp"

#include "core/tensor_access.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace mensurflow::detail::cuda {

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA ") + what +
                                 " failed: " + cudaGetErrorString(status));
    }
}

constexpr std::size_t word = sizeof(float);

void copy_d2d(float* dst, const float* src, std::int64_t count, cudaStream_t stream) {
    check(cudaMemcpyAsync(dst, src, static_cast<std::size_t>(count) * word,
                          cudaMemcpyDeviceToDevice, stream),
          "cudaMemcpyAsync (device to device)");
}

// `height` runs of `width` words: run r is read from src + r * src_pitch and written to
// dst + r * dst_pitch (pitches in words; a pitch is at least the width, as CUDA requires).
void copy_runs(float* dst, std::int64_t dst_pitch, const float* src, std::int64_t src_pitch,
               std::int64_t width, std::int64_t height, cudaStream_t stream) {
    check(cudaMemcpy2DAsync(dst, static_cast<std::size_t>(dst_pitch) * word, src,
                            static_cast<std::size_t>(src_pitch) * word,
                            static_cast<std::size_t>(width) * word,
                            static_cast<std::size_t>(height), cudaMemcpyDeviceToDevice, stream),
          "cudaMemcpy2DAsync (device to device)");
}

} // namespace

void copy_strided(float* dst, const float* src, const Dims& dims, cudaStream_t stream) {
    long long n = 1;
    for (const std::int64_t size : dims.sizes) {
        n *= size;
    }
    if (n == 0) {
        return;
    }
    StridedDims layout = strided_dims(dims);
    void* args[] = {&src, &dst, &n, &layout};
    launch_elementwise("copy_strided", n, args, stream);
}

void pack_vector(float* dst, const float* src, std::int64_t n, std::int64_t stride,
                 cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    if (stride == 1 || n == 1) {
        copy_d2d(dst, src, n, stream);
    } else if (stride > 1) {
        copy_runs(dst, 1, src, stride, 1, n, stream);
    } else {
        copy_d2d(dst, src, 1, stream);
        for (std::int64_t filled = 1; filled < n; filled *= 2) {
            copy_d2d(dst + filled, dst, std::min(filled, n - filled), stream);
        }
    }
}

void pack_block(float* dst, const float* src, std::int64_t rows, std::int64_t cols,
                std::int64_t row_stride, std::int64_t col_stride, cudaStream_t stream) {
    if (rows == 0 || cols == 0) {
        return;
    }
    // A dimension of size 1 is never stepped along, so its stride does not matter.
    const std::int64_t rs = rows == 1 ? cols : row_stride;
    const std::int64_t cs = cols == 1 ? 1 : col_stride;
    if (cs == 1 && rs >= cols) {
        copy_runs(dst, cols, src, rs, cols, rows, stream); // whole rows, one copy
    } else if (rs == 0) {
        // Every row is the same: pack the first, then double the filled rows.
        pack_vector(dst, src, cols, cs, stream);
        for (std::int64_t filled = 1; filled < rows; filled *= 2) {
            copy_d2d(dst + filled * cols, dst, std::min(filled, rows - filled) * cols, stream);
        }
    } else if (cs == 0) {
        // Every column is the same: pack the first, then double the filled columns of all rows.
        copy_runs(dst, cols, src, rs, 1, rows, stream);
        for (std::int64_t filled = 1; filled < cols; filled *= 2) {
            copy_runs(dst + filled, cols, dst, cols, std::min(filled, cols - filled), rows, stream);
        }
    } else {
        // One launch. A cudaMemcpy2DAsync per row or column would queue thousands of tiny copies.
        copy_strided(dst, src, {{rows, cols}, {rs, cs}}, stream);
    }
}

void pack_matrix(float* dst, const Tensor& t, cudaStream_t stream) {
    pack_block(dst, TensorAccess::data<float>(t), t.size(0), t.size(1), t.strides()[0],
               t.strides()[1], stream);
}

} // namespace mensurflow::detail::cuda
