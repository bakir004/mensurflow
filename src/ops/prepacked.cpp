#include "mensurflow/ops/blas.hpp"

#include "backends/cpu/ops/gemm/gemm_packed.hpp"
#include "core/tensor_access.hpp"

#include <stdexcept>
#include <utility>

namespace mensurflow {

struct PrepackedMatrix::Impl {
    cpu::PackedB packed;
};

PrepackedMatrix::PrepackedMatrix(const Tensor& b) {
    if (!b.defined() || b.dim() != 2 || b.dtype() != DType::F32 ||
        b.device().type != DeviceType::CPU || b.requires_grad() || b.size(0) == 0 ||
        b.size(1) == 0) {
        throw std::invalid_argument(
            "PrepackedMatrix: expected nonempty CPU F32 matrix without gradients");
    }
    auto impl = std::make_shared<Impl>();
    impl->packed = cpu::pack_b_f32(detail::TensorAccess::data<float>(b), b.strides()[0],
                                   b.strides()[1], b.size(0), b.size(1));
    impl_ = std::move(impl);
}

Tensor matmul(const Tensor& a, const PrepackedMatrix& b, Execution execution) {
    if (!b.impl_ || !a.defined() || a.dim() != 2 || a.dtype() != DType::F32 ||
        a.device().type != DeviceType::CPU || a.requires_grad() || execution == Execution::GPU ||
        a.size(1) != b.impl_->packed.depth()) {
        throw std::invalid_argument("prepacked matmul: expected CPU F32 [M,K] without gradients");
    }
    const auto n = b.impl_->packed.cols();
    Tensor out = Tensor::empty({a.size(0), n}, a.dtype(), a.device());
    if (a.size(0) != 0) {
        cpu::matmul_f32_prepacked(detail::TensorAccess::data<float>(a), a.strides()[0],
                                  a.strides()[1], b.impl_->packed,
                                  detail::TensorAccess::data<float>(out), n, a.size(0));
    }
    return out;
}

} // namespace mensurflow
