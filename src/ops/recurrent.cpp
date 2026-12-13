#include "mensurflow/ops/recurrent.hpp"

#include "mensurflow/ops/blas.hpp"
#include "mensurflow/ops/elementwise.hpp"

#include <stdexcept>
#include <string>

namespace mensurflow {
namespace {

void require_shape(const Tensor& t, const Shape& shape, const Tensor& x, const std::string& name) {
    if (!t.defined() || t.dtype() != DType::F32 || t.device() != x.device() || t.shape() != shape) {
        throw std::invalid_argument(name + ": incompatible shape, dtype or device");
    }
}

void validate(const Tensor& x, const Tensor& h, const Tensor& wi, const Tensor& wh,
              const Tensor* bi, const Tensor* bh, int gates) {
    if (!x.defined() || !h.defined() || x.dtype() != DType::F32 || x.dim() != 2 || h.dim() != 2 ||
        x.size(1) < 1 || h.size(1) < 1) {
        throw std::invalid_argument("recurrent cell: expected x [N,I], h [N,H], I,H > 0");
    }
    const auto width = gates * h.size(1);
    require_shape(h, {x.size(0), h.size(1)}, x, "recurrent cell hidden");
    require_shape(wi, {width, x.size(1)}, x, "recurrent cell weight_ih");
    require_shape(wh, {width, h.size(1)}, x, "recurrent cell weight_hh");
    if (bi)
        require_shape(*bi, {width}, x, "recurrent cell bias_ih");
    if (bh)
        require_shape(*bh, {width}, x, "recurrent cell bias_hh");
}

Tensor affine(const Tensor& x, const Tensor& w, const Tensor* b, Execution e) {
    Tensor y = matmul(x, w.transpose(0, 1), e);
    return b ? add(y, *b, e) : y;
}

Tensor gate(const Tensor& x, std::int64_t width, int index) {
    return x.slice(1, index * width, (index + 1) * width);
}

} // namespace

Tensor rnn_cell(const Tensor& x, const Tensor& h, const Tensor& wi, const Tensor& wh,
                const Tensor* bi, const Tensor* bh, Execution e) {
    validate(x, h, wi, wh, bi, bh, 1);
    return tanh(add(affine(x, wi, bi, e), affine(h, wh, bh, e), e), e);
}

LstmCellResult lstm_cell(const Tensor& x, const Tensor& h, const Tensor& c, const Tensor& wi,
                         const Tensor& wh, const Tensor* bi, const Tensor* bh, Execution e) {
    validate(x, h, wi, wh, bi, bh, 4);
    require_shape(c, h.shape(), x, "lstm_cell cell");
    const auto width = h.size(1);
    const Tensor g = add(affine(x, wi, bi, e), affine(h, wh, bh, e), e);
    const Tensor i = sigmoid(gate(g, width, 0), e);
    const Tensor f = sigmoid(gate(g, width, 1), e);
    const Tensor n = tanh(gate(g, width, 2), e);
    const Tensor o = sigmoid(gate(g, width, 3), e);
    Tensor cell = add(mul(f, c, e), mul(i, n, e), e);
    Tensor hidden = mul(o, tanh(cell, e), e);
    return {hidden, cell};
}

Tensor gru_cell(const Tensor& x, const Tensor& h, const Tensor& wi, const Tensor& wh,
                const Tensor* bi, const Tensor* bh, Execution e) {
    validate(x, h, wi, wh, bi, bh, 3);
    const auto width = h.size(1);
    const Tensor gi = affine(x, wi, bi, e), gh = affine(h, wh, bh, e);
    const Tensor r = sigmoid(add(gate(gi, width, 0), gate(gh, width, 0), e), e);
    const Tensor z = sigmoid(add(gate(gi, width, 1), gate(gh, width, 1), e), e);
    const Tensor n = tanh(add(gate(gi, width, 2), mul(r, gate(gh, width, 2), e), e), e);
    // Algebraically equivalent update with one fewer full tensor pass and no ones allocation.
    return add(n, mul(z, sub(h, n, e), e), e);
}

} // namespace mensurflow
