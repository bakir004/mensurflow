#pragma once

#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

namespace mensurflow {

// Batched F32 cells: x [N,I], h (and c) [N,H], weight_ih [G*H,I],
// weight_hh [G*H,H], optional biases [G*H]. Weights follow PyTorch's layout.
// G is 1 (tanh RNN), 4 (LSTM: input, forget, candidate, output), or 3
// (GRU: reset, update, candidate). Composed from differentiable CPU operations.
Tensor rnn_cell(const Tensor& x, const Tensor& h, const Tensor& weight_ih, const Tensor& weight_hh,
                const Tensor* bias_ih = nullptr, const Tensor* bias_hh = nullptr,
                Execution execution = Execution::Auto);

struct LstmCellResult {
    Tensor hidden;
    Tensor cell;
};

LstmCellResult lstm_cell(const Tensor& x, const Tensor& h, const Tensor& c, const Tensor& weight_ih,
                         const Tensor& weight_hh, const Tensor* bias_ih = nullptr,
                         const Tensor* bias_hh = nullptr, Execution execution = Execution::Auto);

// Reset-after GRU: n = tanh(x W_in^T + b_in + r * (h W_hn^T + b_hn)),
// h_new = (1-z)*n + z*h. The recurrent candidate bias is inside the reset.
Tensor gru_cell(const Tensor& x, const Tensor& h, const Tensor& weight_ih, const Tensor& weight_hh,
                const Tensor* bias_ih = nullptr, const Tensor* bias_hh = nullptr,
                Execution execution = Execution::Auto);

} // namespace mensurflow
