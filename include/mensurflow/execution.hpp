// Execution: where an operation runs, chosen per call. Every op takes one as its last argument.
//
//   Execution::CPU   run on the CPU.
//   Execution::GPU   run on a GPU: the one the inputs already live on, otherwise the first
//                    available of CUDA, Metal and Vulkan. Throws runtime_error if there is none.
//   Execution::Auto  let the library choose. With explicit transfers (the default, see
//                    mensurflow/transfer.hpp): the device the inputs live on. Inside
//                    Algorithm::run(inputs, tuner): the device the tuner measured as fastest.
//
// Data moves only when the program moves it (Tensor::to). An Execution that names another device
// than the inputs' throws TransferRequired, unless implicit transfers are switched on; then the
// inputs are copied to the execution device and the result back, and the copies are counted and
// traced as implicit.
#pragma once

namespace mensurflow {

enum class Execution { Auto, CPU, GPU };

// "auto", "cpu", "gpu".
const char* execution_name(Execution execution);

} // namespace mensurflow
