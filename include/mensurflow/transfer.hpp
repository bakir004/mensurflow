// Transfers: when data moves between devices.
//
// Data moves only when the program says so. A tensor lives on one device; an op runs where its
// inputs live; moving them is a line in the program:
//
//   Tensor x = Tensor::from_vector(values, {n, k});      // on the CPU
//   Tensor w = weights.to(gpu);                            // host -> GPU: visible in the code
//   Tensor y = relu(matmul(x.to(gpu), w));                 // runs on the GPU, y stays there
//   std::vector<float> out = y.to_vector<float>();         // GPU -> host: visible in the code
//
// Rules in the default mode, Transfers::Explicit:
//   - Execution::Auto runs the op on the device its inputs are on. It never copies them.
//   - Execution::CPU / Execution::GPU must name the inputs' device (GPU data with Execution::GPU,
//     CPU data with Execution::CPU). Anything else throws TransferRequired, whose message names the
//     .to(...) to write.
//   - Tensor::to(device) is the transfer. To the device the tensor is already on, it copies nothing
//     and returns the same tensor (sharing its memory): CPU -> CPU and GPU -> same GPU are free.
//
// Transfers::Implicit is the older behaviour: an op whose Execution names another device copies its
// inputs there and its results back, and Execution::Auto picks the CPU. It is kept for code written
// before, and is selected with set_transfers(Transfers::Implicit), an ImplicitTransfers scope, or
// MENSURFLOW_TRANSFERS=implicit. Each such copy is still counted and traced ("implicit transfer"),
// so a trace shows every one.
//
// Inside a tuned Algorithm (mensurflow/tuning.hpp) the tuner may move an Execution::Auto op to
// another device; that move is the tuner's documented choice and is counted as implicit.
#pragma once

#include <cstdint>
#include <stdexcept>

namespace mensurflow {

enum class Transfers {
    Explicit, // data moves only through Tensor::to (and host reads such as to_vector)
    Implicit, // ops copy inputs to their Execution device and results back
};

// The mode for the whole process. Starts as MENSURFLOW_TRANSFERS ("explicit" or "implicit") when
// set, else Explicit.
Transfers transfers();
void set_transfers(Transfers mode);
const char* transfers_name(Transfers mode); // "explicit", "implicit"

// Implicit transfers while it lives (on every thread), then the previous mode again.
class ImplicitTransfers {
  public:
    ImplicitTransfers();
    ~ImplicitTransfers();
    ImplicitTransfers(const ImplicitTransfers&) = delete;
    ImplicitTransfers& operator=(const ImplicitTransfers&) = delete;

  private:
    Transfers previous_;
};

// Thrown in Transfers::Explicit when an op would have to move its inputs.
class TransferRequired : public std::invalid_argument {
  public:
    using std::invalid_argument::invalid_argument;
};

// Counts since the start of the process (or the last reset), over all threads.
struct TransferStats {
    std::uint64_t explicit_moves = 0; // Tensor::to to another device
    std::uint64_t explicit_bytes = 0;
    std::uint64_t implicit_moves = 0; // copies an op made by itself (Implicit mode, tuned Auto)
    std::uint64_t implicit_bytes = 0;
    std::uint64_t same_device = 0; // Tensor::to to the tensor's own device: nothing copied
};

TransferStats transfer_stats();
void reset_transfer_stats();

namespace detail {
// Called by Tensor::to: counts a move as explicit, or as implicit while an ImplicitMove lives on
// this thread (the dispatcher and the tuner open one around the copies they make).
void count_transfer(std::uint64_t bytes);
void count_same_device();
bool implicit_move_active();

class ImplicitMove {
  public:
    ImplicitMove();
    ~ImplicitMove();
    ImplicitMove(const ImplicitMove&) = delete;
    ImplicitMove& operator=(const ImplicitMove&) = delete;

  private:
    bool previous_;
};
} // namespace detail

} // namespace mensurflow
