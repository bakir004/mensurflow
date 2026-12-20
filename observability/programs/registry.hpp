// Demo programs for the dashboard's Programs page. Each program is one .cpp file in this folder:
//
//   #include "registry.hpp"
//   MF_PROGRAM(my_program, "what it does, in one line") {
//       Tensor x = observe::random_tensor({256, 512}, 1, ctx.device);   // inputs: not traced
//       ctx.begin();                                                   // trace and clock start
//       for (int i = 0; i < ctx.iterations; ++i) {
//           observe::wait_for(relu(matmul(x, x, ctx.execution), ctx.execution));
//       }
//       ctx.end();                                                     // trace and clock stop
//   }
//
// observability/CMakeLists.txt compiles every *.cpp here into `observe`, so adding a program is
// adding a file and rebuilding. `observe list` reports the programs, the dashboard shows the
// file's source next to the trace, and a file programs/torch/<name>.py with the same work lets
// the Benchmarks page time it against PyTorch.
#pragma once

#include "mensurflow/mensurflow.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace observe {

struct ProgramContext {
    mensurflow::Device device;
    mensurflow::Execution execution = mensurflow::Execution::Auto;
    int iterations = 3;
    // Call begin() once the inputs are ready and end() when the measured part is over (before any
    // checking). The trace and the program's time cover what lies between them.
    std::function<void()> begin;
    std::function<void()> end;
    // Optional: report the result against a reference computed outside the measured part.
    std::function<void(double max_abs_error, double max_abs_value, std::size_t elements)> check;
    // Optional: a number to show next to the trace, e.g. metric("barriers saved", 6).
    std::function<void(const std::string& label, double value)> metric;
};

struct Program {
    std::string name;
    std::string description;
    std::string file; // source file, shown next to the trace
    std::string prefers; // "" (any device), "gpu" or a device type such as "vulkan"
    std::function<void(ProgramContext&)> run;
};

inline std::vector<Program>& programs() {
    static std::vector<Program> all;
    return all;
}

struct RegisterProgram {
    explicit RegisterProgram(Program program) { programs().push_back(std::move(program)); }
};

// Deterministic values in [0.1, 1.1) (safe for log, sqrt and division).
inline mensurflow::Tensor random_tensor(mensurflow::Shape shape, std::uint32_t seed,
                                        mensurflow::Device device = {}) {
    std::vector<float> v(static_cast<std::size_t>(mensurflow::numel(shape)));
    for (float& x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = 0.1f + static_cast<float>(seed >> 8) / 16777216.0f;
    }
    return mensurflow::Tensor::from_vector(v, shape, device);
}

// Reads one element, which waits until the op that produced `t` has finished on its device.
inline void wait_for(const mensurflow::Tensor& t) {
    if (t.defined() && t.numel() > 0) {
        unsigned char buffer[16];
        t.contiguous().view({t.numel()}).slice(0, 0, 1).copy_to_host(buffer);
    }
}

} // namespace observe

#define MF_PROGRAM_ON(id, description, prefers)                                                    \
    static void mf_program_##id(observe::ProgramContext& ctx);                                     \
    static const observe::RegisterProgram mf_program_register_##id(                                \
        observe::Program{#id, description, __FILE__, prefers, mf_program_##id});                    \
    static void mf_program_##id([[maybe_unused]] observe::ProgramContext& ctx)

// A program that runs on whatever device the dashboard picks.
#define MF_PROGRAM(id, description) MF_PROGRAM_ON(id, description, "")
