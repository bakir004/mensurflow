// Compiles the embedded CUDA kernels with NVRTC. Built with the CUDA backend; needs no GPU, so it
// checks the kernels, the embedding and the NVRTC options on any machine with the toolkit.
#include "backends/cuda/jit.hpp"
#include "test_util.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

using mensurflow::detail::cuda::compile_elementwise;

int main() {
    return test::run("cuda_jit_test", [] {
        for (const char* architecture : {"compute_75", "compute_86", "compute_89"}) {
            const std::string ptx = compile_elementwise(architecture);
            for (const char* kernel :
                 {"relu_contiguous", "relu_strided", "copy_strided", "reduce_f32",
                  "finish_reduce_f32", "reduce_axis_f32", "extrema_f32", "finish_extrema_f32"}) {
                test::require(ptx.find(std::string(".entry ") + kernel + "(") != std::string::npos,
                              std::string(architecture) + ": entry " + kernel);
            }
            // Flushing denormals would turn small positive inputs into 0, unlike the CPU.
            test::require(ptx.find(".ftz") == std::string::npos,
                          std::string(architecture) + ": denormals are kept");
            // A dynamically indexed copy of the parameters on the stack would be slow.
            test::require(ptx.find("__local_depot") == std::string::npos,
                          std::string(architecture) + ": no stack memory");
            std::cout << architecture << ": " << ptx.size() << " bytes of PTX\n";
        }
        test::require_throws<std::runtime_error>([] { compile_elementwise("compute_1"); },
                                                 "an unknown architecture");
    });
}
