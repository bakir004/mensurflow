#include "blas.hpp"

#include "runtime/memory.hpp"
#include "tensor/tensor.hpp"

#include <stdexcept>
#include <string>

namespace mensurflow {

void require_rank(const char* op, const char* argument, const Tensor& t, int rank) {
    if (!t.storage) {
        blas_error(op, std::string(argument) + " is an empty tensor (default-constructed, never assigned)");
    }
    if (mensurflow::rank(t) != rank) {
        blas_error(op, std::string(argument) + " must have " + std::to_string(rank) + " dimension" +
                           (rank == 1 ? "" : "s") + ", but has shape " + shape_text(t.shape));
    }
    if (t.dtype != DType::f32) {
        blas_error(op, std::string(argument) + " is " + dtype_name(t.dtype) + "; BLAS takes f32 (convert with cast)");
    }
}

} // namespace mensurflow
