#include "ops.hpp"
#include "ops/elementwise/elementwise.hpp"
#include "backends/gpu.hpp"

#include "runtime/memory.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace mensurflow {

void op_error(const char* op, const std::string& problem) {
    throw std::invalid_argument(std::string("mensurflow: ") + op + ": " + problem);
}

void not_implemented(const char* op, Device device) {
    throw std::runtime_error(std::string("mensurflow: ") + op + " has no kernel on " + name(device) +
                             " (yet); move its inputs to the CPU first, e.g. x = mf::to(x, mf::cpu())");
}

// How the user moves t to `device`, for errors: "mf::to(x, mf::metal(0))".
static std::string move_call(const char* input, Device device) {
    std::string target = name(device); // "metal:0"
    const size_t colon = target.find(':');
    target = colon == std::string::npos ? target + "()" : target.substr(0, colon) + "(" + target.substr(colon + 1) + ")";
    return std::string("mf::to(") + input + ", mf::" + target + ")";
}

Device choose_device(const char* op, Device requested, std::initializer_list<NamedInput> inputs) {
    if (requested.kind != DeviceKind::automatic) {
        if (!is_available(requested)) {
            std::string available;
            for (Device d : list_devices()) {
                available += (available.empty() ? "" : ", ") + name(d);
            }
            op_error(op, "device " + name(requested) + " is not available; this machine has: " + available);
        }
        return requested;
    }
    for (const NamedInput& in : inputs) {
        if (in.tensor && in.tensor->storage) {
            return device_of(*in.tensor);
        }
    }
    return cpu();
}

void require_inputs_on(const char* op, Device device, std::initializer_list<NamedInput> inputs) {
    for (const NamedInput& in : inputs) {
        if (in.tensor && !has_values_on(*in.tensor->storage, device)) {
            op_error(op, std::string(in.name) + " is on " + name(device_of(*in.tensor)) + ", but the call runs on " +
                               name(device) + "; ops do not move values between devices, so move it first: " +
                               in.name + " = " + move_call(in.name, device));
        }
    }
}

Tensor output_on(Shape shape, DType dtype, Device device) {
    return device.kind == DeviceKind::cpu ? empty(std::move(shape), dtype)
                                          : device_empty(std::move(shape), device, Writer::gpu, dtype);
}

Tensor full_on(Shape shape, double value, DType dtype, Device device) {
    if (device.kind == DeviceKind::cpu) {
        return full(std::move(shape), value, dtype);
    }
    Tensor out = output_on(std::move(shape), dtype, device);
    Kernel how;
    how.device = device;
    if (dtype == DType::i32 || dtype == DType::i64) { // an arange of step 0: 64-bit exact, unlike a float fill
        Tensor flat = out;
        flat.shape = {numel(out)};
        flat.strides = {1};
        gpu_arange(flat, value, 0, how);
    } else if (numel(out) > 0) {
        unary_into(UnaryOp::fill, out, out, how, float(value));
    }
    return out;
}

Tensor scalar_on(double value, DType dtype, Device device) { return full_on({}, value, dtype, device); }

std::vector<int64_t> read_ints(const Tensor& t) {
    const Device device = device_of(t);
    if (device.kind == DeviceKind::cpu || t.storage->host_valid) {
        return to_ints(t);
    }
    Tensor own = output_on(t.shape, t.dtype, device);
    Kernel how;
    how.device = device;
    unary_into(UnaryOp::copy, own, t, how);
    return to_ints(own);
}

Tensor full_like(const Tensor& x, double value) {
    require_defined("full_like", "x", x);
    return full_on(x.shape, value, x.dtype, device_of(x));
}
Tensor zeros_like(const Tensor& x) { return full_like(x, 0); }
Tensor ones_like(const Tensor& x) { return full_like(x, 1); }

Device op_device(const char* op, Device requested, std::initializer_list<NamedInput> inputs) {
    const Device device = choose_device(op, requested, inputs);
    require_inputs_on(op, device, inputs);
    return device;
}

// ---- argument checks ----

void require_defined(const char* op, const char* name, const Tensor& t) {
    if (!t.storage) {
        op_error(op, std::string(name) + " is an empty tensor (default-constructed, never assigned)");
    }
}

void require_dtype(const char* op, const char* name, const Tensor& t, std::initializer_list<DType> allowed) {
    require_defined(op, name, t);
    if (std::find(allowed.begin(), allowed.end(), t.dtype) != allowed.end()) {
        return;
    }
    std::string list;
    for (DType d : allowed) {
        list += (list.empty() ? "" : ", ") + std::string(dtype_name(d));
    }
    op_error(op, std::string(name) + " is " + dtype_name(t.dtype) + ", but must be " + list +
                     " (convert with mf::cast)");
}

void require_same_dtype(const char* op, const char* a_name, const Tensor& a, const char* b_name, const Tensor& b) {
    if (a.dtype != b.dtype) {
        op_error(op, std::string(a_name) + " is " + dtype_name(a.dtype) + " but " + b_name + " is " +
                         dtype_name(b.dtype) + "; ops do not convert, so cast one first (mf::cast)");
    }
}

void require_rank_at_least(const char* op, const char* name, const Tensor& t, int rank) {
    require_defined(op, name, t);
    if (mensurflow::rank(t) < rank) {
        op_error(op, std::string(name) + " needs at least " + std::to_string(rank) + " dimension" +
                         (rank == 1 ? "" : "s") + ", but has shape " + shape_text(t.shape));
    }
}

void require_shape(const char* op, const char* name, const Tensor& t, const Shape& shape) {
    require_defined(op, name, t);
    if (t.shape != shape) {
        op_error(op, std::string(name) + " must have shape " + shape_text(shape) + ", but has " + shape_text(t.shape));
    }
}

int normalize_axis(const char* op, int axis, int rank) {
    const int dims = std::max(rank, 1);
    if (axis < -dims || axis >= dims) {
        op_error(op, "axis " + std::to_string(axis) + " is out of range for " + std::to_string(rank) +
                         " dimensions (use 0 to " + std::to_string(dims - 1) + ", or -1 for the last)");
    }
    return axis < 0 ? axis + dims : axis;
}

Shape broadcast_shapes(const char* op, const Shape& a, const Shape& b) {
    const size_t dims = std::max(a.size(), b.size());
    Shape out(dims);
    for (size_t i = 0; i < dims; ++i) {
        const int64_t x = i < dims - a.size() ? 1 : a[i - (dims - a.size())];
        const int64_t y = i < dims - b.size() ? 1 : b[i - (dims - b.size())];
        if (x != y && x != 1 && y != 1) {
            op_error(op, "shapes " + shape_text(a) + " and " + shape_text(b) +
                             " do not broadcast (sizes must match or be 1, aligned from the right)");
        }
        out[i] = x == 1 ? y : x;
    }
    return out;
}

Shape broadcast_shapes(const Shape& a, const Shape& b) { return broadcast_shapes("broadcast_shapes", a, b); }

std::string dims_text(const std::vector<int64_t>& values) { return shape_text(values); }

} // namespace mensurflow
