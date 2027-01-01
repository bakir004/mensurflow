#include "tensor.hpp"

#include "runtime/memory.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace mensurflow {

std::string shape_text(const Shape& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        text += (i > 0 ? ", " : "") + std::to_string(shape[i]);
    }
    return text + "]";
}

int64_t numel(const Shape& shape) {
    int64_t count = 1;
    for (int64_t size : shape) {
        if (size < 0) {
            throw std::invalid_argument("mensurflow: negative size in shape " + shape_text(shape));
        }
        if (size != 0 && count > std::numeric_limits<int64_t>::max() / size) {
            throw std::invalid_argument("mensurflow: shape " + shape_text(shape) + " has too many elements");
        }
        count *= size;
    }
    return count;
}

int64_t numel(const Tensor& t) { return numel(t.shape); }

int rank(const Tensor& t) { return int(t.shape.size()); }

Strides contiguous_strides(const Shape& shape) {
    Strides strides(shape.size());
    int64_t stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

bool is_contiguous(const Tensor& t) {
    // Dimensions of size 1 can have any stride without changing which elements are visited.
    int64_t expected = 1;
    for (size_t i = t.shape.size(); i-- > 0;) {
        if (t.shape[i] != 1 && t.strides[i] != expected) {
            return false;
        }
        expected *= t.shape[i];
    }
    return true;
}

Storage::~Storage() { release_copies(*this); }

size_t dtype_size(DType dtype) {
    switch (dtype) {
    case DType::f32:
    case DType::i32:
        return 4;
    case DType::i64:
        return 8;
    case DType::boolean:
        return 1;
    }
    throw std::invalid_argument("mensurflow: not a dtype: " + std::to_string(int(dtype)));
}

const char* dtype_name(DType dtype) {
    switch (dtype) {
    case DType::f32:
        return "f32";
    case DType::i32:
        return "i32";
    case DType::i64:
        return "i64";
    case DType::boolean:
        return "bool";
    }
    throw std::invalid_argument("mensurflow: not a dtype: " + std::to_string(int(dtype)));
}

static Tensor host_tensor(Shape shape, DType dtype) {
    const int64_t count = numel(shape);
    Tensor t;
    t.storage = std::make_shared<Storage>();
    t.storage->bytes = count * int64_t(dtype_size(dtype));
    t.storage->host.resize(size_t(t.storage->bytes));
    t.strides = contiguous_strides(shape);
    t.shape = std::move(shape);
    t.dtype = dtype;
    return t;
}

Tensor empty(Shape shape, DType dtype) { return host_tensor(std::move(shape), dtype); }

bool is_floating_point(DType dtype) { return dtype == DType::f32; }

Tensor from_host(const void* data, Shape shape, DType dtype) {
    Tensor t = host_tensor(std::move(shape), dtype);
    if (t.storage->bytes > 0) {
        if (!data) {
            throw std::invalid_argument("mensurflow: from_host() with null data for shape " + shape_text(t.shape));
        }
        std::memcpy(t.storage->host.data(), data, size_t(t.storage->bytes));
    }
    return t;
}

Tensor device_empty(Shape shape, Device device, Writer writer, DType dtype) {
    const int64_t count = numel(shape);
    Tensor t;
    t.storage = std::make_shared<Storage>();
    Storage& s = *t.storage;
    s.bytes = count * int64_t(dtype_size(dtype));
    s.home = device;
    s.host_valid = false;
    s.copies.push_back(take_buffer(device, size_t(s.bytes), writer));
    t.strides = contiguous_strides(shape);
    t.shape = std::move(shape);
    t.dtype = dtype;
    return t;
}

// One value converted to and from double, which holds every i32, every f32 and the i64 values a program
// writes by hand exactly. Float to integer truncates toward zero; NaN gives 0 and out-of-range values the
// nearest end (so full(..., INT64_MAX) is INT64_MAX everywhere, not whatever the CPU's conversion does).
template <class T>
static T from_double(double v) {
    if constexpr (std::is_same_v<T, float>) {
        return float(v);
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return v != 0 ? 1 : 0;
    } else {
        // Saturating: double(max) rounds up to 2^31 or 2^63, past the largest value, so compare with that bound.
        constexpr double low = double(std::numeric_limits<T>::min()), past_high = -low;
        if (v != v) {
            return 0;
        }
        return v <= low ? std::numeric_limits<T>::min() : v >= past_high ? std::numeric_limits<T>::max() : T(v);
    }
}

static double element_as_double(const std::byte* p, DType dtype) {
    switch (dtype) {
    case DType::f32:
        return double(*reinterpret_cast<const float*>(p));
    case DType::i32:
        return double(*reinterpret_cast<const int32_t*>(p));
    case DType::i64:
        return double(*reinterpret_cast<const int64_t*>(p));
    case DType::boolean:
        return *reinterpret_cast<const uint8_t*>(p) != 0 ? 1.0 : 0.0;
    }
    return 0;
}

static int64_t element_as_int(const std::byte* p, DType dtype) {
    switch (dtype) {
    case DType::i32:
        return *reinterpret_cast<const int32_t*>(p);
    case DType::i64:
        return *reinterpret_cast<const int64_t*>(p);
    default:
        return from_double<int64_t>(element_as_double(p, dtype));
    }
}

template <class T>
static Tensor filled(Shape shape, DType dtype, double value) {
    Tensor t = host_tensor(std::move(shape), dtype);
    std::fill_n(data<T>(t), size_t(numel(t)), from_double<T>(value));
    return t;
}

Tensor full(Shape shape, double value, DType dtype) {
    switch (dtype) {
    case DType::f32:
        return filled<float>(std::move(shape), dtype, value);
    case DType::i32:
        return filled<int32_t>(std::move(shape), dtype, value);
    case DType::i64:
        return filled<int64_t>(std::move(shape), dtype, value);
    case DType::boolean:
        return filled<uint8_t>(std::move(shape), dtype, value);
    }
    throw std::invalid_argument("mensurflow: full(): not a dtype: " + std::to_string(int(dtype)));
}

Tensor zeros(Shape shape, DType dtype) { return host_tensor(std::move(shape), dtype); }
Tensor ones(Shape shape, DType dtype) { return full(std::move(shape), 1, dtype); }
Tensor scalar(double value, DType dtype) { return full({}, value, dtype); }

Tensor eye(int64_t n, int64_t m, DType dtype) {
    if (m < 0) {
        m = n;
    }
    if (n < 0) {
        throw std::invalid_argument("mensurflow: eye(" + std::to_string(n) + ") needs n >= 0");
    }
    Tensor t = host_tensor({n, m}, dtype);
    Tensor one = full({}, 1, dtype);
    const size_t size = dtype_size(dtype);
    for (int64_t i = 0; i < std::min(n, m); ++i) {
        std::memcpy(t.storage->host.data() + size_t(i * m + i) * size, one.storage->host.data(), size);
    }
    return t;
}

template <class T, class From>
static Tensor from_values(const std::vector<From>& values, Shape shape, DType dtype) {
    const int64_t count = numel(shape);
    if (int64_t(values.size()) != count) {
        throw std::invalid_argument("mensurflow: tensor() got " + std::to_string(values.size()) +
                                    " values for shape " + shape_text(shape) + ", which has " +
                                    std::to_string(count));
    }
    Tensor t = host_tensor(std::move(shape), dtype);
    T* out = data<T>(t);
    for (size_t i = 0; i < values.size(); ++i) {
        out[i] = T(values[i]);
    }
    return t;
}

Tensor tensor(std::vector<float> values, Shape shape) { return from_values<float>(values, std::move(shape), DType::f32); }
Tensor bool_tensor(std::vector<bool> values, Shape shape) { return from_values<uint8_t>(values, std::move(shape), DType::boolean); }
Tensor int_tensor(std::vector<int64_t> values, Shape shape, DType dtype) {
    if (dtype == DType::i32) {
        for (int64_t v : values) {
            if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
                throw std::invalid_argument("mensurflow: int_tensor(): " + std::to_string(v) + " does not fit i32");
            }
        }
        return from_values<int32_t>(values, std::move(shape), DType::i32);
    }
    if (dtype != DType::i64) {
        throw std::invalid_argument(std::string("mensurflow: int_tensor() makes i64 or i32, not ") + dtype_name(dtype));
    }
    return from_values<int64_t>(values, std::move(shape), DType::i64);
}

static void require_storage(const Tensor& t, const char* function) {
    if (!t.storage) {
        throw std::invalid_argument(std::string("mensurflow: ") + function +
                                    "() on an empty tensor (default-constructed, never assigned)");
    }
}

void* raw_data(const Tensor& t) { return host_values(*t.storage) + t.offset * int64_t(dtype_size(t.dtype)); }

Device device_of(const Tensor& t) { return t.storage ? t.storage->home : cpu(); }

Tensor to(const Tensor& t, Device device) {
    require_storage(t, "to");
    if (!is_available(device)) {
        throw std::invalid_argument("mensurflow: to(" + name(device) + "): that device is not available");
    }
    if (device == t.storage->home) {
        return t;
    }
    // A new storage whose home is `device`, holding the whole old storage, so the view (offset, strides)
    // stays the same. The old storage keeps its own copies.
    Storage& from = *t.storage;
    Tensor moved = t;
    if (device.kind == DeviceKind::cpu) {
        const std::byte* values = host_values(from);
        moved.storage = std::make_shared<Storage>();
        moved.storage->bytes = from.bytes;
        moved.storage->host.assign(values, values + from.bytes);
        return moved;
    }
    moved.storage = device_empty({from.bytes}, device, Writer::host, DType::boolean).storage; // one byte each
    upload_into(moved, device, host_values(from), size_t(from.bytes));
    return moved;
}

// Visits every element of the view in row-major order with its address, like an odometer: bump the last
// index, carry into earlier ones.
template <class F>
static void for_each_element(const Tensor& t, F visit) {
    const int64_t count = numel(t);
    if (count == 0) {
        return;
    }
    const std::byte* base = static_cast<const std::byte*>(raw_data(t));
    const int64_t size = int64_t(dtype_size(t.dtype));
    const int dims = rank(t);
    std::vector<int64_t> index(size_t(dims), 0);
    int64_t position = 0; // offset of `index` from base, in elements
    for (int64_t i = 0; i < count; ++i) {
        visit(i, base + position * size);
        for (int d = dims - 1; d >= 0; --d) {
            if (++index[d] < t.shape[d]) {
                position += t.strides[d];
                break;
            }
            position -= (t.shape[d] - 1) * t.strides[d];
            index[d] = 0;
        }
    }
}

std::vector<float> to_vector(const Tensor& t) {
    require_storage(t, "to_vector");
    std::vector<float> values(size_t(numel(t)));
    if (t.dtype == DType::f32 && is_contiguous(t) && !values.empty()) {
        const float* base = data<float>(t);
        std::copy(base, base + values.size(), values.begin());
        return values;
    }
    for_each_element(t, [&](int64_t i, const std::byte* p) { values[size_t(i)] = float(element_as_double(p, t.dtype)); });
    return values;
}

std::vector<int64_t> to_ints(const Tensor& t) {
    require_storage(t, "to_ints");
    std::vector<int64_t> values(size_t(numel(t)));
    for_each_element(t, [&](int64_t i, const std::byte* p) { values[size_t(i)] = element_as_int(p, t.dtype); });
    return values;
}

float item(const Tensor& t) {
    require_storage(t, "item");
    if (numel(t) != 1) {
        throw std::invalid_argument("mensurflow: item() needs exactly one element, the tensor has shape " +
                                    shape_text(t.shape));
    }
    return float(element_as_double(static_cast<const std::byte*>(raw_data(t)), t.dtype));
}

float Tensor::item() const { return mensurflow::item(*this); }

void copy_to_host(const Tensor& t, void* dst) {
    require_storage(t, "copy_to_host");
    const Tensor packed = host_contiguous(t);
    if (numel(packed) > 0) {
        std::memcpy(dst, raw_data(packed), nbytes(packed));
    }
}

size_t itemsize(const Tensor& t) { return dtype_size(t.dtype); }
size_t nbytes(const Tensor& t) { return size_t(numel(t)) * itemsize(t); }
bool shares_storage(const Tensor& a, const Tensor& b) { return a.storage && a.storage == b.storage; }
std::string to_string(const Shape& shape) { return shape_text(shape); }

Tensor transpose(const Tensor& t, int dim0, int dim1) {
    const int dims = rank(t);
    if (dim0 < 0 || dim0 >= dims || dim1 < 0 || dim1 >= dims) {
        throw std::invalid_argument("mensurflow: transpose(" + std::to_string(dim0) + ", " +
                                    std::to_string(dim1) + ") on a tensor of shape " + shape_text(t.shape));
    }
    Tensor view = t;
    std::swap(view.shape[size_t(dim0)], view.shape[size_t(dim1)]);
    std::swap(view.strides[size_t(dim0)], view.strides[size_t(dim1)]);
    return view;
}

Tensor host_contiguous(const Tensor& t) {
    require_storage(t, "contiguous");
    if (is_contiguous(t)) {
        return t;
    }
    Tensor out = host_tensor(t.shape, t.dtype);
    std::byte* to = static_cast<std::byte*>(raw_data(out));
    const size_t size = dtype_size(t.dtype);
    for_each_element(t, [&](int64_t i, const std::byte* p) { std::memcpy(to + size_t(i) * size, p, size); });
    return out;
}

} // namespace mensurflow
