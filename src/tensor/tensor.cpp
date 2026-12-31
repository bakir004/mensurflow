#include "tensor.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace mensurflow {

static std::string to_string(const Shape& shape) {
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
            throw std::invalid_argument("mensurflow: negative size in shape " + to_string(shape));
        }
        if (size != 0 && count > std::numeric_limits<int64_t>::max() / size) {
            throw std::invalid_argument("mensurflow: shape " + to_string(shape) + " has too many elements");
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

Tensor empty(Shape shape) {
    const int64_t count = numel(shape);
    Tensor t;
    t.storage = std::make_shared<Storage>();
    t.storage->host.resize(size_t(count));
    t.strides = contiguous_strides(shape);
    t.shape = std::move(shape);
    return t;
}

Tensor zeros(Shape shape) { return empty(std::move(shape)); }

Tensor tensor(std::vector<float> data, Shape shape) {
    const int64_t count = numel(shape);
    if (int64_t(data.size()) != count) {
        throw std::invalid_argument("mensurflow: tensor() got " + std::to_string(data.size()) +
                                    " values for shape " + to_string(shape) + ", which has " +
                                    std::to_string(count));
    }
    Tensor t;
    t.storage = std::make_shared<Storage>(Storage{.host = std::move(data)});
    t.strides = contiguous_strides(shape);
    t.shape = std::move(shape);
    return t;
}

static void require_storage(const Tensor& t, const char* function) {
    if (!t.storage) {
        throw std::invalid_argument(std::string("mensurflow: ") + function +
                                    "() on an empty tensor (default-constructed, never assigned)");
    }
}

float* data(const Tensor& t) { return t.storage->host.data() + t.offset; }

std::vector<float> to_vector(const Tensor& t) {
    require_storage(t, "to_vector");
    std::vector<float> values(size_t(numel(t)));
    if (values.empty()) {
        return values;
    }
    const float* base = data(t);
    if (is_contiguous(t)) {
        std::copy(base, base + values.size(), values.begin());
        return values;
    }
    // Walk the view in row-major order, like an odometer: bump the last index, carry into earlier ones.
    const int dims = rank(t);
    std::vector<int64_t> index(size_t(dims), 0);
    int64_t position = 0; // offset of `index` from base
    for (float& value : values) {
        value = base[position];
        for (int d = dims - 1; d >= 0; --d) {
            if (++index[d] < t.shape[d]) {
                position += t.strides[d];
                break;
            }
            position -= (t.shape[d] - 1) * t.strides[d];
            index[d] = 0;
        }
    }
    return values;
}

float item(const Tensor& t) {
    require_storage(t, "item");
    if (numel(t) != 1) {
        throw std::invalid_argument("mensurflow: item() needs exactly one element, the tensor has shape " +
                                    to_string(t.shape));
    }
    return *data(t);
}

float Tensor::item() const { return mensurflow::item(*this); }

Tensor transpose(const Tensor& t, int dim0, int dim1) {
    const int dims = rank(t);
    if (dim0 < 0 || dim0 >= dims || dim1 < 0 || dim1 >= dims) {
        throw std::invalid_argument("mensurflow: transpose(" + std::to_string(dim0) + ", " +
                                    std::to_string(dim1) + ") on a tensor of shape " + to_string(t.shape));
    }
    Tensor view = t;
    std::swap(view.shape[size_t(dim0)], view.shape[size_t(dim1)]);
    std::swap(view.strides[size_t(dim0)], view.strides[size_t(dim1)]);
    return view;
}

Tensor contiguous(const Tensor& t) {
    require_storage(t, "contiguous");
    if (is_contiguous(t)) {
        return t;
    }
    return tensor(to_vector(t), t.shape);
}

} // namespace mensurflow
