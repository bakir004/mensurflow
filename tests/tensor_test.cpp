// Tensor creation, reading, views and errors, through the public header only.
#include <mensurflow.hpp>

#include <cstdio>
#include <exception>
#include <vector>

namespace mf = mensurflow;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

// True when `body` throws std::exception.
template <typename F> static bool throws(F body) {
    try {
        body();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

int main() {
    // Creating
    mf::Tensor t = mf::tensor({1, 2, 3, 4, 5, 6}, {2, 3});
    CHECK(mf::numel(t) == 6);
    CHECK(mf::rank(t) == 2);
    CHECK((t.strides == mf::Strides{3, 1}));
    CHECK(mf::is_contiguous(t));
    CHECK((mf::to_vector(t) == std::vector<float>{1, 2, 3, 4, 5, 6}));

    mf::Tensor z = mf::zeros({2, 2});
    CHECK((mf::to_vector(z) == std::vector<float>{0, 0, 0, 0}));

    // 0-d and empty tensors
    mf::Tensor scalar = mf::tensor({7}, {});
    CHECK(mf::numel(scalar) == 1 && mf::rank(scalar) == 0);
    CHECK(scalar.item() == 7);
    CHECK(mf::numel(mf::zeros({0, 4})) == 0);
    CHECK(mf::to_vector(mf::zeros({0, 4})).empty());

    // Copies share storage
    mf::Tensor alias = t;
    CHECK(alias.storage == t.storage);

    // Views: transpose swaps shape and strides, no values are copied
    mf::Tensor tt = mf::transpose(t, 0, 1);
    CHECK((tt.shape == mf::Shape{3, 2}));
    CHECK(tt.storage == t.storage);
    CHECK(!mf::is_contiguous(tt));
    CHECK((mf::to_vector(tt) == std::vector<float>{1, 4, 2, 5, 3, 6}));
    CHECK((mf::to_vector(mf::transpose(tt, 0, 1)) == mf::to_vector(t)));

    // contiguous(): a copy for views, the same tensor otherwise
    mf::Tensor c = mf::contiguous(tt);
    CHECK(mf::is_contiguous(c) && c.storage != t.storage);
    CHECK((mf::to_vector(c) == mf::to_vector(tt)));
    CHECK(mf::contiguous(t).storage == t.storage);

    // A 3-d transpose of the outer dimensions
    mf::Tensor cube = mf::tensor({0, 1, 2, 3, 4, 5, 6, 7}, {2, 2, 2});
    CHECK((mf::to_vector(mf::transpose(cube, 0, 2)) == std::vector<float>{0, 4, 2, 6, 1, 5, 3, 7}));

    // Size-1 dimensions do not break contiguity
    CHECK(mf::is_contiguous(mf::transpose(mf::zeros({1, 5}), 0, 1)));

    // Errors at the edge
    CHECK(throws([] { mf::tensor({1, 2, 3}, {2, 2}); }));
    CHECK(throws([] { mf::zeros({2, -1}); }));
    CHECK(throws([] { mf::zeros({int64_t(1) << 40, int64_t(1) << 40}); }));
    CHECK(throws([&] { t.item(); }));
    CHECK(throws([] { mf::to_vector(mf::Tensor{}); }));
    CHECK(throws([&] { mf::transpose(t, 0, 2); }));

    if (failures == 0) {
        std::printf("tensor_test: all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}
