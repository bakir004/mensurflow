// Device names, parsing, availability, the default device and init(), through the public header only.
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
    // Names and parsing are inverses
    CHECK(mf::name(mf::cpu()) == "cpu");
    CHECK(mf::name(mf::cuda(1)) == "cuda:1");
    CHECK(mf::name(mf::Device{}) == "none");
    for (mf::Device d : {mf::cpu(), mf::cuda(0), mf::cuda(3), mf::metal(0), mf::vulkan(2)}) {
        CHECK(mf::parse_device(mf::name(d)) == d);
    }
    CHECK(mf::parse_device("metal") == mf::metal(0));
    CHECK(throws([] { mf::parse_device("tpu"); }));
    CHECK(throws([] { mf::parse_device("cuda:"); }));
    CHECK(throws([] { mf::parse_device("cuda:-1"); }));
    CHECK(throws([] { mf::parse_device("cuda:1x"); }));
    CHECK(throws([] { mf::parse_device("cpu:1"); }));

    // The CPU is always available and comes last; nothing unset is ever available
    const std::vector<mf::Device> devices = mf::list_devices();
    CHECK(!devices.empty() && devices.back() == mf::cpu());
    CHECK(mf::best_device() == devices.front());
    CHECK(mf::is_available(mf::cpu()));
    CHECK(!mf::is_available(mf::Device{}));
    CHECK(!mf::is_available(mf::cuda(1000)));

    // The default is the best device until it is set
    CHECK(mf::default_device() == mf::best_device());
    mf::set_default_device(mf::cpu());
    CHECK(mf::default_device() == mf::cpu());
    CHECK(throws([] { mf::set_default_device(mf::cuda(1000)); }));
    CHECK(mf::default_device() == mf::cpu()); // a failed set changes nothing

    // init() reads --device in both spellings and leaves other arguments alone
    char program[] = "program", other[] = "--steps", value[] = "10", flag[] = "--device", cpu[] = "cpu";
    char* argv1[] = {program, other, value, flag, cpu};
    mf::init(5, argv1);
    CHECK(mf::default_device() == mf::cpu());

    char joined[] = "--device=cpu";
    char* argv2[] = {program, joined};
    mf::init(2, argv2);
    CHECK(mf::default_device() == mf::cpu());

    char* argv3[] = {program, flag};
    CHECK(throws([&] { mf::init(2, argv3); }));

    if (failures == 0) {
        std::printf("device_test: all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}
