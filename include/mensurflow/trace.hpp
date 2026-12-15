// Optional tracing. With MENSURFLOW_ENABLE_TRACING defined (CMake: -DMENSURFLOW_ENABLE_TRACING=ON),
// MENSURFLOW_TRACE(...) opens a span that lasts until the end of the enclosing scope and hands one
// Event to `hook` when it closes. Without it the macro expands to nothing and its arguments are never
// evaluated, so a normal build pays nothing.
//
// The library only produces events; it never stores or prints them. Whoever wants them sets `hook`
// (the observability tool does, see observability/). With no hook set, a span costs one atomic load.
// GPU kernels may still be running when their span closes: the duration is the time spent in the call.
//
// Inside a traced scope, two more macros annotate the span MENSURFLOW_TRACE opened there:
//
//     MENSURFLOW_TRACE("vk::upload", device);
//     MENSURFLOW_TRACE_BYTES(bytes);                          // data moved by this step
//     MENSURFLOW_TRACE_DETAIL("staging copy into batch " + std::to_string(batch));
//
// Their arguments are evaluated only when a hook is listening, so building a detail string costs
// nothing in an untraced run; without MENSURFLOW_ENABLE_TRACING they expand to nothing at all.
// DETAIL may be used several times; the parts are joined with " · ".
//
// Spans measured elsewhere (a GPU's own timestamps, read back after the work finished) are handed
// over with trace::emit(); their Event names a `lane`, so a viewer draws them on their own row
// instead of nesting them under the host's spans.
#pragma once

#ifdef MENSURFLOW_ENABLE_TRACING

#include "mensurflow/device.hpp"
#include "mensurflow/dtype.hpp"
#include "mensurflow/shape.hpp"
#include "mensurflow/tensor.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace mensurflow::trace {

// The pointers and strings of an Event are valid only during the hook call: copy what you keep.
struct Event {
    const char* name;           // op name, e.g. "matmul"
    Device device;              // where it ran
    DType dtype;                // dtype the kernel was chosen for
    std::vector<Shape> inputs;  // input shapes
    std::vector<Shape> outputs; // output shapes
    std::int64_t start_ns;      // steady_clock
    std::int64_t end_ns;
    std::string detail;      // what happened, in words (MENSURFLOW_TRACE_DETAIL); may be empty
    std::int64_t bytes = -1; // data this step moved or allocated (MENSURFLOW_TRACE_BYTES); -1: none
    const char* lane = nullptr; // null: the calling thread; else a named row, e.g. "GPU vulkan:0"
};

using Hook = void (*)(const Event& event);

inline std::atomic<Hook> hook{nullptr};

// Whether anyone is collecting: backends check it before doing extra work for tracing.
inline bool listening() { return hook.load(std::memory_order_relaxed) != nullptr; }

// Hands over an event with its own start and end (steady_clock ns), e.g. from GPU timestamps.
inline void emit(const Event& event) {
    if (Hook h = hook.load(std::memory_order_relaxed)) {
        h(event);
    }
}

class Span {
  public:
    Span(const char* name, Device device, const std::vector<Tensor>& inputs,
         const std::vector<Tensor>& outputs)
        : active_(hook.load(std::memory_order_relaxed) != nullptr) {
        if (!active_) {
            return;
        }
        event_.name = name;
        event_.device = device;
        const std::vector<Tensor>& first = inputs.empty() ? outputs : inputs;
        event_.dtype = first.empty() ? DType::F32 : first[0].dtype();
        for (const Tensor& t : inputs) {
            event_.inputs.push_back(t.shape());
        }
        for (const Tensor& t : outputs) {
            event_.outputs.push_back(t.shape());
        }
        event_.start_ns = now();
    }

    // A step on one tensor: allocation, a copy between devices.
    Span(const char* name, Device device, const Shape& shape, DType dtype)
        : active_(hook.load(std::memory_order_relaxed) != nullptr) {
        if (!active_) {
            return;
        }
        event_.name = name;
        event_.device = device;
        event_.dtype = dtype;
        event_.outputs.push_back(shape);
        event_.start_ns = now();
    }

    // A backend step with no tensor at hand (a submit, a wait, a pipeline compile).
    Span(const char* name, Device device)
        : active_(hook.load(std::memory_order_relaxed) != nullptr) {
        if (!active_) {
            return;
        }
        event_.name = name;
        event_.device = device;
        event_.dtype = DType::F32;
        event_.start_ns = now();
    }

    Span(const Span&) = delete;
    Span& operator=(const Span&) = delete;

    ~Span() {
        if (!active_) {
            return;
        }
        event_.end_ns = now();
        if (Hook h = hook.load(std::memory_order_relaxed)) {
            h(event_);
        }
    }

    bool active() const { return active_; }

    void detail(const std::string& text) {
        if (text.empty()) {
            return;
        }
        event_.detail += event_.detail.empty() ? text : " · " + text;
    }

    void bytes(std::int64_t n) { event_.bytes = event_.bytes < 0 ? n : event_.bytes + n; }

  private:
    static std::int64_t now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    bool active_;
    Event event_{};
};

} // namespace mensurflow::trace

#define MENSURFLOW_TRACE(...) ::mensurflow::trace::Span mensurflow_trace_span_(__VA_ARGS__)
#define MENSURFLOW_TRACE_DETAIL(...)                                                               \
    do {                                                                                           \
        if (mensurflow_trace_span_.active()) {                                                     \
            mensurflow_trace_span_.detail(__VA_ARGS__);                                            \
        }                                                                                          \
    } while (0)
#define MENSURFLOW_TRACE_BYTES(...)                                                                \
    do {                                                                                           \
        if (mensurflow_trace_span_.active()) {                                                     \
            mensurflow_trace_span_.bytes(static_cast<std::int64_t>(__VA_ARGS__));                  \
        }                                                                                          \
    } while (0)

#else

#define MENSURFLOW_TRACE(...) ((void)0)
#define MENSURFLOW_TRACE_DETAIL(...) ((void)0)
#define MENSURFLOW_TRACE_BYTES(...) ((void)0)

#endif
