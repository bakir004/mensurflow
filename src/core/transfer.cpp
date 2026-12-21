// Transfer mode and counters (see mensurflow/transfer.hpp).
#include "mensurflow/transfer.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace mensurflow {

namespace {

Transfers initial_mode() {
    const char* value = std::getenv("MENSURFLOW_TRANSFERS");
    if (value != nullptr && std::strcmp(value, "implicit") == 0) {
        return Transfers::Implicit;
    }
    return Transfers::Explicit;
}

std::atomic<Transfers>& mode() {
    static std::atomic<Transfers> current{initial_mode()};
    return current;
}

struct Counters {
    std::atomic<std::uint64_t> explicit_moves{0}, explicit_bytes{0};
    std::atomic<std::uint64_t> implicit_moves{0}, implicit_bytes{0};
    std::atomic<std::uint64_t> same_device{0};
};

Counters& counters() {
    static Counters all;
    return all;
}

} // namespace

Transfers transfers() { return mode().load(std::memory_order_relaxed); }

void set_transfers(Transfers value) { mode().store(value, std::memory_order_relaxed); }

const char* transfers_name(Transfers value) {
    return value == Transfers::Explicit ? "explicit" : "implicit";
}

ImplicitTransfers::ImplicitTransfers() : previous_(transfers()) {
    set_transfers(Transfers::Implicit);
}

ImplicitTransfers::~ImplicitTransfers() { set_transfers(previous_); }

TransferStats transfer_stats() {
    Counters& c = counters();
    TransferStats s;
    s.explicit_moves = c.explicit_moves.load();
    s.explicit_bytes = c.explicit_bytes.load();
    s.implicit_moves = c.implicit_moves.load();
    s.implicit_bytes = c.implicit_bytes.load();
    s.same_device = c.same_device.load();
    return s;
}

void reset_transfer_stats() {
    Counters& c = counters();
    c.explicit_moves = 0;
    c.explicit_bytes = 0;
    c.implicit_moves = 0;
    c.implicit_bytes = 0;
    c.same_device = 0;
}

namespace detail {

namespace {
thread_local bool inside_implicit_move = false;
} // namespace

bool implicit_move_active() { return inside_implicit_move; }

ImplicitMove::ImplicitMove() : previous_(inside_implicit_move) { inside_implicit_move = true; }

ImplicitMove::~ImplicitMove() { inside_implicit_move = previous_; }

void count_transfer(std::uint64_t bytes) {
    Counters& c = counters();
    if (!inside_implicit_move) {
        ++c.explicit_moves;
        c.explicit_bytes += bytes;
    } else {
        ++c.implicit_moves;
        c.implicit_bytes += bytes;
    }
}

void count_same_device() { ++counters().same_device; }

} // namespace detail

} // namespace mensurflow
