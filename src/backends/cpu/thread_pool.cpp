#include "backends/cpu/thread_pool.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define MENSURFLOW_CPU_RELAX() _mm_pause()
#else
#define MENSURFLOW_CPU_RELAX() std::this_thread::yield()
#endif

namespace mensurflow::cpu {

namespace {

// The job word: a job counter in the high bits, the worker left out of the team in the next 16 and
// the team size in the low 16, so a worker reads all three
// with one load and never pairs a new counter with an old team.
constexpr std::uint64_t team_bits = 16;
constexpr std::uint64_t team_mask = (std::uint64_t{1} << team_bits) - 1;

// Whether worker w takes part in the job `word`: inside the team size and not the one left out.
inline bool is_member(int w, std::uint64_t word) {
    return w < static_cast<int>(word & team_mask) &&
           w != static_cast<int>((word >> team_bits) & team_mask);
}

// How often an idle worker that spins for the next job gives its hardware thread away with
// std::this_thread::yield. When a team uses every hardware thread (24 on a 12-core CPU with SMT),
// a worker woken from sleep may find all the processors it may run on taken by the pool's own idle
// spinners, and the OS lets it wait until one of them stops: up to the whole spin budget (then 2 ms),
// while the rest of the team waits for it. Measured on conv2d at batch 1 with the folded strategy
// on 24 threads (teams of 24, 12 and 21 threads in turn, so each 24-thread job wakes 21 workers):
// a start later than 300 us in 23-69 of 162 such jobs without yielding, 1-2 of 162 with it; the
// forward pass after 1 ms of idle took 2.6-2.7 ms per call in 5 of 6 processes without, 0.62-0.74
// ms in all 6 with it.
// yield returns at once when nothing else waits for the processor, so a spinner reacts to the
// next job as fast as before. The caller does not yield while it waits for the team: it could hand
// its processor to another program's thread and lose the rest of its time slice (the conv1
// backward pass back to back was 5% slower when it did).
constexpr auto yield_every = std::chrono::microseconds(20);

// What a sleeping worker waits on. One per worker, so waking the team wakes exactly its members and
// they do not queue up behind one mutex.
struct alignas(64) Sleeper {
    std::atomic<bool> asleep{false};
    std::mutex mutex;
    std::condition_variable wake;
};

struct Pool {
    std::atomic<std::uint64_t> job{0};
    PoolBody body{nullptr, nullptr};          // valid while the participating workers run
    std::atomic<int> remaining{0};            // participating workers that have not finished
    std::atomic<bool> busy{false};            // a team is running
    std::atomic<int> started{0};              // worker threads started
    std::atomic<std::int64_t> spin_us{50000}; // see set_pool_spin_us
    // sleepers[w - 1] belongs to worker w. Only the thread that holds `busy` reads or grows the
    // vector; a worker keeps a pointer to its own entry.
    std::vector<std::unique_ptr<Sleeper>> sleepers;

    // Barrier: threads that have arrived in the current phase, and the phase number.
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<std::uint32_t> phase{0};
    int team = 1;
};

// Never destroyed: the workers are detached and still blocked in it when the process exits.
Pool& pool() {
    static Pool* instance = new Pool();
    return *instance;
}

thread_local int t_tid = -1;

// `seen` is the job word before the worker was started: a worker that starts running only after the
// next job was published must still run that job, so it must not read its starting point itself.
void worker_loop(int w, std::uint64_t seen, Sleeper* self) {
    Pool& p = pool();
    bool member = true; // of the job `seen` (a new worker is about to get its first job)

    for (;;) {
        std::uint64_t now = p.job.load(std::memory_order_acquire);
        if (now == seen) {
            // A member of the last team spins for spin_us (the next call usually wants it again),
            // checking the clock every 256 pauses, then sleeps. While it spins it gives its
            // hardware thread away every yield_every (see there). A worker the last team did not
            // need sleeps at once: spinning, it would only take the other hardware thread of a core
            // from a thread that is working.
            const auto start = std::chrono::steady_clock::now();
            const auto budget = std::chrono::microseconds(p.spin_us.load(std::memory_order_relaxed));
            auto last_yield = start;
            for (int i = member ? 1 : 256; (now = p.job.load(std::memory_order_acquire)) == seen; ++i) {
                if ((i & 255) != 0) {
                    MENSURFLOW_CPU_RELAX();
                    continue;
                }
                const auto t = std::chrono::steady_clock::now();
                if (!member || t - start > budget) {
                    std::unique_lock<std::mutex> lock(self->mutex);
                    self->asleep.store(true, std::memory_order_seq_cst);
                    // Woken only for a job it is a member of; other jobs pass it by.
                    self->wake.wait(lock, [&] {
                        const std::uint64_t j = p.job.load(std::memory_order_seq_cst);
                        return j != seen && is_member(w, j);
                    });
                    self->asleep.store(false, std::memory_order_relaxed);
                } else if (t - last_yield > yield_every) {
                    std::this_thread::yield();
                    last_yield = t;
                } else {
                    MENSURFLOW_CPU_RELAX();
                }
            }
        }
        seen = now;
        member = is_member(w, now);
        if (member) {
            t_tid = w;
            p.body.call(p.body.object, w);
            t_tid = -1;
            p.remaining.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
}

} // namespace

void set_pool_spin_us(std::int64_t microseconds) {
    pool().spin_us.store(microseconds < 0 ? 0 : microseconds, std::memory_order_relaxed);
}

std::int64_t pool_spin_us() {
    return pool().spin_us.load(std::memory_order_relaxed);
}

int pool_worker_count() {
    return pool().started.load(std::memory_order_relaxed);
}

int pool_thread_index() {
    return t_tid;
}

bool pool_run(int team, PoolBody body, int skip) {
    Pool& p = pool();
    if (team < 1 || team > static_cast<int>(team_mask) || skip < 0 || skip >= team || t_tid >= 0 ||
        p.busy.exchange(true, std::memory_order_acquire)) {
        return false;
    }
    // Start the workers this team needs (worker w is always tid w).
    for (int w = p.started.load(std::memory_order_relaxed) + 1; w < team; ++w) {
        const std::uint64_t before = p.job.load(std::memory_order_relaxed);
        p.sleepers.push_back(std::make_unique<Sleeper>());
        Sleeper* const self = p.sleepers.back().get();
        std::thread([w, before, self] { worker_loop(w, before, self); }).detach();
        p.started.store(w, std::memory_order_relaxed);
    }
    p.body = body;
    const int members = team - (skip != 0 ? 1 : 0);
    p.team = members;
    p.arrived.store(0, std::memory_order_relaxed);
    p.remaining.store(members - 1, std::memory_order_relaxed);
    const std::uint64_t counter = (p.job.load(std::memory_order_relaxed) >> (2 * team_bits)) + 1;
    p.job.store((counter << (2 * team_bits)) | (static_cast<std::uint64_t>(skip) << team_bits) |
                    static_cast<std::uint64_t>(team),
                std::memory_order_seq_cst);
    // Wake the members that are asleep. A worker sets `asleep` before it checks the job word and we
    // publish the job word before we check `asleep` (both sequentially consistent), so one of the two
    // sees the other.
    for (int w = 1; w < team; ++w) {
        if (w == skip) {
            continue;
        }
        Sleeper& sleeper = *p.sleepers[static_cast<std::size_t>(w) - 1];
        if (sleeper.asleep.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lock(sleeper.mutex);
            sleeper.wake.notify_one();
        }
    }

    t_tid = 0;
    body.call(body.object, 0);
    t_tid = -1;
    while (p.remaining.load(std::memory_order_acquire) > 0) {
        MENSURFLOW_CPU_RELAX();
    }
    p.busy.store(false, std::memory_order_release);
    return true;
}

void pool_barrier() {
    Pool& p = pool();
    if (p.team <= 1) {
        return;
    }
    const std::uint32_t phase = p.phase.load(std::memory_order_acquire);
    if (p.arrived.fetch_add(1, std::memory_order_acq_rel) == p.team - 1) {
        p.arrived.store(0, std::memory_order_relaxed);
        p.phase.store(phase + 1, std::memory_order_release);
        return;
    }
    for (int i = 1; p.phase.load(std::memory_order_acquire) == phase; ++i) {
        MENSURFLOW_CPU_RELAX();
        if ((i & 4095) == 0) {
            std::this_thread::yield(); // a long wait: let the other hardware thread of the core run
        }
    }
}

} // namespace mensurflow::cpu
