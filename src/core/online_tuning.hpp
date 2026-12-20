// Online auto-tuning internals (the public side is mensurflow/autotune.hpp).
//
// Three pieces, each replaceable on its own:
//
//   size_class / class_key   which calls share a result: the kernel's key values rounded up to the
//                            ladder 1, 2, 3, 4, 6, 8, 12, ... (2^k and 1.5 * 2^k).
//   StepSearch               the search, as a resumable state machine: next() gives the point to
//                            run, report() takes its time. make_step_search picks the strategy;
//                            the first one, GridStepSearch, measures every allowed point of the
//                            kernel's grid (its fixed SearchRegions), the default first.
//   OnlineTuner              the per-process table (key -> search or finished result), the file,
//                            and the two calls dispatch() makes around a tunable kernel:
//                            before() picks the settings and says whether to time the call,
//                            after() hands the time to the search.
#pragma once

#include "core/dispatcher.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mensurflow::detail {

// The smallest value of 1, 2, 3, 4, 6, 8, 12, 16, 24, ... that is >= value (value <= 0 gives 0).
std::int64_t size_class(std::int64_t value);

// "m=256,n=256,k=192" from names and values, each value rounded to its size class.
std::string class_key(const std::vector<std::string>& names, const std::vector<std::int64_t>& values);

class StepSearch {
  public:
    virtual ~StepSearch() = default;
    // The next point to run, or nothing when the search has finished.
    virtual std::optional<TuningConfig> next() = 0;
    // The time of a point next() gave (median of its samples), in milliseconds.
    virtual void report(const TuningConfig& point, double ms) = 0;
    virtual bool done() const = 0;
    virtual TuningConfig best() const = 0;
    virtual double best_ms() const = 0;    // +inf before anything was reported
    virtual double default_ms() const = 0; // the kernel's own settings; +inf if not measured
    virtual std::size_t planned() const = 0;
    virtual std::size_t measured() const = 0;
};

// Every point, in the order given; points[0] is the default.
class GridStepSearch final : public StepSearch {
  public:
    explicit GridStepSearch(std::vector<TuningConfig> points);
    std::optional<TuningConfig> next() override;
    void report(const TuningConfig& point, double ms) override;
    bool done() const override { return next_ >= points_.size(); }
    TuningConfig best() const override { return best_; }
    double best_ms() const override { return best_ms_; }
    double default_ms() const override { return default_ms_; }
    std::size_t planned() const override { return points_.size(); }
    std::size_t measured() const override { return next_; }

  private:
    std::vector<TuningConfig> points_;
    std::size_t next_ = 0;
    TuningConfig best_;
    double best_ms_;
    double default_ms_;
};

// The search for one call: the kernel's default first, then every point of its grid that
// `allowed` accepts for these arguments. The strategy is chosen here.
std::unique_ptr<StepSearch> make_step_search(const TunableKernel& tunable, const OpArgs& args);

// What dispatch() does with one tunable call.
struct OnlineTicket {
    bool time = false;    // synchronize and time the call, then call after()
    std::string key;      // the table entry it belongs to
    TuningConfig point;   // the settings it runs with
};

class OnlineTuner {
  public:
    static OnlineTuner& instance();

    // Sets args.tuning for the kernel `tunable` about to run on `device`: the stored result, the
    // next candidate of the search (Tune mode), or nothing (the kernel's own settings).
    OnlineTicket before(const TunableKernel& tunable, OpArgs& args, Device device);
    void after(const OnlineTicket& ticket, double ms);

    void save();
    // Candidates measured and planned over the searches still running.
    std::pair<std::uint64_t, std::uint64_t> progress();
    void reset(); // forgets everything (tests); the file is read again on next use

  private:
    struct Entry {
        std::unique_ptr<StepSearch> search; // null once finished or loaded
        TuningConfig best;
        double best_ms = 0, default_ms = 0;
        bool have_result = false;
        // The candidate being sampled: its untimed calls left and its samples so far.
        std::optional<TuningConfig> current;
        int warmup_left = 0;
        std::vector<double> samples;
        std::vector<std::string> params; // names, for the file
        std::string kernel, device;
        int version = 1;
    };

    void load_locked();
    // The entry for `key`, created with a new search if there is none.
    Entry& entry_locked(const std::string& key, const TunableKernel& tunable, const OpArgs& args,
                        Device device);

    std::mutex mutex_;
    bool loaded_ = false;
    std::map<std::string, Entry> entries_;
    // Lines of the file for other machines, written back unchanged.
    std::vector<std::string> foreign_;
};

// Fast check for dispatch(): false in Off mode.
bool online_tuning_enabled();

} // namespace mensurflow::detail
