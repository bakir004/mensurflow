// Online auto-tuning: options, size classes, the grid search, the per-process table and its file
// (see mensurflow/autotune.hpp and core/online_tuning.hpp).
#include "core/online_tuning.hpp"

#include "backends/cpu/threads.hpp"
#include "core/tuning.hpp"
#include "mensurflow/autotune.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace mensurflow {

namespace {

std::mutex& options_mutex() {
    static std::mutex m;
    return m;
}

AutotuneOptions& options_storage() {
    static AutotuneOptions options = [] {
        AutotuneOptions o;
        if (const char* mode = std::getenv("MENSURFLOW_AUTOTUNE")) {
            o.mode = parse_autotune_mode(mode);
        }
        if (const char* file = std::getenv("MENSURFLOW_TUNING_FILE")) {
            o.file = file;
        }
        return o;
    }();
    return options;
}

std::atomic<int>& mode_flag() { // AutotuneMode as int, for the lock-free check in dispatch()
    static std::atomic<int> flag{static_cast<int>(options_storage().mode)};
    return flag;
}

struct Counters {
    std::atomic<std::uint64_t> calls{0}, applied{0}, candidates{0}, timed{0}, searches{0},
        finished{0}, loaded{0};
};

Counters& counters() {
    static Counters c;
    return c;
}

void save_at_exit() {
    if (mode_flag().load() != static_cast<int>(AutotuneMode::Tune)) {
        return; // switched out of tuning since: nothing of this run's searches to keep
    }
    try {
        detail::OnlineTuner::instance().save();
    } catch (...) {
    }
}

} // namespace

const char* autotune_mode_name(AutotuneMode mode) {
    switch (mode) {
    case AutotuneMode::Off:
        return "off";
    case AutotuneMode::Use:
        return "use";
    case AutotuneMode::Tune:
        return "tune";
    }
    return "?";
}

AutotuneMode parse_autotune_mode(const std::string& name) {
    if (name == "off" || name == "0") {
        return AutotuneMode::Off;
    }
    if (name == "use") {
        return AutotuneMode::Use;
    }
    if (name == "tune" || name == "1" || name.empty()) {
        return AutotuneMode::Tune;
    }
    throw std::invalid_argument("autotune mode must be off, use or tune, not '" + name + "'");
}

void configure_autotune(const AutotuneOptions& options) {
    if (options.samples < 1 || options.warmup < 0) {
        throw std::invalid_argument("configure_autotune: samples >= 1 and warmup >= 0");
    }
    {
        std::lock_guard<std::mutex> lock(options_mutex());
        options_storage() = options;
    }
    mode_flag() = static_cast<int>(options.mode);
    if (options.mode == AutotuneMode::Tune) {
        static const bool registered = [] {
            // Everything the exit handler uses must exist before it is registered: statics made
            // later are destroyed before it runs. The machine name also needs the GPU backends,
            // which are alive now and may not be at exit.
            detail::OnlineTuner::instance();
            detail::machine_name();
            counters();
            mode_flag();
            return std::atexit(save_at_exit) == 0;
        }();
        (void)registered;
    }
}

AutotuneOptions autotune_options() {
    std::lock_guard<std::mutex> lock(options_mutex());
    return options_storage();
}

void init(int& argc, char** argv) {
    AutotuneOptions options = autotune_options();
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mf-autotune") {
            options.mode = AutotuneMode::Tune;
        } else if (arg.rfind("--mf-autotune=", 0) == 0) {
            options.mode = parse_autotune_mode(arg.substr(std::strlen("--mf-autotune=")));
        } else if (arg.rfind("--mf-tuning-file=", 0) == 0) {
            options.file = arg.substr(std::strlen("--mf-tuning-file="));
        } else {
            argv[kept++] = argv[i];
            continue;
        }
    }
    if (kept < argc) {
        argv[kept] = nullptr;
    }
    argc = kept;
    configure_autotune(options);
}

AutotuneStats autotune_stats() {
    const Counters& c = counters();
    AutotuneStats s{c.calls, c.applied, c.candidates, c.timed, c.searches, c.finished, c.loaded};
    std::tie(s.points_measured, s.points_planned) = detail::OnlineTuner::instance().progress();
    return s;
}

void save_autotune() { detail::OnlineTuner::instance().save(); }

} // namespace mensurflow

namespace mensurflow::detail {

bool online_tuning_enabled() {
    return mode_flag().load(std::memory_order_relaxed) != static_cast<int>(AutotuneMode::Off);
}

// ---------------------------------------------------------------------------- size classes

std::int64_t size_class(std::int64_t value) {
    if (value <= 0) {
        return 0;
    }
    for (std::int64_t power = 1;; power *= 2) {
        if (value <= power) {
            return power;
        }
        if (power >= 2 && value <= power + power / 2) {
            return power + power / 2;
        }
        if (power > (std::numeric_limits<std::int64_t>::max() >> 2)) {
            return value;
        }
    }
}

std::string class_key(const std::vector<std::string>& names,
                      const std::vector<std::int64_t>& values) {
    std::string key;
    for (std::size_t i = 0; i < values.size(); ++i) {
        key += (i ? "," : "") + (i < names.size() ? names[i] : "x" + std::to_string(i)) + "=" +
               std::to_string(size_class(values[i]));
    }
    return key;
}

// ---------------------------------------------------------------------------- grid search

GridStepSearch::GridStepSearch(std::vector<TuningConfig> points)
    : points_(std::move(points)), best_ms_(std::numeric_limits<double>::infinity()),
      default_ms_(std::numeric_limits<double>::infinity()) {
    if (!points_.empty()) {
        best_ = points_[0];
    }
}

std::optional<TuningConfig> GridStepSearch::next() {
    if (done()) {
        return std::nullopt;
    }
    return points_[next_];
}

void GridStepSearch::report(const TuningConfig& point, double ms) {
    if (done() || !(point == points_[next_])) {
        return; // not the point asked for (a stale report): ignore
    }
    if (next_ == 0) {
        default_ms_ = ms;
    }
    if (ms < best_ms_) {
        best_ms_ = ms;
        best_ = point;
    }
    ++next_;
}

namespace {

// Every point of a region: the cartesian product of its axes, the other parameters at `start`.
void expand(const SearchRegion& region, std::size_t axis, TuningConfig point,
            std::vector<TuningConfig>& out) {
    if (axis == region.axes.size()) {
        out.push_back(point);
        return;
    }
    const SearchAxis& a = region.axes[axis];
    for (std::int64_t value : a.values) {
        point.values[static_cast<std::size_t>(a.param)] = value;
        expand(region, axis + 1, point, out);
    }
}

} // namespace

std::unique_ptr<StepSearch> make_step_search(const TunableKernel& tunable, const OpArgs& args) {
    const TuningConfig defaults = tunable.defaults();
    std::vector<TuningConfig> points{defaults};
    std::set<TuningConfig> seen{defaults};
    for (const SearchRegion& region : tunable.space(args)) {
        std::vector<TuningConfig> all;
        expand(region, 0, region.start, all);
        for (const TuningConfig& p : all) {
            if (seen.insert(p).second && (tunable.allowed == nullptr || tunable.allowed(args, p))) {
                points.push_back(p);
            }
        }
    }
    return std::make_unique<GridStepSearch>(std::move(points));
}

// ---------------------------------------------------------------------------- the table

OnlineTuner& OnlineTuner::instance() {
    static OnlineTuner tuner;
    return tuner;
}

namespace {

std::string values_text(const std::vector<std::string>& params, const TuningConfig& config) {
    std::string text;
    for (int i = 0; i < config.size; ++i) {
        text += (i ? " " : "") + (static_cast<std::size_t>(i) < params.size() ? params[i] : "p") +
                "=" + std::to_string(config.values[static_cast<std::size_t>(i)]);
    }
    return text;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

} // namespace

// File format, one result per line, tab-separated (the machine name contains '|'):
//   machine  kernel  version  device  size class  p1=v1 p2=v2 ...  best ms  default ms
// Lines of other machines are kept as they are.
void OnlineTuner::load_locked() {
    if (loaded_) {
        return;
    }
    loaded_ = true;
    // Name the machine now, while every backend is up: at exit, when save() runs, the GPU backends
    // may already be gone and the name would lose its GPU part.
    machine_name();
    std::ifstream in(autotune_options().file);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::vector<std::string> f;
        std::stringstream fields(line);
        for (std::string part; std::getline(fields, part, '\t');) {
            f.push_back(part);
        }
        if (f.size() != 8) {
            continue;
        }
        if (f[0] != machine_name()) {
            foreign_.push_back(line);
            continue;
        }
        Entry entry;
        entry.kernel = f[1];
        entry.version = std::stoi(f[2]);
        entry.device = f[3];
        std::stringstream values(f[5]);
        for (std::string pair; values >> pair;) {
            const auto eq = pair.find('=');
            if (eq == std::string::npos || entry.best.size >= TuningConfig::capacity) {
                continue;
            }
            entry.params.push_back(pair.substr(0, eq));
            entry.best.values[static_cast<std::size_t>(entry.best.size++)] =
                std::stoll(pair.substr(eq + 1));
        }
        entry.best_ms = std::stod(f[6]);
        entry.default_ms = std::stod(f[7]);
        entry.have_result = true;
        entries_[f[1] + "|" + f[2] + "|" + f[3] + "|" + f[4]] = std::move(entry);
        ++counters().loaded;
    }
}

OnlineTuner::Entry& OnlineTuner::entry_locked(const std::string& key, const TunableKernel& tunable,
                                              const OpArgs& args, Device device) {
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        return it->second;
    }
    Entry& entry = entries_[key];
    entry.kernel = tunable.name;
    entry.version = tunable.version;
    entry.device = device_type_name(device.type);
    entry.params = tunable.params;
    entry.search = make_step_search(tunable, args);
    ++counters().searches;
    return entry;
}

OnlineTicket OnlineTuner::before(const TunableKernel& tunable, OpArgs& args, Device device) {
    ++counters().calls;
    std::string size = class_key(tunable.key_names, tunable.key(args));
    if (device.type == DeviceType::CPU) {
        // The best tiles depend on the thread count, which is kept exact.
        size += ",threads=" + std::to_string(cpu::max_threads());
    }
    OnlineTicket ticket;
    ticket.key = tunable.name + "|" + std::to_string(tunable.version) + "|" +
                 device_type_name(device.type) + "|" + size;

    std::lock_guard<std::mutex> lock(mutex_);
    load_locked();
    const bool tune = autotune_options().mode == AutotuneMode::Tune;
    auto found = entries_.find(ticket.key);
    if (found == entries_.end() && !tune) {
        return ticket; // nothing stored, not tuning: the kernel's own settings
    }
    Entry& entry = entry_locked(ticket.key, tunable, args, device);
    if (entry.have_result) {
        if (tunable.allowed == nullptr || tunable.allowed(args, entry.best)) {
            args.tuning = entry.best;
            ++counters().applied;
        }
        return ticket;
    }
    if (!tune || !entry.search) {
        return ticket;
    }
    // Tuning: run the candidate being sampled, or start the next one.
    if (!entry.current) {
        entry.current = entry.search->next();
        entry.warmup_left = autotune_options().warmup;
        entry.samples.clear();
    }
    if (!entry.current) {
        return ticket; // finished between calls; after() stores it
    }
    if (tunable.allowed != nullptr && !tunable.allowed(args, *entry.current)) {
        return ticket; // not valid for this size of the class: own settings, not timed
    }
    args.tuning = *entry.current;
    ticket.point = *entry.current;
    ++counters().candidates;
    if (entry.warmup_left > 0) {
        --entry.warmup_left;
        return ticket;
    }
    ticket.time = true;
    return ticket;
}

void OnlineTuner::after(const OnlineTicket& ticket, double ms) {
    ++counters().timed;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(ticket.key);
    if (it == entries_.end()) {
        return;
    }
    Entry& entry = it->second;
    if (!entry.search || !entry.current || !(*entry.current == ticket.point)) {
        return;
    }
    entry.samples.push_back(ms);
    if (static_cast<int>(entry.samples.size()) < autotune_options().samples) {
        return;
    }
    entry.search->report(*entry.current, median(entry.samples));
    entry.current.reset();
    if (entry.search->done()) {
        entry.best = entry.search->best();
        entry.best_ms = entry.search->best_ms();
        entry.default_ms = entry.search->default_ms();
        entry.have_result = true;
        entry.search.reset();
        ++counters().finished;
    }
}

void OnlineTuner::save() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (autotune_options().mode == AutotuneMode::Off) {
        return;
    }
    load_locked();
    const std::string path = autotune_options().file;
    const std::string temporary = path + ".tmp";
    {
        std::ofstream out(temporary);
        if (!out) {
            return;
        }
        out << "# mensurflow online tuning results (mensurflow/autotune.hpp), tab-separated:\n"
            << "# machine, kernel, version, device, size class, settings, best ms, default ms\n";
        for (const std::string& line : foreign_) {
            out << line << '\n';
        }
        for (const auto& [key, entry] : entries_) {
            if (!entry.have_result) {
                continue; // unfinished searches start over next time
            }
            const auto last = key.rfind('|');
            out << machine_name() << '\t' << entry.kernel << '\t' << entry.version << '\t'
                << entry.device << '\t' << key.substr(last + 1) << '\t'
                << values_text(entry.params, entry.best) << '\t' << entry.best_ms << '\t'
                << entry.default_ms << '\n';
        }
    }
    std::rename(temporary.c_str(), path.c_str()); // readers see the old file or the new one
}

std::pair<std::uint64_t, std::uint64_t> OnlineTuner::progress() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::uint64_t measured = 0, planned = 0;
    for (const auto& [key, entry] : entries_) {
        if (entry.search) {
            measured += entry.search->measured();
            planned += entry.search->planned();
        }
    }
    return {measured, planned};
}

void OnlineTuner::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    foreign_.clear();
    loaded_ = false;
}

} // namespace mensurflow::detail
