// The tuning options and the tuning file, at the path the program declares (none until it does). One line
// per entry, appended as searches finish; when the file is
// read, a later line for the same key replaces an earlier one:
//
//   gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=0 | bm=64 bn=64 bk=32 tm=4 tn=4 | best 412.0 us, default 530.1 us
//   gemm | auto Apple M3 Pro, 12 threads | m=32 n=32 k=32 ta=0 tb=0 c=0 | device=cpu | best 3.1 us, default 41.0 us
//
// The fields: the op, the machine (the device kind and its hardware's name; "auto" and the CPU's name for
// the fastest device), the user parameters, the kernel parameters ("defaults" when the defaults won, or the
// fastest device), and the times. A file copied to another machine has no matching entries.
#include "tuning.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace mensurflow {

// ---- Options ----

static TuneOptions from_environment() {
    TuneOptions options;
    if (const char* autotune = std::getenv("MENSURFLOW_AUTOTUNE")) {
        options.autotune = std::string(autotune) == "1";
    }
    if (const char* file = std::getenv("MENSURFLOW_TUNING_FILE")) {
        options.file = file;
    }
    return options;
}

static std::mutex tuning_lock; // the options and the entries

static TuneOptions& current_options() {
    static TuneOptions options = from_environment();
    return options;
}

// ---- The file ----

static constexpr double invalid_ns = std::numeric_limits<double>::infinity(); // a device with no kernel

struct Entry {
    std::string op, machine;
    std::vector<std::pair<std::string, int64_t>> user;
    std::string values; // "bm=64 bn=64", "defaults" or "device=cpu"
    double best_ns = 0, default_ns = 0;
    KernelValues parsed; // `values` as name = value pairs (not device=), parsed once when the entry is added
};

struct TuningFile {
    std::string path; // what was loaded; another configure_tuning() file reloads
    std::vector<Entry> entries;
    std::map<std::string, size_t> exact; // op | machine | user text -> entries index
};

static TuningFile& loaded_file() {
    static TuningFile file;
    return file;
}

static std::string user_text(const std::vector<std::pair<std::string, int64_t>>& user) {
    std::string text;
    for (const auto& [name, value] : user) {
        text += (text.empty() ? "" : " ") + name + "=" + std::to_string(value);
    }
    return text;
}

static std::string user_text(const UserParams& user) {
    std::string text;
    for (const UserParam& p : user) {
        text += (text.empty() ? "" : " ") + std::string(p.name) + "=" + std::to_string(p.value);
    }
    return text;
}

static std::string key_of(const std::string& op, const std::string& machine, const std::string& user) {
    return op + " | " + machine + " | " + user;
}

static std::vector<std::string> split_fields(const std::string& line) {
    std::vector<std::string> fields;
    size_t from = 0;
    for (size_t at; (at = line.find(" | ", from)) != std::string::npos; from = at + 3) {
        fields.push_back(line.substr(from, at - from));
    }
    fields.push_back(line.substr(from));
    return fields;
}

static KernelValues parse_values(const std::string& text) {
    KernelValues values;
    std::istringstream in(text);
    for (std::string pair; in >> pair;) {
        const size_t eq = pair.find('=');
        if (eq != std::string::npos && pair.compare(0, eq, "device") != 0) {
            values.push_back({pair.substr(0, eq), std::atoi(pair.c_str() + eq + 1)});
        }
    }
    return values;
}

static void add_entry(TuningFile& file, Entry entry) {
    entry.parsed = parse_values(entry.values);
    const std::string key = key_of(entry.op, entry.machine, user_text(entry.user));
    const auto found = file.exact.find(key);
    if (found != file.exact.end()) {
        file.entries[found->second] = std::move(entry);
    } else {
        file.exact[key] = file.entries.size();
        file.entries.push_back(std::move(entry));
    }
}

// Loads the file once (and again if configure_tuning() names another one). Lines it cannot read are skipped.
static TuningFile& entries_locked() {
    TuningFile& file = loaded_file();
    const std::string& path = current_options().file;
    if (file.path == path) {
        return file;
    }
    file = TuningFile{path, {}, {}};
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        const std::vector<std::string> f = split_fields(line);
        if (line.empty() || line[0] == '#' || f.size() != 5) {
            continue;
        }
        Entry entry{f[0], f[1], {}, f[3], 0, 0, {}};
        std::istringstream user(f[2]);
        for (std::string pair; user >> pair;) {
            const size_t eq = pair.find('=');
            if (eq != std::string::npos) {
                entry.user.push_back({pair.substr(0, eq), std::atoll(pair.c_str() + eq + 1)});
            }
        }
        double best_us = 0, default_us = 0;
        if (f[3] == "no kernel") {
            entry.best_ns = entry.default_ns = invalid_ns;
        } else if (std::sscanf(f[4].c_str(), "best %lf us, default %lf us", &best_us, &default_us) == 2) {
            entry.best_ns = best_us * 1e3;
            entry.default_ns = default_us * 1e3;
        } else {
            continue;
        }
        add_entry(file, std::move(entry));
    }
    return file;
}

static void store_locked(Entry entry) {
    TuningFile& file = entries_locked();
    const std::string& path = current_options().file;
    const bool fresh = !std::ifstream(path).good();
    std::ofstream out(path, std::ios::app);
    if (fresh) {
        out << "# mensurflow tuning file: op | machine | user parameters | kernel parameters | times\n";
    }
    char times[96];
    std::snprintf(times, sizeof(times), "best %.1f us, default %.1f us", entry.best_ns / 1e3, entry.default_ns / 1e3);
    if (entry.values == "no kernel") {
        std::snprintf(times, sizeof(times), "-");
    }
    out << entry.op << " | " << entry.machine << " | " << user_text(entry.user) << " | " << entry.values << " | "
        << times << "\n";
    add_entry(file, std::move(entry));
}

// The entry for this key, else the closest one: the same op, machine and non-size parameters, every size
// within 2x, the smallest sum of |log2(size ratio)|.
static const Entry* find_locked(const std::string& op, const std::string& machine, const UserParams& user,
                                bool leading = false) {
    TuningFile& file = entries_locked();
    const auto found = file.exact.find(key_of(op, machine, user_text(user)));
    if (found != file.exact.end()) {
        return &file.entries[found->second];
    }
    const Entry* closest = nullptr;
    double closest_distance = std::numeric_limits<double>::infinity();
    for (const Entry& e : file.entries) {
        if (e.op != op || e.machine != machine || (leading ? e.user.size() < user.size() : e.user.size() != user.size())) {
            continue;
        }
        double distance = 0;
        for (size_t i = 0; i < user.size() && std::isfinite(distance); ++i) {
            if (e.user[i].first != user[i].name) {
                distance = std::numeric_limits<double>::infinity();
            } else if (!user[i].size) {
                distance = e.user[i].second == user[i].value ? distance : std::numeric_limits<double>::infinity();
            } else {
                const double ratio = std::log2(double(std::max<int64_t>(e.user[i].second, 1)) /
                                               double(std::max<int64_t>(user[i].value, 1)));
                distance = std::fabs(ratio) <= 1 ? distance + std::fabs(ratio) : std::numeric_limits<double>::infinity();
            }
        }
        if (distance < closest_distance) {
            closest_distance = distance;
            closest = &e;
        }
    }
    return closest;
}

static bool has_exact_locked(const std::string& op, const std::string& machine, const UserParams& user) {
    const Entry* e = find_locked(op, machine, user);
    if (!e) {
        return false;
    }
    for (size_t i = 0; i < user.size(); ++i) {
        if (e->user[i].second != user[i].value) {
            return false;
        }
    }
    return true;
}

// "vulkan Apple M3 Pro": the kind and the hardware, so another machine, or another GPU, never matches.
// Every lookup needs it, so it is made once per device. Called with tuning_lock held.
static const std::string& machine_of(Device device) {
    static std::map<std::pair<int, int>, std::string> made;
    std::string& machine = made[{int(device.kind), device.index}];
    if (machine.empty()) {
        std::string kind = name(device);
        machine = kind.substr(0, kind.find(':')) + " " + description(device);
    }
    return machine;
}

static const std::string& auto_machine() {
    static const std::string machine = "auto " + description(cpu());
    return machine;
}


static Entry make_entry(const Tunable& call, std::string machine, std::string values, double best_ns, double default_ns) {
    Entry entry{call.op, std::move(machine), {}, std::move(values), best_ns, default_ns, {}};
    for (const UserParam& p : call.user) {
        entry.user.push_back({p.name, p.value});
    }
    return entry;
}

// ---- What a call runs with ----

static thread_local bool searching = false; // the tuner's own calls run exactly the values they are given

static std::string user_label(const UserParams& user) {
    std::string text;
    for (const UserParam& p : user) {
        text += (text.empty() ? "" : " ") + std::string(p.name) + "=" + std::to_string(p.value);
    }
    return text;
}

// Searches every device in `devices` that has no exact entry yet and records the fastest one if asked.
static void search(const Tunable& call, const std::vector<Device>& devices, Device call_device, bool record_fastest) {
    TuneOptions options;
    {
        std::lock_guard<std::mutex> guard(tuning_lock);
        options = current_options();
    }
    searching = true;
    struct Done {
        ~Done() { searching = false; }
    } done;

    Device fastest = call_device;
    double fastest_ns = std::numeric_limits<double>::infinity(), call_device_ns = fastest_ns;
    for (Device d : devices) {
        double ns = std::numeric_limits<double>::infinity();
        std::unique_lock<std::mutex> guard(tuning_lock);
        const bool known = has_exact_locked(call.op, machine_of(d), call.user);
        if (known) {
            ns = find_locked(call.op, machine_of(d), call.user)->best_ns;
            guard.unlock();
        } else {
            guard.unlock(); // the search calls the op, which must not wait for this lock
            const std::string label = std::string(call.op) + " on " + name(d) + " (" + user_label(call.user) + ")";
            TuneResult result;
            try {
                result = optimize(call.axes(d), call.runner_on(d), options, label);
            } catch (const std::runtime_error&) {
                // The op has no kernel on this device: recorded, so the next run does not try again.
                guard.lock();
                store_locked(make_entry(call, machine_of(d), "no kernel", invalid_ns, invalid_ns));
                continue;
            }
            if (result.measured == 0) {
                continue; // nothing ran on this device: every point, defaults included, was rejected
            }
            ns = result.best_ns;
            guard.lock();
            store_locked(make_entry(call, machine_of(d), values_text(result.best), result.best_ns, result.default_ns));
        }
        if (ns < fastest_ns) {
            fastest_ns = ns;
            fastest = d;
        }
        if (d == call_device) {
            call_device_ns = ns;
        }
    }
    if (record_fastest && std::isfinite(fastest_ns)) {
        std::lock_guard<std::mutex> guard(tuning_lock);
        store_locked(make_entry(call, auto_machine(), "device=" + name(fastest), fastest_ns, call_device_ns));
    }
}

KernelValues tuned_values(const Tunable& call, Device device, bool tune, bool all_devices) {
    if (searching) {
        return {};
    }
    if (tune && tuning_options().file.empty()) {
        throw std::invalid_argument(std::string("mensurflow: ") + call.op +
                                    ": autotune writes its results to the tuning file, and none is declared; "
                                    "declare where it is with mf::configure_tuning({.file = \"tuning.txt\"}), "
                                    "--tuning-file PATH or MENSURFLOW_TUNING_FILE");
    }
    if (tune) {
        const std::vector<Device> devices = all_devices ? list_devices() : std::vector<Device>{device};
        bool missing = false;
        {
            std::lock_guard<std::mutex> guard(tuning_lock);
            for (Device d : devices) {
                missing |= !has_exact_locked(call.op, machine_of(d), call.user);
            }
            missing |= all_devices && !has_exact_locked(call.op, auto_machine(), call.user);
        }
        if (missing) {
            search(call, devices, device, all_devices);
        }
    }
    std::lock_guard<std::mutex> guard(tuning_lock);
    const Entry* e = find_locked(call.op, machine_of(device), call.user);
    return e ? e->parsed : KernelValues{};
}

Device tuned_device(const std::string& op, const UserParams& user, bool leading) {
    std::lock_guard<std::mutex> guard(tuning_lock);
    const Entry* e = find_locked(op, auto_machine(), user, leading);
    if (e && e->values.rfind("device=", 0) == 0) {
        const Device d = parse_device(e->values.substr(7));
        if (is_available(d)) {
            return d;
        }
    }
    return best_device();
}

void configure_tuning(const TuneOptions& options) {
    std::lock_guard<std::mutex> guard(tuning_lock);
    current_options() = options;
}

TuningSwitches tuning_switches() {
    std::lock_guard<std::mutex> guard(tuning_lock);
    const TuneOptions& options = current_options();
    return {!options.file.empty(), options.autotune};
}

TuneOptions tuning_options() {
    std::lock_guard<std::mutex> guard(tuning_lock);
    return current_options();
}

} // namespace mensurflow
