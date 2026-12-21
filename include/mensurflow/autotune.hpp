// Online auto-tuning: kernels tune themselves while the program runs. Nothing is wrapped.
//
//   int main(int argc, char** argv) {
//       mensurflow::init(argc, argv); // takes --mf-autotune and --mf-tuning-file=PATH out of argv
//       ... the program, written as usual ...
//   }
//
//   ./train --mf-autotune      tune: each tunable kernel call whose (kernel, device, size class) has
//                              no result yet runs with the next candidate settings of its search and
//                              is timed. Slower at first; once a search has measured every candidate
//                              the best settings are used and the cost is gone. Results are written
//                              to the tuning file at exit (and by save_autotune()).
//   ./train                    use (the default): calls apply the file's results; calls without one
//                              run with the kernel's own settings. Nothing is timed.
//   MENSURFLOW_AUTOTUNE=tune|use|off and MENSURFLOW_TUNING_FILE=PATH do the same without init().
//
// What is tuned: kernels that declare tunable settings (TunableKernel in src/core/dispatcher.hpp:
// matmul on the CPU without AVX2, Metal and Vulkan so far). Each declares its own fixed grid of
// values per setting (tile sizes and the like), independent of the program; the search walks that
// grid. Results are keyed by the call's *size class*: every size rounded up to the next value of
// 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, ... (powers of two and 1.5 times them), so a
// result found for 1000 x 1000 serves 1000 x 1000 and 900 x 1020 alike, and a training run with
// a few layer shapes needs a few searches.
//
// Measuring a candidate (this first version): the device is synchronized before and after the
// call and the host time between is taken, `samples` times per candidate after `warmup` untimed
// calls; the median counts. The synchronization is what makes tuning slow on a GPU; deferred
// timing from GPU timestamps is the planned next step (docs/plan/ONLINE_AUTOTUNING.md).
//
// The search strategy is pluggable (detail::StepSearch in src/core/online_tuning.hpp): it is asked
// for the next point and told its time, one real call at a time.
#pragma once

#include <cstdint>
#include <string>

namespace mensurflow {

enum class AutotuneMode {
    Off,  // the file is neither read nor written; kernels use their own settings
    Use,  // apply stored results (default)
    Tune, // apply stored results and search for the missing ones
};

const char* autotune_mode_name(AutotuneMode mode);   // "off", "use", "tune"
AutotuneMode parse_autotune_mode(const std::string& name); // also "1" = tune, "0" = off

struct AutotuneOptions {
    AutotuneMode mode = AutotuneMode::Use;
    std::string file = "mensurflow_online_tuning.txt";
    int warmup = 1;  // untimed calls with a new candidate (pipeline compilation, caches)
    int samples = 3; // timed calls per candidate; the median counts
};

// Reads the options from the environment (MENSURFLOW_AUTOTUNE, MENSURFLOW_TUNING_FILE), then
// from the command line, and removes the flags it used from argv so the program's own argument
// parsing never sees them:
//   --mf-autotune            same as --mf-autotune=tune
//   --mf-autotune=MODE       off | use | tune
//   --mf-tuning-file=PATH
void init(int& argc, char** argv);

void configure_autotune(const AutotuneOptions& options);
AutotuneOptions autotune_options();

struct AutotuneStats {
    std::uint64_t calls = 0;       // tunable kernel calls seen
    std::uint64_t applied = 0;     // calls that ran with a stored or finished result
    std::uint64_t candidates = 0;  // calls that ran a candidate of an unfinished search
    std::uint64_t timed = 0;       // of those, the calls that were timed (after warm-up)
    std::uint64_t searches = 0;    // searches started in this process
    std::uint64_t finished = 0;    // searches finished in this process
    std::uint64_t loaded = 0;      // results read from the file for this machine
    // Progress of the searches still running: candidates measured and planned, summed.
    std::uint64_t points_measured = 0;
    std::uint64_t points_planned = 0;
};

AutotuneStats autotune_stats();

// Writes the results to the file now (in Tune mode it also happens at exit).
void save_autotune();

} // namespace mensurflow
