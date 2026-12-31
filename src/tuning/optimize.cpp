// The search space and the search (docs/FINAL_PLAN.md, layer 3: "Search methods"): systematic, random,
// genetic and annealing. Every method walks the space through one Search, which measures a point once,
// remembers it, and stops at the budget; the other methods of the plan fit behind the same signature.
#include "tuning.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <cmath>
#include <unordered_map>
#include <random>
#include <stdexcept>

namespace mensurflow {

int64_t space_size(const std::vector<Axis>& axes) {
    int64_t size = 1;
    for (const Axis& axis : axes) {
        size *= int64_t(axis.values.size());
    }
    return size;
}

KernelValues space_point(const std::vector<Axis>& axes, int64_t index) {
    KernelValues point;
    for (const Axis& axis : axes) {
        const int64_t count = int64_t(axis.values.size());
        point.push_back({axis.name, axis.values[size_t(index % count)]});
        index /= count;
    }
    return point;
}

std::string values_text(const KernelValues& values) {
    if (values.empty()) {
        return "defaults";
    }
    std::string text;
    for (const auto& [name, value] : values) {
        text += (text.empty() ? "" : " ") + name + "=" + std::to_string(value);
    }
    return text;
}

using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// One warm-up run (which throws if the point is invalid), then runs_per_point · scale timed runs.
static double time_point(const Runner& run, const KernelValues& values, const TuneOptions& options, int scale) {
    run(values);
    std::vector<double> times;
    for (int i = 0; i < std::max(1, options.runs_per_point) * scale; ++i) {
        const Clock::time_point t0 = Clock::now();
        run(values);
        times.push_back(std::chrono::duration<double, std::nano>(Clock::now() - t0).count());
    }
    return median(times);
}

static constexpr double invalid_point = std::numeric_limits<double>::infinity();

// A point as one index per axis ("digits"), or as its index in the whole space ("flat", mixed radix).
using Digits = std::vector<int>;

struct Search {
    const std::vector<Axis>& axes;
    const Runner& run;
    const TuneOptions& options;
    std::string label;
    int64_t total = 0;
    int64_t budget = 0;   // valid points to measure; 0: no limit
    int64_t attempts = 0; // evaluate() calls, including points already seen: ends a search that only revisits
    int64_t max_attempts = 0;
    std::unordered_map<int64_t, double> seen; // flat -> time, or invalid_point
    TuneResult result;
    Clock::time_point start = Clock::now(), last_print = Clock::now();
    std::mt19937_64 random{20261231};
};

static Digits digits_of(const Search& s, int64_t flat) {
    Digits digits;
    for (const Axis& axis : s.axes) {
        digits.push_back(int(flat % int64_t(axis.values.size())));
        flat /= int64_t(axis.values.size());
    }
    return digits;
}

static int64_t flat_of(const Search& s, const Digits& digits) {
    int64_t flat = 0, radix = 1;
    for (size_t i = 0; i < s.axes.size(); ++i) {
        flat += digits[i] * radix;
        radix *= int64_t(s.axes[i].values.size());
    }
    return flat;
}

static bool finished(const Search& s) {
    return (s.budget > 0 && s.result.measured >= s.budget) ||
           (s.options.max_seconds > 0 && seconds_since(s.start) >= s.options.max_seconds) ||
           int64_t(s.seen.size()) >= s.total || (s.max_attempts > 0 && s.attempts >= s.max_attempts);
}

static void print_progress(const Search& s) {
    std::fprintf(stderr, "\rmensurflow: tuning %s: %lld of %lld points tried (%lld invalid), best %.1f us   ",
                 s.label.c_str(), (long long)s.seen.size(), (long long)s.total, (long long)s.result.invalid,
                 s.result.best_ns / 1e3);
}

// The point's time: measured the first time, remembered after that; invalid_point if the device rejects it.
static double evaluate(Search& s, int64_t flat) {
    ++s.attempts;
    const auto found = s.seen.find(flat);
    if (found != s.seen.end()) {
        return found->second;
    }
    if (finished(s)) {
        return invalid_point;
    }
    const KernelValues point = space_point(s.axes, flat);
    double ns = invalid_point;
    try {
        ns = time_point(s.run, point, s.options, 1);
        ++s.result.measured;
        if (ns < s.result.best_ns) {
            s.result.best_ns = ns;
            s.result.best = point;
        }
    } catch (const std::invalid_argument&) {
        ++s.result.invalid; // the device rejected these values; nothing ran
    }
    s.seen[flat] = ns;
    if (s.options.progress && seconds_since(s.last_print) >= 1) {
        print_progress(s);
        s.last_print = Clock::now();
    }
    return ns;
}

static int64_t random_flat(Search& s) { return std::uniform_int_distribution<int64_t>(0, s.total - 1)(s.random); }

static double chance(Search& s) { return std::uniform_real_distribution<double>(0, 1)(s.random); }

// A random point the device accepts, or -1 once the search is over.
static int64_t random_valid(Search& s) {
    while (!finished(s)) {
        const int64_t flat = random_flat(s);
        if (evaluate(s, flat) != invalid_point) {
            return flat;
        }
    }
    return -1;
}

// One axis moved to a neighbouring value (or, now and then, to any value).
static void mutate_axis(Search& s, Digits& digits, size_t axis) {
    const int count = int(s.axes[axis].values.size());
    if (count < 2) {
        return;
    }
    if (chance(s) < 0.15) {
        digits[axis] = std::uniform_int_distribution<int>(0, count - 1)(s.random);
        return;
    }
    const int step = chance(s) < 0.5 ? -1 : 1;
    const int moved = digits[axis] + step;
    digits[axis] = moved < 0 || moved >= count ? digits[axis] - step : moved;
}

static void search_systematic(Search& s) {
    for (int64_t flat = 0; flat < s.total && !finished(s); ++flat) {
        evaluate(s, flat);
    }
}

static void search_random(Search& s) {
    while (!finished(s)) {
        evaluate(s, random_flat(s));
    }
}

// A generation of valid points; the next keeps the best two, and fills up with children of tournament
// winners: each axis from one parent or the other, then each axis mutated with probability 1/axes.
static void search_genetic(Search& s) {
    std::vector<int64_t> population;
    while (int(population.size()) < std::max(2, s.options.population)) {
        const int64_t flat = random_valid(s);
        if (flat < 0) {
            return;
        }
        population.push_back(flat);
    }
    auto time_of = [&s](int64_t flat) { return s.seen.at(flat); };
    auto tournament = [&]() {
        int64_t winner = population[size_t(random_flat(s) % int64_t(population.size()))];
        for (int round = 0; round < 2; ++round) {
            const int64_t other = population[size_t(random_flat(s) % int64_t(population.size()))];
            winner = time_of(other) < time_of(winner) ? other : winner;
        }
        return winner;
    };
    while (!finished(s)) {
        std::sort(population.begin(), population.end(), [&](int64_t a, int64_t b) { return time_of(a) < time_of(b); });
        std::vector<int64_t> next(population.begin(), population.begin() + 2);
        int64_t stuck = 0; // children in a row that were measured before
        while (next.size() < population.size() && !finished(s)) {
            if (stuck > 64) { // the population has converged: bring in a random point
                const int64_t flat = random_valid(s);
                if (flat < 0) {
                    return;
                }
                next.push_back(flat);
                stuck = 0;
                continue;
            }
            const Digits a = digits_of(s, tournament()), b = digits_of(s, tournament());
            Digits child(a.size());
            for (size_t i = 0; i < a.size(); ++i) {
                child[i] = chance(s) < 0.5 ? a[i] : b[i];
                if (chance(s) < 1.0 / double(a.size())) {
                    mutate_axis(s, child, i);
                }
            }
            const int64_t flat = flat_of(s, child);
            const bool known = s.seen.count(flat) != 0;
            stuck = known ? stuck + 1 : 0;
            if (evaluate(s, flat) != invalid_point) {
                next.push_back(flat);
            }
        }
        if (next.size() == population.size()) {
            population = next;
        }
    }
}

// One point walks the space: a step to a neighbour is taken if it is faster, and if it is slower by a
// fraction d with probability exp(-d / T). T starts at options.temperature and cools to a hundredth of it
// as the budget is used, so the walk explores first and then settles into the best basin it found.
static void search_annealing(Search& s) {
    int64_t current = random_valid(s);
    if (current < 0) {
        return;
    }
    int64_t stuck = 0; // steps in a row that found nothing new
    while (!finished(s)) {
        if (stuck > 64) { // every neighbour has been measured: start again somewhere else
            current = random_valid(s);
            if (current < 0) {
                return;
            }
            stuck = 0;
        }
        Digits digits = digits_of(s, current);
        mutate_axis(s, digits, size_t(random_flat(s) % int64_t(s.axes.size())));
        const int64_t flat = flat_of(s, digits);
        const int64_t measured = s.result.measured + s.result.invalid;
        const double ns = evaluate(s, flat);
        stuck = s.result.measured + s.result.invalid == measured ? stuck + 1 : 0;
        if (ns == invalid_point || flat == current) {
            continue;
        }
        const double used = double(s.result.measured) / double(s.budget);
        const double temperature = std::max(1e-9, s.options.temperature) * std::pow(0.01, std::min(1.0, used));
        const double slower = (ns - s.seen.at(current)) / s.seen.at(current);
        if (slower <= 0 || chance(s) < std::exp(-slower / temperature)) {
            current = flat;
        }
    }
}

TuneResult optimize(const std::vector<Axis>& axes, const Runner& run, const TuneOptions& options,
                    const std::string& label) {
    Search s{.axes = axes, .run = run, .options = options, .label = label};
    s.total = space_size(axes);
    s.result.best_ns = invalid_point;
    TuneMethod method = options.method;
    if (method == TuneMethod::systematic) {
        s.budget = options.max_points;
    } else {
        s.budget = options.max_points > 0 ? options.max_points : 200;
        s.max_attempts = 20 * s.budget + 10000;
        if (s.total <= s.budget) {
            method = TuneMethod::systematic; // the budget covers every point: no reason to sample
        }
    }
    switch (method) {
    case TuneMethod::systematic:
        search_systematic(s);
        break;
    case TuneMethod::random:
        search_random(s);
        break;
    case TuneMethod::genetic:
        search_genetic(s);
        break;
    case TuneMethod::annealing:
        search_annealing(s);
        break;
    }

    // One lucky measurement must not win: time the winner and the defaults again, twice each, alternating,
    // with three times the runs, and keep the faster of each.
    TuneResult result = s.result;
    double best_ns = invalid_point, default_ns = invalid_point;
    for (int round = 0; round < 2 && result.measured > 0; ++round) {
        try {
            default_ns = std::min(default_ns, time_point(run, {}, options, 3));
        } catch (const std::invalid_argument&) {
        }
        best_ns = std::min(best_ns, time_point(run, result.best, options, 3));
    }
    result.default_ns = default_ns;
    result.best_ns = best_ns;
    if (result.best.empty() || default_ns <= best_ns) { // the defaults won (or were the only point): one time
        result.best = {};
        result.best_ns = result.default_ns = std::min(default_ns, best_ns);
    }
    if (options.progress) {
        s.result.best_ns = result.best_ns;
        print_progress(s);
        std::fprintf(stderr, "\n");
    }
    return result;
}

} // namespace mensurflow
