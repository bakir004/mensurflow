// Public part of the tuning package (docs/FINAL_PLAN.md, layer 3). The internal part is src/tuning/.
//
// The tuning file is the program's: the library has none until the program declares where it is, with
// configure_tuning({.file = "..."}), --tuning-file PATH or MENSURFLOW_TUNING_FILE. Without one, every call
// runs with the kernels' defaults, and asking to tune is an error.
//
// Every op call whose kernel parameters are all unset reads the tuning file: the entry for this op, this
// device and these user parameters (shapes, transposes), or the closest one with every size within 2x,
// gives the kernel parameters; without one the kernel's defaults are used. Reading is cheap: the file is
// loaded once per program.
//
// Tuning (searching for the best kernel parameters and writing them to the file) happens only when asked:
// for one call with .autotune = true, or for every call with configure_tuning({.autotune = true}) or the
// --autotune flag. It runs the first time a call meets user parameters the file has no entry for, and
// blocks that call until the search ends; the next run of the program reads the entry and pays nothing.
//   - Call on a chosen device: only that device's kernel parameters are searched.
//   - Call on auto: every device is searched (the tuner moves copies of the inputs there itself), and the
//     file also records which device was fastest, kernel time only, transfers not counted. The call still
//     runs where its inputs are; <op>_device() (in the op's header) reads that answer, so the program can
//     move its data there.
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/tensor.hpp>

#include <string>
#include <vector>

namespace mensurflow {

// How a search walks the space. Each one measures a point at most once, and every method but systematic
// stops after max_points (200 if 0); a space no larger than that is searched systematically by all of them.
enum class TuneMethod {
    systematic, // every point, in order: finds the best for sure, and is the slowest
    random,     // points in a random order, until the budget runs out
    genetic,    // a population of points: the fastest are crossed and mutated into the next generation
    annealing,  // one point walks to neighbouring values; it takes a slower step too, less often as it cools
};

struct TuneOptions {
    bool autotune = false; // tune every call that has no entry yet and no fixed kernel parameters
    TuneMethod method = TuneMethod::systematic;
    // Timing one point: one warm-up run, then exactly this many; the point's time is their median.
    int runs_per_point = 5;
    // Limits of one search (one op, one device, one set of user parameters); 0 means no limit.
    int max_points = 0; // valid points measured
    double max_seconds = 0;
    int population = 16;      // genetic: points per generation
    double temperature = 0.3; // annealing: at the start, a step 30% slower is taken with probability 1/e
    std::string file; // where the tuning file is (relative paths: to the working directory); empty: none
    bool progress = true;                       // print the search's progress to stderr
};

// Set when the program starts. init() reads --autotune, --tune-method systematic|random|genetic|annealing,
// --tune-runs N, --tune-points N, --tune-seconds S and --tuning-file PATH; the environment variables MENSURFLOW_AUTOTUNE=1 and
// MENSURFLOW_TUNING_FILE set the same before that.
void configure_tuning(const TuneOptions& options);
TuneOptions tuning_options();

// For an op whose "how" is a Kernel (kernel.hpp), the device the tuning file says is fastest for inputs of
// these shapes, in the op's argument order: the answer of a tuned call on auto, like dot_device() for dot.
// The program uses it to choose where to move its data first:
//     const Device d = mf::best_device_for("softmax", {x.shape});
//     x = mf::to(x, d);
// best_device() if the file has no entry for the op near these shapes.
Device best_device_for(const std::string& op, const std::vector<Shape>& inputs);

} // namespace mensurflow
