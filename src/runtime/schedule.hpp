// The scheduler (docs/FINAL_PLAN.md, 2.3): which recorded GPU commands may run at the same time, from the
// buffers each one reads and writes. The same for every backend; a backend records the result its own way
// (Vulkan: one barrier between levels instead of one between every pair of commands).
//
// Like Tomasulo's register status table, it keeps, per buffer, the level of its last writer and of its
// last reader so far, and puts each command at the first level after every command it depends on:
//   read after write   (RAW) it reads a buffer an earlier command writes: wait for that write;
//   write after read   (WAR) it writes a buffer an earlier command reads: wait for that read;
//   write after write  (WAW) it writes a buffer an earlier command writes: wait for that write.
// Commands at one level do not depend on each other, so they may run together; a barrier between levels
// covers every dependency. This needs as few barriers as possible: levels = the longest chain of
// dependent commands, and no fewer barriers can separate that chain.
#pragma once

#include <vector>

namespace mensurflow {

// One command's buffers, by identity (any pointer that is the same for the same buffer).
struct BufferAccess {
    std::vector<const void*> reads;
    std::vector<const void*> writes;
};

// The level of each command, in recording order: 0 for those that depend on no earlier command, and so on.
std::vector<int> schedule_levels(const std::vector<BufferAccess>& commands);

} // namespace mensurflow
