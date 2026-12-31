// The scheduler. See schedule.hpp.
#include "runtime/schedule.hpp"

#include <algorithm>
#include <unordered_map>

namespace mensurflow {

std::vector<int> schedule_levels(const std::vector<BufferAccess>& commands) {
    struct Status {
        int written = -1; // level of the last command that wrote the buffer
        int read = -1;    // the highest level of a command that read it since
    };
    std::unordered_map<const void*, Status> status;
    std::vector<int> levels(commands.size());
    for (size_t i = 0; i < commands.size(); ++i) {
        const BufferAccess& c = commands[i];
        int level = 0;
        for (const void* b : c.reads) { // RAW
            level = std::max(level, status[b].written + 1);
        }
        for (const void* b : c.writes) { // WAW and WAR
            const Status& s = status[b];
            level = std::max({level, s.written + 1, s.read + 1});
        }
        levels[i] = level;
        for (const void* b : c.reads) {
            status[b].read = std::max(status[b].read, level);
        }
        for (const void* b : c.writes) {
            status[b].written = level;
            status[b].read = -1; // later writers wait for this write, which came after those reads
        }
    }
    return levels;
}

} // namespace mensurflow
