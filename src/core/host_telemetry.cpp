#include "core/host_telemetry.h"

#include <algorithm>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>

namespace ninfer {
namespace {

// Reads a whole file; empty when it cannot be read.
std::string read_file(const char* path) {
    std::ifstream file(path);
    if (!file) { return {}; }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// A cgroup limit is a byte count; "max" and a huge sentinel both mean "unlimited".
std::optional<std::uint64_t> parse_limit(const std::string& text) {
    if (text.empty() || text == "max") { return std::nullopt; }
    std::optional<std::uint64_t> value;
    try {
        const unsigned long long parsed = std::stoull(text);
        // cgroup v1 reports an unset limit as a page-count sentinel far above any real budget.
        if (parsed < (1ull << 60)) { value = parsed; }
    } catch (...) {
        return std::nullopt;
    }
    return value;
}

std::optional<std::uint64_t> parse_count(const std::string& text) {
    if (text.empty()) { return std::nullopt; }
    try {
        return std::stoull(text);
    } catch (...) {
        return std::nullopt;
    }
}

// The memory budget of the cgroup this process is in: cgroup v2 first, then v1. Both report the
// limit and the current usage of the same group, so the used share is exact.
struct CgroupMemory {
    std::optional<std::uint64_t> limit_bytes;
    std::optional<std::uint64_t> usage_bytes;
};

CgroupMemory read_cgroup_memory() {
    CgroupMemory result;
    const std::string v2_limit  = read_file("/sys/fs/cgroup/memory.max");
    const std::string v2_usage  = read_file("/sys/fs/cgroup/memory.current");
    if (!v2_limit.empty() || !v2_usage.empty()) {
        result.limit_bytes = parse_limit(v2_limit);
        result.usage_bytes = parse_count(v2_usage);
        if (result.limit_bytes) { return result; }
    }
    const std::string v1_limit = read_file("/sys/fs/cgroup/memory/memory.limit_in_bytes");
    const std::string v1_usage = read_file("/sys/fs/cgroup/memory/memory.usage_in_bytes");
    if (!v1_limit.empty() || !v1_usage.empty()) {
        result.limit_bytes = parse_limit(v1_limit);
        result.usage_bytes = parse_count(v1_usage);
    }
    return result;
}

// The machine's memory, for a process that is not in a limited cgroup: /proc/meminfo's MemTotal
// and MemAvailable.
struct SystemMemory {
    std::optional<std::uint64_t> total_bytes;
    std::optional<std::uint64_t> available_bytes;
};

SystemMemory read_system_memory() {
    SystemMemory result;
    std::ifstream file("/proc/meminfo");
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream in(line);
        std::string label;
        std::uint64_t value = 0;
        std::string unit;
        if (!(in >> label >> value >> unit)) { continue; }
        if (label == "MemTotal:") {
            result.total_bytes = value * 1024ull;
        } else if (label == "MemAvailable:") {
            result.available_bytes = value * 1024ull;
        }
    }
    return result;
}

#if defined(__linux__)
// The whole-machine CPU tick counts of /proc/stat's first "cpu" line. guest and guest_nice are
// children of user and nice and stay out; steal counts as idle, with no runnable work for us.
struct CpuTicks {
    std::uint64_t user   = 0;
    std::uint64_t nice   = 0;
    std::uint64_t system = 0;
    std::uint64_t idle   = 0;
};

bool read_cpu_ticks(CpuTicks& out) {
    std::ifstream file("/proc/stat");
    std::string line;
    if (!std::getline(file, line)) { return false; }
    std::istringstream in(line);
    std::string label;
    if (!(in >> label) || label != "cpu") { return false; }
    std::uint64_t user = 0, nice = 0, system = 0, idle = 0, iowait = 0, irq = 0, softirq = 0,
                 steal = 0;
    if (!(in >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal)) { return false; }
    out.user   = user;
    out.nice   = nice;
    out.system = system;
    out.idle   = idle + iowait + steal;
    return true;
}

// The busy share of the window since the previous call, 0..100. Empty on the first call, when
// /proc/stat is unreadable, or when the window is empty.
std::optional<double> cpu_busy_percent_since_last() {
    static std::mutex mutex;
    static bool have_previous = false;
    static CpuTicks previous{};
    CpuTicks now{};
    if (!read_cpu_ticks(now)) { return std::nullopt; }
    const std::lock_guard lock(mutex);
    if (!have_previous) {
        have_previous = true;
        previous      = now;
        return std::nullopt;
    }
    const std::uint64_t busy_delta =
        (now.user - previous.user) + (now.nice - previous.nice) + (now.system - previous.system);
    const std::uint64_t idle_delta = now.idle - previous.idle;
    const std::uint64_t total      = busy_delta + idle_delta;
    previous                      = now;
    if (total == 0) { return std::nullopt; }
    return 100.0 * static_cast<double>(busy_delta) / static_cast<double>(total);
}
#endif

} // namespace

HostReading read_host_telemetry() noexcept {
    HostReading reading;
    // A limited cgroup wins over the machine's memory: it is the budget this process may use.
    const CgroupMemory cgroup = read_cgroup_memory();
    if (cgroup.limit_bytes) {
        reading.memory_total_bytes = cgroup.limit_bytes;
        if (cgroup.usage_bytes) {
            reading.memory_used_bytes = std::min(*cgroup.usage_bytes, *cgroup.limit_bytes);
        }
    } else {
        const SystemMemory system = read_system_memory();
        reading.memory_total_bytes = system.total_bytes;
        if (system.total_bytes && system.available_bytes) {
            reading.memory_used_bytes = *system.total_bytes - *system.available_bytes;
        }
    }
#if defined(__linux__)
    reading.cpu_utilization_percent = cpu_busy_percent_since_last();
#endif
    return reading;
}

} // namespace ninfer
