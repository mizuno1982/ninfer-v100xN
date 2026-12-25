#include "serve/serve_metrics.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace ninfer::serve {
namespace {

void append(std::string& out, const char* name, const char* type, const char* help, double value) {
    char line[640];
    const double finite = std::isfinite(value) ? value : 0.0;
    std::snprintf(line, sizeof(line), "# HELP %s %s\n# TYPE %s %s\n%s %.17g\n", name, help, name,
                  type, name, finite);
    out += line;
}

// A labelled family: one HELP/TYPE header, then one sample per label set.
void append_family(std::string& out, const char* name, const char* type, const char* help) {
    out.append("# HELP ").append(name).append(" ").append(help).append("\n");
    out.append("# TYPE ").append(name).append(" ").append(type).append("\n");
}

void append_value(std::string& out, const char* name, const std::string& labels, double value) {
    char text[40];
    std::snprintf(text, sizeof(text), "%.17g", std::isfinite(value) ? value : 0.0);
    out.append(name).append("{").append(labels).append("} ").append(text).append("\n");
}

double ratio(double numerator, double denominator) {
    return denominator > 0.0 ? numerator / denominator : 0.0;
}

// Each GPU family's samples, one per device NVML read the field of; a family no device has is
// left out.
void append_gpus(std::string& out, std::span<const ninfer::GpuReading> gpus) {
    const auto family = [&](const char* name, const char* help, auto field) {
        bool header = false;
        for (const ninfer::GpuReading& gpu : gpus) {
            const auto value = field(gpu);
            if (!value) { continue; }
            if (!header) {
                append_family(out, name, "gauge", help);
                header = true;
            }
            append_value(out, name, "device=\"" + std::to_string(gpu.device) + "\"",
                         static_cast<double>(*value));
        }
    };
    family("ninfer:gpu_utilization_percent",
           "Share of the last sample period in which a kernel ran on the GPU, 0-100 (NVML).",
           [](const ninfer::GpuReading& g) { return g.utilization_percent; });
    family("ninfer:gpu_memory_utilization_percent",
           "Share of the last sample period in which device memory was read or written, 0-100 (NVML).",
           [](const ninfer::GpuReading& g) { return g.memory_utilization_percent; });
    family("ninfer:gpu_memory_used_bytes", "Device memory in use by all processes.",
           [](const ninfer::GpuReading& g) { return g.memory_used_bytes; });
    family("ninfer:gpu_memory_total_bytes", "Device memory the driver reports.",
           [](const ninfer::GpuReading& g) { return g.memory_total_bytes; });
    family("ninfer:gpu_temperature_celsius", "GPU die temperature.",
           [](const ninfer::GpuReading& g) { return g.temperature_celsius; });
    family("ninfer:gpu_power_watts", "Board power draw.",
           [](const ninfer::GpuReading& g) { return g.power_watts; });
    family("ninfer:gpu_power_limit_watts", "Enforced board power limit.",
           [](const ninfer::GpuReading& g) { return g.power_limit_watts; });
    family("ninfer:gpu_sm_clock_mhz", "SM clock.",
           [](const ninfer::GpuReading& g) { return g.sm_clock_mhz; });
    family("ninfer:gpu_memory_clock_mhz", "Memory clock.",
           [](const ninfer::GpuReading& g) { return g.memory_clock_mhz; });
}

} // namespace

void ServeMetrics::record_done(const GenerationOutcome& outcome) {
    const GenerationMetrics& metrics = outcome.metrics;
    const std::lock_guard lock(mutex_);
    ++requests_total_;
    prefix_cache_hit_tokens_total_ += metrics.prefix_cache_hit_tokens;
    // The prefill the engine actually computed for this request: the prompt less the prefix it
    // reused. The seconds are the same request's prefill execution time, so the two counters
    // cover the same work.
    prefill_tokens_total_ += static_cast<std::uint64_t>(std::max(
        0, outcome.prompt_tokens - static_cast<int>(metrics.prefix_cache_hit_tokens)));
    prefill_seconds_total_ += metrics.prefill_seconds;
}

void ServeMetrics::record_failure() {
    const std::lock_guard lock(mutex_);
    ++requests_failed_total_;
}

void ServeMetrics::record_rejection() {
    const std::lock_guard lock(mutex_);
    ++requests_rejected_total_;
}

std::string ServeMetrics::render(const ninfer::RuntimeStats& stats, double uptime_seconds,
                                 std::span<const ninfer::GpuReading> gpus,
                                 const ninfer::HostReading& host) const {
    // The Engine's counters cover every unit of work it executed, in-flight work included. The
    // decode pair comes from it directly; the prefill pair is accumulated here from the same
    // requests, so tokens and seconds always describe the same work.
    const auto predicted_tokens = static_cast<double>(stats.committed_decode_tokens);
    const double decode_seconds = stats.decode_wall_seconds;

    const std::lock_guard lock(mutex_);
    const auto prompt_tokens    = static_cast<double>(prefill_tokens_total_);
    const double prefill_seconds = prefill_seconds_total_;
    const auto admitted         = static_cast<double>(stats.running_requests) +
                             static_cast<double>(stats.prefilling_requests) +
                             static_cast<double>(stats.waiting_requests);

    std::string out;
    out.reserve(4096);
    append(out, "llamacpp:prompt_tokens_total", "counter",
           "Prompt tokens evaluated by prefill; reused prefix tokens are excluded.", prompt_tokens);
    append(out, "llamacpp:prompt_seconds_total", "counter", "Prefill execution time in seconds.",
           prefill_seconds);
    append(out, "llamacpp:tokens_predicted_total", "counter",
           "Tokens committed by decode rounds.", predicted_tokens);
    append(out, "llamacpp:tokens_predicted_seconds_total", "counter",
           "Decode execution time in seconds.", decode_seconds);
    append(out, "llamacpp:n_decode_total", "counter", "Decode rounds executed.",
           static_cast<double>(stats.decode_rounds));
    append(out, "llamacpp:n_busy_slots_per_decode", "gauge",
           "Average number of requests per decode round.",
           ratio(static_cast<double>(stats.decode_row_rounds),
                 static_cast<double>(stats.decode_rounds)));
    append(out, "llamacpp:prompt_tokens_seconds", "gauge", "Average prefill throughput in tokens/s.",
           ratio(prompt_tokens, prefill_seconds));
    append(out, "llamacpp:predicted_tokens_seconds", "gauge",
           "Average generation throughput in tokens/s.",
           ratio(predicted_tokens, decode_seconds));
    append(out, "llamacpp:requests_processing", "gauge", "Requests holding an execution lane.",
           static_cast<double>(stats.running_requests));
    append(out, "llamacpp:requests_deferred", "gauge", "Requests waiting for admission.",
           static_cast<double>(stats.waiting_requests));
    append(out, "ninfer:requests_total", "counter", "Requests completed with an outcome.",
           static_cast<double>(requests_total_));
    append(out, "ninfer:requests_failed_total", "counter", "Accepted requests that ended in an error.",
           static_cast<double>(requests_failed_total_));
    append(out, "ninfer:requests_rejected_total", "counter",
           "Generation requests rejected during preparation, one per request_rejected log event "
           "(overload, invalid or oversized prompt or media).",
           static_cast<double>(requests_rejected_total_));
    append(out, "ninfer:requests_admitted", "gauge",
           "Requests the Engine holds right now: running, prefilling or waiting for admission.",
           admitted);
    append(out, "ninfer:prefix_cache_hit_tokens_total", "counter",
           "Prompt tokens of completed requests served from a cached prefix.",
           static_cast<double>(prefix_cache_hit_tokens_total_));
    append(out, "ninfer:draft_tokens_total", "counter",
           "Speculative draft tokens proposed.",
           static_cast<double>(stats.speculative_drafted_tokens));
    append(out, "ninfer:draft_accepted_tokens_total", "counter",
           "Speculative draft tokens accepted.",
           static_cast<double>(stats.speculative_accepted_tokens));
    append(out, "ninfer:uptime_seconds", "gauge", "Seconds since the server became ready.",
           uptime_seconds);
    if (host.memory_total_bytes) {
        append(out, "ninfer:host_memory_total_bytes", "gauge",
               "Memory budget of this process's cgroup, or the machine's memory when it is "
               "unlimited.",
               static_cast<double>(*host.memory_total_bytes));
    }
    if (host.memory_used_bytes) {
        append(out, "ninfer:host_memory_used_bytes", "gauge", "Memory in use.",
               static_cast<double>(*host.memory_used_bytes));
    }
    if (host.cpu_utilization_percent) {
        append(out, "ninfer:cpu_utilization_percent", "gauge",
               "Whole-machine CPU busy share since the previous reading, 0-100.",
               *host.cpu_utilization_percent);
    }
    append_gpus(out, gpus);
    return out;
}

} // namespace ninfer::serve
