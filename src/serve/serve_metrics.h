#pragma once

// GET /metrics in the Prometheus text format. It is the data source of the built-in monitor page
// and of any dashboard built against llama.cpp's --metrics names: the llamacpp:-prefixed series
// keep those names and meanings, so computed prefill tokens (prefix-cache hits excluded) against
// prefill execution time, and committed decode tokens against decode execution time. The
// ninfer:-prefixed series report what llama.cpp has no name for.
//
// Every counter is either the Engine's own live number or a serve-level accumulation of the same
// event, so a rate computed from two samples covers the same work on both sides.

#include "core/gpu_telemetry.h"
#include "core/host_telemetry.h"
#include "serve/generation_service.h"

#include <cstdint>
#include <mutex>
#include <span>
#include <string>

namespace ninfer::serve {

class ServeMetrics {
public:
    // One completed request. Called from the request-done funnel, so every protocol and both
    // streaming modes count exactly once.
    void record_done(const GenerationOutcome& outcome);
    // One accepted request that ended in an error instead of an outcome.
    void record_failure();
    // One request refused before it reached the Engine: overload, an invalid or oversized prompt
    // or media.
    void record_rejection();

    // `stats` is the Engine's live RuntimeStats and `uptime_seconds` the time since the server
    // became ready. `gpus` and `host` are optional telemetry readings; a reading the platform
    // cannot take contributes no series.
    [[nodiscard]] std::string render(const ninfer::RuntimeStats& stats, double uptime_seconds,
                                     std::span<const ninfer::GpuReading> gpus = {},
                                     const ninfer::HostReading& host = {}) const;

private:
    mutable std::mutex mutex_;
    std::uint64_t requests_total_                = 0;
    std::uint64_t requests_failed_total_         = 0;
    std::uint64_t requests_rejected_total_       = 0;
    std::uint64_t prefix_cache_hit_tokens_total_ = 0;
    std::uint64_t prefill_tokens_total_          = 0;
    double prefill_seconds_total_                = 0.0;
};

} // namespace ninfer::serve
