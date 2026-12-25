#pragma once

// The in-memory feed behind the built-in monitor page's two data cards: the Recent requests
// table and the Model log. It is fed at the same chokepoints that write --request-log-jsonl
// and the operational log (request done, request error, request rejected), so the three views
// never disagree, and at startup it seeds itself from the tail of an existing JSONL file so a
// restart shows the recent history immediately instead of an empty table.
//
// Every cell and every log line is rendered once, when the event arrives, from that event's own
// numbers. A figure the event cannot provide renders as an em dash -- the feed never estimates
// and never repeats a stale value into a new row.

#include "serve/request_log.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace ninfer::serve {

class MonitorFeed {
public:
    // Bounds of the ring. The page asks for at most kRequestLimitCap table rows and
    // kLogLimitCap log lines; the ring holds the larger of the two so one bounded deque backs
    // both cards.
    static constexpr int kRequestLimitCap   = 200;
    static constexpr int kLogLimitCap       = 1000;
    static constexpr std::size_t kRingCap   = 1000;
    // How much of an existing JSONL file the startup seed reads: the newest tail, so seeding
    // stays cheap whatever the file has grown to.
    static constexpr std::uint64_t kSeedTailBytes = 2ull * 1024 * 1024;

    void record_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void record_rejected(const RequestRejectionLogContext& context);
    void record_error(const RequestLogContext& context, const std::string& message);

    // Reads the newest at most kSeedTailBytes of <path> and ingests the request_done,
    // request_error and request_rejected records it holds, oldest first; the other record
    // kinds of the log are not part of these two cards. When the window cut the file
    // mid-line, the torn first line is dropped. An empty path, a missing file or an unreadable
    // one seeds nothing and leaves the rings empty.
    void seed_from_jsonl_tail(const std::string& path);

    // GET /monitor/requests: {"columns": [...], "rows": [...], "kept": N, "totals": "..."},
    // rows newest first, each one a rendered cell array. `limit` is clamped to
    // [1, kRequestLimitCap]; a value below one reads the default of twenty.
    std::string requests_json(int limit) const;
    // GET /monitor/log: {"lines": [{"seq": N, "text": "..."}], "source": "..."}, oldest first.
    // `limit` is clamped to [1, kLogLimitCap]; a value below one reads the default of two
    // hundred.
    std::string log_json(int limit) const;

private:
    // One normalized request_done: the single shape both the live chokepoint and the JSONL
    // seed produce, so the table renders every event through the same path.
    struct DoneEvent {
        std::uint64_t timestamp_unix_ms   = 0;
        std::uint64_t id                 = 0;
        std::string protocol             = "?";
        std::string finish_reason        = "done";
        long long prompt_tokens          = 0;
        long long completion_tokens      = 0;
        long long cache_hit_tokens       = 0;
        long long computed_prefill_tokens = 0;
        bool has_ttft       = false;
        double ttft_seconds = 0.0;
        double decode_seconds   = 0.0;
        double prefill_seconds  = 0.0;
        std::uint64_t drafted_tokens  = 0;
        std::uint64_t accepted_tokens = 0;
    };

    // One entry of the ring: the rendered table cells (a JSON array) and the rendered log
    // text. `seq` counts every entry of the process, seeded ones included, and never repeats
    // within a run.
    struct Entry {
        std::uint64_t seq = 0;
        nlohmann::json cells;
        std::string text;
    };

    void push_done(const DoneEvent& event);
    void push_error(std::uint64_t timestamp_unix_ms, std::uint64_t id,
                    const std::string& protocol, const std::string& message);
    void push_rejected(std::uint64_t timestamp_unix_ms, std::uint64_t id,
                       const std::string& protocol, const std::string& message);
    // Appends one rendered entry to the ring; caller holds mutex_.
    void append_locked(nlohmann::json cells, std::string text);

    mutable std::mutex mutex_;
    std::deque<Entry> entries_;
    // Done and error events ingested, seeded ones included: the "of M" the totals report.
    // Rejections are not counted -- they never reached the model, as the table's Status chip
    // already says.
    std::uint64_t kept_ = 0;
    std::uint64_t seq_  = 0;
};

} // namespace ninfer::serve