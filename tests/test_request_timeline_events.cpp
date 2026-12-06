#include "serve/observations.h"

#include <chrono>
#include <stdexcept>

using namespace ninfer;
using namespace ninfer::serve;
using Json = nlohmann::json;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Json next(const std::shared_ptr<MonitorEvents::Subscription>& subscriber) {
    const auto event = subscriber->next(std::chrono::milliseconds(10));
    require(event.has_value(), "missing SSE event");
    return Json::parse(event->substr(event->find("data: ") + 6));
}
} // namespace

int main() {
    ServiceObservations observations;
    const auto subscriber = observations.events.subscribe();
    const RequestLogMetadata metadata{.http_request_id = "proxy-a", .model = "qwen4"};
    std::uint64_t sequence = 0;
    const auto receive = [&](const char* kind) {
        const auto event = next(subscriber);
        require(event["kind"] == kind && event["sequence"] == ++sequence &&
                    event["server_instance_id"] == observations.instance_id() &&
                    event["request_timeline_version"] == 1 &&
                    event["details"]["http_request_id"] == metadata.http_request_id,
                "SSE phase lost its order, identity or version");
        return event;
    };
    observations.preparing(1, "openai_chat_completions", metadata);
    require(receive("request_preparing")["details"]["model"] == "qwen4", "model missing");
    observations.prepared({.engine_request_id = 7, .id = 1,
                           .http_request_id = metadata.http_request_id, .model = metadata.model});
    receive("request_submitted");

    const auto steady = std::chrono::steady_clock::now() - std::chrono::seconds(2);
    GenerationSchedulingObservation boundary{
        .transition = GenerationSchedulingTransition::Admitted,
        .engine_request_id = 7,
        .steady_ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            steady.time_since_epoch()).count()),
        .elapsed_ns = 50000000,
        .reused_prompt_tokens = 128,
    };
    observations.scheduling(1, boundary);
    const auto admit = receive("admitted");
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto lag = now - admit["timestamp_unix_ms"].get<std::int64_t>();
    require(lag >= 1900 && lag < 2200 && admit["details"]["elapsed_ns"] == 50000000,
            "the worker timestamp was replaced by SSE delivery time");
    boundary.transition = GenerationSchedulingTransition::PrefillStarted;
    boundary.host_to_device_bytes = 1048576;
    observations.scheduling(1, boundary);
    const auto prefill = receive("prefill_started")["details"];
    require(prefill["cached_tokens"] == 128 && prefill["host_to_device_bytes"] == 1048576,
            "prefix and transfer counters were lost");
    boundary.transition = GenerationSchedulingTransition::FirstToken;
    boundary.request_prefill_tokens = 896;
    observations.scheduling(1, boundary);
    require(receive("decode_started")["details"]["computed_prefill_tokens"] == 896,
            "first output lost the prefill count");

    GenerationOutcome outcome;
    outcome.prompt_tokens = 1024;
    outcome.completion_tokens = 10;
    outcome.stats.computed_prefill_tokens = 896;
    outcome.stats.reused_prompt_tokens = 128;
    outcome.stats.timings.prefill_seconds = 0.5;
    outcome.stats.timings.decode_seconds = 0.1;
    outcome.stats.timings.control_seconds = 0.02;
    observations.done(1, outcome);
    const auto done = receive("request_completed")["details"];
    require(done["completion_tokens"] == 10 && done["prefill_execution_seconds"] == 0.5 &&
                done["decode_execution_seconds"] == 0.1 && done["control_execution_seconds"] == 0.02 &&
                done["execution"].is_object() && !done.contains("generated_token_ids"),
            "request summary lost measured phase data or exported token content");
    require(observations.snapshot(true).requests.empty(), "terminal request remained active");
    // A terminal SSE write may fail after generation has completed and the active row is gone.
    observations.response_failed({.id = 1, .http_request_id = metadata.http_request_id});
    receive("response_failed");

    observations.preparing(2, "openai_chat_completions", metadata);
    receive("request_preparing");
    observations.rejected(2);
    receive("request_rejected");

    observations.preparing(4, "openai_chat_completions", metadata);
    receive("request_preparing");
    outcome.finish_reason = FinishReason::Cancelled;
    outcome.completion_tokens = 9;
    observations.done(4, outcome);
    require(receive("request_cancelled")["details"]["decode_tokens"] == 8,
            "cancellation lost the final decode interval count");

    subscriber->close();
    require(!observations.events.has_subscribers(), "closed subscriber still receives events");
    observations.preparing(3, "openai_chat_completions", metadata);
    observations.failed(3, false);
    require(observations.snapshot().counters.failed == 1, "without an SSE client counters stopped");
}
