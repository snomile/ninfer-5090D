#include "product/logging/logging.h"
#include "serve/request_log.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>
#include <spdlog/sinks/callback_sink.h>

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>

using namespace ninfer;
using namespace ninfer::serve;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::filesystem::path temp_path(const char* suffix) {
    return std::filesystem::temp_directory_path() /
           ("ninfer-async-" + std::to_string(::getpid()) + suffix);
}

// Real backpressure: the pipe has an open read end but nobody drains it until we request that.
class SlowSink {
public:
    explicit SlowSink(const char* suffix) : path(temp_path(suffix)) {
        require(::mkfifo(path.c_str(), 0600) == 0, "mkfifo failed");
        fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
        require(fd >= 0, "FIFO reader open failed");
    }
    ~SlowSink() {
        if (reader.joinable()) {
            reader.request_stop();
            reader.join();
        }
        ::close(fd);
        std::filesystem::remove(path);
    }
    void start_drain() {
        reader = std::jthread([this](std::stop_token stop) {
            char bytes[16384];
            for (;;) {
                const auto count = ::read(fd, bytes, sizeof(bytes));
                if (count > 0) output.append(bytes, static_cast<std::size_t>(count));
                else if (stop.stop_requested()) return;
                else std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
    }
    std::string finish() {
        reader.request_stop();
        reader.join();
        return std::move(output);
    }
    std::filesystem::path path;
private:
    int fd = -1;
    std::string output;
    std::jthread reader;
};

void jsonl_backpressure(bool large_records) {
    SlowSink sink(large_records ? "-bytes.fifo" : "-count.fifo");
    constexpr std::uint64_t count_limit_attempts = 10000;
    const auto attempts = large_records ? 256 : count_limit_attempts;
    RequestLogStatistics stats;
    {
        JsonlRequestLog log("slow", sink.path.string());
        const std::string large_message(96 * 1024, 'x');
        for (std::uint64_t i = 0; i < attempts; ++i) {
            if (large_records) {
                log.write_request_error({.id = i}, large_message);
            } else {
                log.write_request_scheduling(i, "proxy-" + std::to_string(i),
                                            {.transition = GenerationSchedulingTransition::Admitted,
                                             .engine_request_id = i,
                                             .reused_prompt_tokens = 64,
                                             .host_to_device_bytes = 128});
            }
        }
        stats = log.statistics();
        sink.start_drain();
    }
    require(stats.dropped_records > 0, "producers failed to reach a bounded queue");
    require(stats.queued_records <= JsonlRequestLog::kMaxQueuedRecords &&
                stats.queued_bytes <= JsonlRequestLog::kMaxQueuedBytes,
            "log queue exceeded its bounds");
    if (large_records) require(stats.queued_records < attempts, "byte bound was not exercised");
    std::istringstream records(sink.finish());
    std::uint64_t accepted = 0, dropped = 0, previous = 0;
    for (std::string line; std::getline(records, line);) {
        const auto record = Json::parse(line);
        if (record["event"] == "request_log_status") {
            dropped = record["dropped_records"].get<std::uint64_t>();
            continue;
        }
        const auto id = record["request"]["request_id"].get<std::uint64_t>();
        require(!accepted || id > previous, "asynchronous writer reordered records");
        if (!large_records) {
            require(record["request"]["http_request_id"] == "proxy-" + std::to_string(id) &&
                        record["transition"] == "admitted" &&
                        record["prefix_cache_hit_tokens"] == 64 &&
                        record["host_to_device_bytes"] == 128,
                    "queued observation did not preserve its identity or counters");
        }
        previous = id;
        ++accepted;
    }
    require(accepted > 0 && accepted + dropped == attempts && dropped == stats.dropped_records,
            "shutdown lost an accepted record or overflow was not reported");
}

void jsonl_write_failure() {
    const auto path = temp_path("-full.jsonl");
    const auto child = ::fork();
    require(child >= 0, "fork failed");
    if (child == 0) {
        ::signal(SIGXFSZ, SIG_IGN);
        const std::string payload(16 * 1024, 'x');
        // Leave room for two complete records, plus an incomplete third record.
        const auto size = format_request_error_json("full", 1700000000000, {.id = 1}, payload).size() + 1;
        const rlimit limit{2 * size + 40, 2 * size + 40};
        if (::setrlimit(RLIMIT_FSIZE, &limit) != 0) ::_exit(2);
        try {
            JsonlRequestLog log("full", path.string());
            for (unsigned i = 1; i <= 4; ++i) log.write_request_error({.id = i}, payload);
            const auto deadline = Clock::now() + std::chrono::seconds(3);
            while (log.enabled() && Clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const auto stats = log.statistics();
            if (stats.enabled || stats.write_errors != 1 || stats.written_records != 2 ||
                stats.dropped_records != 2 ||
                stats.queued_records || stats.queued_bytes) ::_exit(3);
            log.write_request_start({.id = 5});
            log.write_request_scheduling(5, "proxy", {});
            log.write_request_done({.id = 5}, {});
            if (log.statistics().dropped_records != 5) ::_exit(5);
        } catch (...) { ::_exit(4); }
        ::_exit(0);
    }
    int status = 0;
    const auto waited = ::waitpid(child, &status, 0);
    std::ifstream persisted(path);
    const std::string data{std::istreambuf_iterator<char>(persisted), {}};
    std::filesystem::remove(path);
    require(waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "failed write did not disable logging and account for the unsaved record");
    require(std::count(data.begin(), data.end(), '\n') == 2, "complete disk lines disagree with counters");
    JsonlRequestLog disabled("off", "");
    disabled.write_request_start({.id = 6});
    require(!disabled.statistics().enabled && disabled.statistics().dropped_records == 0,
            "an unconfigured log is not a write failure");
}

void live_benchmark_transitions() {
    const auto path = temp_path("-live.jsonl");
    {
        JsonlRequestLog log("bench", path.string());
        for (const auto kind : {GenerationSchedulingTransition::Paused,
                                GenerationSchedulingTransition::Restored}) {
            const auto before = log.statistics().written_records;
            log.write_request_scheduling(7, "bench-attempt",
                {.transition = kind, .route = GenerationRecoveryRoute::Replay});
            // Less than the normal 250ms flush interval, while the writer remains alive.
            const auto deadline = Clock::now() + std::chrono::milliseconds(180);
            while (log.statistics().written_records == before && Clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            require(log.statistics().written_records == before + 1,
                    "live benchmark trigger delayed until the next ordinary batch");
            std::ifstream file(path);
            std::string line, last;
            while (std::getline(file, line)) last = std::move(line);
            require(Json::parse(last)["transition"] == scheduling_transition_name(kind),
                    "live reader cannot see the confirmed trigger");
        }
    }
    std::filesystem::remove(path);
}

void explicit_service_flush() {
    product::LoggingRuntime runtime({.logger_name = "test", .presentation = product::LogPresentation::Service});
    std::promise<void> entered, release;
    auto gate = release.get_future();
    runtime.logger()->sinks().push_back(std::make_shared<spdlog::sinks::callback_sink_st>(
        [&](const spdlog::details::log_msg&) { entered.set_value(); gate.wait(); }));
    runtime.logger()->info("flush barrier");
    entered.get_future().wait();
    auto flush = std::async(std::launch::async, [&] { runtime.flush(); });
    const auto before_release = flush.wait_for(std::chrono::milliseconds(80));
    release.set_value();
    flush.get();
    require(before_release == std::future_status::timeout,
            "explicit flush returned while an earlier accepted message was still in the worker");
}

void operational_backpressure() {
    SlowSink sink("-stderr.fifo");
    const int saved = ::dup(STDERR_FILENO);
    const int pipe = ::open(sink.path.c_str(), O_WRONLY);
    require(saved >= 0 && pipe >= 0 && ::dup2(pipe, STDERR_FILENO) >= 0, "stderr redirect failed");
    ::close(pipe);
    std::size_t dropped = 0;
    constexpr std::size_t attempts = 8192;
    {
        product::LoggingRuntime runtime({.logger_name = "test",
            .color = product::LogColorMode::Never, .presentation = product::LogPresentation::Service});
        const std::string payload(256, 'x');
        for (std::size_t i = 0; i < attempts; ++i) runtime.logger()->info("record {} | {}", i, payload);
        dropped = runtime.dropped_records();
        sink.start_drain();
    }
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    std::istringstream records(sink.finish());
    std::size_t accepted = 0;
    bool warned = false;
    for (std::string line; std::getline(records, line);) {
        accepted += line.find("record ") != std::string::npos;
        warned |= line.find("operational log dropped " + std::to_string(dropped)) != std::string::npos;
    }
    require(dropped > 0 && warned && accepted + dropped == attempts,
            "service logger failed to bound writes or drain accepted records");
}
} // namespace

int main() {
    try {
        jsonl_write_failure();
        live_benchmark_transitions();
        explicit_service_flush();
        jsonl_backpressure(false);
        jsonl_backpressure(true);
        operational_backpressure();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
