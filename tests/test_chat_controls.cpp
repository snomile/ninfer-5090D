#include "serve/generation_service.h"
#include "serve/openai_chat.h"
#include "serve/request_identity.h"
#include "serve/translate.h"

#include <limits>
#include <stdexcept>
#include <string>

using namespace ninfer::serve;
using Json = RequestJson;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void chat_budget() {
    auto body = Json::parse(R"({"model":"qwen","messages":[{"role":"user","content":"hi"}]})");
    const auto parse = [&] { return parse_chat_completion_request(body, {.default_max_tokens = 2048}); };
    ninfer::product::ServeOptions settings;
    settings.launch.generation.thinking_budget = 1536;
    require(to_request_options(parse().generation, settings, false).execution.thinking.budget == 1536,
            "missing budget did not retain the server default");
    body["thinking_budget"] = nullptr;
    require(!parse().generation.thinking_budget, "null budget created a request override");
    const ApiError capacity_error{.status = 400, .code = "thinking_budget_capacity_insufficient"};
    require(chat_preparation_error(parse(), capacity_error).param.empty(),
            "capacity failure attributed a server default to the caller");
    body["thinking_budget"] = 1024;
    require(chat_preparation_error(parse(), capacity_error).param == "thinking_budget",
            "model-specific closure budget error lost the Chat request parameter");
    require(to_request_options(parse().generation, settings, false).execution.thinking.budget == 1024,
            "valid request budget did not override the server default");
    body["enable_thinking"] = false;
    require(parse().generation.enable_thinking == false, "budget enabled non-thinking requests");
    body["max_tokens"] = 8192;
    body["max_completion_tokens"] = 2048;
    for (const Json& value : {Json(0), Json(1023), Json(-1), Json(1024.0), Json("1024"),
                             Json(true), Json(2048), Json(std::numeric_limits<std::uint64_t>::max())}) {
        body["thinking_budget"] = value;
        try {
            (void)parse();
        } catch (const ApiException& error) {
            require(error.error().status == 400 && error.error().param == "thinking_budget",
                    "invalid budget returned the wrong HTTP error");
            continue;
        }
        throw std::runtime_error("invalid budget was accepted");
    }
}

void proxy_identity() {
    httplib::Request request;
    require(proxy_request_id(request).empty(), "missing correlation ID became a value");
    request.set_header("x-proxy-request-id", "proxy-9_A.b");
    require(proxy_request_id(request) == "proxy-9_A.b", "valid correlation ID was not preserved");
    request.set_header("X-Proxy-Request-Id", "another");
    require(proxy_request_id(request).empty(), "duplicate correlation ID was accepted");
    for (const auto& value : {std::string(97, 'a'), std::string("a,b"), std::string("a b")}) {
        request.headers.clear();
        request.set_header("X-Proxy-Request-Id", value);
        require(proxy_request_id(request).empty(), "invalid correlation ID was accepted");
    }
}

void response_timings() {
    GenerationOutcome result;
    result.prompt_tokens = 20;
    result.completion_tokens = 7;
    result.stats.reused_prompt_tokens = 12;
    result.stats.timings.prompt_wall_seconds = 0.04;
    result.stats.timings.generation_wall_seconds = 0.03;
    result.stats.timings.prefill_seconds = 0.01;
    result.stats.timings.decode_seconds = 0.005;
    const auto wire = Json::parse(make_chat_completion_response(
        OpenAIChatResponseIdentity{.id = "chatcmpl-test", .model = "qwen"}, result));
    require(wire["usage"]["prompt_tokens"] == 20 && wire["timings"]["prompt_n"] == 8 &&
                wire["timings"]["cache_n"] == 12 && wire["timings"]["prompt_per_second"] == 200.0,
            "prefill timing charged cache hits or used the execution-only clock");
    require(wire["usage"]["completion_tokens"] == 7 && wire["timings"]["predicted_n"] == 7 &&
                wire["timings"]["predicted_per_second"] == 200.0,
            "decode timing included the first output token or used the execution-only clock");
    OpenAIChatStream stream({.id = "chatcmpl-test", .model = "qwen"}, true);
    (void)stream.start();
    const auto events = stream.finish(result);
    const auto trailer = Json::parse(events[events.size() - 2].substr(6));
    require(trailer["choices"].empty() && trailer["timings"] == wire["timings"] &&
                trailer["usage"] == wire["usage"],
            "streaming usage trailer changed the aggregate timing or token accounting");
}
} // namespace

int main() {
    chat_budget();
    proxy_identity();
    response_timings();
}
