#pragma once

#include <httplib.h>

#include <algorithm>
#include <string>

namespace ninfer::serve {

[[nodiscard]] inline std::string proxy_request_id(const httplib::Request& request) {
    constexpr const char* header = "X-Proxy-Request-Id";
    if (request.get_header_value_count(header) != 1) return {};
    auto id = request.get_header_value(header);
    if (id.size() > 96 || !std::all_of(id.begin(), id.end(), [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                   (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
        })) {
        return {};
    }
    return id;
}

} // namespace ninfer::serve
