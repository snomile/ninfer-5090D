cmake_minimum_required(VERSION 3.28)
project(ninfer_cpu_serving_tests LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(NINFER_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
find_package(Threads REQUIRED)
enable_testing()

add_library(ninfer::json INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::json INTERFACE "${NINFER_SOURCE_DIR}/third_party")
add_subdirectory("${NINFER_SOURCE_DIR}/third_party/xgrammar" xgrammar EXCLUDE_FROM_ALL)
add_subdirectory("${NINFER_SOURCE_DIR}/third_party/spdlog" spdlog EXCLUDE_FROM_ALL)

add_library(ninfer_cpu_serving STATIC)
foreach(source IN ITEMS
    distributed/deployment
    product/config/configuration product/config/file product/config/options product/config/schema
    product/logging/configuration product/logging/logging product/logging/pretty_format
    product/logging/startup_log
    product/observations product/statistics
    runtime/engine/public_types runtime/observability/execution
    serve/metrics serve/observations serve/openai_chat_request
    serve/openai_chat_response serve/openai_common serve/request_log serve/request_validation
    serve/translate
    text/grammar text/json_input text/json_schema text/schema_composition text/schema_types
    text/tokenizer text/unicode)
  target_sources(ninfer_cpu_serving PRIVATE "${NINFER_SOURCE_DIR}/src/${source}.cpp")
endforeach()
target_sources(ninfer_cpu_serving PRIVATE "${NINFER_SOURCE_DIR}/third_party/utf8proc/utf8proc.c")
target_include_directories(ninfer_cpu_serving
  PUBLIC "${NINFER_SOURCE_DIR}/include" "${NINFER_SOURCE_DIR}/src"
         "${NINFER_SOURCE_DIR}/third_party/cpp-httplib"
  PRIVATE "${NINFER_SOURCE_DIR}/third_party/tomlplusplus"
          "${NINFER_SOURCE_DIR}/third_party/xgrammar/cpp"
          "${NINFER_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson")
target_link_libraries(ninfer_cpu_serving PUBLIC ninfer::json spdlog::spdlog Threads::Threads
                                       PRIVATE ninfer_xgrammar)

foreach(test IN ITEMS async_logging chat_controls metrics pretty_logging request_timeline_events)
  add_executable(ninfer_${test}_test "${NINFER_SOURCE_DIR}/tests/test_${test}.cpp")
  target_link_libraries(ninfer_${test}_test PRIVATE ninfer_cpu_serving)
  add_test(NAME ninfer_${test}_test COMMAND ninfer_${test}_test)
  set_tests_properties(ninfer_${test}_test PROPERTIES TIMEOUT 30
    WORKING_DIRECTORY "${PROJECT_BINARY_DIR}"
    ENVIRONMENT "TMPDIR=${PROJECT_BINARY_DIR}")
endforeach()
