# Dependency-free test harness (tests/unit/test_framework.hpp) so the suite
# builds offline and on cross/embedded toolchains without fetching GoogleTest.

set(EDGEAI_TEST_DATA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/test_data)

function(edgeai_add_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE edgeai::core)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/unit)
  target_compile_definitions(${name} PRIVATE EDGEAI_TEST_DATA_DIR="${EDGEAI_TEST_DATA_DIR}")
  add_test(NAME ${name} COMMAND ${name})
endfunction()

edgeai_add_test(test_types          unit/test_types.cpp)
edgeai_add_test(test_preprocessing  unit/test_preprocessing.cpp)
edgeai_add_test(test_postprocessing unit/test_postprocessing.cpp)
edgeai_add_test(test_latency_stats  unit/test_latency_stats.cpp)
edgeai_add_test(test_backend_interface integration/test_backend_interface.cpp)

# CLI smoke tests (no backend required)
add_test(NAME app_list_backends COMMAND inference_app --list-backends)
add_test(NAME app_rejects_unknown_backend
         COMMAND inference_app --backend does_not_exist --model x.onnx --input-tensor x.f32)
set_tests_properties(app_rejects_unknown_backend PROPERTIES WILL_FAIL TRUE)
