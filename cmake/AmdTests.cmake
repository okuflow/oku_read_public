# Developer-only tests. The dispatch probes link their own generated vector
# object table, with no OCR models, live capture, or external module search.
foreach(_unit batching drain)
  add_executable(oku_read_amd_${_unit}_tests tests/amd_${_unit}_tests.cpp)
  target_include_directories(oku_read_amd_${_unit}_tests PRIVATE src)
  target_link_libraries(oku_read_amd_${_unit}_tests PRIVATE oku_read_warnings)
  add_test(NAME amd_${_unit} COMMAND oku_read_amd_${_unit}_tests)
  set_tests_properties(amd_${_unit} PROPERTIES LABELS "headless;window-free" TIMEOUT 15)
endforeach()

add_executable(oku_read_amd_boxes_tests tests/amd_boxes_tests.cpp)
target_link_libraries(oku_read_amd_boxes_tests PRIVATE oku_read_amd)
add_test(NAME amd_boxes COMMAND oku_read_amd_boxes_tests)
set_tests_properties(amd_boxes PROPERTIES LABELS "headless;window-free;gpu"
  TIMEOUT 120 RESOURCE_LOCK okuread_gpu SKIP_RETURN_CODE 77)

if(OKUREAD_AMD_ADAPTIVE_LAYOUT)
  add_executable(oku_read_amd_layout_tests tests/amd_layout_tests.cpp src/amd/text_layout.cpp)
  target_include_directories(oku_read_amd_layout_tests PRIVATE src include)
  target_link_libraries(oku_read_amd_layout_tests PRIVATE oku_read_warnings)
  add_test(NAME amd_layout COMMAND oku_read_amd_layout_tests)
  set_tests_properties(amd_layout PROPERTIES LABELS "headless;window-free" TIMEOUT 15)
  add_executable(oku_read_amd_layout_gpu_tests tests/amd_layout_gpu_tests.cpp)
  target_link_libraries(oku_read_amd_layout_gpu_tests PRIVATE oku_read_amd)
  add_test(NAME amd_layout_gpu COMMAND oku_read_amd_layout_gpu_tests)
  set_tests_properties(amd_layout_gpu PROPERTIES LABELS "headless;window-free;gpu"
    TIMEOUT 120 RESOURCE_LOCK okuread_gpu SKIP_RETURN_CODE 77)
endif()

set(_amd_test_dir "${_amd_dir}/tests")
set(_amd_test_select)
if(OKUREAD_AMD_TARGETS)
  set(_amd_test_select --targets ${OKUREAD_AMD_TARGETS})
endif()
# compile.py uses C++17. The standalone vector is also valid C with clang -x c.
configure_file(tests/amd_hip_vector.c "${_amd_test_dir}/vector.cpp" COPYONLY)
add_custom_command(OUTPUT "${_amd_test_dir}/objects.cpp"
  COMMAND "${Python3_EXECUTABLE}" -B "${_amd_tools}/compile.py"
    --source "${_amd_test_dir}/vector.cpp" --clang "${OKUREAD_AMD_CLANG}" --lld "${OKUREAD_AMD_LLD}"
    --output "${_amd_test_dir}/objects.cpp" ${_amd_test_select}
  DEPENDS "${_amd_tools}/compile.py" "${_amd_test_dir}/vector.cpp" "${OKUREAD_AMD_CLANG}" "${OKUREAD_AMD_LLD}"
  VERBATIM)
add_library(oku_read_amd_test_module STATIC src/amd_hip_runtime.cpp "${_amd_test_dir}/objects.cpp")
target_include_directories(oku_read_amd_test_module PUBLIC include src)
target_link_libraries(oku_read_amd_test_module PUBLIC oku_read_warnings)
target_compile_definitions(oku_read_amd_test_module PUBLIC OKUREAD_AMD_EMBEDDED_TEST_OBJECTS=1)

foreach(_probe hip_runtime graph interop)
  add_executable(oku_read_amd_${_probe}_tests tests/amd_${_probe}_tests.cpp)
  target_link_libraries(oku_read_amd_${_probe}_tests PRIVATE oku_read_amd_test_module)
  add_test(NAME amd_${_probe} COMMAND oku_read_amd_${_probe}_tests)
endforeach()
target_sources(oku_read_amd_graph_tests PRIVATE src/amd/graph.cpp)
target_sources(oku_read_amd_interop_tests PRIVATE src/amd/interop.cpp)
target_link_libraries(oku_read_amd_interop_tests PRIVATE d3d12 dxgi)

add_test(NAME amd_hip_objects COMMAND oku_read_amd_hip_runtime_tests --verify-objects)
add_test(NAME amd_hip_allocation_errors COMMAND oku_read_amd_hip_runtime_tests --verify-allocation-errors)
add_test(NAME amd_hip_no_device COMMAND oku_read_amd_hip_runtime_tests --verify-no-device)
set_tests_properties(amd_hip_objects amd_hip_allocation_errors amd_hip_no_device
  PROPERTIES LABELS "headless;window-free" TIMEOUT 15)

add_test(NAME amd_compile COMMAND "${Python3_EXECUTABLE}" -B "${_amd_tools}/test_compile.py")
add_test(NAME amd_qualification COMMAND "${Python3_EXECUTABLE}" -B "${_amd_tools}/test_qualification.py")
add_test(NAME amd_prepare COMMAND "${Python3_EXECUTABLE}" -B "${_amd_tools}/test_prepare.py")
add_test(NAME amd_compare COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/tools/bench/test_amd_compare.py")
add_test(NAME amd_numerics COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/tools/bench/test_amd_numerics.py")
add_test(NAME amd_protocol_replies COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/tests/test_amd_worker_protocol.py")
set_tests_properties(amd_compile amd_qualification amd_prepare amd_compare amd_numerics amd_protocol_replies PROPERTIES
  LABELS "headless;window-free" TIMEOUT 120
  ENVIRONMENT "OKUREAD_WORK_DIR=${OKUREAD_WORK_DIR};OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")

set_tests_properties(amd_hip_runtime amd_graph amd_interop PROPERTIES
  LABELS "headless;window-free;gpu" TIMEOUT 120 RESOURCE_LOCK okuread_gpu SKIP_RETURN_CODE 77)
if(NOT OKUREAD_INSTALLED_LAYOUT)
  # The portable worker protocol only uses --generated-bgra with fabricated monitors.
  add_test(NAME amd_worker_protocol COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_SOURCE_DIR}/tests/directml_worker_protocol.py"
    "$<TARGET_FILE:oku_read_amd_worker>" "$<TARGET_FILE:oku_read_snapshot_decoder>")
  set_tests_properties(amd_worker_protocol PROPERTIES
    LABELS "headless;window-free;gpu" TIMEOUT 120 RESOURCE_LOCK okuread_gpu SKIP_RETURN_CODE 77)
endif()
