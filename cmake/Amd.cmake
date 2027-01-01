# Native HIP inference. Clang and LLD are offline build tools, not part of
# the portable program. The driver supplies the matching runtime on Windows.
# tools/ci/portable_inputs.py --amd stages them for Windows in the host folder.
find_program(OKUREAD_AMD_CLANG NAMES clang-21 clang HINTS "${OKUREAD_WORK_DIR}/host" REQUIRED)
find_program(OKUREAD_AMD_LLD NAMES ld.lld-21 ld.lld HINTS "${OKUREAD_WORK_DIR}/host" REQUIRED)
execute_process(COMMAND "${OKUREAD_AMD_CLANG}" --print-targets
  OUTPUT_VARIABLE _amd_backends RESULT_VARIABLE _amd_status TIMEOUT 15)
if(NOT _amd_status STREQUAL "0" OR NOT _amd_backends MATCHES "amdgcn[ \t]+-")
  message(FATAL_ERROR "Checked ${OKUREAD_AMD_CLANG}. It has no AMDGPU backend (amdgcn). Run tools/ci/portable_inputs.py --amd or set OKUREAD_AMD_CLANG.")
endif()
execute_process(COMMAND "${OKUREAD_AMD_CLANG}" --version
  OUTPUT_VARIABLE _amd_version RESULT_VARIABLE _amd_status TIMEOUT 15)
if(OKUREAD_INSTALLED_LAYOUT AND NOT _amd_version MATCHES "clang version 21\\.1\\.8")
  # The kernels must be the ones that passed on a Radeon.
  message(FATAL_ERROR "Packages need the AMD kernels from LLVM 21.1.8. Run tools/ci/portable_inputs.py --amd or set OKUREAD_AMD_CLANG.")
elseif(NOT _amd_status STREQUAL "0" OR NOT _amd_version MATCHES "(clang version 21\\.|AMD clang version 24\\.0\\.0git)")
  message(WARNING "The tested toolchains use Clang 21 or AMD Clang 24.0.0git. Verify the linked kernels and run the device tests with ${OKUREAD_AMD_CLANG}.")
endif()
set(OKUREAD_AMD_TARGETS "" CACHE STRING "AMD ISA subset for iteration (empty builds all supported targets)")
set(_amd_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/amd")
set(_amd_models "${CMAKE_CURRENT_BINARY_DIR}/models/amd")
set(_amd_src "${CMAKE_CURRENT_SOURCE_DIR}/src/amd")
set(_amd_tools "${CMAKE_CURRENT_SOURCE_DIR}/tools/amd")
set(_amd_select)
if(OKUREAD_AMD_TARGETS)
  set(_amd_select --targets ${OKUREAD_AMD_TARGETS})
  message(STATUS "Development AMD targets: ${OKUREAD_AMD_TARGETS}")
else()
  message(STATUS "Embedding all RDNA 2, RDNA 3 and RDNA 4 targets listed by tools/amd/compile.py")
endif()
option(OKUREAD_AMD_CHECK_LDS "Verify shared-memory ordering in the linked AMD kernels" ON)
if(OKUREAD_INSTALLED_LAYOUT AND (OKUREAD_AMD_TARGETS OR NOT OKUREAD_AMD_CHECK_LDS))
  message(FATAL_ERROR "Packages require the full AMD target list and checked kernels. Clear OKUREAD_AMD_TARGETS and enable OKUREAD_AMD_CHECK_LDS.")
endif()
set(_amd_check_tools)
if(OKUREAD_AMD_CHECK_LDS)
  find_program(OKUREAD_AMD_OBJDUMP NAMES llvm-objdump-21 llvm-objdump HINTS "${OKUREAD_WORK_DIR}/host" REQUIRED)
  list(APPEND _amd_select --check-lds --objdump "${OKUREAD_AMD_OBJDUMP}")
  list(APPEND _amd_check_tools "${OKUREAD_AMD_OBJDUMP}")
endif()
add_custom_command(OUTPUT "${_amd_dir}/objects.cpp"
  COMMAND "${Python3_EXECUTABLE}" -B "${_amd_tools}/compile.py"
    --source "${_amd_src}/kernels.cpp" --clang "${OKUREAD_AMD_CLANG}" --lld "${OKUREAD_AMD_LLD}"
    --output "${_amd_dir}/objects.cpp" ${_amd_select}
  DEPENDS "${_amd_tools}/compile.py" "${_amd_src}/kernels.cpp" "${_amd_src}/kernel_abi.hpp" "${_amd_src}/padding.hpp"
    "${OKUREAD_AMD_CLANG}" "${OKUREAD_AMD_LLD}" ${_amd_check_tools}
  VERBATIM)
add_custom_command(OUTPUT "${_amd_dir}/recipes.hpp" "${_amd_models}/det.bin" "${_amd_models}/rec.bin"
    "${_amd_models}/det_tiny.bin" "${_amd_models}/rec_small.bin"
  COMMAND "${Python3_EXECUTABLE}" -B "${_amd_tools}/prepare.py" --models "${OKUREAD_DIRECTML_MODELS}"
    --header "${_amd_dir}/recipes.hpp" --output "${_amd_models}"
  DEPENDS "${_amd_tools}/prepare.py" "${_amd_tools}/rec_means.bin" tools/directml/payload.json
    "${OKUREAD_DIRECTML_MODELS}/det/medium/inference.onnx" "${OKUREAD_DIRECTML_MODELS}/rec/medium/inference.onnx"
    "${OKUREAD_DIRECTML_MODELS}/det/tiny/inference.onnx" "${OKUREAD_DIRECTML_MODELS}/rec/small/inference.onnx"
  VERBATIM)
add_custom_target(oku_read_amd_models DEPENDS "${_amd_dir}/recipes.hpp" "${_amd_models}/det.bin"
  "${_amd_models}/rec.bin" "${_amd_models}/det_tiny.bin" "${_amd_models}/rec_small.bin")
add_library(oku_read_amd_inference_lib STATIC src/amd_hip_runtime.cpp src/amd/network.cpp src/amd/verify.cpp
  "${_amd_dir}/objects.cpp" "${_amd_dir}/recipes.hpp")
add_dependencies(oku_read_amd_inference_lib oku_read_amd_models)
target_include_directories(oku_read_amd_inference_lib PUBLIC src PRIVATE src/amd "${_amd_dir}")
target_link_libraries(oku_read_amd_inference_lib PUBLIC oku_read_core)
add_executable(oku_read_amd_inference EXCLUDE_FROM_ALL tools/bench/amd_inference.cpp src/amd/graph.cpp)
target_link_libraries(oku_read_amd_inference PRIVATE oku_read_amd_inference_lib)

# Reuse D3D12 capture, generated DXIL and the desktop-coordinate OCR policy.
# The HIP worker does not link ONNX Runtime or DirectML.
add_library(oku_read_amd STATIC src/amd/engine.cpp src/amd/interop.cpp
  src/directml/context.cpp src/directml/win_capture.cpp
  src/gpu/dictionary.cpp src/gpu/ocr_kernels.cpp src/gpu/ocr_tokens.cpp src/gpu/ocr_pipeline.cpp
  src/gpu/word_kernels.cpp ${OKUREAD_WORD_SOURCES})
target_compile_definitions(oku_read_amd PUBLIC OKUREAD_USE_AMD=1 OKUREAD_USE_D3D12=1)
target_include_directories(oku_read_amd PUBLIC src/directml src/gpu)
target_link_libraries(oku_read_amd PUBLIC oku_read_amd_inference_lib oku_read_native_decoder d3d11 d3d12 dxgi windowsapp)
okuread_directml_shaders(oku_read_amd)
target_include_directories(oku_read_amd PRIVATE "${_amd_dir}")

function(okuread_amd_shader name source)
  set(_header "${_amd_dir}/${name}_dxil.hpp")
  add_custom_command(OUTPUT "${_header}"
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/directml/compile_shader.py"
      --glslc "${OKUREAD_GLSLC}" --spirv-cross "${OKUREAD_SPIRV_CROSS}" --dxc "${OKUREAD_DXC}"
      --source "${source}" --symbol "${name}" --work-dir "${_amd_dir}" --header "${_header}" ${ARGN}
    DEPENDS "${source}" tools/directml/compile_shader.py "${OKUREAD_GLSLC}" "${OKUREAD_SPIRV_CROSS}" "${OKUREAD_DXC}"
    VERBATIM)
  target_sources(oku_read_amd PRIVATE "${_header}")
endfunction()

okuread_amd_shader(amd_detect_boxes "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/ocr_detect_boxes.comp"
                  --parallel-boxes)
# A control build can run the same HIP kernels with the ordinary two-stage
# detector throughout.
option(OKUREAD_AMD_ADAPTIVE_LAYOUT "Check the layout at full resolution and adapt the recognition to it" ON)
if(OKUREAD_AMD_ADAPTIVE_LAYOUT)
  target_sources(oku_read_amd PRIVATE src/amd/text_layout.cpp src/amd/layout_scan.cpp)
  target_compile_definitions(oku_read_amd PUBLIC OKUREAD_AMD_ADAPTIVE_LAYOUT=1)
  okuread_amd_shader(amd_word_palette "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/ocr_word_palette.comp"
                    --retry-palette)
  foreach(_name line_scan line_checks line_evidence)
    okuread_amd_shader(${_name} "${_amd_src}/${_name}.comp")
  endforeach()
endif()
add_executable(oku_read_amd_worker tools/directml/worker_main.cpp tools/prototype/runtime.manifest)
okuread_app_resources(oku_read_amd_worker)
target_link_libraries(oku_read_amd_worker PRIVATE oku_read_amd oku_read_monitors)
add_dependencies(oku_read_amd_worker oku_read_directml_models)
target_compile_definitions(oku_read PRIVATE OKUREAD_HAS_AMD_WORKER=1)

add_executable(oku_read_amd_accuracy EXCLUDE_FROM_ALL tools/bench/portable_accuracy_main.cpp)
target_include_directories(oku_read_amd_accuracy PRIVATE src/native)
target_link_libraries(oku_read_amd_accuracy PRIVATE oku_read_amd)
add_dependencies(oku_read_amd_accuracy oku_read_directml_models)
foreach(_benchmark oku_read_amd_accuracy oku_read_directml_accuracy)
  target_link_libraries(${_benchmark} PRIVATE pdh)
  target_compile_definitions(${_benchmark} PRIVATE OKUREAD_BENCH_GPU_METRICS=1)
endforeach()

if(OKUREAD_BUILD_TESTS)
  include(cmake/AmdTests.cmake)
endif()
