# The appearance kernels of recognized words. src/vulkan/shaders/word_*.glsl
# is their only source: the Vulkan and DirectML/AMD builds compile it as
# shaders, the CPU build as C++ (src/cpu/word_kernels.cpp).
include_guard(GLOBAL)
set(OKUREAD_WORD_SHADERS word_colors word_cells word_fit word_edges word_outline word_finish word_ring word_cover word_fill)
cmake_path(GET CMAKE_CURRENT_LIST_DIR PARENT_PATH _okuread_root)
file(GLOB OKUREAD_WORD_SHADER_PARTS CONFIGURE_DEPENDS "${_okuread_root}/src/vulkan/shaders/word_*.glsl")
# Host side of the kernels and the stage that uses them.
set(OKUREAD_WORD_SOURCES "${_okuread_root}/src/gpu/appearance.cpp" "${_okuread_root}/src/gpu/word_requests.cpp")
