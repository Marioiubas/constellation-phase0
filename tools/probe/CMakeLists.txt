cmake_minimum_required(VERSION 3.20)
project(constellation_probe LANGUAGES CXX)
add_executable(constellation_probe constellation_probe.cpp)
set_property(TARGET constellation_probe PROPERTY CXX_STANDARD 20)
set_property(TARGET constellation_probe PROPERTY CXX_STANDARD_REQUIRED ON)
if(MSVC)
  target_compile_options(constellation_probe PRIVATE /W4 /permissive-)
  # Static CRT so the probe is a single self-contained exe on a fresh bench.
  set_property(TARGET constellation_probe PROPERTY
               MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
target_link_libraries(constellation_probe PRIVATE
  dxgi d3d12 gdi32 setupapi cfgmgr32 user32 bcrypt advapi32)
# Optional Vulkan correlation: pass -DVULKAN_INCLUDE_DIR=<VulkanSDK>/Include
# (CMAKE_INCLUDE_PATH does NOT reach the compiler's include path, so it can't
# enable the __has_include gate). Without it, or when building from a shell
# whose INCLUDE env var lacks the SDK, the probe reports "not compiled".
if(DEFINED VULKAN_INCLUDE_DIR)
  target_include_directories(constellation_probe PRIVATE ${VULKAN_INCLUDE_DIR})
endif()
