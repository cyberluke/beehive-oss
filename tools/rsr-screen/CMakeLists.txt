file(READ "${CMAKE_SOURCE_DIR}/ggml/src/ggml-cpu/CMakeLists.txt" _ggml_cpu_cmake_contents)
set(_rsr_meta_sources "")
if (NOT _ggml_cpu_cmake_contents MATCHES "wukong-rsr-meta\\.cpp")
    list(APPEND _rsr_meta_sources "${CMAKE_SOURCE_DIR}/ggml/src/ggml-cpu/wukong-rsr-meta.cpp")
endif()

set(TARGET beehive-rsr-screen)
add_executable(${TARGET} rsr_screen.cpp ${_rsr_meta_sources})
target_link_libraries(${TARGET} PRIVATE ggml ggml-base llama-common)
target_include_directories(${TARGET} PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/src
    ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cpu
    ${CMAKE_SOURCE_DIR}/src
)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
if (WIN32)
    set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME "beehive-rsr-screen")
endif()
install(TARGETS ${TARGET} RUNTIME)

if (LLAMA_BUILD_TESTS AND NOT TARGET test-wukong-rsr-meta)
    add_executable(test-wukong-rsr-meta
        ${CMAKE_SOURCE_DIR}/tests/test-wukong-rsr-meta.cpp
        ${_rsr_meta_sources}
    )
    target_link_libraries(test-wukong-rsr-meta PRIVATE ggml ggml-base)
    target_include_directories(test-wukong-rsr-meta PRIVATE
        ${CMAKE_SOURCE_DIR}/ggml/include
        ${CMAKE_SOURCE_DIR}/ggml/src
        ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cpu
    )
    target_compile_features(test-wukong-rsr-meta PRIVATE cxx_std_17)
    add_test(NAME test-wukong-rsr-meta COMMAND test-wukong-rsr-meta)
endif()
