set(TARGET beehive-numa-matrix)
add_executable(${TARGET} numa-matrix.cpp)
target_link_libraries(${TARGET} PRIVATE ggml ggml-base llama-common)
target_include_directories(${TARGET} PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/src
    ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cpu
    ${CMAKE_SOURCE_DIR}/src
)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
if (WIN32)
    set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME "beehive-numa-matrix")
endif()
install(TARGETS ${TARGET} RUNTIME)
