set(TARGET beehive-open64-race)

option(BEEHIVE_RACE_WITH_OPEN64 "Link Open64-compiled kernel object into beehive-open64-race" OFF)
set(BEEHIVE_RACE_OPEN64_OBJ "" CACHE FILEPATH "Path to opencc-compiled race_kernels_open64.o")
set(BEEHIVE_RACE_CLANG_OBJ "" CACHE FILEPATH "Path to clang-compiled race_kernels_clang.o")
set(BEEHIVE_RACE_GCC_OBJ "" CACHE FILEPATH "Path to gcc-compiled race_kernels_gcc.o")

set(RACE_SOURCES
    open64_race_abi.h
    race_kernels_ref.c
    race_kernels_c99.c
    open64_race_bench.cpp
)

add_executable(${TARGET} ${RACE_SOURCES})

target_compile_definitions(${TARGET} PRIVATE BEEHIVE_RACE_HAS_C99=1)

if (BEEHIVE_RACE_WITH_OPEN64 AND EXISTS "${BEEHIVE_RACE_OPEN64_OBJ}")
    target_sources(${TARGET} PRIVATE "${BEEHIVE_RACE_OPEN64_OBJ}")
    target_compile_definitions(${TARGET} PRIVATE BEEHIVE_RACE_HAS_OPEN64=1)
endif()

if (EXISTS "${BEEHIVE_RACE_CLANG_OBJ}")
    target_sources(${TARGET} PRIVATE "${BEEHIVE_RACE_CLANG_OBJ}")
    target_compile_definitions(${TARGET} PRIVATE BEEHIVE_RACE_HAS_CLANG=1)
endif()

if (EXISTS "${BEEHIVE_RACE_GCC_OBJ}")
    target_sources(${TARGET} PRIVATE "${BEEHIVE_RACE_GCC_OBJ}")
    target_compile_definitions(${TARGET} PRIVATE BEEHIVE_RACE_HAS_GCC=1)
endif()

target_include_directories(${TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if (NOT MSVC)
    target_link_libraries(${TARGET} PRIVATE m)
endif()

if (LLAMA_BUILD_TESTS)
    add_test(NAME test-open64-race-c-abi COMMAND ${TARGET} --test-only)
endif()
