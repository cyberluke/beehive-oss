if (NOT WIN32)
    return()
endif()

set(TARGET beehive-win-vnni-race)

option(BEEHIVE_WIN_RACE_WITH_MSVC  "Compile and link MSVC cl.exe Arrow Lake kernels" ON)
set(BEEHIVE_WIN_RACE_CLANG_OBJ "" CACHE FILEPATH "Path to clang-cl-compiled race_clang.obj")
set(BEEHIVE_WIN_RACE_GCC_OBJ   "" CACHE FILEPATH "Path to ucrt64 gcc-compiled race_gcc.obj")

set(WIN_RACE_SOURCES
    win_vnni_race_abi.h
    win_vnni_race_bench.cpp
)

if (MSVC AND NOT CMAKE_C_COMPILER_ID MATCHES "Clang" AND BEEHIVE_WIN_RACE_WITH_MSVC)
    list(APPEND WIN_RACE_SOURCES race_kernels_arrowlake.c)
elseif (CMAKE_C_COMPILER_ID MATCHES "Clang" AND NOT EXISTS "${BEEHIVE_WIN_RACE_CLANG_OBJ}")
    list(APPEND WIN_RACE_SOURCES race_kernels_arrowlake.c)
elseif (CMAKE_C_COMPILER_ID STREQUAL "GNU" AND NOT EXISTS "${BEEHIVE_WIN_RACE_GCC_OBJ}")
    list(APPEND WIN_RACE_SOURCES race_kernels_arrowlake.c)
endif()

add_executable(${TARGET} ${WIN_RACE_SOURCES})

if (MSVC AND NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_compile_options(${TARGET} PRIVATE /O2 /arch:AVX2)
    target_compile_definitions(${TARGET} PRIVATE __AVXVNNI__ __AVXVNNIINT8__)
    if (BEEHIVE_WIN_RACE_WITH_MSVC)
        set_source_files_properties(race_kernels_arrowlake.c PROPERTIES
            COMPILE_DEFINITIONS "RACE_PREFIX=msvc_arl_;RACE_PROVIDER_NAME=\"msvc\";RACE_COMPILER_NAME=\"MSVC cl.exe\"")
        target_compile_definitions(${TARGET} PRIVATE BEEHIVE_WIN_RACE_HAS_MSVC=1)
    endif()
elseif (CMAKE_C_COMPILER_ID MATCHES "Clang")
    if (MSVC)
        target_compile_options(${TARGET} PRIVATE /clang:-O3 /clang:-march=arrowlake-s)
    else()
        target_compile_options(${TARGET} PRIVATE -O3 -march=arrowlake-s)
    endif()
    if (NOT EXISTS "${BEEHIVE_WIN_RACE_CLANG_OBJ}")
        set_source_files_properties(race_kernels_arrowlake.c PROPERTIES
            COMPILE_DEFINITIONS "RACE_PREFIX=clang_arl_;RACE_PROVIDER_NAME=\"clang\";RACE_COMPILER_NAME=\"LLVM clang-cl\"")
        target_compile_definitions(${TARGET} PRIVATE BEEHIVE_WIN_RACE_HAS_CLANG=1)
    endif()
elseif (CMAKE_C_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${TARGET} PRIVATE -O3 -march=arrowlake-s)
    if (NOT EXISTS "${BEEHIVE_WIN_RACE_GCC_OBJ}")
        set_source_files_properties(race_kernels_arrowlake.c PROPERTIES
            COMPILE_DEFINITIONS "RACE_PREFIX=gcc_arl_;RACE_PROVIDER_NAME=\"gcc\";RACE_COMPILER_NAME=\"MSYS2 UCRT64 gcc\"")
        target_compile_definitions(${TARGET} PRIVATE BEEHIVE_WIN_RACE_HAS_GCC=1)
    endif()
endif()

if (EXISTS "${BEEHIVE_WIN_RACE_CLANG_OBJ}")
    target_sources(${TARGET} PRIVATE "${BEEHIVE_WIN_RACE_CLANG_OBJ}")
    target_compile_definitions(${TARGET} PRIVATE BEEHIVE_WIN_RACE_HAS_CLANG=1)
endif()

if (EXISTS "${BEEHIVE_WIN_RACE_GCC_OBJ}")
    target_sources(${TARGET} PRIVATE "${BEEHIVE_WIN_RACE_GCC_OBJ}")
    target_compile_definitions(${TARGET} PRIVATE BEEHIVE_WIN_RACE_HAS_GCC=1)
endif()

target_include_directories(${TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if (LLAMA_BUILD_TESTS)
    add_test(NAME test-win-vnni-race COMMAND ${TARGET} --test-only)
endif()
