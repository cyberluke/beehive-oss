# Static hwloc 2.16.0 embedded build (BSD-3-Clause)
# Builds reproducibly on Windows (MSVC/Clang) and Linux (GCC/Clang) with zero network or runtime dependencies.

set(HWLOC_CORE_SOURCES
    src/base64.c
    src/bind.c
    src/bitmap.c
    src/components.c
    src/cpukinds.c
    src/diff.c
    src/distances.c
    src/memattrs.c
    src/misc.c
    src/pci-common.c
    src/shmem.c
    src/topology.c
    src/topology-noos.c
    src/topology-synthetic.c
    src/topology-x86.c
    src/topology-xml.c
    src/topology-xml-nolibxml.c
    src/traversal.c
)

if (WIN32)
    list(APPEND HWLOC_CORE_SOURCES src/topology-windows.c)
    set(HWLOC_PLATFORM_CONFIG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/config/windows")
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND HWLOC_CORE_SOURCES
        src/topology-linux.c
        src/topology-hardwired.c
    )
    set(HWLOC_PLATFORM_CONFIG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/config/linux")
else()
    set(HWLOC_PLATFORM_CONFIG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/config/linux")
endif()

add_library(hwloc STATIC ${HWLOC_CORE_SOURCES})

set_target_properties(hwloc PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_STANDARD 99
)

# Platform config directory MUST come before include/ so autogen/config.h and static-components.h resolve cleanly.
target_include_directories(hwloc
    PUBLIC
        "${HWLOC_PLATFORM_CONFIG_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_definitions(hwloc PRIVATE
    HWLOC_INSIDE_LIBHWLOC
    HWLOC_BUILD_STATIC=1
)

if (WIN32)
    target_compile_definitions(hwloc PRIVATE
        _CRT_SECURE_NO_WARNINGS
        _CRT_NONSTDC_NO_DEPRECATE
    )
    if (MSVC OR CMAKE_C_COMPILER_ID MATCHES "Clang")
        target_compile_options(hwloc PRIVATE /W0)
    endif()
else()
    target_compile_definitions(hwloc PRIVATE _GNU_SOURCE "RUNSTATEDIR=\"/run\"")
    target_compile_options(hwloc PRIVATE -w)
endif()
