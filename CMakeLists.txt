cmake_minimum_required(VERSION 3.20)
project(acn VERSION 0.1.0 LANGUAGES CXX)

# Only a top-level build builds the tests and installs by default; a project
# that pulls acn in with add_subdirectory or FetchContent gets the acn::acn
# target alone. (CMake 3.21's PROJECT_IS_TOP_LEVEL, spelled out for 3.20.)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(ACN_IS_TOP_LEVEL ON)
else()
    set(ACN_IS_TOP_LEVEL OFF)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(ACN_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

option(ACN_WITH_GMP "Build the BigInt backend against GMP" ON)
option(ACN_BUILD_TESTS "Build tests" ${ACN_IS_TOP_LEVEL})
option(ACN_BUILD_BENCH "Build benchmarks" OFF)
# ACN_STATS and ACN_SCALE_EXP_64 apply to the whole program: every target
# that uses acn::acn gets the same definitions (see config.hpp).
option(ACN_STATS "Enable instrumentation counters" OFF)
option(ACN_SCALE_EXP_64 "Use a 64-bit scale exponent k instead of a 32-bit one" OFF)
option(ACN_WERROR "Treat compiler warnings in the tests as errors" OFF)
option(ACN_INSTALL "Generate the install rules (headers and the CMake package)" ${ACN_IS_TOP_LEVEL})

include(GNUInstallDirs)

add_library(acn INTERFACE)
add_library(acn::acn ALIAS acn)
target_include_directories(acn INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(acn INTERFACE cxx_std_20)

if(ACN_STATS)
    target_compile_definitions(acn INTERFACE ACN_STATS=1)
endif()
if(ACN_SCALE_EXP_64)
    target_compile_definitions(acn INTERFACE ACN_SCALE_EXP_64=1)
endif()

if(ACN_WITH_GMP)
    list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
    find_package(GMP REQUIRED)
    target_link_libraries(acn INTERFACE GMP::GMP)
    target_compile_definitions(acn INTERFACE ACN_WITH_GMP=1)
endif()

if(ACN_INSTALL)
    include(CMakePackageConfigHelpers)
    set(ACN_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/acn"
        CACHE STRING "Where to install acn's CMake package files, relative to the prefix")

    install(TARGETS acn EXPORT acnTargets)
    install(DIRECTORY include/acn DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT acnTargets NAMESPACE acn:: DESTINATION ${ACN_INSTALL_CMAKEDIR})

    configure_package_config_file(cmake/acnConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/acnConfig.cmake
        INSTALL_DESTINATION ${ACN_INSTALL_CMAKEDIR})
    # Header-only: any architecture. 0.x: a new minor version may break the API.
    write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/acnConfigVersion.cmake
        COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/acnConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/acnConfigVersion.cmake
        DESTINATION ${ACN_INSTALL_CMAKEDIR})
    if(ACN_WITH_GMP)
        install(FILES cmake/FindGMP.cmake DESTINATION ${ACN_INSTALL_CMAKEDIR})
    endif()
endif()

if(ACN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(ACN_BUILD_BENCH)
    add_subdirectory(bench)
endif()
