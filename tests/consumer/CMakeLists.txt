# A project that uses acn the two ways README.md describes (#26), built by
# the cmake_consumer_* tests (see run.cmake) and by the consumer CI job:
#   -DACN_CONSUMER_MODE=subdirectory -DACN_SOURCE_DIR=<acn source tree>
#   -DACN_CONSUMER_MODE=package      -DCMAKE_PREFIX_PATH=<acn install prefix>
cmake_minimum_required(VERSION 3.20)
project(acn_consumer CXX)

set(ACN_CONSUMER_MODE "subdirectory" CACHE STRING "How to get acn: subdirectory or package")
if(ACN_CONSUMER_MODE STREQUAL "subdirectory")
    add_subdirectory("${ACN_SOURCE_DIR}" acn)
elseif(ACN_CONSUMER_MODE STREQUAL "package")
    find_package(acn 0.1 CONFIG REQUIRED)
else()
    message(FATAL_ERROR "ACN_CONSUMER_MODE must be subdirectory or package, not '${ACN_CONSUMER_MODE}'")
endif()

add_executable(acn_consumer main.cpp)
target_link_libraries(acn_consumer PRIVATE acn::acn)

# Where the executable is, for run.cmake: a multi-config generator (Ninja
# Multi-Config, Visual Studio, Xcode) puts it in a per-configuration
# directory, not in the build directory itself.
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/acn_consumer_path_$<CONFIG>.txt"
     CONTENT "$<TARGET_FILE:acn_consumer>")
