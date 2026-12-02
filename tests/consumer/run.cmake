# Configures, builds and runs tests/consumer against this acn tree, as a
# project without Catch2 would (CMAKE_DISABLE_FIND_PACKAGE_Catch2). Run in
# script mode (cmake -P) by the cmake_consumer_* tests:
#   MODE=subdirectory: add_subdirectory(ACN_SOURCE_DIR)
#   MODE=package: cmake --install ACN_BINARY_DIR into a fresh prefix, then
#                 find_package(acn) from there
# WORK_DIR is wiped first; GENERATOR, CXX_COMPILER, BUILD_TYPE and
# ACN_WITH_GMP are those of the build running the test.

foreach(var MODE ACN_SOURCE_DIR ACN_BINARY_DIR WORK_DIR GENERATOR CXX_COMPILER BUILD_TYPE ACN_WITH_GMP)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "run.cmake: ${var} is not set")
    endif()
endforeach()

function(run)
    execute_process(COMMAND ${ARGV} RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        string(REPLACE ";" " " command "${ARGV}")
        message(FATAL_ERROR "failed (${result}): ${command}")
    endif()
endfunction()

file(REMOVE_RECURSE "${WORK_DIR}")
set(configure_args
    -S "${CMAKE_CURRENT_LIST_DIR}" -B "${WORK_DIR}/build" -G "${GENERATOR}"
    "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}" "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
    -DCMAKE_DISABLE_FIND_PACKAGE_Catch2=ON "-DACN_CONSUMER_MODE=${MODE}")
if(MODE STREQUAL "subdirectory")
    list(APPEND configure_args "-DACN_SOURCE_DIR=${ACN_SOURCE_DIR}" "-DACN_WITH_GMP=${ACN_WITH_GMP}")
elseif(MODE STREQUAL "package")
    run(${CMAKE_COMMAND} --install "${ACN_BINARY_DIR}" --prefix "${WORK_DIR}/prefix" --config "${BUILD_TYPE}")
    list(APPEND configure_args "-DCMAKE_PREFIX_PATH=${WORK_DIR}/prefix")
else()
    message(FATAL_ERROR "run.cmake: MODE must be subdirectory or package")
endif()

run(${CMAKE_COMMAND} ${configure_args})
run(${CMAKE_COMMAND} --build "${WORK_DIR}/build" --config "${BUILD_TYPE}")
# The executable's path for BUILD_TYPE, which tests/consumer/CMakeLists.txt
# writes: with a multi-config generator it is in a per-configuration
# directory.
file(READ "${WORK_DIR}/build/acn_consumer_path_${BUILD_TYPE}.txt" consumer)
run("${consumer}")
