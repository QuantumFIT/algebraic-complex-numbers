find_package(Catch2 2 REQUIRED)
include(Catch)

add_library(acn_test_main OBJECT test_main.cpp)
target_link_libraries(acn_test_main PUBLIC acn::acn Catch2::Catch2)

# Warning flags of every test target; ACN_WERROR (on in CI) makes them errors.
# -Wconversion covers the headers through the tests that instantiate them.
set(ACN_TEST_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
if(ACN_WERROR)
    list(APPEND ACN_TEST_WARNINGS -Werror)
endif()

function(acn_add_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE acn::acn Catch2::Catch2 acn_test_main)
    target_compile_options(${name} PRIVATE ${ACN_TEST_WARNINGS})
    catch_discover_tests(${name})
endfunction()

acn_add_test(test_config)
acn_add_test(test_int_backend)
acn_add_test(test_concepts)
acn_add_test(test_i128)
acn_add_test(test_ring)
acn_add_test(test_canonical)
acn_add_test(test_static)
acn_add_test(test_dynamic)
acn_add_test(test_convert)
acn_add_test(test_divide)
acn_add_test(test_format)
# Replaces the global operator new to bound the decoders' allocations.
acn_add_test(test_format_untrusted)
acn_add_test(test_interval)
# test_interval builds the shared root table from several threads at once.
find_package(Threads REQUIRED)
target_link_libraries(test_interval PRIVATE Threads::Threads)
acn_add_test(test_matrix)
acn_add_test(test_gates)
acn_add_test(test_circuits)
acn_add_test(test_echelon)
acn_add_test(test_scale_exp)
acn_add_test(test_kernels)
# Replaces the global operator new to count allocations and inject
# std::bad_alloc, so it is its own executable.
acn_add_test(test_alloc)
target_link_libraries(test_alloc PRIVATE Threads::Threads)

# The same scale-exponent tests with a 64-bit ScaleExp. A separate
# executable: ACN_SCALE_EXP_64 changes every type, so it cannot be mixed
# with other acn TUs in one program (test_main.cpp includes only Catch2).
add_executable(test_scale_exp64 test_scale_exp.cpp)
target_link_libraries(test_scale_exp64 PRIVATE acn::acn Catch2::Catch2 acn_test_main)
target_compile_definitions(test_scale_exp64 PRIVATE ACN_SCALE_EXP_64)
target_compile_options(test_scale_exp64 PRIVATE ${ACN_TEST_WARNINGS})
catch_discover_tests(test_scale_exp64 TEST_SUFFIX " (ScaleExp=i64)")

# test_concepts with GNU extensions as well (CMake's default for consumers),
# where libstdc++ treats __int128 as an integer type: Checked<i128> must
# satisfy IntBackend in both modes (#22). test_main.cpp includes only Catch2.
add_executable(test_concepts_gnu test_concepts.cpp)
target_link_libraries(test_concepts_gnu PRIVATE acn::acn Catch2::Catch2 acn_test_main)
set_target_properties(test_concepts_gnu PROPERTIES CXX_EXTENSIONS ON)
target_compile_options(test_concepts_gnu PRIVATE ${ACN_TEST_WARNINGS})
catch_discover_tests(test_concepts_gnu TEST_SUFFIX " (gnu++20)")

# The decoders' tests and fuzzing with a 64-bit ScaleExp as well, since the
# k they accept depends on its width.
add_executable(test_format_untrusted64 test_format_untrusted.cpp)
target_link_libraries(test_format_untrusted64 PRIVATE acn::acn Catch2::Catch2 acn_test_main)
target_compile_definitions(test_format_untrusted64 PRIVATE ACN_SCALE_EXP_64)
target_compile_options(test_format_untrusted64 PRIVATE ${ACN_TEST_WARNINGS})
catch_discover_tests(test_format_untrusted64 TEST_SUFFIX " (ScaleExp=i64)")

# ACN_STATS and ACN_SCALE_EXP_64 are program-wide (#38): TUs compiled with
# different settings must not link together. odr/odr_main.cpp and
# odr/odr_other.cpp exchange an acn::Acn through a function. These targets
# set the definitions themselves instead of taking them from acn::acn.
function(acn_add_odr_object name)
    add_library(${name} OBJECT odr/odr_other.cpp)
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_compile_definitions(${name} PRIVATE ${ARGN})
    target_compile_options(${name} PRIVATE ${ACN_TEST_WARNINGS})
endfunction()
function(acn_add_odr_program name objects)
    add_executable(${name} odr/odr_main.cpp $<TARGET_OBJECTS:${objects}>)
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_compile_definitions(${name} PRIVATE ${ARGN})
    target_compile_options(${name} PRIVATE ${ACN_TEST_WARNINGS})
endfunction()
acn_add_odr_object(odr_other_plain ACN_STATS=0)
acn_add_odr_object(odr_other_stats ACN_STATS=1)
# Equal settings link and count correctly.
acn_add_odr_program(odr_same_plain odr_other_plain ACN_STATS=0)
acn_add_odr_program(odr_same_stats odr_other_stats ACN_STATS=1)
add_test(NAME odr_same_settings_link COMMAND odr_same_plain)
add_test(NAME odr_same_stats_settings_link COMMAND odr_same_stats)
# Different settings: built only by the tests below, which expect the link
# to fail with add_elsewhere undefined.
acn_add_odr_program(odr_mixed_stats odr_other_plain ACN_STATS=1)
acn_add_odr_program(odr_mixed_scale_exp odr_other_plain ACN_STATS=0 ACN_SCALE_EXP_64)
foreach(program IN ITEMS odr_mixed_stats odr_mixed_scale_exp)
    set_target_properties(${program} PROPERTIES EXCLUDE_FROM_ALL ON EXCLUDE_FROM_DEFAULT_BUILD ON)
    add_test(NAME ${program}_fails_to_link
        COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${program} --config $<CONFIG>)
    set_tests_properties(${program}_fails_to_link PROPERTIES
        PASS_REGULAR_EXPRESSION "ndefined (reference to|symbol).*add_elsewhere"
        # Both run the build tool in this build tree.
        RESOURCE_LOCK acn_build_tree)
endforeach()

# AcnDyn arithmetic in destructors that run after the thread's scratch
# buffers were released (#31). Plain executable: one check runs after main
# returns; see scratch_exit.cpp.
add_executable(scratch_exit scratch_exit.cpp)
target_link_libraries(scratch_exit PRIVATE acn::acn Threads::Threads)
target_compile_options(scratch_exit PRIVATE ${ACN_TEST_WARNINGS})
add_test(NAME scratch_exit COMMAND scratch_exit)
set_tests_properties(scratch_exit PROPERTIES
    PASS_REGULAR_EXPRESSION "scratch_exit: thread exit ok[^\r\n]*[\r\n]+scratch_exit: static destruction ok"
    FAIL_REGULAR_EXPRESSION "FAILED|Sanitizer|runtime error")

# ACN_REQUIRE's no-exceptions path: prints the message and aborts. Plain
# executable (no Catch2, which needs exceptions); see require_abort.cpp.
add_executable(require_abort require_abort.cpp)
target_link_libraries(require_abort PRIVATE acn::acn)
target_compile_options(require_abort PRIVATE -fno-exceptions ${ACN_TEST_WARNINGS})
add_test(NAME require_abort COMMAND require_abort)
set_tests_properties(require_abort PROPERTIES
    PASS_REGULAR_EXPRESSION "acn: ACN_REQUIRE abort path[\r\n]+caught SIGABRT"
    FAIL_REGULAR_EXPRESSION "ACN_REQUIRE returned")

# ACN_ASSERT with -DNDEBUG -DACN_DEBUG=1 (in every build type): ACN_DEBUG
# alone decides whether it runs. Plain executable; see assert_abort.cpp.
add_executable(assert_abort assert_abort.cpp)
target_link_libraries(assert_abort PRIVATE acn::acn)
target_compile_definitions(assert_abort PRIVATE NDEBUG ACN_DEBUG=1)
target_compile_options(assert_abort PRIVATE ${ACN_TEST_WARNINGS})
add_test(NAME assert_abort COMMAND assert_abort)
set_tests_properties(assert_abort PROPERTIES
    PASS_REGULAR_EXPRESSION "assert_abort\\.cpp:[0-9]+: main: Assertion `holds && \"ACN_ASSERT abort path\"' failed\\.[\r\n]+caught SIGABRT"
    FAIL_REGULAR_EXPRESSION "ACN_ASSERT returned")

# test_config with ACN_DEBUG set by the build, which config.hpp keeps
# whatever NDEBUG says: ACN_DEBUG=0 goes against the default in a Debug
# build, NDEBUG with ACN_DEBUG=1 in every build.
foreach(value 0 1)
    add_executable(test_config_acn_debug_${value} test_config.cpp)
    target_link_libraries(test_config_acn_debug_${value} PRIVATE acn::acn Catch2::Catch2 acn_test_main)
    target_compile_options(test_config_acn_debug_${value} PRIVATE ${ACN_TEST_WARNINGS})
    catch_discover_tests(test_config_acn_debug_${value} TEST_SUFFIX " (ACN_DEBUG=${value})")
endforeach()
target_compile_definitions(test_config_acn_debug_0 PRIVATE ACN_DEBUG=0 ACN_TEST_EXPECTED_DEBUG=0)
target_compile_definitions(test_config_acn_debug_1 PRIVATE NDEBUG ACN_DEBUG=1 ACN_TEST_EXPECTED_DEBUG=1)

if(ACN_WITH_GMP)
    acn_add_test(test_bigint)
    acn_add_test(test_overflow)
    acn_add_test(test_boundary)

    # tests/reference: PLAN.md §9.5's independent oracle. BigInt-based
    # throughout, so it only exists when GMP is available, same as the
    # rest of the BigInt-gated tests.
    add_library(acn_reference_oracle OBJECT reference/reference.cpp)
    target_link_libraries(acn_reference_oracle PUBLIC acn::acn)
    target_compile_options(acn_reference_oracle PRIVATE ${ACN_TEST_WARNINGS})

    add_executable(test_reference_oracle test_reference_oracle.cpp)
    target_link_libraries(test_reference_oracle PRIVATE acn::acn Catch2::Catch2 acn_test_main acn_reference_oracle)
    target_include_directories(test_reference_oracle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/reference)
    target_compile_options(test_reference_oracle PRIVATE ${ACN_TEST_WARNINGS})
    catch_discover_tests(test_reference_oracle)
endif()

# to_interval against an MPFR reference. MPFR is optional (libmpfr-dev):
# without it the test is not built.
find_library(MPFR_LIBRARY mpfr)
find_library(MPFR_GMP_LIBRARY gmp)
find_path(MPFR_INCLUDE_DIR mpfr.h)
if(MPFR_LIBRARY AND MPFR_GMP_LIBRARY AND MPFR_INCLUDE_DIR)
    acn_add_test(test_interval_mpfr)
    target_include_directories(test_interval_mpfr PRIVATE ${MPFR_INCLUDE_DIR})
    target_link_libraries(test_interval_mpfr PRIVATE ${MPFR_LIBRARY} ${MPFR_GMP_LIBRARY})
else()
    message(STATUS "MPFR not found: test_interval_mpfr is not built")
endif()

if(ACN_STATS)
    acn_add_test(test_stats)
endif()

# acn as a dependency of another CMake project (#26), both ways README.md
# describes: add_subdirectory, and find_package after cmake --install (see
# consumer/run.cmake). The second needs this build's install rules.
set(acn_consumer_modes subdirectory)
if(ACN_INSTALL)
    list(APPEND acn_consumer_modes package)
endif()
foreach(mode IN LISTS acn_consumer_modes)
    add_test(NAME cmake_consumer_${mode}
        COMMAND ${CMAKE_COMMAND}
            "-DMODE=${mode}"
            "-DACN_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
            "-DACN_BINARY_DIR=${PROJECT_BINARY_DIR}"
            "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/consumer-${mode}"
            "-DGENERATOR=${CMAKE_GENERATOR}"
            "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DBUILD_TYPE=$<CONFIG>"
            "-DACN_WITH_GMP=${ACN_WITH_GMP}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/consumer/run.cmake")
endforeach()

# Every public header compiles on its own (PLAN.md §0, #24). One generated
# TU per header includes it first, and twice (#pragma once), then the
# usage in self_contained/<name>.inc if there is one: including a header
# instantiates none of its templates, and that is where a declaration that
# only another header provides goes missing. Compiled with the tests,
# never linked.
file(GLOB acn_public_headers RELATIVE "${PROJECT_SOURCE_DIR}/include" CONFIGURE_DEPENDS
     "${PROJECT_SOURCE_DIR}/include/acn/*.hpp")
file(GLOB acn_header_usages CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/self_contained/*.inc")
set(acn_self_contained_sources "")
foreach(header IN LISTS acn_public_headers)
    get_filename_component(name "${header}" NAME_WE)
    if(NOT ACN_WITH_GMP AND name MATCHES "^(bigint|convert)$")
        continue()  # these two need GMP
    endif()
    set(content "// Generated by tests/CMakeLists.txt: ${header} compiles on its own.\n")
    string(APPEND content "#include \"${header}\"\n#include \"${header}\"\n")
    if("${CMAKE_CURRENT_SOURCE_DIR}/self_contained/${name}.inc" IN_LIST acn_header_usages)
        string(APPEND content "#include \"self_contained/${name}.inc\"\n")
    endif()
    set(source "${CMAKE_CURRENT_BINARY_DIR}/self_contained/${name}.cpp")
    file(CONFIGURE OUTPUT "${source}" CONTENT "${content}" @ONLY)  # rewritten only on change
    list(APPEND acn_self_contained_sources "${source}")
endforeach()
add_library(acn_self_contained OBJECT ${acn_self_contained_sources})
target_link_libraries(acn_self_contained PRIVATE acn::acn)
target_include_directories(acn_self_contained PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(acn_self_contained PRIVATE ${ACN_TEST_WARNINGS})

# README.md's C++ examples compile (#25): one TU per ```cpp block, with the
# tests' warnings, never linked. A block that uses BigInt needs GMP.
file(READ "${PROJECT_SOURCE_DIR}/README.md" acn_readme)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/README.md")
set(acn_readme_sources "")
set(acn_readme_index 0)
while(TRUE)
    string(FIND "${acn_readme}" "```cpp\n" start)
    if(start EQUAL -1)
        break()
    endif()
    math(EXPR start "${start} + 7")
    string(SUBSTRING "${acn_readme}" ${start} -1 acn_readme)
    string(FIND "${acn_readme}" "```" end)
    string(SUBSTRING "${acn_readme}" 0 ${end} snippet)
    math(EXPR end "${end} + 3")
    string(SUBSTRING "${acn_readme}" ${end} -1 acn_readme)
    math(EXPR acn_readme_index "${acn_readme_index} + 1")
    if(NOT ACN_WITH_GMP AND snippet MATCHES "BigInt")
        continue()
    endif()
    set(source "${CMAKE_CURRENT_BINARY_DIR}/readme/snippet_${acn_readme_index}.cpp")
    file(CONFIGURE OUTPUT "${source}" CONTENT "// Generated from README.md by tests/CMakeLists.txt.\n${snippet}" @ONLY)
    list(APPEND acn_readme_sources "${source}")
endwhile()
add_library(acn_readme_snippets OBJECT ${acn_readme_sources})
target_link_libraries(acn_readme_snippets PRIVATE acn::acn)
target_compile_options(acn_readme_snippets PRIVATE ${ACN_TEST_WARNINGS})
