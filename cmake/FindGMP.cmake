# FindGMP: the GMP C library, as the imported target GMP::GMP.
#
# Sets GMP_FOUND. GMP_INCLUDE_DIR (where gmp.h is) and GMP_LIBRARY are
# cache entries, so a GMP outside the default search paths can be given
# directly or found through CMAKE_PREFIX_PATH. Installed next to
# acnConfig.cmake, which uses it to find GMP for projects that use an
# installed acn.

find_path(GMP_INCLUDE_DIR gmp.h)
find_library(GMP_LIBRARY gmp)
mark_as_advanced(GMP_INCLUDE_DIR GMP_LIBRARY)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(GMP REQUIRED_VARS GMP_LIBRARY GMP_INCLUDE_DIR)

if(GMP_FOUND AND NOT TARGET GMP::GMP)
    add_library(GMP::GMP UNKNOWN IMPORTED)
    set_target_properties(GMP::GMP PROPERTIES
        IMPORTED_LOCATION "${GMP_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${GMP_INCLUDE_DIR}")
endif()
