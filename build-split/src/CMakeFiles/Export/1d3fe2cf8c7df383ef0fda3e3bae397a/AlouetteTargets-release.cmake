#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "alouette::core" for configuration "Release"
set_property(TARGET alouette::core APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(alouette::core PROPERTIES
  IMPORTED_LINK_INTERFACE_LANGUAGES_RELEASE "CXX"
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/libalouette_core.a"
  )

list(APPEND _cmake_import_check_targets alouette::core )
list(APPEND _cmake_import_check_files_for_alouette::core "${_IMPORT_PREFIX}/lib/libalouette_core.a" )

# Import target "alouette::alouette" for configuration "Release"
set_property(TARGET alouette::alouette APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(alouette::alouette PROPERTIES
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/bin/alouette"
  )

list(APPEND _cmake_import_check_targets alouette::alouette )
list(APPEND _cmake_import_check_files_for_alouette::alouette "${_IMPORT_PREFIX}/bin/alouette" )

# Import target "alouette::alouette_offline_batch" for configuration "Release"
set_property(TARGET alouette::alouette_offline_batch APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(alouette::alouette_offline_batch PROPERTIES
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/bin/alouette_offline_batch"
  )

list(APPEND _cmake_import_check_targets alouette::alouette_offline_batch )
list(APPEND _cmake_import_check_files_for_alouette::alouette_offline_batch "${_IMPORT_PREFIX}/bin/alouette_offline_batch" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
