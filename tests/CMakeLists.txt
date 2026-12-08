# Use an installed Catch2 v3 if there is one, otherwise download it.
find_package(Catch2 3 QUIET)
if(NOT Catch2_FOUND)
    include(FetchContent)
    FetchContent_Declare(Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.16.1
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(Catch2)
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
endif()
include(Catch)

add_executable(cgls_tests
    test_sparse.cpp
    test_cg.cpp
    test_least_squares.cpp
    test_reorder.cpp
    test_precond.cpp
    test_linexpr.cpp)
target_link_libraries(cgls_tests PRIVATE cgls::cgls Catch2::Catch2WithMain)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(cgls_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

catch_discover_tests(cgls_tests)
