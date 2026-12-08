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

# one executable per test file: each suite builds and runs on its own
foreach(name sparse cg least_squares reorder precond linexpr nullspace)
    add_executable(cgls_test_${name} test_${name}.cpp)
    target_link_libraries(cgls_test_${name} PRIVATE cgls::cgls Catch2::Catch2WithMain)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(cgls_test_${name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    catch_discover_tests(cgls_test_${name})
endforeach()
