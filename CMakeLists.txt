cmake_minimum_required(VERSION 3.20)
project(cgls VERSION 0.1.0 LANGUAGES CXX)

add_library(cgls INTERFACE)
add_library(cgls::cgls ALIAS cgls)

target_include_directories(cgls INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
target_compile_features(cgls INTERFACE cxx_std_20)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(cgls INTERFACE OpenMP::OpenMP_CXX)
endif()

option(CGLS_BUILD_TESTS "Build the cgls unit tests" ${PROJECT_IS_TOP_LEVEL})
if(CGLS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

