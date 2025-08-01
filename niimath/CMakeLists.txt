cmake_minimum_required(VERSION 3.15)

# Get Python include directories and libraries
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# Find numpy headers
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import numpy; print(numpy.get_include())"
    OUTPUT_VARIABLE NUMPY_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

# Find existing niimath source files
set(NIIMATH_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src")

# Define source files needed for the extension
set(NIIMATH_CORE_SRCS
    ${NIIMATH_SRC_DIR}/core.c
    ${NIIMATH_SRC_DIR}/core32.c
    ${NIIMATH_SRC_DIR}/niftilib/nifti2_io.c
    ${NIIMATH_SRC_DIR}/znzlib/znzlib.c
    ${NIIMATH_SRC_DIR}/base64.c
    ${NIIMATH_SRC_DIR}/bw.c
    ${NIIMATH_SRC_DIR}/tensor.c
    ${NIIMATH_SRC_DIR}/bwlabel.c
    ${NIIMATH_SRC_DIR}/fdr.c
    ${NIIMATH_SRC_DIR}/meshify.c
    ${NIIMATH_SRC_DIR}/quadric.c
    ${NIIMATH_SRC_DIR}/radixsort.c
    ${NIIMATH_SRC_DIR}/conform.c
    ${NIIMATH_SRC_DIR}/oldcubes.c
)

# Check if 64-bit support should be included
if(EXISTS "${NIIMATH_SRC_DIR}/core64.c")
    list(APPEND NIIMATH_CORE_SRCS ${NIIMATH_SRC_DIR}/core64.c)
    add_definitions(-DHAVE_64BITS)
endif()

# Create Python extension module
Python_add_library(niimath_c MODULE niimath_c.c ${NIIMATH_CORE_SRCS})

# Set target properties
target_include_directories(niimath_c PRIVATE
    ${NUMPY_INCLUDE_DIR}
    ${NIIMATH_SRC_DIR}
    ${NIIMATH_SRC_DIR}/niftilib
    ${NIIMATH_SRC_DIR}/znzlib
)

# Add preprocessor definitions to match niimath build
target_compile_definitions(niimath_c PRIVATE
    -DFSLSTYLE
    -DPIGZ
    -DREJECT_COMPLEX
    -DHAVE_BUTTERWORTH
    -DHAVE_FORMATS
    -DHAVE_TENSOR
    -DNII2MESH
    -DHAVE_CONFORM
    -DUSE_CLASSIC_CUBES
)

# Try to find zlib
find_package(ZLIB)
if(ZLIB_FOUND)
    target_compile_definitions(niimath_c PRIVATE -DHAVE_ZLIB)
    target_include_directories(niimath_c PRIVATE ${ZLIB_INCLUDE_DIRS})
    target_link_libraries(niimath_c PRIVATE ${ZLIB_LIBRARIES})
endif()

# Link math library on Unix
if(NOT WIN32)
    target_link_libraries(niimath_c PRIVATE m)
endif()

# Set C standard
set_property(TARGET niimath_c PROPERTY C_STANDARD 99)

# Compiler-specific flags
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(niimath_c PRIVATE -Wall -Wextra -O3)
endif()

# OpenMP support
find_package(OpenMP)
if(OpenMP_C_FOUND)
    target_link_libraries(niimath_c PRIVATE OpenMP::OpenMP_C)
endif()

# Install the extension
install(TARGETS niimath_c DESTINATION niimath)