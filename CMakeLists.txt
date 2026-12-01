cmake_minimum_required(VERSION 3.20)
# xbeloader: run original Xbox XBEs natively on Linux x86-64, on the xboxrecomp
# runtime. One binary for every title; no per-game recompile.
project(xbeloader C)

# The Xbox 360 (xsdk toolchain, xbox360/cmake/xeloader-toolchain.cmake)
# builds only the interpreter loader, in the guest-address-table model.
if(XSDK)
    set(XBOXRECOMP_GUEST_TABLE ON CACHE BOOL "" FORCE)
elseif(NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"))
    message(FATAL_ERROR "xbeloader runs Xbox code on the host CPU: Linux x86-64 only")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX)

# The guest owns the low 4 GB of the address space, so the host binary must
# be position independent and load above it: everything is built -fPIE and
# linked -pie, the runtime libraries included.
if(NOT XSDK)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

set(XBOXRECOMP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../xboxrecomp" CACHE PATH
    "Path to the xboxrecomp toolkit root directory")
add_subdirectory(${XBOXRECOMP_DIR} ${CMAKE_BINARY_DIR}/xboxrecomp)

option(XBOXRECOMP_GUEST_TABLE "Guest memory through the address table (Xbox 360 model)" OFF)
if(NOT XBOXRECOMP_GUEST_TABLE)
add_executable(xbeloader src/main.c src/native_cpu.c)
target_link_libraries(xbeloader PRIVATE xboxrecomp)
target_include_directories(xbeloader PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${XBOXRECOMP_DIR}/include
    ${XBOXRECOMP_DIR}/src
    ${XBOXRECOMP_DIR}/src/kernel
)
# fsgsbase: the gates and the signal wrapper use rd/wrfsbase and rd/wrgsbase.
# No stack protector: the signal wrapper runs before the host fs base is back.
target_compile_options(xbeloader PRIVATE -O2 -g -mfsgsbase -fno-stack-protector)
target_link_options(xbeloader PRIVATE -pie -Wl,--wrap=sigaction)
set_target_properties(xbeloader PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")
endif()

# xbeloader-interp: the same loader with the title's x86 run by the portable
# interpreter (xbox360/core) instead of the host CPU -- the Xbox 360's CPU
# path, exercised on the PC against the same runtime. native_cpu.c is swapped
# for interp_cpu.c; nothing else changes.
set(XB360_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../xbox360/core" CACHE PATH
    "Path to the portable x86 interpreter (xbox360/core)")
add_library(xb_interp_core STATIC
    ${XB360_CORE_DIR}/x86.c ${XB360_CORE_DIR}/x86_fpu.c ${XB360_CORE_DIR}/x86_sse.c)
target_include_directories(xb_interp_core PUBLIC ${XB360_CORE_DIR})
# Guest VA == host address (the runtime's native layout); no fused
# multiply-adds, so x87/SSE results match the console bit for bit.
if(XBOXRECOMP_GUEST_TABLE)
    target_compile_definitions(xb_interp_core PUBLIC XB_GUEST_TABLE=1)
else()
    target_compile_definitions(xb_interp_core PUBLIC XB_GUEST_FLAT=1)
endif()
if(XSDK)
    target_compile_options(xb_interp_core PRIVATE -O2 -ffp-contract=off -fno-fast-math)
else()
    target_compile_options(xb_interp_core PRIVATE -O2 -g -msse2 -mfpmath=sse
        -ffp-contract=off -fno-fast-math)
endif()

add_executable(xbeloader-interp src/main.c src/interp_cpu.c)
target_link_libraries(xbeloader-interp PRIVATE xb_interp_core xboxrecomp)
if(XSDK)
    # the x86 -> PowerPC JIT (xbox360/jit), tested on the PC under qemu-ppc
    target_sources(xbeloader-interp PRIVATE ${XB360_CORE_DIR}/../jit/jit.c)
    target_include_directories(xbeloader-interp PRIVATE ${XB360_CORE_DIR}/../jit)
endif()
target_include_directories(xbeloader-interp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${XBOXRECOMP_DIR}/include
    ${XBOXRECOMP_DIR}/src
    ${XBOXRECOMP_DIR}/src/kernel
)
target_compile_options(xbeloader-interp PRIVATE -O2 -g)
if(XSDK)
    # The 360's executable: an xsdk ELF, packed as a XEX.
    set_target_properties(xbeloader-interp PROPERTIES OUTPUT_NAME xeloader SUFFIX ".elf")
    xsdk_add_xex(xbeloader-interp NAME "xeloader")
else()
    target_link_options(xbeloader-interp PRIVATE -pie)
endif()
set_target_properties(xbeloader-interp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")
if(XBOXRECOMP_GUEST_TABLE AND NOT XSDK)
    # The table-model build that tests the 360's memory layout on the PC.
    set_target_properties(xbeloader-interp PROPERTIES OUTPUT_NAME xbeloader-interp-table)
endif()
