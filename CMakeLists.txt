cmake_minimum_required(VERSION 3.20)
# xbeloader: run original Xbox XBEs natively on Linux x86-64, on the xboxrecomp
# runtime. One binary for every title; no per-game recompile.
project(xbeloader C)

# The Xbox 360 (xsdk toolchain, cmake/xeloader-toolchain.cmake)
# builds only the interpreter loader, in the guest-address-table model.
if(XSDK)
    set(XBOXRECOMP_GUEST_TABLE ON CACHE BOOL "" FORCE)
elseif(PS4)
    # PlayStation 4 (OpenOrbis toolchain), NV2A Vulkan over
    # PS4-OpenGNM/vulkan-ps4. Default: interpreter/JIT loader in the
    # guest-address-table model. XBELOADER_PS4_NATIVE: the title's x86 runs on
    # the CPU (32-bit selector 0x33) in the flat model, as on Linux; the loader
    # is a PRX above 4 GB behind a small stub eboot (ps4native/).
    option(XBELOADER_PS4_NATIVE "PS4: run titles natively (flat model, PRX)" OFF)
    if(XBELOADER_PS4_NATIVE)
        set(XBOXRECOMP_GUEST_TABLE OFF CACHE BOOL "" FORCE)
    else()
        set(XBOXRECOMP_GUEST_TABLE ON CACHE BOOL "" FORCE)
    endif()
    set(XBOXRECOMP_BUILD_D3D8 OFF CACHE BOOL "" FORCE)
elseif(WIN32)
    # Windows x64 (cmake/build-windows.sh, clang-cl): only the interpreter
    # loader, in the guest-address-table model -- the host CPU path needs
    # Linux (an LDT segment for FS, fsgsbase, signal wrapping).
    set(XBOXRECOMP_GUEST_TABLE ON CACHE BOOL "" FORCE)
elseif(NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"))
    message(FATAL_ERROR "xbeloader runs Xbox code on the host CPU: Linux x86-64 only")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX)
if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
endif()

# The guest owns the low 4 GB of the address space, so the host binary must
# be position independent and load above it: everything is built -fPIE and
# linked -pie, the runtime libraries included.
if(NOT XSDK AND NOT WIN32 AND NOT PS4)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

set(XBOXRECOMP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../xboxrecomp" CACHE PATH
    "Path to the xboxrecomp toolkit root directory")
if(PS4 AND XBELOADER_PS4_NATIVE)
    # FreeBSD signal numbers, flags and ucontext under OpenOrbis's musl
    # headers, for every TU (the runtime's fault handlers included); and PIC,
    # as all of it links into a PRX.
    add_compile_options("SHELL:-include ${XBOXRECOMP_DIR}/src/platform/orbis_signal_fix.h")
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
add_subdirectory(${XBOXRECOMP_DIR} ${CMAKE_BINARY_DIR}/xboxrecomp)

option(XBOXRECOMP_GUEST_TABLE "Guest memory through the address table (Xbox 360 model)" OFF)
if(PS4 AND XBELOADER_PS4_NATIVE)
    # Only the native loader: the interpreter targets below are table-model.
    add_subdirectory(ps4native)
    return()
elseif(NOT XBOXRECOMP_GUEST_TABLE)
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
# interpreter (cpu/core) instead of the host CPU -- the Xbox 360's CPU
# path, exercised on the PC against the same runtime. native_cpu.c is swapped
# for interp_cpu.c; nothing else changes.
# cpu/: the portable x86 interpreter (core/) and the JITs (jit/).
set(XB_CPU_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpu")
add_library(xb_interp_core STATIC
    ${XB_CPU_DIR}/core/x86.c ${XB_CPU_DIR}/core/x86_fpu.c ${XB_CPU_DIR}/core/x86_sse.c)
target_include_directories(xb_interp_core PUBLIC ${XB_CPU_DIR}/core)
# Guest VA == host address (the runtime's native layout); no fused
# multiply-adds, so x87/SSE results match the console bit for bit.
if(XBOXRECOMP_GUEST_TABLE)
    target_compile_definitions(xb_interp_core PUBLIC XB_GUEST_TABLE=1)
else()
    target_compile_definitions(xb_interp_core PUBLIC XB_GUEST_FLAT=1)
endif()
if(XSDK)
    target_compile_options(xb_interp_core PRIVATE -O2 -ffp-contract=off -fno-fast-math)
elseif(PS4)
    target_compile_options(xb_interp_core PRIVATE -O2 -msse2 -mfpmath=sse -ffp-contract=off -fno-fast-math)
elseif(WIN32)
    # clang-cl: SSE2 is the x64 baseline; no contraction, as above.
    target_compile_options(xb_interp_core PRIVATE /O2 -ffp-contract=off -fno-fast-math)
else()
    target_compile_options(xb_interp_core PRIVATE -O2 -g -msse2 -mfpmath=sse
        -ffp-contract=off -fno-fast-math)
endif()

add_executable(xbeloader-interp src/main.c src/interp_cpu.c)
target_link_libraries(xbeloader-interp PRIVATE xb_interp_core xboxrecomp)
if(XSDK)
    # the x86 -> PowerPC JIT (cpu/jit), tested on the PC under qemu-ppc
    target_sources(xbeloader-interp PRIVATE
        ${XB_CPU_DIR}/jit/jit.c
        ${XB_CPU_DIR}/jit/xdk_hooks.c)
    # The native hooks stand in for x86 float code: no fused multiply-adds, as
    # in the interpreter, or FFT/DCT results round differently on the console
    # (25 fmadds without this; bit-exact vs the x86 with it, tmp/overnight/hookcheck).
    set_source_files_properties(${XB_CPU_DIR}/jit/xdk_hooks.c PROPERTIES
        COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")
    target_include_directories(xbeloader-interp PRIVATE ${XB_CPU_DIR}/jit)
elseif(PS4)
    # x86-32 -> x86-64 JIT (cpu/jit/jit_x64.c) + shared XDK native hooks
    target_sources(xbeloader-interp PRIVATE
        ${XB_CPU_DIR}/jit/jit_x64.c
        ${XB_CPU_DIR}/jit/xdk_hooks.c)
    set_source_files_properties(${XB_CPU_DIR}/jit/xdk_hooks.c PROPERTIES
        COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")
    target_include_directories(xbeloader-interp PRIVATE ${XB_CPU_DIR}/jit)
endif()
target_include_directories(xbeloader-interp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${XBOXRECOMP_DIR}/include
    ${XBOXRECOMP_DIR}/src
    ${XBOXRECOMP_DIR}/src/kernel
)
if(WIN32)
    target_compile_options(xbeloader-interp PRIVATE /O2 /Z7)
else()
    target_compile_options(xbeloader-interp PRIVATE -O2 -g)
endif()
if(XSDK)
    # The 360's executable: an xsdk ELF, packed as a XEX.
    set_target_properties(xbeloader-interp PROPERTIES OUTPUT_NAME xeloader SUFFIX ".elf")
    xsdk_add_xex(xbeloader-interp NAME "xeloader")
elseif(PS4)
    # PlayStation 4: OpenOrbis ELF converted into eboot.bin (FSELF).
    set_target_properties(xbeloader-interp PROPERTIES OUTPUT_NAME xbeloader SUFFIX ".elf")
    if(COMMAND ps4_add_fself)
        ps4_add_fself(xbeloader-interp)
    endif()
elseif(WIN32)
    # The Windows build is the only loader there; called xbeloader.exe.
    set_target_properties(xbeloader-interp PROPERTIES OUTPUT_NAME xbeloader)
else()
    target_link_options(xbeloader-interp PRIVATE -pie)
endif()
set_target_properties(xbeloader-interp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")
if(PS4)
    # The same loader as a library for a front end to link in (Theseus on the
    # PS4 runs games inside its own app): main becomes xbeloader_main.
    add_library(xbeloader_embed STATIC src/main.c src/interp_cpu.c
        ${XB_CPU_DIR}/jit/jit_x64.c
        ${XB_CPU_DIR}/jit/xdk_hooks.c)
    target_compile_definitions(xbeloader_embed PRIVATE main=xbeloader_main XBELOADER_EMBEDDED=1)
    target_include_directories(xbeloader_embed PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${XB_CPU_DIR}/jit
        ${XBOXRECOMP_DIR}/include
        ${XBOXRECOMP_DIR}/src
        ${XBOXRECOMP_DIR}/src/kernel
    )
    target_link_libraries(xbeloader_embed PRIVATE xb_interp_core xboxrecomp)
    target_compile_options(xbeloader_embed PRIVATE -O2 -g)
endif()
if(XBOXRECOMP_GUEST_TABLE AND NOT XSDK AND NOT WIN32 AND NOT PS4)
    # The table-model build that tests the 360's memory layout on the PC.
    set_target_properties(xbeloader-interp PROPERTIES OUTPUT_NAME xbeloader-interp-table)
endif()

# CPU tests (Linux PC): the interpreter on its own 64 MB guest RAM model.
#   x86_test     differential test against the real CPU (32-bit build);
#                writes the vectors x86_replay and jit/qemu/check.sh replay
#   x86_replay   replays those vectors through the interpreter
#   x86_lock_test  LOCK-prefix atomicity across threads
if(NOT XSDK AND NOT WIN32 AND NOT PS4 AND NOT XBOXRECOMP_GUEST_TABLE)
    set(XB_CORE_SRC ${XB_CPU_DIR}/core/x86.c ${XB_CPU_DIR}/core/x86_fpu.c
        ${XB_CPU_DIR}/core/x86_sse.c ${XB_CPU_DIR}/core/x86_vec.c ${XB_CPU_DIR}/core/guest.c)
    add_library(xb_test_core STATIC ${XB_CORE_SRC})
    target_include_directories(xb_test_core PUBLIC ${XB_CPU_DIR}/core)
    target_compile_options(xb_test_core PRIVATE -O2 -ffp-contract=off -fno-fast-math)
    target_link_libraries(xb_test_core PUBLIC m)
    set_target_properties(xb_test_core PROPERTIES POSITION_INDEPENDENT_CODE OFF)
    add_executable(x86_replay ${XB_CPU_DIR}/host/x86_replay.c)
    target_link_libraries(x86_replay PRIVATE xb_test_core)
    add_executable(x86_lock_test ${XB_CPU_DIR}/host/x86_lock_test.c)
    target_link_libraries(x86_lock_test PRIVATE xb_test_core pthread)
    add_executable(x86_test ${XB_CPU_DIR}/host/x86_test.c ${XB_CORE_SRC})
    target_include_directories(x86_test PRIVATE ${XB_CPU_DIR}/core)
    target_compile_options(x86_test PRIVATE -m32 -O1 -g -Wall -Wno-unused-function
        -msse2 -mfpmath=sse -ffp-contract=off)
    target_link_libraries(x86_test PRIVATE m)
    target_link_options(x86_test PRIVATE -m32 -no-pie)
    set_target_properties(x86_test PROPERTIES POSITION_INDEPENDENT_CODE OFF)
endif()
