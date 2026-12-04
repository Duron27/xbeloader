# OG Xbox emulator for the 360. One portable core, two front ends:
#   PC reference:  cmake -S . -B build-host && cmake --build build-host
#   360 XEX:       cmake -S . -B build-xenon -DCMAKE_TOOLCHAIN_FILE=<xsdk>/cmake/xsdk.cmake && cmake --build build-xenon
cmake_minimum_required(VERSION 3.25)
project(xbox360 C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_EXTENSIONS ON)

add_library(xbcore STATIC
	core/guest.c core/xbe.c core/xbe_report.c
	core/x86.c core/x86_fpu.c core/x86_sse.c core/x86_vec.c
	core/xk.c core/xk_mem.c core/xk_calls.c core/xk_file.c core/xk_mmio.c
	core/nv2a_pgraph.c core/nv2a_vsh_interp.c core/xk_ordinals.c)
# the host must not fuse x86 multiplies and adds (PowerPC fmadd)
if(NOT XSDK)
	target_link_libraries(xbcore PUBLIC m)
endif()
set_source_files_properties(core/x86.c core/x86_fpu.c core/x86_sse.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")
target_include_directories(xbcore PUBLIC core)
target_compile_options(xbcore PRIVATE -Wall -Wextra -O2)

if(XSDK)
	option(XB360_VULKAN "Link vulkan4xenon for live 360 TV rendering" ON)
	# vulkan4xenon checkout: -DXB360_V4X_DIR=... or the VULKAN4XENON_DIR env var
	set(XB360_V4X_DIR "$ENV{VULKAN4XENON_DIR}"
		CACHE PATH "Path to vulkan4xenon checkout")
	if(XB360_VULKAN AND NOT EXISTS "${XB360_V4X_DIR}/build/libvulkan4xenon.a")
		message(STATUS "vulkan4xenon not found (set VULKAN4XENON_DIR); building without TV rendering")
	endif()
	if(XB360_VULKAN AND EXISTS "${XB360_V4X_DIR}/build/libvulkan4xenon.a")
		add_executable(xbox360 xenon/main.c gfx/vk_nv2a.c)
		target_compile_definitions(xbox360 PRIVATE XB360_V4X=1)
		target_include_directories(xbox360 PRIVATE
			gfx
			"${XB360_V4X_DIR}/include"
			"${XB360_V4X_DIR}/third_party/vulkan-headers/include")
		target_compile_options(xbox360 PRIVATE -Wall -Wextra -Wno-format-truncation -O2)
		target_link_libraries(xbox360 PRIVATE
			xbcore
			"${XB360_V4X_DIR}/build/libvulkan4xenon.a"
			stdc++)
	else()
		add_executable(xbox360 xenon/main.c)
		target_compile_options(xbox360 PRIVATE -Wall -Wextra -Wno-format-truncation -O2)
		target_link_libraries(xbox360 PRIVATE xbcore)
	endif()
	xsdk_add_xex(xbox360 NAME "OG Xbox")
else()
	add_executable(x86_replay host/x86_replay.c)
	target_link_libraries(x86_replay PRIVATE xbcore)
	add_executable(x86_run host/x86_run.c)
	target_compile_options(x86_run PRIVATE -Wall -Wextra -O2)
	target_link_libraries(x86_run PRIVATE xbcore)
	add_executable(xk_run host/xk_run.c)
	target_compile_options(xk_run PRIVATE -Wall -Wextra -O2)
	target_link_libraries(xk_run PRIVATE xbcore)
	add_executable(x86_lock_test host/x86_lock_test.c)
	target_link_libraries(x86_lock_test PRIVATE xbcore pthread)
	add_executable(xbe_info host/xbe_info.c)
	target_compile_options(xbe_info PRIVATE -Wall -Wextra -O2)
	target_link_libraries(xbe_info PRIVATE xbcore)
endif()

# Differential test of the interpreter against native execution (32-bit host build).
if(NOT XSDK AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|i[3-6]86")
	add_executable(x86_test host/x86_test.c core/x86.c core/x86_fpu.c core/x86_sse.c core/x86_vec.c core/guest.c)
	target_include_directories(x86_test PRIVATE core)
	target_compile_options(x86_test PRIVATE -m32 -O1 -g -Wall -Wno-unused-function -msse2 -mfpmath=sse -ffp-contract=off)
	target_link_libraries(x86_test PRIVATE m)
	target_link_options(x86_test PRIVATE -m32)
endif()
