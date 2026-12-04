# The Xbox 360 build of xbeloader-interp: xsdk's toolchain and the console
# libraries openmw-xenon built (SDL2/SDL3, vulkan4xenon, glslang-xenon),
# with the runtime in its guest-address-table model.
#
#   cmake -B build-xsdk -DCMAKE_TOOLCHAIN_FILE=../xbox360/cmake/xeloader-toolchain.cmake
set(OPENMW_XENON "$ENV{HOME}/AndroidStudioProjects/openmw-xenon" CACHE PATH "openmw-xenon checkout (its xsdk and console libraries)")
include("${OPENMW_XENON}/cmake/xenon-toolchain.cmake")
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES OPENMW_XENON)

get_filename_component(XELOADER_COMPAT "${CMAKE_CURRENT_LIST_DIR}/../../xboxrecomp/src/platform/xsdk_compat" ABSOLUTE)
string(APPEND CMAKE_C_FLAGS_INIT " -I${XELOADER_COMPAT} -include ${XELOADER_COMPAT}/xsdk_compat.h")
string(APPEND CMAKE_CXX_FLAGS_INIT " -I${XELOADER_COMPAT} -include ${XELOADER_COMPAT}/xsdk_compat.h")

set(XBOXRECOMP_GUEST_TABLE ON CACHE BOOL "" FORCE)

set(V4X "${OPENMW_XENON}/sources/xenosworks/vulkan4xenon")
set(Vulkan_INCLUDE_DIR "${V4X}/third_party/vulkan-headers/include" CACHE PATH "")
set(Vulkan_LIBRARY "${V4X}/build/libvulkan4xenon.a" CACHE FILEPATH "")
set(XELOADER_GLSLANG_SRC "${OPENMW_XENON}/sources/xenosworks/glslang-xenon" CACHE PATH "")
set(XELOADER_GLSLANG_LIB "${OPENMW_XENON}/build/openmw/glslang-xenon/glslang" CACHE PATH "")
set(XBOXRECOMP_BUILD_D3D8 OFF CACHE BOOL "" FORCE)   # D3D8-on-GL layer: PC only
