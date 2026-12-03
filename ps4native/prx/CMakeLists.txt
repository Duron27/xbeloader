# libxbeloader.prx: see ../CMakeLists.txt.
set(XBL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../src)

string(REPLACE "${OO_PS4_TOOLCHAIN}/lib/crt1.o" "${OO_PS4_TOOLCHAIN}/lib/crtlib.o"
       CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}")

add_executable(xbeloader-prx ${XBL_SRC}/main.c ${XBL_SRC}/native_cpu.c)
target_compile_definitions(xbeloader-prx PRIVATE main=xbeloader_main XBELOADER_PRX=1)
target_link_libraries(xbeloader-prx PRIVATE xboxrecomp)
target_include_directories(xbeloader-prx PRIVATE
    ${XBL_SRC}
    ${XBOXRECOMP_DIR}/include
    ${XBOXRECOMP_DIR}/src
    ${XBOXRECOMP_DIR}/src/kernel)
# No stack protector: the gates and the signal entry run before the host fs
# base is back.
target_compile_options(xbeloader-prx PRIVATE -O2 -g -fno-stack-protector)
target_link_options(xbeloader-prx PRIVATE -Wl,--export-dynamic-symbol=xbeloader_main)
set_target_properties(xbeloader-prx PROPERTIES OUTPUT_NAME libxbeloader SUFFIX ".elf"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin/ps4native")
add_custom_command(TARGET xbeloader-prx POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_SOURCE_DIR}/bin/ps4native/sce_module"
    COMMAND ${CMAKE_COMMAND} -E env "OO_PS4_TOOLCHAIN=${OO_PS4_TOOLCHAIN}"
        ${PS4_CREATE_FSELF} "-in=$<TARGET_FILE:xbeloader-prx>"
        "-out=$<TARGET_FILE:xbeloader-prx>.oelf"
        "-lib=${CMAKE_SOURCE_DIR}/bin/ps4native/sce_module/libxbeloader.prx"
        --paid 0x3800000000000011
    COMMENT "Creating PS4 module libxbeloader.prx"
    VERBATIM)

