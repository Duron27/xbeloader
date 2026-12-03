# PS4 native loader: xbeloader as a PRX (libxbeloader.prx) plus a stub eboot.
#
# The PS4 always loads an eboot at 0x400000, and xbeloader's is ~46 MB --
# squarely inside the Xbox RAM window the title must see at its own
# addresses. Modules load far above 4 GB, so the loader lives in one and the
# eboot only loads it and calls xbeloader_main: the eboot then takes under
# 1 MB at 0x400000, which the memory layout leaves out of the guest window.
#
# The module is in prx/: CMAKE_EXE_LINKER_FLAGS is per directory, and a module
# links with crtlib.o where the eboot links with crt1.o.
add_subdirectory(prx)

add_executable(xbeloader-stub stub.c)
target_compile_options(xbeloader-stub PRIVATE -O2)
set_target_properties(xbeloader-stub PROPERTIES OUTPUT_NAME xbeloader-stub SUFFIX ".elf"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin/ps4native")
ps4_add_fself(xbeloader-stub OUT_DIR "${CMAKE_SOURCE_DIR}/bin/ps4native")
