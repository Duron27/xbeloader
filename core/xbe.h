/* XBE (OG Xbox executable) parsing and loading into guest RAM.
 * Endian-neutral: the same code runs on x86-64 Linux and on the 360. */
#ifndef XB360_XBE_H
#define XB360_XBE_H

#include <stddef.h>
#include <stdint.h>

#include "guest.h"

enum {
    XBE_MAX_SECTIONS = 64,
    XBE_MAX_LIBS = 64,
    XBE_MAX_IMPORTS = 512,

    XBE_SEC_WRITABLE = 0x01,
    XBE_SEC_PRELOAD = 0x02,
    XBE_SEC_EXECUTABLE = 0x04,
};

typedef struct XbeSection {
    char name[24];
    uint32_t flags, va, vsize, raw, raw_size;
} XbeSection;

typedef struct XbeLib {
    char name[9];
    uint16_t major, minor, build, flags;
} XbeLib;

typedef struct Xbe {
    uint32_t base;          /* image base, normally 0x10000 */
    uint32_t headers_size;
    uint32_t image_size;
    uint32_t entry;         /* decoded */
    uint32_t thunk_va;      /* kernel thunk table, decoded */
    uint32_t tls_va;
    uint32_t stack_commit, heap_reserve, heap_commit;
    int debug;              /* 1 if the debug XOR keys decoded it */

    uint32_t title_id;
    char title[96];         /* UTF-8 from the certificate's UTF-16 name */
    uint32_t region, version, media;

    uint32_t num_sections;
    XbeSection sections[XBE_MAX_SECTIONS];
    uint32_t num_libs;
    XbeLib libs[XBE_MAX_LIBS];

    /* Filled by xbe_load from the thunk table in guest RAM. */
    uint32_t num_imports;
    uint16_t imports[XBE_MAX_IMPORTS];  /* kernel export ordinals */
} Xbe;

/* Parses the header of an XBE file image. 0 on success; else -1 with a reason in err. */
int xbe_parse(const uint8_t *file, size_t size, Xbe *x, char *err, size_t err_size);

/* Copies the headers and every section to their VAs in guest RAM (zero-filling
 * the virtual tail) and reads the kernel import ordinals. 0 or -1 with err. */
int xbe_load(Xbe *x, const uint8_t *file, size_t size, Guest *g, char *err, size_t err_size);

#endif
