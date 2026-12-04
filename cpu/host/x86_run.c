/* Runs an XBE's entry point in the interpreter until it stops, then prints
 * why: a kernel import (with its ordinal, return address and arguments), an
 * unsupported instruction, a fault. The PC side of milestone 1; the numbers
 * are checked against xbeloader's log of the same title.
 *   x86_run <default.xbe> [max-instructions] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "guest.h"
#include "x86.h"
#include "xbe.h"

enum {
    KERNEL_WINDOW = 0xFE000000u,    /* thunk slot i -> KERNEL_WINDOW + 4 * i */
    STACK_TOP = 0x00F7FFF0u,        /* same as xbeloader, so esp compares */
    TIB_VA = 0x00762000u,
};

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    long n;
    uint8_t *p;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
    p = n > 0 ? malloc((size_t)n) : NULL;
    if (p && fread(p, 1, (size_t)n, f) != (size_t)n) { free(p); p = NULL; }
    fclose(f);
    *size = p ? (size_t)n : 0;
    return p;
}

int main(int argc, char **argv)
{
    static Xbe x;
    Guest g;
    X86 c;
    char err[160];
    size_t size;
    uint8_t *file;
    uint64_t budget = argc > 2 ? strtoull(argv[2], NULL, 0) : 100000000ull;
    uint32_t i;
    X86Stop st;

    if (argc < 2) { fprintf(stderr, "usage: x86_run <default.xbe> [max-instructions]\n"); return 2; }
    file = read_file(argv[1], &size);
    if (!file || xbe_parse(file, size, &x, err, sizeof err) || guest_open(&g)
            || xbe_load(&x, file, size, &g, err, sizeof err)) {
        fprintf(stderr, "%s: %s\n", argv[1], file ? err : "cannot read");
        return 1;
    }
    for (i = 0; i < x.num_imports; i++)
        guest_wr32(&g, x.thunk_va + 4 * i, KERNEL_WINDOW + 4 * i);

    /* A minimal TIB: StackBase/StackLimit, Self. */
    guest_wr32(&g, TIB_VA + 0x04, STACK_TOP + 0x10);
    guest_wr32(&g, TIB_VA + 0x08, STACK_TOP - 0x10000);
    guest_wr32(&g, TIB_VA + 0x18, TIB_VA);

    x86_init(&c, &g);
    c.kernel_base = KERNEL_WINDOW;
    c.kernel_size = 4 * x.num_imports;
    c.fs_base = TIB_VA;
    c.r[X86_ESP] = STACK_TOP;
    c.eip = x.entry;
    printf("%s: entry %08X, %u imports\n", x.title, x.entry, x.num_imports);

    st = x86_run(&c, budget);
    printf("stopped: %s after %llu instructions at %08X\n", x86_stop_name(st),
           (unsigned long long)c.icount, c.stop_eip);
    if (st == X86_STOP_KERNEL) {
        uint32_t slot = (c.eip - KERNEL_WINDOW) / 4, esp = c.r[X86_ESP];
        printf("  kernel ordinal %u (slot %u) esp=%08X ret=%08X args %08X %08X %08X %08X\n",
               x.imports[slot], slot, esp, guest_rd32(&g, esp), guest_rd32(&g, esp + 4),
               guest_rd32(&g, esp + 8), guest_rd32(&g, esp + 12), guest_rd32(&g, esp + 16));
    } else if (st == X86_STOP_UNSUPPORTED || st == X86_STOP_UD) {
        const uint8_t *p = guest_ptr(&g, c.stop_eip, 8);
        printf("  opcode info %X; bytes", c.stop_info);
        for (i = 0; p && i < 8; i++) printf(" %02X", p[i]);
        printf("\n");
    } else if (st == X86_STOP_FAULT) {
        printf("  fault address %08X\n", c.fault_addr);
    }
    printf("  eax=%08X ecx=%08X edx=%08X ebx=%08X esp=%08X ebp=%08X esi=%08X edi=%08X fl=%08X\n",
           c.r[0], c.r[1], c.r[2], c.r[3], c.r[4], c.r[5], c.r[6], c.r[7], c.eflags);
    return 0;
}
