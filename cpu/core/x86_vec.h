/* Recorded interpreter test vectors: a snippet, its inputs, and what a real
 * x86 produced. host/x86_test --vec writes them on the PC (native results);
 * x86vec_run replays one through the interpreter anywhere, so the 360 build
 * (PowerPC FPU, libm, big-endian host) is checked against the same CPU. */
#ifndef XB360_X86_VEC_H
#define XB360_X86_VEC_H

#include <stddef.h>
#include <stdint.h>

#include "guest.h"
#include "x86.h"

enum {
    X86VEC_SIZE = 292,                  /* bytes per record in the file */
    X86VEC_SCRATCH = 0x00500000u,       /* 64 KB filled from the seed */
    X86VEC_SCRATCH_LEN = 0x10000u,
    X86VEC_DATA = X86VEC_SCRATCH + 0x8000u,
    X86VEC_CODE = 0x00520000u,
};

typedef struct X86Vec {
    uint32_t seed;                      /* scratch contents: x86vec_fill */
    uint8_t len, pre_len, tol_kind, tol_off, tol_n;
    int8_t skip_reg;
    uint32_t flag_mask;
    double tol;
    uint32_t in[9], out[9];             /* eax ecx edx ebx esp ebp esi edi eflags */
    uint32_t mem_hash;                  /* scratch after the run, tolerance bytes zeroed */
    uint8_t tolvals[32];                /* native values of the approximate results */
    uint8_t code[64];
    uint8_t pre[96];                    /* placed at X86VEC_DATA after the fill */
} X86Vec;

void x86vec_parse(const uint8_t *rec, X86Vec *v);
void x86vec_write(const X86Vec *v, uint8_t *rec);

/* Fills scratch from the seed, then the preset bytes. */
void x86vec_fill(uint8_t *scratch, const X86Vec *v);

/* FNV-1a of scratch with the tolerance bytes (at DATA+0x2000+tol_off) zeroed. */
uint32_t x86vec_hash(const uint8_t *scratch, const X86Vec *v);

/* Replays v in guest RAM; 0 when it matches, else 1 with a reason in why. */
int x86vec_run(Guest *g, const X86Vec *v, char *why, size_t why_len);
/* The same through another engine (run: from c as set up, to the stop at the
 * snippet's end, which is the kernel window). */
int x86vec_run_with(Guest *g, const X86Vec *v, char *why, size_t why_len, X86Stop (*run)(X86 *c));

#endif
