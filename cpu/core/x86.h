/* x86-32 interpreter for OG Xbox code (Pentium III: i686 integer, x87, MMX,
 * SSE1). Portable C over guest RAM (guest.h), so the same core runs on the
 * PC, where it is checked against native execution, and on the 360.
 *
 * Integer, string, x87 (on host doubles), MMX and SSE1. */
#ifndef XB360_X86_H
#define XB360_X86_H

#include <stdint.h>

#include "guest.h"

enum { X86_EAX, X86_ECX, X86_EDX, X86_EBX, X86_ESP, X86_EBP, X86_ESI, X86_EDI };

enum {
    X86_CF = 0x0001, X86_PF = 0x0004, X86_AF = 0x0010, X86_ZF = 0x0040,
    X86_SF = 0x0080, X86_TF = 0x0100, X86_IF = 0x0200, X86_DF = 0x0400,
    X86_OF = 0x0800,
    X86_STATUS = X86_CF | X86_PF | X86_AF | X86_ZF | X86_SF | X86_OF,
};

typedef enum X86Stop {
    X86_STOP_NONE = 0,
    X86_STOP_BUDGET,       /* ran the instruction count it was given */
    X86_STOP_KERNEL,       /* eip reached the kernel-thunk window (x86_kernel_base) */
    X86_STOP_FAULT,        /* memory access outside guest RAM (fault_addr) */
    X86_STOP_UNSUPPORTED,  /* opcode not implemented yet (eip at it) */
    X86_STOP_UD,           /* invalid opcode / ud2 */
    X86_STOP_DIVIDE,       /* #DE */
    X86_STOP_INT3,
    X86_STOP_INT,          /* int n (vector in stop_info) */
    X86_STOP_HLT,
} X86Stop;

typedef struct X86 {
    uint32_t r[8];
    uint32_t eip;
    uint32_t eflags;
    uint32_t fs_base, gs_base;
    const Guest *g;

    /* Calls into [kernel_base, kernel_base + kernel_size) stop the run
     * (X86_STOP_KERNEL) with eip there, before anything is fetched. */
    uint32_t kernel_base, kernel_size;

    /* Time stamp counter for rdtsc; NULL counts retired instructions. */
    uint64_t (*rdtsc)(void *user);
    void *user;
    /* in al/ax/eax: NULL reads 0 */
    uint32_t (*io_in)(void *user, uint32_t port, int size);

    /* x87: the stack in host doubles (the 360 has no 80-bit type; Xbox D3D
     * runs the FPU at 24-bit precision anyway). st[i] is physical register i;
     * ST(k) is st[(top + k) & 7]. */
    double st[8];
    uint32_t fpu_top;
    uint16_t fcw, fsw;     /* fsw holds C0-C3 and exception bits; top is fpu_top */
    uint8_t fempty;        /* bit i: physical register i is empty */
    uint8_t fint_ok;       /* bit i: fint[i] holds register i exactly (fild m64) */
    int64_t fint[8];
    /* SSE: eight 128-bit registers as four lanes of raw bits each */
    uint32_t xmm[8][4] __attribute__((aligned(16)));   /* 16-aligned: the JIT keeps them in VMX registers */
    uint32_t mxcsr;
    /* MMX: kept apart from the x87 stack (titles separate them with emms) */
#if defined(__XSDK__) || defined(__powerpc__)
    uint64_t mm[8] __attribute__((aligned(16)));   /* the PPC JIT keeps them in VMX registers */
#else
    uint64_t mm[8];
#endif

    uint64_t icount;
    X86Stop stop;
    uint32_t stop_eip;     /* start of the instruction that stopped */
    uint32_t fault_addr;
    uint32_t stop_info;

    /* The JIT's lazy flags (jit.c): the last flag-setting operation, from
     * which eflags' status bits are worked out when something reads them.
     * lf_kind 0: eflags is exact; else kind | size << 8. The interpreter never sees a nonzero
     * lf_kind -- the JIT folds it into eflags before handing over. */
    uint32_t lf_kind, lf_a, lf_b, lf_res;
    uint32_t jit_left;     /* instructions the JIT may still run (jit_run) */
} X86;

void x86_init(X86 *c, const Guest *g);

/* Runs up to max_insns instructions; returns why it stopped. eip is left at
 * the instruction that stopped (not executed), except X86_STOP_BUDGET. */
X86Stop x86_run(X86 *c, uint64_t max_insns);

const char *x86_stop_name(X86Stop s);
/* One MMX operation on register values, as the interpreter does it (for the
 * JIT): op the 0F opcode, sub the ModRM reg field (0F 71-73's shift kind),
 * imm the immediate (shift count, PSHUFW's order), a the destination's value,
 * b the source's. Returns the destination's new value. Only the opcodes whose
 * whole effect is that: unpack, pack, compare, the lane arithmetic, logic,
 * the shifts, PMADDWD, PSADBW, PSHUFW. */
uint64_t x86_mmx_op(uint32_t op, uint32_t sub, uint32_t imm, uint64_t a, uint64_t b);

#endif
