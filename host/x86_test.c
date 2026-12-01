/* Differential test for core/x86.c: each case runs once natively (this
 * program is built -m32) and once in the interpreter, from the same
 * registers, flags and memory, and the results must match. Flags the
 * architecture leaves undefined for an instruction are masked per case.
 *
 *   x86_test [cases-per-form] [seed]
 *
 * Memory: a scratch block at the same address natively (MAP_FIXED) and in
 * guest RAM, so addresses in registers mean the same thing to both. */
#define _GNU_SOURCE
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fenv.h>
#include <math.h>
#include <sys/mman.h>

#include "guest.h"
#include "x86.h"
#include "x86_vec.h"

enum {
    SCRATCH = 0x00500000u,      /* data at +0x8000, stack top at +0x10000 */
    SCRATCH_LEN = 0x10000u,
    DATA = SCRATCH + 0x8000u,
    STACK_TOP = SCRATCH + 0xF000u,
    CODE_VA = 0x00520000u,      /* the interpreter's copy of the snippet */
};

typedef struct Regs {           /* pushad/popad order, then eflags */
    uint32_t edi, esi, ebp, esp, ebx, edx, ecx, eax, eflags;
} Regs;

static Regs s_in, s_out;
static uint32_t s_host_esp, s_out_esp;
static uint8_t *s_page;
static Guest s_g;

static uint64_t s_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void)
{
    s_rng ^= s_rng << 13; s_rng ^= s_rng >> 7; s_rng ^= s_rng << 17;
    return (uint32_t)(s_rng >> 16);
}

/* Interesting operand values: edges more often than plain random. */
static uint32_t rval(void)
{
    static const uint32_t edge[] = { 0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF,
                                     0x7FFFFFFF, 0x80000000u, 0xFFFFFFFFu, 0x10, 0x0F, 31, 32 };
    uint32_t k = rnd() % 4;
    if (k == 0) return edge[rnd() % (sizeof edge / sizeof edge[0])];
    if (k == 1) return rnd() & 0xFF;
    return rnd() ^ (rnd() << 16);
}

static void put32(uint8_t **p, uint32_t v) { memcpy(*p, &v, 4); *p += 4; }

/* Runs code natively with s_in; results in s_out (esp in s_out_esp). */
enum { PROLOGUE_LEN = 20 };

static void run_native(const uint8_t *code, int len)
{
    uint8_t *p = (uint8_t *)(uintptr_t)(CODE_VA - PROLOGUE_LEN);
    *p++ = 0x60;                                /* pushad */
    *p++ = 0x9C;                                /* pushfd */
    *p++ = 0x89; *p++ = 0x25; put32(&p, (uint32_t)(uintptr_t)&s_host_esp);
    *p++ = 0xBC; put32(&p, (uint32_t)(uintptr_t)&s_in);
    *p++ = 0x61;                                /* popad */
    *p++ = 0x9D;                                /* popfd */
    *p++ = 0xBC; put32(&p, s_in.esp);           /* the test's esp */
    if (p != (uint8_t *)(uintptr_t)CODE_VA) { fprintf(stderr, "prologue length\n"); exit(2); }
    memcpy(p, code, (size_t)len); p += len;
    *p++ = 0x89; *p++ = 0x25; put32(&p, (uint32_t)(uintptr_t)&s_out_esp);
    *p++ = 0xBC; put32(&p, (uint32_t)(uintptr_t)(&s_out + 1));
    *p++ = 0x9C;                                /* pushfd */
    *p++ = 0x60;                                /* pushad */
    *p++ = 0x8B; *p++ = 0x25; put32(&p, (uint32_t)(uintptr_t)&s_host_esp);
    *p++ = 0x9D;
    *p++ = 0x61;
    *p++ = 0xC3;
    ((void (*)(void))(uintptr_t)(CODE_VA - PROLOGUE_LEN))();
}

typedef struct Case {
    uint8_t code[64];
    int len;
    uint8_t pre[96];        /* bytes placed at DATA before the run (float inputs) */
    int pre_len;
    int tol_kind;           /* 1: doubles, 2: floats at DATA+0x2000+tol_off, compared with tolerance */
    int tol_off, tol_n;
    double tol;
    uint32_t flag_mask;     /* flags to compare (of X86_STATUS | DF) */
    int skip_reg;           /* register whose value is undefined, or -1 */
    const char *name;
} Case;

static int s_fail, s_run, s_written;
static FILE *s_vecf;    /* --vec: passing cases are recorded here */

static void dump_case(const Case *k)
{
    int i;
    fprintf(stderr, "  %s: bytes", k->name);
    for (i = 0; i < k->len; i++) fprintf(stderr, " %02X", k->code[i]);
    fprintf(stderr, "\n  in : eax=%08X ecx=%08X edx=%08X ebx=%08X esp=%08X ebp=%08X esi=%08X edi=%08X fl=%03X\n",
            s_in.eax, s_in.ecx, s_in.edx, s_in.ebx, s_in.esp, s_in.ebp, s_in.esi, s_in.edi, s_in.eflags & 0xFFF);
    if (k->pre_len) {
        double d0, d1;
        memcpy(&d0, k->pre, 8); memcpy(&d1, k->pre + 8, 8);
        fprintf(stderr, "  pre: %a %a (cw %04X)\n", d0, d1, k->pre[0x40] | k->pre[0x41] << 8);
    }
}

static void run_case(const Case *k)
{
    static uint8_t mem0[SCRATCH_LEN];
    uint8_t *gs = guest_ptr(&s_g, SCRATCH, SCRATCH_LEN);
    X86 c;
    X86Vec v;
    int i, bad = 0, steps;
    uint32_t want[8], got[8];
    uint32_t mask = k->flag_mask;

    /* identical memory, rebuilt from a seed (x86_vec.c) so a recorded case
     * can be replayed elsewhere */
    memset(&v, 0, sizeof v);
    v.seed = rnd();
    v.pre_len = (uint8_t)k->pre_len;
    memcpy(v.pre, k->pre, sizeof v.pre);
    x86vec_fill(mem0, &v);
    memcpy((void *)(uintptr_t)SCRATCH, mem0, SCRATCH_LEN);
    memcpy(gs, mem0, SCRATCH_LEN);

    if (fegetround() != FE_TONEAREST) { static int once; if (!once++) fprintf(stderr, "host rounding left at %d before %s\n", fegetround(), k->name); }
    /* interpreter first: a case it says faults (#DE) is not run natively */
    x86_init(&c, &s_g);
    c.r[X86_EAX] = s_in.eax; c.r[X86_ECX] = s_in.ecx; c.r[X86_EDX] = s_in.edx; c.r[X86_EBX] = s_in.ebx;
    c.r[X86_ESP] = s_in.esp; c.r[X86_EBP] = s_in.ebp; c.r[X86_ESI] = s_in.esi; c.r[X86_EDI] = s_in.edi;
    c.eflags = s_in.eflags | 2;
    memcpy(guest_ptr(&s_g, CODE_VA, (uint32_t)k->len), k->code, (size_t)k->len);
    c.eip = CODE_VA;
    for (steps = 0; steps < 100000 && c.eip != CODE_VA + (uint32_t)k->len; steps++) {
        X86Stop st = x86_run(&c, 1);
        if (st != X86_STOP_BUDGET) {
            if (st == X86_STOP_DIVIDE)
                return;
            s_fail++;
            fprintf(stderr, "FAIL %s: interpreter stopped (%s, info %X) at %08X\n", k->name,
                    x86_stop_name(st), c.stop_info, c.stop_eip);
            dump_case(k);
            return;
        }
    }
    s_run++;

    run_native(k->code, k->len);

    want[X86_EAX] = s_out.eax; want[X86_ECX] = s_out.ecx; want[X86_EDX] = s_out.edx; want[X86_EBX] = s_out.ebx;
    want[X86_ESP] = s_out_esp; want[X86_EBP] = s_out.ebp; want[X86_ESI] = s_out.esi; want[X86_EDI] = s_out.edi;
    memcpy(got, c.r, sizeof got);
    for (i = 0; i < 8; i++)
        if (i != k->skip_reg && want[i] != got[i]) bad |= 1 << i;
    if ((s_out.eflags & mask) != (c.eflags & mask)) bad |= 0x100;
    if (k->tol_kind) {      /* approximate results: compare, then make them equal for memcmp */
        uint8_t *nat = (uint8_t *)(uintptr_t)(DATA + 0x2000 + (uint32_t)k->tol_off);
        uint8_t *gst = gs + (DATA + 0x2000 - SCRATCH) + k->tol_off;
        int w = k->tol_kind == 1 ? 8 : 4;
        for (i = 0; i < k->tol_n; i++) {
            double a, b;
            if (w == 8) { memcpy(&a, nat + 8 * i, 8); memcpy(&b, gst + 8 * i, 8); }
            else { float fa, fb; memcpy(&fa, nat + 4 * i, 4); memcpy(&fb, gst + 4 * i, 4); a = fa; b = fb; }
            if (!(isnan(a) && isnan(b)) && !(a == b)
                    && !(isfinite(a) && isfinite(b) && fabs(a - b) <= k->tol * fmax(fabs(a), fabs(b))))
                bad |= 0x400;
        }
        memcpy(gst, nat, (size_t)(w * k->tol_n));
    }
    if (memcmp((void *)(uintptr_t)SCRATCH, gs, SCRATCH_LEN)) bad |= 0x200;
    if (!bad && s_vecf) {
        uint8_t rec[X86VEC_SIZE];
        const uint8_t *nat = (const uint8_t *)(uintptr_t)SCRATCH;
        v.len = (uint8_t)k->len;
        memcpy(v.code, k->code, sizeof v.code);
        v.skip_reg = (int8_t)k->skip_reg;
        v.flag_mask = mask;
        v.tol_kind = (uint8_t)k->tol_kind; v.tol_off = (uint8_t)k->tol_off; v.tol_n = (uint8_t)k->tol_n; v.tol = k->tol;
        v.in[0] = s_in.eax; v.in[1] = s_in.ecx; v.in[2] = s_in.edx; v.in[3] = s_in.ebx;
        v.in[4] = s_in.esp; v.in[5] = s_in.ebp; v.in[6] = s_in.esi; v.in[7] = s_in.edi; v.in[8] = s_in.eflags | 2;
        for (i = 0; i < 8; i++) v.out[i] = want[i];
        v.out[8] = s_out.eflags;
        if (k->tol_kind)
            memcpy(v.tolvals, nat + (DATA + 0x2000 - SCRATCH) + k->tol_off, (size_t)((k->tol_kind == 1 ? 8 : 4) * k->tol_n));
        v.mem_hash = x86vec_hash(nat, &v);
        x86vec_write(&v, rec);
        fwrite(rec, 1, sizeof rec, s_vecf);
        s_written++;
    }
    if (bad) {
        static const char *const nm[] = { "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi" };
        s_fail++;
        if (s_fail <= 40) {
            fprintf(stderr, "FAIL %s:", k->name);
            for (i = 0; i < 8; i++)
                if (bad & (1 << i)) fprintf(stderr, " %s native %08X interp %08X;", nm[i], want[i], got[i]);
            if (bad & 0x100)
                fprintf(stderr, " flags native %03X interp %03X (mask %03X);", s_out.eflags & mask, c.eflags & mask, mask);
            if (bad & 0x400) fprintf(stderr, " approximate result out of tolerance;");
            if (bad & 0x200) {
                for (i = 0; i < (int)SCRATCH_LEN; i++)
                    if (((uint8_t *)(uintptr_t)SCRATCH)[i] != gs[i]) break;
                fprintf(stderr, " memory differs at %08X (native %02X interp %02X);", SCRATCH + i,
                        ((uint8_t *)(uintptr_t)SCRATCH)[i], gs[i]);
            }
            fprintf(stderr, "\n");
            dump_case(k);
        }
    }
}

/* Random inputs: data registers random, esi/edi/ebp point into the data
 * area when a case uses memory, esp is the test stack. */
static void random_in(int mem)
{
    s_in.eax = rval(); s_in.ecx = rval(); s_in.edx = rval(); s_in.ebx = rval();
    s_in.ebp = rval(); s_in.esi = rval(); s_in.edi = rval();
    if (mem) {
        s_in.esi = DATA + (rnd() & 0x3FC);
        s_in.edi = DATA + 0x2000 + (rnd() & 0x3FC);
        s_in.ebp = DATA + 0x1000 + (rnd() & 0x3FC);
    }
    s_in.esp = STACK_TOP;
    s_in.eflags = (rnd() & (X86_STATUS)) | 0x202;
}

static int rreg_noesp(void) { int r; do r = (int)(rnd() & 7); while (r == 4); return r; }

#define ALLF (X86_STATUS | X86_DF)

static void case_begin(Case *k, const char *name)
{
    memset(k, 0, sizeof *k);
    k->name = name;
    k->flag_mask = ALLF;
    k->skip_reg = -1;
}

static void emit(Case *k, int n, ...)
{
    va_list ap;
    int i;
    va_start(ap, n);
    for (i = 0; i < n; i++) k->code[k->len++] = (uint8_t)va_arg(ap, int);
    va_end(ap);
}

static void emit32(Case *k, uint32_t v) { memcpy(k->code + k->len, &v, 4); k->len += 4; }
static void emit16(Case *k, uint32_t v) { memcpy(k->code + k->len, &v, 2); k->len += 2; }

/* size: 1, 2 or 4 -> prefix and opcode low bit */
static void sized(Case *k, int sz, int op)
{
    if (sz == 2) emit(k, 1, 0x66);
    emit(k, 1, sz == 1 ? op : op | 1);
}

static int modrm_reg(int sz, int *reg, int *rm)
{
    *reg = sz == 1 ? (int)(rnd() & 7) : rreg_noesp();
    *rm = sz == 1 ? (int)(rnd() & 7) : rreg_noesp();
    return 0xC0 | (*reg << 3) | *rm;
}

static void forms(int n)
{
    static const int sizes[] = { 1, 2, 4 };
    Case k;
    int i, j, s, reg, rm;

    for (i = 0; i < n; i++) {
        for (s = 0; s < 3; s++) {
            int sz = sizes[s];
            for (j = 0; j < 8; j++) {           /* ALU r/m,reg  reg,r/m  eAX,imm  grp1 */
                uint32_t logic = (j == 1 || j == 4 || j == 6) ? X86_AF : 0;
                random_in(0);
                case_begin(&k, "alu rm,r"); sized(&k, sz, j * 8); emit(&k, 1, modrm_reg(sz, &reg, &rm));
                k.flag_mask &= ~logic; run_case(&k);
                random_in(0);
                case_begin(&k, "alu r,rm"); sized(&k, sz, j * 8 + 2); emit(&k, 1, modrm_reg(sz, &reg, &rm));
                k.flag_mask &= ~logic; run_case(&k);
                random_in(0);
                case_begin(&k, "alu eax,imm"); sized(&k, sz, j * 8 + 4);
                if (sz == 1) emit(&k, 1, rval() & 0xFF); else if (sz == 2) emit16(&k, rval()); else emit32(&k, rval());
                k.flag_mask &= ~logic; run_case(&k);
                random_in(0);
                case_begin(&k, "grp1 imm"); sized(&k, sz, 0x80); emit(&k, 1, 0xC0 | (j << 3) | (sz == 1 ? (int)(rnd() & 7) : rreg_noesp()));
                if (sz == 1) emit(&k, 1, rval() & 0xFF); else if (sz == 2) emit16(&k, rval()); else emit32(&k, rval());
                k.flag_mask &= ~logic; run_case(&k);
                if (sz != 1) {
                    random_in(0);
                    case_begin(&k, "grp1 83"); if (sz == 2) emit(&k, 1, 0x66);
                    emit(&k, 2, 0x83, 0xC0 | (j << 3) | rreg_noesp()); emit(&k, 1, rval() & 0xFF);
                    k.flag_mask &= ~logic; run_case(&k);
                }
                random_in(1);                   /* memory forms */
                case_begin(&k, "alu [esi+d8],r"); sized(&k, sz, j * 8);
                emit(&k, 2, 0x46 | ((sz == 1 ? (int)(rnd() & 3) : rreg_noesp()) << 3), rnd() & 0x7C);
                k.flag_mask &= ~logic; run_case(&k);
                random_in(1);
                case_begin(&k, "alu r,[edi+ebx*4]"); sized(&k, sz, j * 8 + 2);
                s_in.ebx = rnd() & 0xFF;
                emit(&k, 2, 0x04 | (((int)(rnd() & 3)) << 3), 0x9F);
                k.flag_mask &= ~logic; run_case(&k);
            }
            for (j = 0; j < 8; j++) {           /* shifts and rotates */
                int cnt = (int)(rnd() % 34);
                int bits = sz * 8;
                uint32_t m;
                random_in(0);
                case_begin(&k, "shift imm"); sized(&k, sz, 0xC0); emit(&k, 1, 0xC0 | (j << 3) | (sz == 1 ? (int)(rnd() & 7) : rreg_noesp())); emit(&k, 1, cnt);
                m = ALLF & ~X86_AF;
                if ((cnt & 31) != 1) m &= ~X86_OF;
                if (j >= 4 && (cnt & 31) >= bits) m &= ~X86_CF;
                if (j == 6) { k.len = 0; continue; }    /* /6 is an alias, skip */
                k.flag_mask = m; run_case(&k);
                random_in(0);
                case_begin(&k, "shift cl"); sized(&k, sz, 0xD2); emit(&k, 1, 0xC0 | (j << 3) | (sz == 1 ? (int)(rnd() & 7) : rreg_noesp()));
                s_in.ecx = (s_in.ecx & ~0xFFu) | (rnd() % 40);
                m = ALLF & ~X86_AF;
                if ((s_in.ecx & 31) != 1) m &= ~X86_OF;
                if (j >= 4 && (s_in.ecx & 31) >= (uint32_t)bits) m &= ~X86_CF;
                k.flag_mask = m;
                if ((k.code[k.len - 1] & 7) == 1 || (sz == 1 && (k.code[k.len - 1] & 7) == 5)) continue;  /* shifting cl/ch itself: fine but skip */
                run_case(&k);
                random_in(0);
                case_begin(&k, "shift 1"); sized(&k, sz, 0xD0); emit(&k, 1, 0xC0 | (j << 3) | (sz == 1 ? (int)(rnd() & 7) : rreg_noesp()));
                k.flag_mask = ALLF & ~X86_AF; run_case(&k);
            }
            for (j = 0; j < 8; j++) {           /* group 3 */
                uint32_t m = ALLF;
                random_in(0);
                if (j == 1) continue;
                case_begin(&k, "grp3"); sized(&k, sz, 0xF6);
                rm = sz == 1 ? (int)(rnd() & 7) : rreg_noesp();
                emit(&k, 1, 0xC0 | (j << 3) | rm);
                if (j == 0) { if (sz == 1) emit(&k, 1, rval() & 0xFF); else if (sz == 2) emit16(&k, rval()); else emit32(&k, rval()); m &= ~X86_AF; }
                if (j == 2) m = 0;
                if (j == 4 || j == 5) m &= ~(X86_SF | X86_ZF | X86_AF | X86_PF);
                if (j >= 6) {
                    m = 0;
                    if (rnd() & 1) { s_in.edx = rnd() & 0xF; }  /* quotients that fit */
                }
                k.flag_mask = m; run_case(&k);
            }
            if (sz != 1) {
                random_in(0);                   /* imul forms */
                case_begin(&k, "imul r,rm"); if (sz == 2) emit(&k, 1, 0x66);
                emit(&k, 3, 0x0F, 0xAF, modrm_reg(sz, &reg, &rm));
                k.flag_mask = X86_CF | X86_OF | X86_DF; run_case(&k);
                random_in(0);
                case_begin(&k, "imul r,rm,imm8"); if (sz == 2) emit(&k, 1, 0x66);
                emit(&k, 3, 0x6B, modrm_reg(sz, &reg, &rm), rval() & 0xFF);
                k.flag_mask = X86_CF | X86_OF | X86_DF; run_case(&k);
                random_in(0);
                case_begin(&k, "imul r,rm,imm"); if (sz == 2) emit(&k, 1, 0x66);
                emit(&k, 2, 0x69, modrm_reg(sz, &reg, &rm)); if (sz == 2) emit16(&k, rval()); else emit32(&k, rval());
                k.flag_mask = X86_CF | X86_OF | X86_DF; run_case(&k);
                random_in(0);                   /* bt family, register */
                for (j = 0; j < 4; j++) {
                    random_in(0);
                    case_begin(&k, "bt r,r"); if (sz == 2) emit(&k, 1, 0x66);
                    emit(&k, 3, 0x0F, 0xA3 + j * 8, modrm_reg(sz, &reg, &rm));
                    k.flag_mask = X86_CF; run_case(&k);
                    random_in(0);
                    case_begin(&k, "bt r,imm"); if (sz == 2) emit(&k, 1, 0x66);
                    emit(&k, 4, 0x0F, 0xBA, 0xC0 | ((4 + j) << 3) | rreg_noesp(), rnd() & 0xFF);
                    k.flag_mask = X86_CF; run_case(&k);
                    random_in(1);
                    case_begin(&k, "bt [esi],r"); if (sz == 2) emit(&k, 1, 0x66);
                    s_in.eax = (rnd() % 512) - 256;
                    emit(&k, 3, 0x0F, 0xA3 + j * 8, 0x06);
                    k.flag_mask = X86_CF; run_case(&k);
                }
                random_in(0);                   /* bsf/bsr */
                if (rnd() & 3) s_in.ebx = rval() | 0;
                case_begin(&k, "bsf/bsr"); if (sz == 2) emit(&k, 1, 0x66);
                emit(&k, 3, 0x0F, 0xBC | (rnd() & 1), 0xC3 | (rreg_noesp() << 3));
                k.flag_mask = X86_ZF;
                if ((sz == 2 ? (s_in.ebx & 0xFFFF) : s_in.ebx) == 0) k.skip_reg = (k.code[k.len - 1] >> 3) & 7;
                run_case(&k);
                for (j = 0; j < 4; j++) {       /* shld/shrd */
                    int cnt = (int)(rnd() % 32);
                    random_in(0);
                    case_begin(&k, "shld/shrd"); if (sz == 2) emit(&k, 1, 0x66);
                    emit(&k, 3, 0x0F, j < 2 ? 0xA4 : 0xAC, modrm_reg(sz, &reg, &rm));
                    if (j & 1) { k.code[k.len - 2] |= 1; } else emit(&k, 1, cnt);
                    if (j & 1) { s_in.ecx = (s_in.ecx & ~0xFFu) | (rnd() % 32); cnt = (int)(s_in.ecx & 31);
                                 if (reg == 1 || rm == 1) continue; }
                    k.flag_mask = ALLF & ~X86_AF;
                    if (cnt != 1) k.flag_mask &= ~X86_OF;
                    if (sz == 2 && cnt > 16) { k.flag_mask = 0; k.skip_reg = rm; }
                    if (sz == 2 && cnt > 15) k.flag_mask &= ~X86_CF;
                    run_case(&k);
                }
            }
            random_in(0);                       /* inc/dec r/m */
            case_begin(&k, "inc/dec"); sized(&k, sz, 0xFE); emit(&k, 1, 0xC0 | ((int)(rnd() & 1) << 3) | (sz == 1 ? (int)(rnd() & 7) : rreg_noesp()));
            run_case(&k);
            random_in(0);                       /* xchg, xadd, cmpxchg */
            case_begin(&k, "xchg"); sized(&k, sz, 0x86); emit(&k, 1, modrm_reg(sz, &reg, &rm)); k.flag_mask = ALLF; run_case(&k);
            random_in(0);
            case_begin(&k, "xadd"); if (sz == 2) emit(&k, 1, 0x66); emit(&k, 3, 0x0F, sz == 1 ? 0xC0 : 0xC1, modrm_reg(sz, &reg, &rm)); run_case(&k);
            random_in(0);
            if (rnd() & 1) s_in.eax = s_in.ebx;
            case_begin(&k, "cmpxchg"); if (sz == 2) emit(&k, 1, 0x66); emit(&k, 3, 0x0F, sz == 1 ? 0xB0 : 0xB1, 0xC3 | (rreg_noesp() << 3)); run_case(&k);
            random_in(1);                       /* string ops */
            for (j = 0; j < 5; j++) {
                static const int sop[] = { 0xA4, 0xAA, 0xAC, 0xA6, 0xAE };
                int rep = (int)(rnd() % 3);
                random_in(1);
                s_in.ecx = rnd() % 20;
                if (rnd() & 1) s_in.eflags |= X86_DF;
                if (rnd() & 1) { s_in.eax = 0x01010101u * (rnd() & 1); }
                case_begin(&k, "string");
                if (rep) emit(&k, 1, rep == 1 ? 0xF3 : 0xF2);
                if ((sop[j] == 0xA4 || sop[j] == 0xAA || sop[j] == 0xAC) && rep == 2) k.code[0] = 0xF3;
                sized(&k, sz, sop[j]);
                run_case(&k);
            }
        }
        /* fixed-size odds and ends */
        random_in(0); case_begin(&k, "movzx/movsx"); emit(&k, 3, 0x0F, 0xB6 + (rnd() & 1) + 8 * (rnd() & 1), 0xC0 | (rreg_noesp() << 3) | (int)(rnd() & 7)); run_case(&k);
        random_in(0); case_begin(&k, "cmovcc"); emit(&k, 3, 0x0F, 0x40 + (rnd() & 15), modrm_reg(4, &reg, &rm)); run_case(&k);
        random_in(0); case_begin(&k, "setcc"); emit(&k, 3, 0x0F, 0x90 + (rnd() & 15), 0xC0 | (int)(rnd() & 7)); run_case(&k);
        random_in(0); case_begin(&k, "bswap"); emit(&k, 2, 0x0F, 0xC8 + rreg_noesp()); run_case(&k);
        random_in(0); case_begin(&k, "cbw/cwde/cdq"); if (rnd() & 1) emit(&k, 1, 0x66); emit(&k, 1, 0x98 + (rnd() & 1)); run_case(&k);
        random_in(0); case_begin(&k, "lahf/sahf"); emit(&k, 1, 0x9E + (rnd() & 1)); run_case(&k);
        random_in(0); case_begin(&k, "cmc/clc/stc"); emit(&k, 1, (int[]){ 0xF5, 0xF8, 0xF9 }[rnd() % 3]); run_case(&k);
        random_in(0); case_begin(&k, "lea"); emit(&k, 3, 0x8D, 0x84 | (rreg_noesp() << 3), (int)(rnd() & 0xFF)); emit32(&k, rval()); run_case(&k);
        random_in(1); case_begin(&k, "push/pop"); emit(&k, 4, 0x50 + rreg_noesp(), 0x6A, rnd() & 0xFF, 0x58 + rreg_noesp()); emit(&k, 1, 0x58 + rreg_noesp()); run_case(&k);
        random_in(1); case_begin(&k, "pushad/popad"); emit(&k, 4, 0x60, 0x87, 0xC3, 0x61); run_case(&k);
        random_in(1); case_begin(&k, "call/ret"); emit(&k, 1, 0xE8); emit32(&k, 1); emit(&k, 3, 0xEB, 0x01, 0xC3); run_case(&k);
        random_in(1); case_begin(&k, "enter/leave"); emit(&k, 4, 0xC8, rnd() & 0x3C, 0x00, rnd() % 3); emit(&k, 1, 0xC9); run_case(&k);
        random_in(0); case_begin(&k, "jcc"); emit(&k, 4, 0x70 + (rnd() & 15), 0x02, 0x31, 0xC0); emit(&k, 2, 0x31, 0xDB); run_case(&k);
        random_in(0); case_begin(&k, "loop"); s_in.ecx = 1 + rnd() % 5; emit(&k, 4, 0x40, 0xE2, 0xFD, 0x90); k.flag_mask = ALLF & ~(X86_STATUS); run_case(&k);
        random_in(1); case_begin(&k, "mov [ebp+d32],imm"); emit(&k, 2, 0xC7, 0x85); emit32(&k, rnd() & 0x3FC); emit32(&k, rval()); run_case(&k);
        random_in(1); case_begin(&k, "pop [esp+4]"); emit(&k, 4, 0x6A, rnd() & 0x7F, 0x8F, 0x44); emit(&k, 1, 0x24); emit(&k, 1, 0x04); run_case(&k);
    }
}

/* ── Floating point: x87, SSE, MMX ─────────────────────────── */

/* Inputs live at DATA: values at +0..+0x3F, x87 control word at +0x40,
 * MXCSR at +0x44, the host's MXCSR (restored at the end) at +0x48. Results
 * go to DATA+0x2000 (edi). */
enum { P_CW = 0x40, P_MXCSR = 0x44, P_HOSTMX = 0x48 };

static double rdouble(int sane)
{
    static const double sp[] = { 0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, -2.5, 1e10, -1e-10,
                                 INFINITY, -INFINITY, NAN, 4294967296.0, 32767.5, -32768.5,
                                 2147483647.0, 2147483648.0, -2147483648.5, 1.5, 2.5, -0.5, 1e18 };
    uint32_t k = rnd() % 8;
    if (k < 2) {
        double v = sp[rnd() % (sizeof sp / sizeof sp[0])];
        if (sane && !isfinite(v)) v = 7.0;
        return v;
    }
    if (k == 2) return (double)(int32_t)(rnd() % 2001) - 1000;
    {   /* random significand, modest exponent */
        uint64_t m = ((uint64_t)rnd() << 32 | rnd()) & 0x000FFFFFFFFFFFFFull;
        int e = (int)(rnd() % (sane ? 60 : 120)) - (sane ? 30 : 60);
        uint64_t b = ((uint64_t)(rnd() & 1) << 63) | ((uint64_t)(1023 + e) << 52) | m;
        double d;
        memcpy(&d, &b, 8);
        return d;
    }
}

static float rfloat(void)
{
    static const uint32_t sp[] = { 0, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u,
                                   0x7FC00000u, 0xFFC00000u, 0x7FA00001u, 0x7FC12345u, 0x00000001u,
                                   0x807FFFFFu, 0x00800000u, 0x7F7FFFFFu, 0x4F000000u, 0xCF000000u,
                                   0x3F000000u, 0x3FC00000u, 0x40200000u, 0xBFC00000u };
    uint32_t k = rnd() % 6, b;
    float f;
    if (k == 0) b = sp[rnd() % (sizeof sp / sizeof sp[0])];
    else if (k == 1) { f = (float)((int32_t)(rnd() % 2001) - 1000) / 4.0f; memcpy(&b, &f, 4); }
    else b = ((rnd() & 1) << 31) | ((uint32_t)(127 - 40 + (int)(rnd() % 80)) << 23) | (rnd() & 0x7FFFFF);
    memcpy(&f, &b, 4);
    return f;
}

static void fp_begin(Case *k, const char *name, uint16_t cw, uint32_t mxcsr)
{
    uint32_t host = 0x1F80;
    case_begin(k, name);
    k->pre_len = 0x4C;
    memcpy(k->pre + P_CW, &cw, 2);
    memcpy(k->pre + P_MXCSR, &mxcsr, 4);
    memcpy(k->pre + P_HOSTMX, &host, 4);
    random_in(1);
    s_in.esi = DATA;
    s_in.edi = DATA + 0x2000;
    k->flag_mask = 0;
    /* fninit; fldcw [esi+P_CW]; ldmxcsr [esi+P_MXCSR] */
    emit(k, 5, 0xDB, 0xE3, 0xD9, 0x6E, P_CW);
    emit(k, 4, 0x0F, 0xAE, 0x56, P_MXCSR);
}

static void fp_end(Case *k)
{
    emit(k, 2, 0xDB, 0xE3);                         /* fninit */
    emit(k, 4, 0x0F, 0xAE, 0x56, P_HOSTMX);         /* ldmxcsr host */
    run_case(k);
}

static void put_d(Case *k, int off, double v) { memcpy(k->pre + off, &v, 8); }
static void put_f(Case *k, int off, float v) { memcpy(k->pre + off, &v, 4); }

/* fnstsw ax; and eax, mask */
static void fsw_to_eax(Case *k, uint32_t mask) { emit(k, 3, 0xDF, 0xE0, 0x25); emit32(k, mask); }

static void x87_cases(void)
{
    static const uint16_t cws[] = { 0x027F, 0x007F, 0x067F, 0x0A7F, 0x0E7F, 0x0C7F };  /* 53-bit RC0-3, 24-bit */
    Case k;
    int j, i;
    uint16_t cw = cws[rnd() % 2];   /* arithmetic at 53 or 24 bits, round to nearest */
    uint16_t cwr = cws[rnd() % 6];  /* any rounding (conversions) */

    for (j = 0; j < 8; j++) {       /* D8 st0,st(1) / DC st(1),st0 / DE ...p, all eight ops */
        static const uint8_t esc[3] = { 0xD8, 0xDC, 0xDE };
        for (i = 0; i < 3; i++) {
            if (i == 2 && j == 2) continue;
            if (i == 2 && j == 3) continue;
            fp_begin(&k, "x87 st op", cw, 0x1F80);
            put_d(&k, 0, rdouble(1)); put_d(&k, 8, rdouble(1));
            emit(&k, 6, 0xDD, 0x46, 0, 0xDD, 0x46, 8);
            emit(&k, 2, esc[i], 0xC0 | (j << 3) | 1);
            fsw_to_eax(&k, (j == 2 || j == 3) ? 0x7F00 : 0x7D00);
            if (j == 3 || i == 2) emit(&k, 2, 0xD9, 0xE8);     /* keep the stack shape */
            emit(&k, 6, 0xDD, 0x5F, 0, 0xDD, 0x5F, 8);
            fp_end(&k);
        }
        fp_begin(&k, "x87 mem32 op", cw, 0x1F80);           /* D8 m32, DC m64, DA m32int, DE m16int */
        put_d(&k, 0, rdouble(1)); put_f(&k, 8, (float)rdouble(1));
        emit(&k, 3, 0xDD, 0x46, 0); emit(&k, 3, 0xD8, 0x46 | (j << 3), 8);
        fsw_to_eax(&k, (j == 2 || j == 3) ? 0x7F00 : 0x7D00);
        if (j == 3) emit(&k, 2, 0xD9, 0xE8);
        emit(&k, 3, 0xDD, 0x5F, 0); fp_end(&k);
        fp_begin(&k, "x87 mem64 op", cw, 0x1F80);
        put_d(&k, 0, rdouble(1)); put_d(&k, 8, rdouble(1));
        emit(&k, 3, 0xDD, 0x46, 0); emit(&k, 3, 0xDC, 0x46 | (j << 3), 8);
        fsw_to_eax(&k, (j == 2 || j == 3) ? 0x7F00 : 0x7D00);
        if (j == 3) emit(&k, 2, 0xD9, 0xE8);
        emit(&k, 3, 0xDD, 0x5F, 0); fp_end(&k);
        fp_begin(&k, "x87 int op", cw, 0x1F80);
        put_d(&k, 0, rdouble(1)); { uint32_t v = rval(); memcpy(k.pre + 8, &v, 4); }
        emit(&k, 3, 0xDD, 0x46, 0); emit(&k, 3, (rnd() & 1) ? 0xDA : 0xDE, 0x46 | (j << 3), 8);
        fsw_to_eax(&k, (j == 2 || j == 3) ? 0x7F00 : 0x7D00);
        if (j == 3) emit(&k, 2, 0xD9, 0xE8);
        emit(&k, 3, 0xDD, 0x5F, 0); fp_end(&k);
    }

    {   /* 24-bit precision ties: m sits halfway between two 24-bit values,
         * d is far below a double ulp of m, so the double sum is still m and
         * only the exact sum says which way the x87 rounds */
        double m = ldexp((double)((1u << 23) | (rnd() & 0x7FFFFF)) + 0.5, (int)(rnd() % 40) - 43);
        double d = ldexp(1.0 + (rnd() & 0xFFFF) / 65536.0, ilogb(m) - 60 - (int)(rnd() % 8));
        if (rnd() & 1) m = -m;
        if (rnd() & 1) d = -d;
        fp_begin(&k, "x87 pc24 tie", 0x007F, 0x1F80);
        put_d(&k, 0, m); put_d(&k, 8, d);
        emit(&k, 6, 0xDD, 0x46, 0, 0xDD, 0x46, 8);
        emit(&k, 2, 0xD8, (rnd() & 1) ? 0xC1 : 0xE1);      /* fadd / fsub st0, st1 */
        emit(&k, 2, 0xDD, 0xD9);                            /* fstp st1 */
        emit(&k, 3, 0xDD, 0x5F, 0);
        fp_end(&k);
    }

    /* conversions under every rounding mode */
    fp_begin(&k, "fist", cwr, 0x1F80);
    put_d(&k, 0, rdouble(0));
    emit(&k, 3, 0xDD, 0x46, 0);
    emit(&k, 9, 0xDB, 0x57, 0, 0xDF, 0x57, 8, 0xDF, 0x7F, 16);    /* fist m32, fist m16, fistp m64 */
    fp_end(&k);
    fp_begin(&k, "frndint", cwr, 0x1F80);
    put_d(&k, 0, rdouble(0));
    emit(&k, 5, 0xDD, 0x46, 0, 0xD9, 0xFC); emit(&k, 3, 0xDD, 0x5F, 0); fp_end(&k);
    fp_begin(&k, "fild", cwr, 0x1F80);
    { uint32_t v = rval(), w = rval(); memcpy(k.pre, &v, 4); memcpy(k.pre + 4, &w, 4); }
    emit(&k, 9, 0xDB, 0x46, 0, 0xDF, 0x46, 0, 0xDF, 0x6E, 0);       /* fild m32, m16, m64 */
    emit(&k, 9, 0xDD, 0x5F, 0, 0xDD, 0x5F, 8, 0xDF, 0x7F, 16); fp_end(&k);
    fp_begin(&k, "fld/fstp m32", cwr, 0x1F80);
    put_f(&k, 0, rfloat()); put_d(&k, 8, rdouble(0));
    emit(&k, 9, 0xD9, 0x46, 0, 0xDD, 0x46, 8, 0xD9, 0x5F, 4); emit(&k, 3, 0xDD, 0x5F, 8); fp_end(&k);
    fp_begin(&k, "fld/fstp m80", cw, 0x1F80);
    put_d(&k, 0, rdouble(0));
    emit(&k, 6, 0xDD, 0x46, 0, 0xDB, 0x7F, 0);          /* fld m64; fstp m80 to [edi] */
    emit(&k, 6, 0xDB, 0x6F, 0, 0xDD, 0x5F, 16);         /* fld m80 [edi]; fstp m64 */
    fp_end(&k);

    /* one-operand and stack ops */
    {
        static const uint8_t ops[] = { 0xE0, 0xE1, 0xFA, 0xFC, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED, 0xEE, 0xC9, 0xC1 };
        uint8_t o = ops[rnd() % sizeof ops];
        fp_begin(&k, "x87 unary", cw, 0x1F80);
        put_d(&k, 0, rdouble(0)); put_d(&k, 8, rdouble(0));
        emit(&k, 6, 0xDD, 0x46, 0, 0xDD, 0x46, 8);
        emit(&k, 2, 0xD9, o);
        if (o >= 0xE8 && o <= 0xEE) emit(&k, 3, 0xDD, 0x5F, 16);
        emit(&k, 6, 0xDD, 0x5F, 0, 0xDD, 0x5F, 8);
        fp_end(&k);
    }
    fp_begin(&k, "ftst/fxam", cw, 0x1F80);
    put_d(&k, 0, rdouble(0));
    emit(&k, 5, 0xDD, 0x46, 0, 0xD9, (rnd() & 1) ? 0xE4 : 0xE5);
    fsw_to_eax(&k, 0x4700); emit(&k, 2, 0xDD, 0xD8); fp_end(&k);
    fp_begin(&k, "fcomi", cw, 0x1F80);
    put_d(&k, 0, rdouble(0)); put_d(&k, 8, (rnd() & 3) ? rdouble(0) : 1.0);
    if (rnd() & 3) memcpy(k.pre + 8, k.pre, 8 * (rnd() & 1));
    emit(&k, 6, 0xDD, 0x46, 0, 0xDD, 0x46, 8);
    { static const uint8_t f[4][2] = { { 0xDB, 0xF1 }, { 0xDB, 0xE9 }, { 0xDF, 0xF1 }, { 0xDF, 0xE9 } };
      i = (int)(rnd() % 4); emit(&k, 2, f[i][0], f[i][1]); }
    k.flag_mask = X86_STATUS; fp_end(&k);
    fp_begin(&k, "fcom/fucom", cw, 0x1F80);
    put_d(&k, 0, rdouble(0)); put_d(&k, 8, rdouble(0));
    emit(&k, 6, 0xDD, 0x46, 0, 0xDD, 0x46, 8);
    { static const uint8_t f[5][2] = { { 0xD8, 0xD1 }, { 0xD8, 0xD9 }, { 0xDD, 0xE1 }, { 0xDE, 0xD9 }, { 0xDA, 0xE9 } };
      i = (int)(rnd() % 5); emit(&k, 2, f[i][0], f[i][1]); }
    fsw_to_eax(&k, 0x4700); fp_end(&k);
    fp_begin(&k, "fcmov", cw, 0x1F80);
    put_d(&k, 0, rdouble(0)); put_d(&k, 8, rdouble(0));
    emit(&k, 6, 0xDD, 0x46, 0, 0xDD, 0x46, 8);
    emit(&k, 2, (rnd() & 1) ? 0xDA : 0xDB, 0xC0 | ((rnd() & 3) << 3) | 1);
    emit(&k, 6, 0xDD, 0x5F, 0, 0xDD, 0x5F, 8); fp_end(&k);
    fp_begin(&k, "fprem/fscale", 0x027F, 0x1F80);
    put_d(&k, 0, rdouble(1)); put_d(&k, 8, (double)((int)(rnd() % 61) - 30) + 0.25 * (rnd() & 3));
    emit(&k, 6, 0xDD, 0x46, 0, 0xDD, 0x46, 8);
    { static const uint8_t f[3] = { 0xF8, 0xF5, 0xFD }; emit(&k, 2, 0xD9, f[rnd() % 3]); }
    fsw_to_eax(&k, 0x4500); emit(&k, 6, 0xDD, 0x5F, 0, 0xDD, 0x5F, 8); fp_end(&k);
    {   /* transcendentals: approximate */
        static const uint8_t f[] = { 0xF0, 0xF1, 0xF2, 0xF3, 0xF9, 0xFB, 0xFE, 0xFF, 0xF4 };
        uint8_t o = f[rnd() % sizeof f];
        double a = (double)(int)(rnd() % 2000 - 1000) / 1000.0;
        fp_begin(&k, "x87 transcendental", 0x027F, 0x1F80);
        put_d(&k, 0, o == 0xF1 ? fabs(a) * 100 + 0.01 : a); put_d(&k, 8, rdouble(1));
        emit(&k, 6, 0xDD, 0x46, 8, 0xDD, 0x46, 0);
        emit(&k, 2, 0xD9, o);
        if (o == 0xF1 || o == 0xF3 || o == 0xF9) emit(&k, 2, 0xD9, 0xE8);
        emit(&k, 6, 0xDD, 0x5F, 0, 0xDD, 0x5F, 8);
        k.tol_kind = 1; k.tol_off = 0; k.tol_n = 2; k.tol = 1e-14;
        fp_end(&k);
    }
}

static void sse_cases(void)
{
    static const uint32_t mx[] = { 0x1F80, 0x1F80, 0x3F80, 0x5F80, 0x7F80, 0x9F80 };   /* RC, FTZ */
    Case k;
    int i, j;
    uint32_t m = mx[rnd() % 6];
    static const uint8_t arith[] = { 0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F, 0x54, 0x55, 0x56, 0x57, 0x14, 0x15 };

    for (j = 0; j < (int)sizeof arith; j++) {
        for (i = 0; i < 3; i++) {   /* ps reg, ss reg, ps mem */
            int q;
            if (i == 1 && !(arith[j] == 0x51 || (arith[j] >= 0x58 && arith[j] <= 0x5F))) continue;
            fp_begin(&k, i == 1 ? "sse ss" : "sse ps", 0x037F, (arith[j] >= 0x58 && arith[j] <= 0x5F) ? (m & 0x8000) | 0x1F80 : m);
            for (q = 0; q < 8; q++) put_f(&k, 4 * q, rfloat());
            if (rnd() & 1) memcpy(k.pre + 16, k.pre, 16);
            emit(&k, 8, 0x0F, 0x10, 0x46, 0, 0x0F, 0x10, 0x4E, 16);    /* movups xmm0,[esi]; xmm1,[esi+16] */
            if (i == 1) emit(&k, 1, 0xF3);
            if (i == 2) emit(&k, 4, 0x0F, arith[j], 0x46, 16);
            else emit(&k, 3, 0x0F, arith[j], 0xC1);
            emit(&k, 4, 0x0F, 0x11, 0x47, 0);
            fp_end(&k);
        }
    }
    for (i = 0; i < 2; i++) {      /* rcp/rsqrt: approximations */
        int q;
        fp_begin(&k, "rcp/rsqrt", 0x037F, 0x1F80);
        for (q = 0; q < 4; q++) put_f(&k, 4 * q, fabsf(rfloat()) + 1e-3f);
        emit(&k, 4, 0x0F, 0x10, 0x4E, 0);
        emit(&k, 3, 0x0F, 0x52 + i, 0xC1);
        emit(&k, 4, 0x0F, 0x11, 0x47, 0);
        k.tol_kind = 2; k.tol_off = 0; k.tol_n = 4; k.tol = 1.5 / 4096;
        fp_end(&k);
    }
    {
        int q;
        fp_begin(&k, "cmpps/cmpss", 0x037F, 0x1F80);
        for (q = 0; q < 8; q++) put_f(&k, 4 * q, rfloat());
        if (rnd() & 1) memcpy(k.pre + 16, k.pre, 8);
        emit(&k, 8, 0x0F, 0x10, 0x46, 0, 0x0F, 0x10, 0x4E, 16);
        if (rnd() & 1) emit(&k, 1, 0xF3);
        emit(&k, 4, 0x0F, 0xC2, 0xC1, rnd() & 7);
        emit(&k, 4, 0x0F, 0x11, 0x47, 0);
        fp_end(&k);
        fp_begin(&k, "shufps/movhlps/movlhps/movss", 0x037F, 0x1F80);
        for (q = 0; q < 8; q++) { uint32_t v = rnd(); memcpy(k.pre + 4 * q, &v, 4); }
        emit(&k, 8, 0x0F, 0x10, 0x46, 0, 0x0F, 0x10, 0x4E, 16);
        switch (rnd() % 7) {
        case 0: emit(&k, 4, 0x0F, 0xC6, 0xC1, rnd() & 0xFF); break;
        case 1: emit(&k, 3, 0x0F, 0x12, 0xC1); break;
        case 2: emit(&k, 3, 0x0F, 0x16, 0xC1); break;
        case 3: emit(&k, 4, 0xF3, 0x0F, 0x10, 0xC1); break;
        case 4: emit(&k, 5, 0xF3, 0x0F, 0x10, 0x46, 20); break;
        case 5: emit(&k, 4, 0x0F, 0x12, 0x46, 24); emit(&k, 4, 0x0F, 0x17, 0x47, 16); break;
        default: emit(&k, 4, 0x0F, 0x16, 0x46, 24); emit(&k, 4, 0x0F, 0x13, 0x4F, 16); break;
        }
        emit(&k, 4, 0x0F, 0x11, 0x47, 0);
        fp_end(&k);
        fp_begin(&k, "comiss/movmskps", 0x037F, 0x1F80);
        for (q = 0; q < 8; q++) put_f(&k, 4 * q, rfloat());
        if (rnd() & 1) memcpy(k.pre + 16, k.pre, 4);
        emit(&k, 8, 0x0F, 0x10, 0x46, 0, 0x0F, 0x10, 0x4E, 16);
        emit(&k, 3, 0x0F, 0x2E + (rnd() & 1), 0xC1);
        emit(&k, 3, 0x0F, 0x50, 0xD8);                  /* movmskps ebx, xmm0 */
        k.flag_mask = X86_STATUS;
        fp_end(&k);
        fp_begin(&k, "cvt ss<->si", 0x037F, m & ~0x8000u);
        for (q = 0; q < 8; q++) put_f(&k, 4 * q, (rnd() & 1) ? rfloat() : (float)rdouble(0));
        s_in.ecx = rval();
        emit(&k, 8, 0x0F, 0x10, 0x46, 0, 0x0F, 0x10, 0x4E, 16);
        emit(&k, 4, 0x0F, 0x10, 0x56, 32);              /* xmm2 too: cvtsi2ss keeps its upper lanes */
        emit(&k, 4, 0xF3, 0x0F, 0x2D, 0xC0);            /* cvtss2si eax, xmm0 */
        emit(&k, 4, 0xF3, 0x0F, 0x2C, 0xD9);            /* cvttss2si ebx, xmm1 */
        emit(&k, 4, 0xF3, 0x0F, 0x2A, 0xD1);            /* cvtsi2ss xmm2, ecx */
        emit(&k, 4, 0x0F, 0x11, 0x57, 0);
        fp_end(&k);
        fp_begin(&k, "cvt ps<->pi", 0x037F, m & ~0x8000u);
        for (q = 0; q < 8; q++) put_f(&k, 4 * q, (rnd() & 1) ? rfloat() : (float)rdouble(0));
        emit(&k, 8, 0x0F, 0x10, 0x46, 0, 0x0F, 0x6F, 0x4E, 16);    /* xmm0, mm1 */
        emit(&k, 3, 0x0F, 0x2D - (rnd() & 1), 0xD0);    /* cvt(t)ps2pi mm2, xmm0 */
        emit(&k, 3, 0x0F, 0x2A, 0xC1);                  /* cvtpi2ps xmm0, mm1 */
        emit(&k, 8, 0x0F, 0x11, 0x47, 0, 0x0F, 0x7F, 0x57, 16);
        emit(&k, 2, 0x0F, 0x77);
        fp_end(&k);
    }
}

static void mmx_cases(void)
{
    static const uint8_t two[] = { 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B,
                                   0x74, 0x75, 0x76, 0xD1, 0xD2, 0xD3, 0xD5, 0xD8, 0xD9, 0xDA, 0xDB, 0xDC,
                                   0xDD, 0xDE, 0xDF, 0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE8, 0xE9, 0xEA,
                                   0xEB, 0xEC, 0xED, 0xEE, 0xEF, 0xF1, 0xF2, 0xF3, 0xF5, 0xF6, 0xF8, 0xF9,
                                   0xFA, 0xFC, 0xFD, 0xFE };
    Case k;
    int j, q;
    for (j = 0; j < (int)sizeof two; j++) {
        uint8_t o = two[j];
        int shift = (o & 0xF0) == 0xD0 ? (o <= 0xD3) : (o == 0xE1 || o == 0xE2 || (o >= 0xF1 && o <= 0xF3));
        fp_begin(&k, "mmx", 0x037F, 0x1F80);
        for (q = 0; q < 4; q++) { uint32_t v = rval(); memcpy(k.pre + 4 * q, &v, 4); }
        if (shift) { uint32_t c = rnd() % 70, z = (rnd() & 7) ? 0 : 1; memcpy(k.pre + 8, &c, 4); memcpy(k.pre + 12, &z, 4); }
        emit(&k, 8, 0x0F, 0x6F, 0x46, 0, 0x0F, 0x6F, 0x4E, 8);
        if (rnd() & 1) emit(&k, 3, 0x0F, o, 0xC1);
        else emit(&k, 4, 0x0F, o, 0x46, 8);
        emit(&k, 6, 0x0F, 0x7F, 0x47, 0, 0x0F, 0x77);
        fp_end(&k);
    }
    for (j = 0; j < 8; j++) {
        static const uint8_t sh[][2] = { { 0x71, 2 }, { 0x71, 4 }, { 0x71, 6 }, { 0x72, 2 }, { 0x72, 4 }, { 0x72, 6 }, { 0x73, 2 }, { 0x73, 6 } };
        fp_begin(&k, "mmx shift imm", 0x037F, 0x1F80);
        for (q = 0; q < 2; q++) { uint32_t v = rval(); memcpy(k.pre + 4 * q, &v, 4); }
        emit(&k, 4, 0x0F, 0x6F, 0x46, 0);
        emit(&k, 4, 0x0F, sh[j][0], 0xC0 | (sh[j][1] << 3), rnd() % 70);
        emit(&k, 6, 0x0F, 0x7F, 0x47, 0, 0x0F, 0x77);
        fp_end(&k);
    }
    fp_begin(&k, "mmx misc", 0x037F, 0x1F80);
    for (q = 0; q < 4; q++) { uint32_t v = rval(); memcpy(k.pre + 4 * q, &v, 4); }
    s_in.ecx = rval();
    emit(&k, 8, 0x0F, 0x6F, 0x46, 0, 0x0F, 0x6F, 0x4E, 8);
    switch (rnd() % 7) {
    case 0: emit(&k, 4, 0x0F, 0x70, 0xC1, rnd() & 0xFF); break;      /* pshufw */
    case 1: emit(&k, 4, 0x0F, 0xC4, 0xC1, rnd() & 7); break;         /* pinsrw mm0, ecx */
    case 2: emit(&k, 4, 0x0F, 0xC5, 0xD9, rnd() & 7); break;         /* pextrw ebx, mm1 */
    case 3: emit(&k, 3, 0x0F, 0xD7, 0xD9); break;                    /* pmovmskb ebx, mm1 */
    case 4: emit(&k, 3, 0x0F, 0xF7, 0xC1); break;                    /* maskmovq mm0, mm1 -> [edi] */
    case 5: emit(&k, 6, 0x0F, 0x6E, 0xC1, 0x0F, 0x7E, 0xCB); break;  /* movd mm0,ecx; movd ebx,mm1 */
    default: emit(&k, 4, 0x0F, 0xE7, 0x4F, 24); break;               /* movntq */
    }
    emit(&k, 6, 0x0F, 0x7F, 0x47, 0, 0x0F, 0x77);
    fp_end(&k);
}

static void fp_forms(int n)
{
    int i;
    for (i = 0; i < n; i++) {
        x87_cases();
        sse_cases();
        mmx_cases();
    }
}

int main(int argc, char **argv)
{
    int n;
    if (argc > 2 && strcmp(argv[1], "--vec") == 0) {   /* x86_test --vec out.bin [n] [seed] */
        s_vecf = fopen(argv[2], "wb");
        if (!s_vecf) { perror(argv[2]); return 1; }
        argv += 2;
        argc -= 2;
    }
    n = argc > 1 ? atoi(argv[1]) : 200;
    if (argc > 2) s_rng ^= strtoull(argv[2], NULL, 0) * 0x2545F4914F6CDD1Dull;

    /* the native copy of each snippet sits at CODE_VA, as the interpreter's does */
    s_page = mmap((void *)(uintptr_t)(CODE_VA - 0x1000), 0x2000, PROT_READ | PROT_WRITE | PROT_EXEC,
                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (s_page != (void *)(uintptr_t)(CODE_VA - 0x1000)) { perror("mmap code"); return 1; }
    if (mmap((void *)(uintptr_t)SCRATCH, SCRATCH_LEN, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) != (void *)(uintptr_t)SCRATCH) {
        perror("mmap scratch");
        return 1;
    }
    if (guest_open(&s_g)) { fprintf(stderr, "no guest RAM\n"); return 1; }
    forms(n);
    fp_forms(n);
    printf("x86_test: %d cases, %d failures\n", s_run, s_fail);
    if (s_vecf) { fclose(s_vecf); printf("x86_test: %d vectors written\n", s_written); }
    return s_fail != 0;
}
