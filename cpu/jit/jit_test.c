/* The JIT against the interpreter, on 32-bit PowerPC under qemu-ppc (see
 * jit/qemu/README.md):
 *   jit_test vec <vectors.bin>   recorded x86 results (host/x86_test --vec)
 *   jit_test fuzz [n] [seed]     random integer code: JIT vs interpreter */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "guest.h"
#include "jit.h"
#include "x86_vec.h"

static int s_fuzz_sane;   /* JIT_FUZZ_SANE */
static X86Stop run_jit(X86 *c)
{
    jit_invalidate(X86VEC_CODE, 0x1000);
    return jit_run(c, 1000000);
}

static int vec(const char *path, Guest *g)
{
    FILE *f = fopen(path, "rb");
    uint8_t rec[X86VEC_SIZE];
    X86Vec v;
    char why[160];
    unsigned n = 0, bad = 0;
    if (!f) { fprintf(stderr, "can't open %s\n", path); return 2; }
    while (fread(rec, 1, sizeof rec, f) == sizeof rec) {
        x86vec_parse(rec, &v);
        if (x86vec_run_with(g, &v, why, sizeof why, run_jit)) {
            if (++bad <= 30) {
                unsigned i;
                printf("vector %u: %s; code", n, why);
                for (i = 0; i < v.len; i++) printf(" %02X", v.code[i]);
                printf("\n");
            }
        }
        n++;
    }
    printf("jit_test vec: %u vectors, %u failures; %llu blocks, %llu insns jit, %llu interp\n", n, bad,
           (unsigned long long)g_jit_stats.blocks, (unsigned long long)g_jit_stats.insns_jit,
           (unsigned long long)g_jit_stats.insns_interp);
    return bad != 0;
}

/* ── Fuzz: random integer code through both engines ───────── */

enum { FZ_CODE = 0x00600000u, FZ_DATA = 0x00500000u, FZ_DATA_LEN = 0x10000u, FZ_MAXI = 96 };
static uint32_t s_rng;
static uint32_t rnd(void) { s_rng ^= s_rng << 13; s_rng ^= s_rng >> 17; s_rng ^= s_rng << 5; return s_rng; }
static const int s_gp[5] = { 0, 1, 2, 3, 5 };     /* registers random code may write */
static int gp(void) { return s_gp[rnd() % 5]; }
static int gp8(void) { int r = (int)(rnd() % 8); return r; }   /* al..bh: eax..ebx bytes only */

typedef struct Prog { uint8_t b[FZ_MAXI * 16]; int n, start[FZ_MAXI + 1], ni; int jcc_at[FZ_MAXI]; } Prog;
static void put(Prog *p, uint32_t v) { p->b[p->n++] = (uint8_t)v; }
static void put32(Prog *p, uint32_t v) { put(p, v); put(p, v >> 8); put(p, v >> 16); put(p, v >> 24); }
static void putn(Prog *p, uint32_t v, int sz) { if (sz == 1) put(p, v); else if (sz == 2) { put(p, v); put(p, v >> 8); } else put32(p, v); }

/* a ModRM for an r/m operand with reg field r: a register (sz 1: al..bh) or
 * memory at esi/edi + disp8, [disp32] or fs:[disp32] */
static void rm(Prog *p, int r, int sz, int allow_mem)
{
    uint32_t k = rnd() % 8;
    if (!allow_mem || k < 4) {
        int x = sz == 1 ? gp8() : gp();
        put(p, 0xC0 | r << 3 | x);
    } else if (k < 6) {
        put(p, 0x40 | r << 3 | (6 + (int)(rnd() & 1)));
        put(p, rnd() % 128 - 64);
    } else if (k == 6) {
        put(p, 0x44 | r << 3);                      /* SIB, no index */
        put(p, (rnd() & 0xC0) | 4 << 3 | (6 + (int)(rnd() & 1)));
        put(p, rnd() % 128 - 64);
    } else {
        put(p, 0x05 | r << 3);
        put32(p, FZ_DATA + 0x3000 + rnd() % 0x100);
    }
}

/* an xmm or memory operand */
static void xrm(Prog *p, int r)
{
    if (rnd() & 1) put(p, 0xC0 | r << 3 | (int)(rnd() % 8));
    else rm(p, r, 4, 1);
}

static int size_prefix(Prog *p)
{
    uint32_t k = rnd() % 6;
    if (k == 0) return 1;
    if (k == 1) { put(p, 0x66); return 2; }
    return 4;
}

void jit_test_forget(uint32_t va, uint32_t len);
static int s_x87_run;   /* a long block of x87 only: the block's stub and size limits */
static void gen_insn(Prog *p, int i)
{
    uint32_t k = s_x87_run ? 66 + rnd() % 4 : rnd() % 74;
    int sz, r;
    p->jcc_at[i] = -1;
    if (rnd() % 12 == 0) put(p, 0x64);   /* fs: harmless on register forms */
    switch (k) {
    case 0: case 1: case 2: case 3: {      /* ALU r/m,reg / reg,r/m */
        int aop = (int)(rnd() % 8), dir = (int)(rnd() & 1);
        sz = size_prefix(p);
        put(p, (uint32_t)(aop << 3 | dir << 1 | (sz != 1)));
        rm(p, sz == 1 ? gp8() : gp(), sz, 1);
        break;
    }
    case 4: case 5: {                     /* ALU r/m, imm */
        int aop = (int)(rnd() % 8);
        sz = size_prefix(p);
        if (sz == 1) { put(p, 0x80); rm(p, aop, 1, 1); put(p, rnd()); }
        else if (rnd() & 1) { put(p, 0x83); rm(p, aop, sz, 1); put(p, rnd()); }
        else { put(p, 0x81); rm(p, aop, sz, 1); putn(p, rnd(), sz); }
        break;
    }
    case 6:                                /* ALU al/eax, imm */
        sz = size_prefix(p);
        put(p, (uint32_t)((rnd() % 8) << 3 | 4 | (sz != 1)));
        putn(p, rnd(), sz);
        break;
    case 7:                                /* TEST */
        sz = size_prefix(p);
        if (rnd() & 1) { put(p, 0x84 | (sz != 1)); rm(p, sz == 1 ? gp8() : gp(), sz, 1); }
        else { put(p, 0xF6 | (sz != 1)); rm(p, 0, sz, 1); putn(p, rnd(), sz); }
        break;
    case 8: case 9: {                     /* MOV */
        int dir = (int)(rnd() % 3);
        sz = size_prefix(p);
        if (dir < 2) { put(p, 0x88 | dir << 1 | (sz != 1)); rm(p, sz == 1 ? gp8() : gp(), sz, 1); }
        else if (rnd() & 1) { put(p, 0xC6 | (sz != 1)); rm(p, 0, sz, 1); putn(p, rnd(), sz); }
        else if (sz == 1) { put(p, 0xB0 + gp8()); put(p, rnd()); }
        else { put(p, 0xB8 + gp()); putn(p, rnd(), sz); }
        break;
    }
    case 10: {                             /* LEA with any base/index */
        put(p, 0x8D);
        r = gp();
        if (rnd() & 1) { put(p, 0x80 | r << 3 | 4); put(p, rnd() & 0xFF); put32(p, rnd()); }
        else { int x = (int)(rnd() % 8); put(p, 0x40 | r << 3 | (x == 4 ? 3 : x)); put(p, rnd()); }
        break;
    }
    case 11:                               /* INC/DEC */
        if (rnd() & 1) { put(p, 0x40 | (rnd() & 8) | gp()); }
        else { sz = size_prefix(p); put(p, 0xFE | (sz != 1)); rm(p, (int)(rnd() & 1), sz, 1); }
        break;
    case 12:                               /* PUSH */
        if (rnd() % 3 == 0) { put(p, 0x50 + gp()); }
        else if (rnd() & 1) { put(p, 0x6A); put(p, rnd()); }
        else { put(p, 0xFF); rm(p, 6, 4, 1); }
        break;
    case 13: put(p, 0x58 + gp()); break;  /* POP */
    case 14:                               /* NOT/NEG */
        sz = size_prefix(p);
        put(p, 0xF6 | (sz != 1)); rm(p, 2 + (int)(rnd() & 1), sz, 1);
        break;
    case 15: put(p, 0xF7); rm(p, 4 + (int)(rnd() & 1), 4, 1); break;   /* MUL/IMUL */
    case 16:                               /* IMUL r, r/m (, imm) */
        r = gp();
        if (rnd() % 3 == 0) { put(p, 0x0F); put(p, 0xAF); rm(p, r, 4, 1); }
        else if (rnd() & 1) { put(p, 0x6B); rm(p, r, 4, 1); put(p, rnd()); }
        else { put(p, 0x69); rm(p, r, 4, 1); put32(p, rnd()); }
        break;
    case 17: case 18: {                   /* SHL/SHR/SAR */
        static const int sub[3] = { 4, 5, 7 };
        sz = size_prefix(p);
        r = sub[rnd() % 3];
        if (rnd() & 1) { put(p, 0xD0 | (sz != 1)); rm(p, r, sz, 1); }
        else { put(p, 0xC0 | (sz != 1)); rm(p, r, sz, 1); put(p, rnd() % 34); }
        break;
    }
    case 19:                               /* MOVZX/MOVSX */
        if (rnd() % 4 == 0) put(p, 0x66);
        put(p, 0x0F); put(p, 0xB6 | (rnd() & 1) | (rnd() & 8));
        rm(p, gp(), 1, 1);   /* source size from the opcode; reg forms read al..bh / ax.. */
        break;
    case 20:                               /* SETcc */
        put(p, 0x0F); put(p, 0x90 | (rnd() & 15)); rm(p, 0, 1, 1);
        break;
    case 21:                               /* CMOVcc */
        put(p, 0x0F); put(p, 0x40 | (rnd() & 15)); rm(p, gp(), 4, 1);
        break;
    case 22:                               /* XCHG */
        if (rnd() & 1) { put(p, 0x91 + (int)(rnd() % 3)); }
        else { sz = size_prefix(p); put(p, 0x86 | (sz != 1)); rm(p, sz == 1 ? gp8() : gp(), sz, 0); }
        break;
    case 23: put(p, rnd() & 1 ? 0x99 : 0x98); break;
    case 24: put(p, 0x0F); put(p, 0xC8 + gp()); break;
    case 25: case 26: case 27:             /* Jcc forward (patched later) */
        put(p, 0x70 | (rnd() & 15)); p->jcc_at[i] = p->n; put(p, 0);
        break;
    case 28: put(p, 0xF8 + (rnd() & 1)); break;      /* clc/stc: interpreter */
    case 29: put(p, 0xF5); break;                    /* cmc */
    case 30: put(p, 0xD1); rm(p, (int)(rnd() & 1), 4, 1); break;   /* rol/ror */
    case 31: put(p, 0x9C); put(p, 0x80); put(p, 0x24); put(p, 0x24); put(p, 0xEF); put(p, 0x58); break; /* pushfd; and byte [esp],~AF; pop eax */
    case 32: put(p, 0x9F); put(p, 0x80); put(p, 0xE4); put(p, 0xEF); break;   /* lahf; and ah,~AF */
    case 33: put(p, 0x9E); break;                    /* sahf */
    case 34: put(p, 0x0F); put(p, 0xA3); put(p, 0xC0 | gp() << 3 | gp()); break;   /* bt */
    case 37: case 38:                                /* loads from the code page (translated code) */
        sz = size_prefix(p);
        if (rnd() & 1) { put(p, 0x8A | (sz != 1)); put(p, 0x05 | (sz == 1 ? gp8() : gp()) << 3); put32(p, FZ_CODE + rnd() % 0x200); }
        else { put(p, 0x0F); put(p, 0xB6 | (rnd() & 9)); put(p, 0x05 | gp() << 3); put32(p, FZ_CODE + rnd() % 0x200); }
        break;
    case 42: case 43:                                /* shift by cl */
        sz = size_prefix(p);
        if (rnd() & 1) { put(p, 0xB1); put(p, rnd() % 40); }   /* mov cl, imm8 (0 sometimes) */
        { static const int sub[3] = { 4, 5, 7 }; put(p, 0xD2 | (sz != 1)); rm(p, sub[rnd() % 3], sz, 1); }
        break;
    case 44: case 45: {                              /* SSE scalar arithmetic, compare, convert */
        static const int ops[8] = { 0x58, 0x59, 0x5C, 0x5E, 0x2C, 0x2D, 0x2E, 0x2F };
        int o2 = ops[rnd() % 8];
        if (o2 != 0x2E && o2 != 0x2F) put(p, 0xF3);
        put(p, 0x0F); put(p, o2);
        xrm(p, o2 == 0x2C || o2 == 0x2D ? gp() : (int)(rnd() % 8));
        break;
    }
    case 46: case 47: {                              /* SSE moves and logic */
        static const int ops[14] = { 0x10, 0x11, 0x10, 0x11, 0x28, 0x29, 0x54, 0x55, 0x56, 0x57, 0x12, 0x13, 0x16, 0x17 };
        int o2 = ops[rnd() % 14];
        if (o2 <= 0x11 && (rnd() & 1)) put(p, 0xF3);
        put(p, 0x0F); put(p, o2);
        if (o2 == 0x13 || o2 == 0x17) rm(p, (int)(rnd() % 8), 4, 1);   /* stores: memory, or #UD on a register */
        else xrm(p, (int)(rnd() % 8));
        break;
    }
    case 72: case 73: {                              /* SSE packed: arithmetic, shuffles, cvt(t)ps2pi */
        static const int ops[10] = { 0x58, 0x59, 0x5C, 0x5E, 0x58, 0x14, 0x15, 0xC6, 0x2C, 0x2D };
        int o2 = ops[rnd() % 10];
        put(p, 0x0F); put(p, o2);
        xrm(p, (int)(rnd() % 8));
        if (o2 == 0xC6) put(p, rnd() & 0xFF);
        break;
    }
    case 48:                                         /* comiss + jcc */
        put(p, 0x0F); put(p, 0x2E | (rnd() & 1)); xrm(p, (int)(rnd() % 8));
        put(p, 0x70 | (rnd() & 15)); p->jcc_at[i] = p->n; put(p, 0);
        break;
    case 52: case 53: {                              /* (rep) movs / stos, now and then backwards */
        int back = rnd() % 6 == 0;
        put(p, 0xB9); put32(p, rnd() % 24);          /* mov ecx, n */
        if (back) put(p, 0xFD);
        if (rnd() % 4) put(p, 0xF3);
        sz = size_prefix(p);
        put(p, (rnd() & 1 ? 0xA4 : 0xAA) | (sz != 1));
        if (back) put(p, 0xFC);
        break;
    }
    case 54: case 55:                                /* div / idiv */
        r = (int)(rnd() % 3);
        if (r == 0) { put(p, 0x31); put(p, 0xD2); }  /* xor edx,edx */
        else if (r == 1) put(p, 0x99);               /* cdq */
        put(p, 0xF7); rm(p, 6 + (int)(rnd() & 1), 4, 1);
        break;
    case 56:                                         /* bsf / bsr */
        put(p, 0x0F); put(p, 0xBC | (rnd() & 1)); rm(p, gp(), 4, 1);
        break;
    case 57:                                         /* cvtsi2ss */
        put(p, 0xF3); put(p, 0x0F); put(p, 0x2A); rm(p, (int)(rnd() % 8), 4, 1);
        break;
    case 58: case 59: {                              /* MMX moves */
        static const int ops[8] = { 0x6F, 0x7F, 0xE7, 0x62, 0x6A, 0x6E, 0x7E, 0x77 };
        int o2 = ops[rnd() % 8];
        put(p, 0x0F); put(p, o2);
        if (o2 == 0x77) break;
        if (o2 == 0x6E || o2 == 0x7E) rm(p, (int)(rnd() % 8), 4, 1);
        else if (o2 == 0xE7) { put(p, 0x05 | (int)(rnd() % 8) << 3); put32(p, FZ_DATA + 0x3000 + rnd() % 0x100); }  /* memory only */
        else if (rnd() & 1) put(p, 0xC0 | (int)(rnd() % 64));                    /* mm, mm */
        else rm(p, (int)(rnd() % 8), 4, 1);    /* register forms here name gp registers' numbers: mm0-mm7 */
        break;
    }
    case 60: put(p, 0x0F); put(p, 0x18); rm(p, (int)(rnd() % 4), 4, 1); break;   /* prefetch */
    case 61: put(p, 0x9F); put(p, 0x80); put(p, 0xE4); put(p, 0xEF); put(p, 0x9E); break;   /* lahf; and ah,~AF; sahf */
    case 62: case 63: case 64: {                     /* MMX arithmetic */
        static const uint8_t ops[] = { 0x60, 0x61, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6B, 0x74, 0x75,
            0x76, 0x70, 0xD1, 0xD2, 0xD3, 0xD5, 0xD8, 0xD9, 0xDA, 0xDB, 0xDC, 0xDD, 0xDE, 0xDF, 0xE0, 0xE1,
            0xE2, 0xE3, 0xE4, 0xE5, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED, 0xEE, 0xEF, 0xF1, 0xF2, 0xF3, 0xF5,
            0xF6, 0xF8, 0xF9, 0xFA, 0xFC, 0xFD, 0xFE };
        int o2 = ops[rnd() % sizeof ops];
        put(p, 0x0F); put(p, o2);
        if (rnd() & 1) put(p, 0xC0 | (int)(rnd() % 64));
        else rm(p, (int)(rnd() % 8), 4, 1);
        if (o2 == 0x70) put(p, rnd());
        break;
    }
    case 65: {                                       /* MMX shifts by an immediate */
        static const uint8_t subs[3] = { 2, 4, 6 };
        int o2 = 0x71 + (int)(rnd() % 3), sub = subs[rnd() % 3];
        if (o2 == 0x73 && sub == 4) sub = 2;
        put(p, 0x0F); put(p, o2); put(p, 0xC0 | sub << 3 | (int)(rnd() % 8));
        put(p, rnd() % 70);
        break;
    }
    case 66: case 67: case 68: case 69: {            /* x87 */
        static const uint8_t mem_forms[][2] = { { 0xD9, 0 }, { 0xD9, 2 }, { 0xD9, 3 }, { 0xDD, 0 }, { 0xDD, 2 },
            { 0xDD, 3 }, { 0xDB, 0 }, { 0xDB, 2 }, { 0xDB, 3 }, { 0xD8, 0 }, { 0xD8, 1 }, { 0xD8, 4 },
            { 0xD8, 5 }, { 0xD8, 6 }, { 0xD8, 7 }, { 0xDC, 0 }, { 0xDC, 1 }, { 0xDC, 4 }, { 0xDC, 6 }, { 0xDF, 7 }, { 0xDF, 7 }, { 0xDF, 5 } };
        static const uint8_t reg_forms[][2] = { { 0xD8, 0xC0 }, { 0xD8, 0xC8 }, { 0xD8, 0xE0 }, { 0xD8, 0xE8 },
            { 0xD8, 0xF0 }, { 0xD8, 0xF8 }, { 0xDC, 0xC0 }, { 0xDC, 0xE8 }, { 0xDC, 0xF8 }, { 0xDE, 0xC0 },
            { 0xDE, 0xC8 }, { 0xDE, 0xE0 }, { 0xDE, 0xF8 }, { 0xDD, 0xD0 }, { 0xDD, 0xD8 }, { 0xD9, 0xC0 },
            { 0xD9, 0xC8 } };
        uint32_t f = rnd() % 16;
        if (f < 8) {
            int j = (int)(rnd() % (sizeof mem_forms / 2));
            put(p, mem_forms[j][0]);
            if (rnd() & 1) { put(p, 0x40 | mem_forms[j][1] << 3 | (6 + (int)(rnd() & 1))); put(p, rnd() % 128 - 64); }
            else { put(p, 0x05 | mem_forms[j][1] << 3); put32(p, FZ_DATA + 0x3000 + rnd() % 0x100); }
        } else if (f < 14) {
            int j = (int)(rnd() % (sizeof reg_forms / 2));
            put(p, reg_forms[j][0]); put(p, reg_forms[j][1] | (int)(rnd() % 8));
        } else if (f == 14) {
            static const uint8_t misc[4] = { 0xE0, 0xE1, 0xE8, 0xEE };
            put(p, 0xD9); put(p, misc[rnd() % 4]);
        } else {
            /* fldcw: precision and rounding now and then (the data's own word, or a usual one) */
            put(p, 0xD9); put(p, 0x2D); put32(p, FZ_DATA + 0x3000 + (rnd() % 0x80) * 2);
        }
        break;
    }
    case 35:                                         /* adc/sbb chain */
        put(p, rnd() & 1 ? 0x11 : 0x19); rm(p, gp(), 4, 1);
        break;
    default:                                         /* cmp + jcc / setcc pair */
        sz = size_prefix(p);
        put(p, 0x38 | (sz != 1)); rm(p, sz == 1 ? gp8() : gp(), sz, 1);
        put(p, 0x70 | (rnd() & 15)); p->jcc_at[i] = p->n; put(p, 0);
        break;
    }
}

static void gen(Prog *p, int ni)
{
    int i;
    p->n = 0;
    p->ni = ni;
    for (i = 0; i < ni; i++) {
        p->start[i] = p->n;
        gen_insn(p, i);
    }
    p->start[ni] = p->n;
    for (i = 0; i < ni; i++)
        if (p->jcc_at[i] >= 0) {
            int t = i + 1 + (int)(rnd() % (uint32_t)(ni - i));
            p->b[p->jcc_at[i]] = (uint8_t)(p->start[t] - (p->jcc_at[i] + 1));
        }
}

static void setup(Guest *g, X86 *c, const Prog *p, uint32_t seed)
{
    uint8_t *d = guest_ptr(g, FZ_DATA, FZ_DATA_LEN), *code = guest_ptr(g, FZ_CODE, 0x1000);
    uint32_t i, x = seed | 1;
    for (i = 0; i < FZ_DATA_LEN; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; d[i] = (uint8_t)x; }
    memset(code, 0x90, 0x1000);
    memcpy(code, p->b, (size_t)p->n);
    x86_init(c, g);
    for (i = 0; i < 8; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; c->r[i] = (i & 1) ? x : x % 7; }
    c->r[X86_ESI] = FZ_DATA + 0x4000;
    c->r[X86_EDI] = FZ_DATA + 0x8000;
    c->r[X86_ESP] = FZ_DATA + 0xF000;
    c->fs_base = 0x100;    /* fs: accesses stay inside the scratch area */
    c->eflags = 0x202 | (x & X86_STATUS);
    {   /* xmm lanes: ordinary floats mostly, with zeros, NaNs, infinities, tiny and huge values */
        static const uint32_t odd[8] = { 0, 0x80000000u, 0x7FC00000u, 0xFF800001u, 0x7F800000u, 0x00012345u, 0x4F000000u, 0x7F7FFFFFu };
        int j, k;
        for (j = 0; j < 8; j++)
            for (k = 0; k < 4; k++) {
                x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                c->xmm[j][k] = (x & 7) == 0 ? odd[(x >> 3) & 7] ^ (x & 0x80000000u)
                               : (x & 7) == 1 ? x                                           /* any bits */
                               : (x & 7) == 2 ? (x & 0x80FFFFFFu) | 0x00800000u * ((x >> 8) & 3)   /* near tiny */
                               : (x & 0x807FFFFFu) | (0x3C000000u + ((x >> 8) & 0x07800000u));
            }
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        if ((x & 3) == 0) c->mxcsr = 0x1F80 | (x & 0xE000);   /* other rounding, FTZ */
        for (j = 0; j < 8; j++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; c->mm[j] = (uint64_t)x << 32 | (x * 2654435761u); }
        /* the x87: a few registers in use, floats mostly, some doubles and odd values; a usual control word */
        {
            static const uint16_t cw[4] = { 0x027F, 0x007F, 0x037F, 0x0C7F };
            for (j = 0; j < 8; j++) {
                float fv;
                x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                fv = (float)((int32_t)x % 100000) / 64.0f;
                c->st[j] = (x & 15) == 0 ? (double)x * 1e-3 : (x & 15) == 1 ? 0.0 : (x & 15) == 2 ? 1e300 :
                          (x & 15) == 3 ? (double)(fv * 1e-22f) : (x & 15) == 4 ? (double)(fv * 1e-37f) : fv;
            }
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            c->fempty = (uint8_t)(x & (x >> 8));
            c->fpu_top = (x >> 16) & 7;
            c->fcw = cw[(x >> 20) & 3];
        }
        if (s_fuzz_sane) {
            /* JIT_FUZZ_SANE=1: only the state fast FP promises to match on -- MXCSR as at
             * boot, normal values, the control word the mode is for (FAST_FP=2: single) */
            c->mxcsr = 0x1F80;
            for (j = 0; j < 8; j++)
                for (k = 0; k < 4; k++) {
                    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                    c->xmm[j][k] = (x & 0x807FFFFFu) | (0x3C000000u + ((x >> 8) & 0x07800000u));
                }
            for (j = 0; j < 8; j++) {
                x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                c->st[j] = (double)((float)((int32_t)x % 100000) / 64.0f);
            }
            c->fcw = (jit_options & JIT_OPT_X87_VMX) ? 0x007F : 0x027F;
        }
    }
    c->eip = FZ_CODE;
}

static uint32_t hash_data(Guest *g)
{
    const uint8_t *d = guest_ptr(g, FZ_DATA, FZ_DATA_LEN);
    uint32_t h = 2166136261u, i;
    for (i = 0; i < FZ_DATA_LEN; i++) h = (h ^ d[i]) * 16777619u;
    return h;
}

static int one(Guest *g, const char *hex, uint32_t ds)
{
    static Prog p;
    static X86 a, b;     /* static: 16-aligned (the stack is only 8) */
    uint32_t end, i, steps = 0;
    X86Stop sb;
    p.n = 0;
    while (hex[0] && hex[1]) {
        unsigned v;
        if (hex[0] == ' ') { hex++; continue; }
        sscanf(hex, "%2x", &v);
        put(&p, v);
        hex += 2;
    }
    end = FZ_CODE + (uint32_t)p.n;
    setup(g, &a, &p, ds);
    while (a.eip != end && steps++ < 10000)
        if (x86_run(&a, 1) != X86_STOP_BUDGET) break;
    setup(g, &b, &p, ds);
    jit_invalidate(FZ_CODE, 0x1000);
    b.kernel_base = end;
    b.kernel_size = 1;
    sb = jit_run(&b, 100000);
    printf("stop %s icount %llu/%llu flags %03X/%03X\n", x86_stop_name(sb), (unsigned long long)a.icount,
           (unsigned long long)b.icount, a.eflags & 0xFD5, b.eflags & 0xFD5);
    for (i = 0; i < 8; i++)
        printf("  r%u %08X %08X%s\n", i, a.r[i], b.r[i], a.r[i] != b.r[i] ? "  <--" : "");
    return 0;
}

static int fuzz(Guest *g, unsigned count, uint32_t seed)
{
    static Prog p;
    static X86 a, b;     /* static: 16-aligned (the stack is only 8) */
    unsigned t, bad = 0;
    s_rng = seed ? seed : 1;
    for (t = 0; t < count; t++) {
        uint32_t ds = rnd(), end, ha, hb, steps = 0, i;
        X86Stop sa = X86_STOP_NONE, sb;
        s_x87_run = rnd() % 8 == 0;
        gen(&p, s_x87_run ? 60 + (int)(rnd() % (FZ_MAXI - 59)) : 1 + (int)(rnd() % 24));
        end = FZ_CODE + (uint32_t)p.n;
        setup(g, &a, &p, ds);
        while (a.eip != end && steps++ < 10000) {
            sa = x86_run(&a, 1);
            if (sa != X86_STOP_BUDGET) break;
        }
        ha = hash_data(g);
        setup(g, &b, &p, ds);
        if (rnd() & 1) jit_test_forget(FZ_DATA, FZ_DATA_LEN);   /* the slow paths, now and then */
        jit_invalidate(FZ_CODE, 0x1000);
        b.kernel_base = end;
        b.kernel_size = 1;
        do sb = jit_run(&b, 1 + rnd() % 40); while (sb == X86_STOP_BUDGET);
        hb = hash_data(g);
        {
            /* the same early stop (a fault from wild random code) counts as agreeing */
            int diff = (a.eip == end ? sb != X86_STOP_KERNEL : sb != sa || b.eip != a.eip)
                       || ha != hb || a.icount != b.icount
                       || (a.eflags & ~0x10u) != (b.eflags & ~0x10u);
            for (i = 0; i < 8; i++) diff |= a.r[i] != b.r[i];
            diff |= memcmp(a.xmm, b.xmm, sizeof a.xmm) != 0 || a.mxcsr != b.mxcsr;
            for (i = 0; i < 8; i++)
                diff |= !(a.fempty & (1 << i)) && memcmp(&a.st[i], &b.st[i], 8) != 0;
            diff |= a.fint_ok != b.fint_ok || a.fcw != b.fcw || a.fsw != b.fsw;
            diff |= memcmp(a.mm, b.mm, sizeof a.mm) != 0 || a.fpu_top != b.fpu_top || a.fempty != b.fempty
                    || (a.eflags & 0x400) != (b.eflags & 0x400);
            if (diff && ++bad <= 10) {
                int j, k;
                printf("case %u (seed %u, data %u): stop %s/%s icount %llu/%llu flags %03X/%03X mem %s\n", t, seed, ds,
                       x86_stop_name(sa), x86_stop_name(sb), (unsigned long long)a.icount,
                       (unsigned long long)b.icount, a.eflags & 0xFD5, b.eflags & 0xFD5, ha == hb ? "same" : "DIFFERS");
                for (i = 0; i < 8; i++)
                    if (a.r[i] != b.r[i]) printf("  r%u interp %08X jit %08X\n", i, a.r[i], b.r[i]);
                for (i = 0; i < 8; i++)
                    if (memcmp(&a.st[i], &b.st[i], 8))
                        printf("  st[%u]%s interp %.17g jit %.17g\n", i, (a.fempty >> i) & 1 ? " (empty)" : "", a.st[i], b.st[i]);
                printf("  top %u/%u empty %02X/%02X cw %04X\n", a.fpu_top, b.fpu_top, a.fempty, b.fempty, a.fcw);
                for (i = 0; i < 32; i++)
                    if (a.xmm[i / 4][i % 4] != b.xmm[i / 4][i % 4])
                        printf("  xmm%u[%u] interp %08X jit %08X\n", i / 4, i % 4, a.xmm[i / 4][i % 4], b.xmm[i / 4][i % 4]);
                for (j = 0; j < p.ni; j++) {
                    printf("  +%02X:", p.start[j]);
                    for (k = p.start[j]; k < p.start[j + 1]; k++) printf(" %02X", p.b[k]);
                    printf("\n");
                }
            }
        }
    }
    printf("jit_test fuzz: %u programs, %u failures; %llu blocks, %llu insns jit, %llu interp\n", count, bad,
           (unsigned long long)g_jit_stats.blocks, (unsigned long long)g_jit_stats.insns_jit,
           (unsigned long long)g_jit_stats.insns_interp);
    return bad != 0;
}

/* A loop of ordinary integer code (calls, memory, a counted loop), through
 * both engines: same result, and the time each took. */
#include <time.h>
static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static int bench(Guest *g, uint32_t iters)
{
    static const uint8_t code[] = {
        0xEB, 0x04, 0x8D, 0x04, 0x40, 0xC3,                 /* jmp main; f: lea eax,[eax+eax*2]; ret */
        0xB9, 0, 0, 0, 0,                                   /* main: mov ecx, iters */
        0x01, 0xC8, 0x31, 0xC2, 0x89, 0xCB,                 /* L: add eax,ecx; xor edx,eax; mov ebx,ecx */
        0x81, 0xE3, 0xFF, 0x00, 0x00, 0x00,                 /* and ebx,0xFF */
        0x89, 0x14, 0x9E, 0x03, 0x04, 0x9E,                 /* mov [esi+ebx*4],edx; add eax,[esi+ebx*4] */
        0xE8, 0xE0, 0xFF, 0xFF, 0xFF,                       /* call f */
        0x49, 0x75, 0xE6,                                   /* dec ecx; jnz L */
    };
    static Prog p;
    static X86 a, b;     /* static: 16-aligned (the stack is only 8) */
    double t0, t1, t2;
    X86Stop sa, sb;
    memcpy(p.b, code, sizeof code);
    p.n = (int)sizeof code;
    p.b[7] = (uint8_t)iters; p.b[8] = (uint8_t)(iters >> 8); p.b[9] = (uint8_t)(iters >> 16); p.b[10] = (uint8_t)(iters >> 24);
    setup(g, &a, &p, 5);
    a.kernel_base = FZ_CODE + (uint32_t)p.n;
    a.kernel_size = 1;
    t0 = now_s();
    sa = x86_run(&a, ~0ull >> 1);
    t1 = now_s();
    setup(g, &b, &p, 5);
    jit_invalidate(FZ_CODE, 0x1000);
    b.kernel_base = FZ_CODE + (uint32_t)p.n;
    b.kernel_size = 1;
    t2 = now_s();
    sb = jit_run(&b, ~0ull >> 1);
    t2 = now_s() - t2;
    printf("bench: %llu insns; interp %s %.3f s (%.1f MIPS), jit %s %.3f s (%.1f MIPS), x%.1f; eax %08X/%08X edx %08X/%08X\n",
           (unsigned long long)a.icount, x86_stop_name(sa), t1 - t0, (double)a.icount / (t1 - t0) * 1e-6,
           x86_stop_name(sb), t2, (double)b.icount / t2 * 1e-6, (t1 - t0) / t2,
           a.r[0], b.r[0], a.r[2], b.r[2]);
    return a.r[0] != b.r[0] || a.r[2] != b.r[2] || a.icount != b.icount;
}

/* Block chaining across pages: a loop on one page calls into code on the
 * next, which is then rewritten (as C writes are reported: jit_invalidate).
 * The loop's block, chained into the old code, must go to the new. */
static int chain(Guest *g)
{
    static const uint8_t a_code[] = {
        0xB9, 0xE8, 0x03, 0x00, 0x00,           /* mov ecx, 1000 */
        0xE9, 0, 0, 0, 0,                       /* L: jmp B */
        0x83, 0xC0, 0x10,                       /* back: add eax, 16 (round 2: 32) */
        0x49, 0x75, 0xF5,                       /* dec ecx; jnz L */
    };
    uint8_t b_code[8] = { 0x83, 0xC0, 0x01, 0xE9, 0, 0, 0, 0 };   /* B: add eax, 1 (rounds 1, 2: 2); jmp back */
    /* round 1 rewrites B (A's link into it must go); round 2 rewrites A's back
     * half (B's link into it, made when it already existed, must go) */
    uint32_t A = FZ_CODE, B = FZ_CODE + 0x1000, rel, want[3] = { 17000, 18000, 34000 };
    static Prog p;
    static X86 c;        /* static: 16-aligned */
    int round, bad = 0;
    memcpy(p.b, a_code, sizeof a_code);
    p.n = (int)sizeof a_code;
    rel = B - (A + 10);
    p.b[6] = (uint8_t)rel; p.b[7] = (uint8_t)(rel >> 8); p.b[8] = (uint8_t)(rel >> 16); p.b[9] = (uint8_t)(rel >> 24);
    rel = (A + 10) - (B + 8);
    b_code[4] = (uint8_t)rel; b_code[5] = (uint8_t)(rel >> 8); b_code[6] = (uint8_t)(rel >> 16); b_code[7] = (uint8_t)(rel >> 24);
    for (round = 0; round < 3; round++) {
        uint8_t *bp = guest_ptr(g, B, sizeof b_code);
        X86Stop st;
        if (round == 2) p.b[12] = 0x20;
        setup(g, &c, &p, 3);                    /* writes page A */
        if (round != 1) jit_invalidate(A, 0x1000);
        if (round < 2) {
            b_code[2] = (uint8_t)(round + 1);
            memcpy(bp, b_code, sizeof b_code);
            jit_invalidate(B, sizeof b_code);
        }
        c.r[0] = 0;
        c.kernel_base = A + (uint32_t)p.n;
        c.kernel_size = 1;
        do st = jit_run(&c, 1u << 20); while (st == X86_STOP_BUDGET);
        printf("chain round %d: eax %u (want %u), %s\n", round, c.r[0], want[round], x86_stop_name(st));
        bad |= c.r[0] != want[round];
    }
    return bad;
}

uint32_t jit_test_xlate(X86 *c, uint32_t eip, uint32_t **code, uint32_t *end);

/* dump <xbe> <eip>...: load the image's sections, translate a block at each eip,
 * print its size and write the PPC words to dump_<eip>.bin */
static int dump(Guest *g, const char *path, int n, char **eips)
{
    FILE *f = fopen(path, "rb");
    static uint8_t d[16u << 20];
    size_t len;
    uint32_t base, nsec, sa, i;
    static X86 c;        /* static: 16-aligned */
    if (!f) return 2;
    len = fread(d, 1, sizeof d, f);
    fclose(f);
#define LE(q) ((uint32_t)(q)[0] | (uint32_t)(q)[1] << 8 | (uint32_t)(q)[2] << 16 | (uint32_t)(q)[3] << 24)
    base = LE(d + 0x104); nsec = LE(d + 0x11C); sa = LE(d + 0x120);
    for (i = 0; i < nsec; i++) {
        uint32_t s[5], k;
        for (k = 0; k < 5; k++) s[k] = LE(d + sa - base + i * 56 + 4 * k);
        if (s[3] + s[4] <= len && s[4]) memcpy(guest_ptr(g, s[1], s[4]), d + s[3], s[4]);
    }
    memset(&c, 0, sizeof c);
    c.g = g;
    for (i = 0; i < (uint32_t)n; i++) {
        uint32_t eip = (uint32_t)strtoul(eips[i], NULL, 16), end, *code, w;
        char name[64];
        if (!strncmp(eips[i], "cw=", 3)) { c.fcw = (uint16_t)strtoul(eips[i] + 3, NULL, 16); continue; }   /* the x87 control word for the next blocks */
        FILE *o;
        w = jit_test_xlate(&c, eip, &code, &end);
        snprintf(name, sizeof name, "dump_%x.bin", eip);
        o = fopen(name, "wb");
        fwrite(code, 4, w, o);
        fclose(o);
        printf("block %08X-%08X: %u PPC words (incl. stubs), cw %04X\n", eip, end, w, c.fcw);
    }
    return 0;
}

/* The JIT's knowledge of which x87 registers hold singles, across blocks
 * (r15's single bits, rotated with the stack at a block's end): a multiply
 * by a double that a single cannot hold must go to the interpreter, by a
 * single must not, and so must a NaN loaded from memory. qemu's fmuls rounds
 * a double operand right anyway, so the fuzzer cannot see these: count. */
static void report_line(const char *l) { printf("  %s\n", l); }
static uint64_t x87sgl_case(Guest *g, int dbl, int nan, int *bad_out)
{
    static Prog p;
    static X86 a, b;
    uint32_t end, i, steps = 0, cw = FZ_DATA + 0x3000, d64 = cw + 8, f32 = cw + 16, nanp = cw + 20;
    uint64_t i0;
    uint8_t *m;
    int bad = 0;
    p.n = 0;
    put(&p, 0xD9); put(&p, 0x2D); put32(&p, cw);                   /* fldcw: single, to nearest */
    /* eight loads, a pop: the stack turned by one, the double in ST1 with a
     * single above it (where a bit left unturned would claim one) */
    for (i = 0; i < 5; i++) { put(&p, 0xD9); put(&p, 0x05); put32(&p, f32); }   /* fld dword 1.5 */
    put(&p, 0xDD); put(&p, 0x05); put32(&p, d64);                  /* fld qword: 0.1, or 0.5 */
    put(&p, 0xD9); put(&p, 0x05); put32(&p, f32);
    put(&p, 0xD9); put(&p, 0x05); put32(&p, f32);
    put(&p, 0xDD); put(&p, 0xD8);                                  /* fstp st0 */
    put(&p, 0x75); put(&p, 0x00);                                  /* jnz to the next instruction: the block ends */
    put(&p, 0xD8); put(&p, 0xC9);                                  /* fmul st0, st1 */
    if (nan) { put(&p, 0xD9); put(&p, 0x05); put32(&p, nanp); }   /* fld dword: a signalling NaN */
    end = FZ_CODE + (uint32_t)p.n;
    for (i = 0; i < 2; i++) {
        X86 *c = i ? &b : &a;
        setup(g, c, &p, 1);
        m = (uint8_t *)guest_ptr(g, cw, 32);
        {
            double dv = dbl ? 0.1 : 0.5;
            uint64_t u;
            uint32_t one5 = 0x3FC00000u, sn = 0x7F812345u;
            int k;
            memcpy(&u, &dv, 8);
            m[0] = 0x7F; m[1] = 0x00;
            for (k = 0; k < 8; k++) m[8 + k] = (uint8_t)(u >> (8 * k));
            for (k = 0; k < 4; k++) { m[16 + k] = (uint8_t)(one5 >> (8 * k)); m[20 + k] = (uint8_t)(sn >> (8 * k)); }
        }
        c->fempty = 0xFF;
    }
    while (a.eip != end && steps++ < 100)
        if (x86_run(&a, 1) != X86_STOP_BUDGET) break;
    jit_invalidate(FZ_CODE, 0x1000);
    {   /* a first run translates the blocks; the second goes block to block
         * without leaving the JIT, r15 carried along (the case tested) */
        static X86 w;
        memcpy(&w, &b, sizeof w);
        w.kernel_base = end;
        w.kernel_size = 1;
        jit_run(&w, 1000);
    }
    b.kernel_base = end;
    b.kernel_size = 1;
    i0 = g_jit_stats.insns_interp;
    jit_run(&b, 1000);
    i0 = g_jit_stats.insns_interp - i0;
    for (i = 0; i < 8; i++)
        if (memcmp(&a.st[i], &b.st[i], 8) && !(a.fempty >> i & 1)) bad = 1;
    if (a.fpu_top != b.fpu_top || a.fempty != b.fempty) bad = 1;
    if (getenv("X87SGL_DEBUG")) jit_report(report_line);
    *bad_out |= bad;
    return i0;
}
static int x87sgl(Guest *g)
{
    int bad = 0;
    uint64_t c0 = x87sgl_case(g, 0, 0, &bad), cd = x87sgl_case(g, 1, 0, &bad), cn = x87sgl_case(g, 0, 1, &bad);
    if (cd != c0 + 1 || cn != c0 + 1) bad = 1;
    printf("x87 single bits: interpreted %llu with singles, %llu with a double (want +1), %llu with a NaN load (want +1)%s\n",
           (unsigned long long)c0, (unsigned long long)cd, (unsigned long long)cn, bad ? "  <-- WRONG" : "");
    return bad;
}

int main(int argc, char **argv)
{
    Guest g;
    void *pool = mmap(NULL, 8u << 20, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pool == MAP_FAILED || guest_open(&g) || jit_init(pool, 8u << 20)) {
        fprintf(stderr, "setup failed\n");
        return 2;
    }
    s_fuzz_sane = getenv("JIT_FUZZ_SANE") && atoi(getenv("JIT_FUZZ_SANE"));
    if (getenv("JIT_PROF") && atoi(getenv("JIT_PROF"))) jit_options |= JIT_OPT_PROF;
    if (getenv("JIT_PTIME") && atoi(getenv("JIT_PTIME")) && (jit_options & JIT_OPT_PROF)) jit_ptime = 1;
    if (getenv("JIT_FAST_FP") && atoi(getenv("JIT_FAST_FP"))) {
        int fpm = atoi(getenv("JIT_FAST_FP"));
        jit_options |= JIT_OPT_FAST_FP;     /* expect mismatches on NaN / infinity / denormal cases only */
        if (fpm == 2)
            jit_options |= JIT_OPT_X87_VMX;
        else if (fpm >= 3)
            jit_options |= JIT_OPT_X87_HYBRID;
    }
    if (argc > 2 && !strcmp(argv[1], "vec"))
        return vec(argv[2], &g);
    if (argc > 2 && !strcmp(argv[1], "one"))
        return one(&g, argv[2], argc > 3 ? (uint32_t)atoi(argv[3]) : 7);
    if (argc > 3 && !strcmp(argv[1], "dump"))
        return dump(&g, argv[2], argc - 3, argv + 3);
    if (argc > 1 && !strcmp(argv[1], "x87sgl"))
        return x87sgl(&g);
    if (argc > 1 && !strcmp(argv[1], "chain"))
        return chain(&g);
    if (argc > 1 && !strcmp(argv[1], "bench"))
    {
        int rc = bench(&g, argc > 2 ? (uint32_t)atoi(argv[2]) : 1000000);
        if (jit_ptime) jit_report(report_line);
        return rc;
    }
    if (argc > 1 && !strcmp(argv[1], "fuzz"))
        return fuzz(&g, argc > 2 ? (unsigned)atoi(argv[2]) : 10000, argc > 3 ? (uint32_t)atoi(argv[3]) : 1);
    fprintf(stderr, "usage: jit_test vec <vectors.bin> | fuzz [n] [seed]\n");
    return 2;
}
