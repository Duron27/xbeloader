#include "x86_vec.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "le.h"
#include "x86.h"

static uint64_t le64v(const uint8_t *p) { return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32; }
static void st_le64v(uint8_t *p, uint64_t v) { st_le32(p, (uint32_t)v); st_le32(p + 4, (uint32_t)(v >> 32)); }

void x86vec_parse(const uint8_t *r, X86Vec *v)
{
    uint64_t tb = le64v(r + 16);
    int i;
    v->seed = le32(r);
    v->len = r[4]; v->pre_len = r[5]; v->skip_reg = (int8_t)r[6]; v->tol_kind = r[7];
    v->tol_off = r[8]; v->tol_n = r[9];
    v->flag_mask = le32(r + 12);
    memcpy(&v->tol, &tb, 8);
    for (i = 0; i < 9; i++) { v->in[i] = le32(r + 24 + 4 * i); v->out[i] = le32(r + 60 + 4 * i); }
    v->mem_hash = le32(r + 96);
    memcpy(v->tolvals, r + 100, 32);
    memcpy(v->code, r + 132, 64);
    memcpy(v->pre, r + 196, 96);
}

void x86vec_write(const X86Vec *v, uint8_t *r)
{
    uint64_t tb;
    int i;
    memset(r, 0, X86VEC_SIZE);
    memcpy(&tb, &v->tol, 8);
    st_le32(r, v->seed);
    r[4] = v->len; r[5] = v->pre_len; r[6] = (uint8_t)v->skip_reg; r[7] = v->tol_kind;
    r[8] = v->tol_off; r[9] = v->tol_n;
    st_le32(r + 12, v->flag_mask);
    st_le64v(r + 16, tb);
    for (i = 0; i < 9; i++) { st_le32(r + 24 + 4 * i, v->in[i]); st_le32(r + 60 + 4 * i, v->out[i]); }
    st_le32(r + 96, v->mem_hash);
    memcpy(r + 100, v->tolvals, 32);
    memcpy(r + 132, v->code, 64);
    memcpy(r + 196, v->pre, 96);
}

void x86vec_fill(uint8_t *s, const X86Vec *v)
{
    uint32_t x = v->seed | 1, i;
    for (i = 0; i < X86VEC_SCRATCH_LEN; i += 4) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        st_le32(s + i, x);
    }
    if (v->pre_len)
        memcpy(s + (X86VEC_DATA - X86VEC_SCRATCH), v->pre, v->pre_len);
}

static uint32_t tol_width(const X86Vec *v) { return v->tol_kind == 1 ? 8u : 4u; }

uint32_t x86vec_hash(const uint8_t *s, const X86Vec *v)
{
    uint32_t h = 2166136261u, i, lo = 0, hi = 0;
    if (v->tol_kind) {
        lo = X86VEC_DATA + 0x2000 - X86VEC_SCRATCH + v->tol_off;
        hi = lo + tol_width(v) * v->tol_n;
    }
    for (i = 0; i < X86VEC_SCRATCH_LEN; i++) {
        uint8_t b = (i >= lo && i < hi) ? 0 : s[i];
        h = (h ^ b) * 16777619u;
    }
    return h;
}

int x86vec_run(Guest *g, const X86Vec *v, char *why, size_t n)
{
    return x86vec_run_with(g, v, why, n, NULL);
}

int x86vec_run_with(Guest *g, const X86Vec *v, char *why, size_t n, X86Stop (*run)(X86 *c))
{
    static const char *const nm[] = { "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi" };
    static const int order[8] = { X86_EAX, X86_ECX, X86_EDX, X86_EBX, X86_ESP, X86_EBP, X86_ESI, X86_EDI };
    uint8_t *s = guest_ptr(g, X86VEC_SCRATCH, X86VEC_SCRATCH_LEN);
    uint8_t *code = guest_ptr(g, X86VEC_CODE, 64);
    X86 c;
    int i, steps;

    x86vec_fill(s, v);
    memcpy(code, v->code, 64);
    x86_init(&c, g);
    for (i = 0; i < 8; i++) c.r[order[i]] = v->in[i];
    c.eflags = v->in[8] | 2;
    c.eip = X86VEC_CODE;
    if (run) {
        /* another engine (the JIT): it stops where the snippet ends */
        X86Stop st;
        c.kernel_base = X86VEC_CODE + (uint32_t)v->len;
        c.kernel_size = 1;
        st = run(&c);
        if (st != X86_STOP_KERNEL) {
            snprintf(why, n, "stopped (%s, info %X) at +%X", x86_stop_name(st), (unsigned)c.stop_info,
                     (unsigned)(c.stop_eip - X86VEC_CODE));
            return 1;
        }
        steps = 0;
    }
    for (steps = 0; !run && steps < 100000 && c.eip != X86VEC_CODE + (uint32_t)v->len; steps++) {
        X86Stop st = x86_run(&c, 1);
        if (st != X86_STOP_BUDGET) {
            snprintf(why, n, "stopped (%s, info %X) at +%X", x86_stop_name(st), (unsigned)c.stop_info,
                     (unsigned)(c.stop_eip - X86VEC_CODE));
            return 1;
        }
    }
    for (i = 0; i < 8; i++)
        if (i != v->skip_reg && c.r[order[i]] != v->out[i]) {
            snprintf(why, n, "%s native %08X interp %08X", nm[i], (unsigned)v->out[i], (unsigned)c.r[order[i]]);
            return 1;
        }
    if ((c.eflags & v->flag_mask) != (v->out[8] & v->flag_mask)) {
        snprintf(why, n, "flags native %03X interp %03X", (unsigned)(v->out[8] & v->flag_mask),
                 (unsigned)(c.eflags & v->flag_mask));
        return 1;
    }
    if (v->tol_kind) {
        const uint8_t *got = s + (X86VEC_DATA + 0x2000 - X86VEC_SCRATCH) + v->tol_off;
        for (i = 0; i < v->tol_n; i++) {
            double a, b;
            if (v->tol_kind == 1) {
                uint64_t ba = le64v(v->tolvals + 8 * i), bb = le64v(got + 8 * i);
                memcpy(&a, &ba, 8); memcpy(&b, &bb, 8);
            } else {
                uint32_t ba = le32(v->tolvals + 4 * i), bb = le32(got + 4 * i);
                float fa, fb;
                memcpy(&fa, &ba, 4); memcpy(&fb, &bb, 4);
                a = fa; b = fb;
            }
            if (!(isnan(a) && isnan(b)) && !(a == b)
                    && !(isfinite(a) && isfinite(b) && fabs(a - b) <= v->tol * fmax(fabs(a), fabs(b)))) {
                snprintf(why, n, "approximate result %d: native %g interp %g", i, a, b);
                return 1;
            }
        }
    }
    if (x86vec_hash(s, v) != v->mem_hash) {
        snprintf(why, n, "memory hash differs");
        return 1;
    }
    return 0;
}
