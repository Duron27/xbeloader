/* Portable NV2A PGRAPH state tracker, vertex extractor, and texture decoder.
 * Endian-neutral: reads all guest RAM via guest_ptr / le16 / le32. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nv2a_pgraph.h"
#include "nv2a_vsh_interp.h"

enum {
    MAX_ATTRS     = 16,
    MAX_RAW_VERTS = 16384,
    MAX_INDICES   = 65536,
    MAX_INLINE    = 65536,
    MAX_OUT_VERTS = 131072,
};

typedef struct AttrState {
    uint32_t offset;
    uint8_t type;
    uint8_t size;
    uint16_t stride;
} AttrState;

typedef struct RawVert {
    float a[MAX_ATTRS][4];
    int pos_comps;
} RawVert;

struct Nv2aPgraph {
    const Guest *g;
    Nv2aCallbacks cb;
    void *cb_user;

    /* Surface state */
    uint32_t clip_x, clip_y, clip_w, clip_h;
    uint32_t surf_fmt, surf_pitch, color_offset, zeta_offset;
    uint32_t clear_color, zstencil_clear;
    uint32_t clear_rect_h, clear_rect_v;
    int clear_rect_set;

    /* Render state */
    int blend_enable;
    uint32_t blend_src, blend_dst;
    int depth_test, depth_write;
    uint32_t depth_func;
    int cull_enable;
    uint32_t cull_face, front_face;
    int alpha_test;
    uint32_t alpha_func, alpha_ref;

    /* Transform state */
    uint32_t xf_mode;
    float composite[16];
    int composite_set;
    float vp_offset[4];
    float vp_scale[4];
    int vp_set;

    /* Texture stage 0 */
    uint32_t tex0_offset, tex0_fmt, tex0_addr, tex0_ctl0, tex0_ctl1, tex0_rect, tex0_palette;
    uint32_t stage_program;
    int stage_program_set;

    /* Vertex attributes & immediate state */
    AttrState attr[MAX_ATTRS];
    float cur_attr[MAX_ATTRS][4];

    /* Active primitive batch */
    uint32_t prim;
    RawVert *raw;
    uint32_t raw_count;
    uint32_t *idx;
    uint32_t idx_count;
    uint32_t *inl;
    uint32_t inl_count;
    Nv2aVert *out;
};

static inline float u32_to_f(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

Nv2aPgraph *nv2a_pgraph_create(const Guest *g)
{
    Nv2aPgraph *pg = calloc(1, sizeof *pg);
    if (!pg) return NULL;
    nv2a_vsh_reset();
    pg->g = g;
    pg->clip_w = 640;
    pg->clip_h = 480;
    pg->surf_pitch = 640 * 4;
    pg->blend_src = 1;    /* ONE */
    pg->blend_dst = 0;    /* ZERO */
    pg->depth_func = 0x0201; /* LESS */
    pg->depth_write = 1;
    pg->cull_face = 0x0405;  /* BACK */
    pg->front_face = 0x0901; /* CCW */
    pg->cur_attr[3][0] = 1.0f;
    pg->cur_attr[3][1] = 1.0f;
    pg->cur_attr[3][2] = 1.0f;
    pg->cur_attr[3][3] = 1.0f;

    pg->raw = malloc(sizeof(RawVert) * MAX_RAW_VERTS);
    pg->idx = malloc(sizeof(uint32_t) * MAX_INDICES);
    pg->inl = malloc(sizeof(uint32_t) * MAX_INLINE);
    pg->out = malloc(sizeof(Nv2aVert) * MAX_OUT_VERTS);
    if (!pg->raw || !pg->idx || !pg->inl || !pg->out) {
        nv2a_pgraph_destroy(pg);
        return NULL;
    }
    return pg;
}

void nv2a_pgraph_destroy(Nv2aPgraph *pg)
{
    if (!pg) return;
    free(pg->raw);
    free(pg->idx);
    free(pg->inl);
    free(pg->out);
    free(pg);
}

void nv2a_pgraph_set_callbacks(Nv2aPgraph *pg, const Nv2aCallbacks *cb, void *user)
{
    if (!pg) return;
    if (cb) pg->cb = *cb;
    else memset(&pg->cb, 0, sizeof pg->cb);
    pg->cb_user = user;
}

/* ── texture format helpers ───────────────────────────────── */

static int tex_is_swizzled(uint32_t cf)
{
    switch (cf) {
    case 0x00: case 0x01: case 0x02: case 0x03: case 0x04: case 0x05:
    case 0x06: case 0x07: case 0x0B: case 0x19: case 0x1A: case 0x3A:
    case 0x3B: case 0x3C: case 0x3D: case 0x3E: case 0x3F:
        return 1;
    default:
        return 0;
    }
}

static int tex_is_dxt(uint32_t cf)
{
    return cf == 0x0Cu || cf == 0x0Eu || cf == 0x0Fu;
}

static void build_tex0(const Nv2aPgraph *pg, Nv2aTexDesc *t)
{
    uint32_t cf = (pg->tex0_fmt >> 8) & 0x7Fu;
    memset(t, 0, sizeof *t);
    if (!(pg->tex0_ctl0 & (1u << 30)))
        return;
    t->enabled = 1;
    t->offset = pg->tex0_offset & 0x03FFFFFFu;
    t->palette = pg->tex0_palette & 0x03FFFFFFu;
    t->fmt = cf;
    t->address = pg->tex0_addr;
    t->swizzled = tex_is_swizzled(cf);
    if (t->swizzled || tex_is_dxt(cf)) {
        uint32_t lu = (pg->tex0_fmt >> 20) & 0xFu;
        uint32_t lv = (pg->tex0_fmt >> 24) & 0xFu;
        if (lu > 11) lu = 11;
        if (lv > 11) lv = 11;
        t->width = 1u << lu;
        t->height = 1u << lv;
        t->pitch = 0;
    } else {
        t->width = (pg->tex0_rect >> 16) & 0xFFFFu;
        t->height = pg->tex0_rect & 0xFFFFu;
        t->pitch = (pg->tex0_ctl1 >> 16) & 0xFFFFu;
    }
    if (t->width == 0 || t->height == 0 || t->width > 2048 || t->height > 2048)
        t->enabled = 0;
}

static uint32_t swizzle_off(uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
    uint32_t out = 0, bit = 1, sx = 1, sy = 1;
    while (sx < w || sy < h) {
        if (sx < w) {
            if (x & sx) out |= bit;
            bit <<= 1;
            sx <<= 1;
        }
        if (sy < h) {
            if (y & sy) out |= bit;
            bit <<= 1;
            sy <<= 1;
        }
    }
    return out;
}

static void rgb565_to_rgba(uint16_t c, uint8_t *o)
{
    uint32_t r = (c >> 11) & 31, g = (c >> 5) & 63, b = c & 31;
    o[0] = (uint8_t)((r << 3) | (r >> 2));
    o[1] = (uint8_t)((g << 2) | (g >> 4));
    o[2] = (uint8_t)((b << 3) | (b >> 2));
    o[3] = 255;
}

static void decode_dxt_block(const uint8_t *blk, uint32_t cf, uint8_t out[16][4])
{
    const uint8_t *cblk = (cf == 0x0Cu) ? blk : blk + 8;
    uint16_t c0 = le16(cblk), c1 = le16(cblk + 2);
    uint32_t bits = le32(cblk + 4);
    uint8_t pal[4][4];
    rgb565_to_rgba(c0, pal[0]);
    rgb565_to_rgba(c1, pal[1]);
    if (cf != 0x0Cu || c0 > c1) {
        for (int i = 0; i < 3; i++) {
            pal[2][i] = (uint8_t)((2 * pal[0][i] + pal[1][i] + 1) / 3);
            pal[3][i] = (uint8_t)((pal[0][i] + 2 * pal[1][i] + 1) / 3);
        }
        pal[2][3] = 255;
        pal[3][3] = 255;
    } else {
        for (int i = 0; i < 3; i++) {
            pal[2][i] = (uint8_t)((pal[0][i] + pal[1][i]) / 2);
            pal[3][i] = 0;
        }
        pal[2][3] = 255;
        pal[3][3] = 0;
    }
    for (int i = 0; i < 16; i++) {
        uint32_t idx = (bits >> (2 * i)) & 3u;
        memcpy(out[i], pal[idx], 4);
    }
    if (cf == 0x0Eu) { /* DXT3 explicit 4-bit alpha */
        for (int i = 0; i < 16; i++) {
            uint8_t a = (blk[i / 2] >> ((i & 1) * 4)) & 0xFu;
            out[i][3] = (uint8_t)((a << 4) | a);
        }
    } else if (cf == 0x0Fu) { /* DXT5 interpolated alpha */
        uint8_t ap[8];
        ap[0] = blk[0];
        ap[1] = blk[1];
        if (ap[0] > ap[1]) {
            for (int i = 1; i <= 6; i++)
                ap[i + 1] = (uint8_t)(((7 - i) * ap[0] + i * ap[1] + 3) / 7);
        } else {
            for (int i = 1; i <= 4; i++)
                ap[i + 1] = (uint8_t)(((5 - i) * ap[0] + i * ap[1] + 2) / 5);
            ap[6] = 0;
            ap[7] = 255;
        }
        uint64_t ab = (uint64_t)blk[2] | ((uint64_t)blk[3] << 8) | ((uint64_t)blk[4] << 16)
                    | ((uint64_t)blk[5] << 24) | ((uint64_t)blk[6] << 32) | ((uint64_t)blk[7] << 40);
        for (int i = 0; i < 16; i++)
            out[i][3] = ap[(ab >> (3 * i)) & 7u];
    }
}

int nv2a_decode_texture_rgba8(const Guest *g, const Nv2aTexDesc *t, uint8_t *out_rgba)
{
    uint32_t w = t->width, h = t->height, cf = t->fmt;
    if (!g || !t->enabled || !w || !h || w > 2048 || h > 2048)
        return 0;

    if (tex_is_dxt(cf)) {
        uint32_t bw = (w + 3) / 4, bh = (h + 3) / 4;
        uint32_t bsz = (cf == 0x0Cu) ? 8u : 16u;
        const uint8_t *src = guest_ptr(g, t->offset, bw * bh * bsz);
        if (!src) return 0;
        for (uint32_t by = 0; by < bh; by++) {
            for (uint32_t bx = 0; bx < bw; bx++) {
                uint8_t px[16][4];
                decode_dxt_block(src + (by * bw + bx) * bsz, cf, px);
                for (uint32_t py = 0; py < 4 && by * 4 + py < h; py++) {
                    for (uint32_t px_i = 0; px_i < 4 && bx * 4 + px_i < w; px_i++) {
                        uint8_t *dst = out_rgba + ((by * 4 + py) * w + (bx * 4 + px_i)) * 4;
                        memcpy(dst, px[py * 4 + px_i], 4);
                    }
                }
            }
        }
        return 1;
    }

    uint32_t bpp = 4;
    if (cf == 0x00 || cf == 0x01 || cf == 0x0B || cf == 0x13 || cf == 0x19 || cf == 0x1F) bpp = 1;
    else if (cf == 0x02 || cf == 0x03 || cf == 0x04 || cf == 0x05 || cf == 0x10 || cf == 0x11
             || cf == 0x1A || cf == 0x1C || cf == 0x1D || cf == 0x24 || cf == 0x25) bpp = 2;

    uint32_t pitch = t->swizzled ? (w * bpp) : (t->pitch ? t->pitch : w * bpp);
    const uint8_t *src = guest_ptr(g, t->offset, pitch * h);
    if (!src) return 0;
    const uint8_t *pal = (cf == 0x0B && t->palette) ? guest_ptr(g, t->palette, 256 * 4) : NULL;

    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const uint8_t *p = t->swizzled
                ? src + swizzle_off(x, y, w, h) * bpp
                : src + y * pitch + x * bpp;
            uint8_t *dst = out_rgba + (y * w + x) * 4;
            switch (cf) {
            case 0x06: case 0x12: /* A8R8G8B8 (BGRA in LE) */
                dst[0] = p[2]; dst[1] = p[1]; dst[2] = p[0]; dst[3] = p[3];
                break;
            case 0x07: case 0x1E: /* X8R8G8B8 */
                dst[0] = p[2]; dst[1] = p[1]; dst[2] = p[0]; dst[3] = 255;
                break;
            case 0x0B: /* SZ_I8_A8R8G8B8 (256-entry ARGB palette) */
                if (pal) {
                    const uint8_t *pe = pal + (uint32_t)p[0] * 4;
                    dst[0] = pe[2]; dst[1] = pe[1]; dst[2] = pe[0]; dst[3] = pe[3];
                } else {
                    dst[0] = dst[1] = dst[2] = p[0]; dst[3] = 255;
                }
                break;
            case 0x3C: case 0x3D: case 0x3E: case 0x3F: /* R8G8B8A8 / B8G8R8A8 */
                dst[0] = p[2]; dst[1] = p[1]; dst[2] = p[0]; dst[3] = (cf & 1) ? 255 : p[3];
                break;
            case 0x05: case 0x11: /* R5G6B5 */
                rgb565_to_rgba(le16(p), dst);
                break;
            case 0x04: case 0x1D: { /* A4R4G4B4 */
                uint16_t v = le16(p);
                dst[0] = (uint8_t)(((v >> 8) & 15) * 17);
                dst[1] = (uint8_t)(((v >> 4) & 15) * 17);
                dst[2] = (uint8_t)((v & 15) * 17);
                dst[3] = (uint8_t)(((v >> 12) & 15) * 17);
                break;
            }
            case 0x02: case 0x10: { /* A1R5G5B5 */
                uint16_t v = le16(p);
                dst[0] = (uint8_t)((((v >> 10) & 31) * 255) / 31);
                dst[1] = (uint8_t)((((v >> 5) & 31) * 255) / 31);
                dst[2] = (uint8_t)(((v & 31) * 255) / 31);
                dst[3] = (v & 0x8000u) ? 255 : 0;
                break;
            }
            case 0x03: case 0x1C: { /* X1R5G5B5 */
                uint16_t v = le16(p);
                dst[0] = (uint8_t)((((v >> 10) & 31) * 255) / 31);
                dst[1] = (uint8_t)((((v >> 5) & 31) * 255) / 31);
                dst[2] = (uint8_t)(((v & 31) * 255) / 31);
                dst[3] = 255;
                break;
            }
            case 0x00: case 0x13: /* L8 / LIN_L8 */
                dst[0] = dst[1] = dst[2] = p[0]; dst[3] = 255;
                break;
            case 0x01: /* AY8 */
                dst[0] = dst[1] = dst[2] = dst[3] = p[0];
                break;
            case 0x19: case 0x1F: /* A8 / LIN_A8 */
                dst[0] = dst[1] = dst[2] = 255; dst[3] = p[0];
                break;
            case 0x1A: /* A8Y8 */
                dst[0] = dst[1] = dst[2] = p[0]; dst[3] = p[1];
                break;
            case 0x24: case 0x25: { /* YUY2 / UYVY */
                const uint8_t *gpair = src + y * pitch + (x & ~1u) * 2;
                int yoff = (cf == 0x24) ? 0 : 1;
                int c = (int)gpair[(x & 1u) ? 2 + yoff : yoff] - 16;
                int d = (int)gpair[1 - yoff] - 128;
                int e = (int)gpair[3 - yoff] - 128;
                int r = (298 * c + 409 * e + 128) >> 8;
                int gr = (298 * c - 100 * d - 208 * e + 128) >> 8;
                int b = (298 * c + 516 * d + 128) >> 8;
                dst[0] = (uint8_t)(r < 0 ? 0 : r > 255 ? 255 : r);
                dst[1] = (uint8_t)(gr < 0 ? 0 : gr > 255 ? 255 : gr);
                dst[2] = (uint8_t)(b < 0 ? 0 : b > 255 ? 255 : b);
                dst[3] = 255;
                break;
            }
            default:
                if (bpp == 4) { dst[0] = p[2]; dst[1] = p[1]; dst[2] = p[0]; dst[3] = p[3]; }
                else { dst[0] = dst[1] = dst[2] = dst[3] = 255; }
                break;
            }
        }
    }
    return 1;
}

/* ── vertex fetching & transformation ─────────────────────── */

static int attr_elem_bytes(uint8_t type, uint8_t size)
{
    if (!size) return 0;
    switch (type) {
    case 0: case 4: return size;        /* UBYTE D3D / OGL */
    case 1: case 5: return size * 2;    /* SHORT NORM / SHORT */
    case 2:         return size * 4;    /* FLOAT */
    case 6:         return 4;           /* CMP 11:11:10 */
    default:        return size * 4;
    }
}

static void read_attr_ptr(const uint8_t *p, uint8_t type, uint8_t size, float out[4])
{
    out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;
    if (!p || !size) return;
    if (type == 2) { /* FLOAT */
        for (uint8_t i = 0; i < size && i < 4; i++)
            out[i] = u32_to_f(le32(p + i * 4));
    } else if (type == 0) { /* D3D UBYTE4 (BGRA) */
        if (size >= 4) {
            out[0] = p[2] / 255.0f;
            out[1] = p[1] / 255.0f;
            out[2] = p[0] / 255.0f;
            out[3] = p[3] / 255.0f;
        } else {
            for (uint8_t i = 0; i < size; i++) out[i] = p[i] / 255.0f;
        }
    } else if (type == 4) { /* OGL UBYTE (RGBA) */
        for (uint8_t i = 0; i < size && i < 4; i++)
            out[i] = p[i] / 255.0f;
    } else if (type == 1) { /* SHORT_NORM */
        for (uint8_t i = 0; i < size && i < 4; i++)
            out[i] = (float)(int16_t)le16(p + i * 2) / 32767.0f;
    } else if (type == 5) { /* SHORT */
        for (uint8_t i = 0; i < size && i < 4; i++)
            out[i] = (float)(int16_t)le16(p + i * 2);
    }
}

static void fetch_array_vert(const Nv2aPgraph *pg, uint32_t vi, RawVert *v)
{
    memcpy(v->a, pg->cur_attr, sizeof v->a);
    v->pos_comps = pg->attr[0].size ? pg->attr[0].size : 4;
    for (int a = 0; a < MAX_ATTRS; a++) {
        const AttrState *st = &pg->attr[a];
        if (!st->size) continue;
        uint32_t stride = st->stride ? st->stride : (uint32_t)attr_elem_bytes(st->type, st->size);
        const uint8_t *p = guest_ptr(pg->g, (st->offset & 0x03FFFFFFu) + vi * stride,
                                     (uint32_t)attr_elem_bytes(st->type, st->size));
        read_attr_ptr(p, st->type, st->size, v->a[a]);
    }
}

static void decode_inline_verts(Nv2aPgraph *pg)
{
    uint32_t stride_words = 0;
    for (int a = 0; a < MAX_ATTRS; a++)
        if (pg->attr[a].size)
            stride_words += (uint32_t)((attr_elem_bytes(pg->attr[a].type, pg->attr[a].size) + 3) / 4);
    if (!stride_words)
        return;

    uint32_t nv = pg->inl_count / stride_words;
    for (uint32_t i = 0; i < nv && pg->raw_count < MAX_RAW_VERTS; i++) {
        RawVert *v = &pg->raw[pg->raw_count++];
        memcpy(v->a, pg->cur_attr, sizeof v->a);
        v->pos_comps = pg->attr[0].size ? pg->attr[0].size : 4;
        uint32_t wpos = i * stride_words;
        for (int a = 0; a < MAX_ATTRS; a++) {
            if (!pg->attr[a].size) continue;
            uint32_t nw = (uint32_t)((attr_elem_bytes(pg->attr[a].type, pg->attr[a].size) + 3) / 4);
            uint8_t bytes[16];
            for (uint32_t k = 0; k < nw && k < 4; k++)
                st_le32(bytes + k * 4, pg->inl[wpos + k]);
            read_attr_ptr(bytes, pg->attr[a].type, pg->attr[a].size, v->a[a]);
            wpos += nw;
        }
    }
}

static void transform_vert(const Nv2aPgraph *pg, const RawVert *r, const Nv2aTexDesc *tex,
                           int use_vsh, int use_ffp, Nv2aVert *o)
{
    float w = (float)(pg->clip_w ? pg->clip_w : 640);
    float h = (float)(pg->clip_h ? pg->clip_h : 480);

    if (use_vsh) {
        Nv2aVshOutput vo;
        if (nv2a_vsh_run(r->a, &vo)) {
            float sx = vo.pos[0], sy = vo.pos[1], sz = vo.pos[2], sw = vo.pos[3];
            float nx = (sx / w) * 2.0f - 1.0f;
            float ny = (sy / h) * 2.0f - 1.0f;
            const float *vps = nv2a_vsh_constant(58);
            const float *vpo = nv2a_vsh_constant(59);
            float zmax = (vps && fabsf(vps[2]) > 10.0f) ? (fabsf(vps[2]) + fabsf(vpo[2])) : 1.0f;
            float nz = (zmax > 1e-5f) ? (sz / zmax) : 0.5f;
            if (nz < 0.0f) nz = 0.0f;
            if (nz > 1.0f) nz = 1.0f;
            float cw = (fabsf(sw) > 1e-5f && fabsf(sw) < 1e6f) ? sw : 1.0f;
            o->x = nx * cw;
            o->y = ny * cw;
            o->z = nz * cw;
            o->w = cw;
            o->r = vo.d0[0];
            o->g = vo.d0[1];
            o->b = vo.d0[2];
            o->a = vo.d0[3];
            float tu = vo.tex[0][0], tv = vo.tex[0][1];
            if (fabsf(vo.tex[0][3]) > 1e-5f && fabsf(vo.tex[0][3] - 1.0f) > 1e-5f) {
                tu /= vo.tex[0][3];
                tv /= vo.tex[0][3];
            }
            if (tex->enabled && !tex->swizzled && !tex_is_dxt(tex->fmt) && tex->width && tex->height) {
                o->u = tu / (float)tex->width;
                o->v = tv / (float)tex->height;
            } else {
                o->u = tu;
                o->v = tv;
            }
            return;
        }
    }

    if (use_ffp) {
        const float *m = pg->composite;
        float x = r->a[0][0], y = r->a[0][1], z = r->a[0][2], pw = (r->pos_comps >= 4) ? r->a[0][3] : 1.0f;
        float cx = m[0] * x + m[1] * y + m[2] * z + m[3] * pw;
        float cy = m[4] * x + m[5] * y + m[6] * z + m[7] * pw;
        float cz = m[8] * x + m[9] * y + m[10] * z + m[11] * pw;
        float cw = m[12] * x + m[13] * y + m[14] * z + m[15] * pw;
        if (pg->vp_set && fabsf(pg->vp_scale[0]) > 1.0f && fabsf(pg->vp_scale[1]) > 1.0f && fabsf(cw) > 1e-6f) {
            float sx = cx / cw, sy = cy / cw, sz = cz / cw;
            float nx = (sx - pg->vp_offset[0]) / pg->vp_scale[0];
            float ny = -(sy - pg->vp_offset[1]) / pg->vp_scale[1];
            float nz = (fabsf(pg->vp_scale[2]) > 1e-5f)
                     ? ((sz - pg->vp_offset[2]) / pg->vp_scale[2]) : 0.5f;
            o->x = nx * cw;
            o->y = ny * cw;
            o->z = nz * cw;
            o->w = cw;
        } else {
            o->x = cx;
            o->y = -cy;
            o->z = cz;
            o->w = cw;
        }
    } else {
        /* Screen-space pre-transformed vertex (x in [0..w], y in [0..h]). */
        o->x = (r->a[0][0] / w) * 2.0f - 1.0f;
        o->y = (r->a[0][1] / h) * 2.0f - 1.0f;
        o->z = (r->a[0][2] >= 0.0f && r->a[0][2] <= 1.0f) ? r->a[0][2] : 0.5f;
        o->w = 1.0f;
    }

    o->r = r->a[3][0];
    o->g = r->a[3][1];
    o->b = r->a[3][2];
    o->a = r->a[3][3];

    if (tex->enabled && !tex->swizzled && !tex_is_dxt(tex->fmt) && tex->width && tex->height) {
        o->u = r->a[9][0] / (float)tex->width;
        o->v = r->a[9][1] / (float)tex->height;
    } else {
        o->u = r->a[9][0];
        o->v = r->a[9][1];
    }
}

static void emit_tri(Nv2aPgraph *pg, uint32_t *out_n,
                     const Nv2aVert *a, const Nv2aVert *b, const Nv2aVert *c)
{
    if (*out_n + 3 > MAX_OUT_VERTS) return;
    pg->out[(*out_n)++] = *a;
    pg->out[(*out_n)++] = *b;
    pg->out[(*out_n)++] = *c;
}

static void flush_batch(Nv2aPgraph *pg)
{
    if (!pg->prim || !pg->cb.on_draw)
        return;

    if (pg->inl_count) {
        decode_inline_verts(pg);
    } else if (pg->idx_count) {
        for (uint32_t i = 0; i < pg->idx_count && pg->raw_count < MAX_RAW_VERTS; i++)
            fetch_array_vert(pg, pg->idx[i], &pg->raw[pg->raw_count++]);
    }
    if (pg->raw_count < 3)
        return;

    Nv2aTexDesc tex0;
    build_tex0(pg, &tex0);

    int use_vsh = ((pg->xf_mode & 3u) == 2u);
    int use_ffp = !use_vsh && pg->composite_set && pg->raw[0].pos_comps < 4;

    uint32_t out_n = 0;
    Nv2aVert v0, v1, v2, v3;
    switch (pg->prim) {
    case 5: /* TRIANGLES */
        for (uint32_t i = 0; i + 2 < pg->raw_count; i += 3) {
            transform_vert(pg, &pg->raw[i], &tex0, use_vsh, use_ffp, &v0);
            transform_vert(pg, &pg->raw[i + 1], &tex0, use_vsh, use_ffp, &v1);
            transform_vert(pg, &pg->raw[i + 2], &tex0, use_vsh, use_ffp, &v2);
            emit_tri(pg, &out_n, &v0, &v1, &v2);
        }
        break;
    case 6: /* TRIANGLE_STRIP */
        for (uint32_t i = 0; i + 2 < pg->raw_count; i++) {
            transform_vert(pg, &pg->raw[i], &tex0, use_vsh, use_ffp, &v0);
            transform_vert(pg, &pg->raw[i + 1], &tex0, use_vsh, use_ffp, &v1);
            transform_vert(pg, &pg->raw[i + 2], &tex0, use_vsh, use_ffp, &v2);
            if (i & 1) emit_tri(pg, &out_n, &v0, &v2, &v1);
            else emit_tri(pg, &out_n, &v0, &v1, &v2);
        }
        break;
    case 7: case 10: /* TRIANGLE_FAN / POLYGON */
        transform_vert(pg, &pg->raw[0], &tex0, use_vsh, use_ffp, &v0);
        for (uint32_t i = 1; i + 1 < pg->raw_count; i++) {
            transform_vert(pg, &pg->raw[i], &tex0, use_vsh, use_ffp, &v1);
            transform_vert(pg, &pg->raw[i + 1], &tex0, use_vsh, use_ffp, &v2);
            emit_tri(pg, &out_n, &v0, &v1, &v2);
        }
        break;
    case 8: /* QUADS */
        for (uint32_t i = 0; i + 3 < pg->raw_count; i += 4) {
            transform_vert(pg, &pg->raw[i], &tex0, use_vsh, use_ffp, &v0);
            transform_vert(pg, &pg->raw[i + 1], &tex0, use_vsh, use_ffp, &v1);
            transform_vert(pg, &pg->raw[i + 2], &tex0, use_vsh, use_ffp, &v2);
            transform_vert(pg, &pg->raw[i + 3], &tex0, use_vsh, use_ffp, &v3);
            emit_tri(pg, &out_n, &v0, &v1, &v2);
            emit_tri(pg, &out_n, &v0, &v2, &v3);
        }
        break;
    case 9: /* QUAD_STRIP */
        for (uint32_t i = 0; i + 3 < pg->raw_count; i += 2) {
            transform_vert(pg, &pg->raw[i], &tex0, use_vsh, use_ffp, &v0);
            transform_vert(pg, &pg->raw[i + 1], &tex0, use_vsh, use_ffp, &v1);
            transform_vert(pg, &pg->raw[i + 2], &tex0, use_vsh, use_ffp, &v2);
            transform_vert(pg, &pg->raw[i + 3], &tex0, use_vsh, use_ffp, &v3);
            emit_tri(pg, &out_n, &v0, &v1, &v3);
            emit_tri(pg, &out_n, &v0, &v3, &v2);
        }
        break;
    default:
        break;
    }

    if (!out_n)
        return;

    /* Diagnostic on first draw if env XB360_DBG_DRAW is set (PC host only) */
#ifndef __XSDK__
    {
        static int dbg = -1;
        if (dbg < 0) dbg = getenv("XB360_DBG_DRAW") != NULL;
        if (dbg && dbg <= 5) {
            dbg++;
            fprintf(stderr, "  [PG] prim=%u raw=%u inl=%u idx=%u xf=%u comp=%d tex_ctl0=%08X tex_fmt=%08X tex_off=%08X\n",
                    pg->prim, pg->raw_count, pg->inl_count, pg->idx_count,
                    pg->xf_mode, pg->composite_set, pg->tex0_ctl0, pg->tex0_fmt, pg->tex0_offset);
            for (int a = 0; a < MAX_ATTRS; a++)
                if (pg->attr[a].size)
                    fprintf(stderr, "    attr[%d]: type=%u size=%u stride=%u off=%08X\n",
                            a, pg->attr[a].type, pg->attr[a].size, pg->attr[a].stride, pg->attr[a].offset);
            for (uint32_t vi = 0; vi < 6 && vi < out_n; vi++)
                fprintf(stderr, "    out[%u]: pos=(%.2f,%.2f,%.2f,%.2f) uv=(%.4f,%.4f) col=(%.2f,%.2f,%.2f,%.2f)\n",
                        vi, pg->out[vi].x, pg->out[vi].y, pg->out[vi].z, pg->out[vi].w,
                        pg->out[vi].u, pg->out[vi].v,
                        pg->out[vi].r, pg->out[vi].g, pg->out[vi].b, pg->out[vi].a);
        }
    }
#endif

    Nv2aDrawBatch b;
    memset(&b, 0, sizeof b);
    b.verts = pg->out;
    b.count = out_n;
    b.tex0 = tex0;
    b.color_offset = pg->color_offset;
    b.surface_w = pg->clip_w ? pg->clip_w : 640;
    b.surface_h = pg->clip_h ? pg->clip_h : 480;
    b.blend_enable = pg->blend_enable;
    b.blend_src = pg->blend_src;
    b.blend_dst = pg->blend_dst;
    b.depth_test = pg->depth_test;
    b.depth_write = pg->depth_write;
    b.depth_func = pg->depth_func;
    b.cull_enable = pg->cull_enable;
    b.cull_face = pg->cull_face;
    b.front_face = pg->front_face;
    b.alpha_test = pg->alpha_test;
    b.alpha_func = pg->alpha_func;
    b.alpha_ref = pg->alpha_ref;
    pg->cb.on_draw(pg->cb_user, &b);
}

static void push_imm_vert(Nv2aPgraph *pg, int comps)
{
    if (!pg->prim || pg->raw_count >= MAX_RAW_VERTS) return;
    RawVert *v = &pg->raw[pg->raw_count++];
    memcpy(v->a, pg->cur_attr, sizeof v->a);
    v->pos_comps = comps;
}

/* ── method entry point ───────────────────────────────────── */

void nv2a_pgraph_method(Nv2aPgraph *pg, uint32_t subch, uint32_t method, uint32_t param)
{
    if (!pg || subch != 0)
        return;

    /* Vertex array offsets & formats */
    if (method >= 0x1720u && method < 0x1720u + MAX_ATTRS * 4) {
        pg->attr[(method - 0x1720u) / 4].offset = param;
        return;
    }
    if (method >= 0x1760u && method < 0x1760u + MAX_ATTRS * 4) {
        AttrState *a = &pg->attr[(method - 0x1760u) / 4];
        a->type = (uint8_t)(param & 0x0Fu);
        a->size = (uint8_t)((param >> 4) & 0x0Fu);
        if (a->size == 7) a->size = 3;
        a->stride = (uint16_t)((param >> 8) & 0xFFu);
        return;
    }
    /* Immediate vertex attributes */
    if (method >= 0x1500u && method <= 0x1508u) { /* SET_VERTEX3F */
        uint32_t c = (method - 0x1500u) / 4;
        pg->cur_attr[0][c] = u32_to_f(param);
        if (c == 2) { pg->cur_attr[0][3] = 1.0f; push_imm_vert(pg, 3); }
        return;
    }
    if (method >= 0x1518u && method <= 0x1524u) { /* SET_VERTEX4F */
        uint32_t c = (method - 0x1518u) / 4;
        pg->cur_attr[0][c] = u32_to_f(param);
        if (c == 3) push_imm_vert(pg, 4);
        return;
    }
    if (method >= 0x1880u && method < 0x1880u + MAX_ATTRS * 8) { /* SET_VERTEX_DATA2F_M */
        uint32_t a = (method - 0x1880u) / 8, c = ((method - 0x1880u) / 4) & 1;
        pg->cur_attr[a][c] = u32_to_f(param);
        if (a == 0 && c == 1) { pg->cur_attr[0][2] = 0.0f; pg->cur_attr[0][3] = 1.0f; push_imm_vert(pg, 2); }
        return;
    }
    if (method >= 0x1A00u && method < 0x1A00u + MAX_ATTRS * 16) { /* SET_VERTEX_DATA4F_M */
        uint32_t a = (method - 0x1A00u) / 16, c = ((method - 0x1A00u) / 4) & 3;
        pg->cur_attr[a][c] = u32_to_f(param);
        if (a == 0 && c == 3) push_imm_vert(pg, 4);
        return;
    }
    if (method >= 0x1940u && method < 0x1940u + MAX_ATTRS * 4) { /* SET_VERTEX_DATA4UB */
        uint32_t a = (method - 0x1940u) / 4;
        pg->cur_attr[a][0] = ((param >> 16) & 0xFFu) / 255.0f;
        pg->cur_attr[a][1] = ((param >> 8) & 0xFFu) / 255.0f;
        pg->cur_attr[a][2] = (param & 0xFFu) / 255.0f;
        pg->cur_attr[a][3] = ((param >> 24) & 0xFFu) / 255.0f;
        return;
    }
    if (method >= 0x1900u && method < 0x1900u + MAX_ATTRS * 4) { /* SET_VERTEX_DATA2S */
        uint32_t a = (method - 0x1900u) / 4;
        pg->cur_attr[a][0] = (float)(int16_t)(param & 0xFFFFu);
        pg->cur_attr[a][1] = (float)(int16_t)(param >> 16);
        return;
    }
    /* Composite matrix, viewport & vertex programs */
    if (method >= 0x0680u && method <= 0x06BCu) {
        pg->composite[(method - 0x0680u) / 4] = u32_to_f(param);
        pg->composite_set = 1;
        return;
    }
    if (method >= 0x09D0u && method < 0x09E0u) {
        nv2a_vsh_constant_component(57, (method - 0x09D0u) / 4, param);
        return;
    }
    if (method >= 0x0A20u && method <= 0x0A2Cu) {
        pg->vp_offset[(method - 0x0A20u) / 4] = u32_to_f(param);
        pg->vp_set = 1;
        nv2a_vsh_constant_component(59, (method - 0x0A20u) / 4, param);
        return;
    }
    if (method >= 0x0A50u && method < 0x0A60u) {
        nv2a_vsh_constant_component(56, (method - 0x0A50u) / 4, param);
        return;
    }
    if (method >= 0x0AF0u && method <= 0x0AFCu) {
        pg->vp_scale[(method - 0x0AF0u) / 4] = u32_to_f(param);
        pg->vp_set = 1;
        nv2a_vsh_constant_component(58, (method - 0x0AF0u) / 4, param);
        return;
    }
    if (method >= 0x0B00u && method < 0x0B80u) {
        nv2a_vsh_program_word(param);
        return;
    }
    if (method >= 0x0B80u && method < 0x0C00u) {
        nv2a_vsh_constant_word(((method - 0x0B80u) >> 2) & 3u, param);
        return;
    }

    switch (method) {
    case 0x0200u: pg->clip_x = param & 0xFFFFu; pg->clip_w = param >> 16; break;
    case 0x0204u: pg->clip_y = param & 0xFFFFu; pg->clip_h = param >> 16; break;
    case 0x0208u: pg->surf_fmt = param; break;
    case 0x020Cu: pg->surf_pitch = param & 0xFFFFu; break;
    case 0x0210u: pg->color_offset = param; break;
    case 0x0214u: pg->zeta_offset = param; break;
    case 0x0300u: pg->alpha_test = param != 0; break;
    case 0x0304u: pg->blend_enable = param != 0; break;
    case 0x0308u: pg->cull_enable = param != 0; break;
    case 0x030Cu: pg->depth_test = param != 0; break;
    case 0x033Cu: pg->alpha_func = param; break;
    case 0x0340u: pg->alpha_ref = param; break;
    case 0x0344u: pg->blend_src = param; break;
    case 0x0348u: pg->blend_dst = param; break;
    case 0x0354u: pg->depth_func = param; break;
    case 0x035Cu: pg->depth_write = param != 0; break;
    case 0x039Cu: pg->cull_face = param; break;
    case 0x03A0u: pg->front_face = param; break;
    case 0x1B00u: pg->tex0_offset = param; break;
    case 0x1B04u: pg->tex0_fmt = param; break;
    case 0x1B08u: pg->tex0_addr = param; break;
    case 0x1B0Cu: pg->tex0_ctl0 = param; break;
    case 0x1B10u: pg->tex0_ctl1 = param; break;
    case 0x1B1Cu: pg->tex0_rect = param; break;
    case 0x1B20u: pg->tex0_palette = param & ~0x3Fu; break;
    case 0x1D8Cu: pg->zstencil_clear = param; break;
    case 0x1D90u: pg->clear_color = param; break;
    case 0x1D98u: pg->clear_rect_h = param; pg->clear_rect_set |= 1; break;
    case 0x1D9Cu: pg->clear_rect_v = param; pg->clear_rect_set |= 2; break;
    case 0x1E70u: pg->stage_program = param; pg->stage_program_set = 1; break;
    case 0x1E94u: pg->xf_mode = param; break;
    case 0x1E98u: nv2a_vsh_set_cxt_write(param); break;
    case 0x1E9Cu: nv2a_vsh_set_load_slot(param); break;
    case 0x1EA0u: nv2a_vsh_set_start_slot(param); break;
    case 0x1EA4u: nv2a_vsh_set_constant_load(param); break;
    case 0x1D94u: /* CLEAR_SURFACE */
        if (pg->cb.on_clear) {
            uint32_t sw = pg->clip_w ? pg->clip_w : 640;
            uint32_t sh = pg->clip_h ? pg->clip_h : 480;
            uint32_t cx = pg->clip_x, cy = pg->clip_y, cw = sw, ch = sh;
            if (pg->clear_rect_set == 3) {
                uint32_t x0 = pg->clear_rect_h & 0xFFFFu, x1 = pg->clear_rect_h >> 16;
                uint32_t y0 = pg->clear_rect_v & 0xFFFFu, y1 = pg->clear_rect_v >> 16;
                if (x1 >= x0 && y1 >= y0) {
                    cx = x0; cy = y0; cw = x1 - x0 + 1; ch = y1 - y0 + 1;
                }
            }
            pg->cb.on_clear(pg->cb_user, pg->clear_color, param, cx, cy, cw, ch,
                            pg->color_offset, sw, sh);
        }
        break;
    case 0x17FCu: /* SET_BEGIN_END */
        if (param == 0) {
            flush_batch(pg);
            pg->prim = 0;
        } else {
            pg->prim = param;
            pg->raw_count = 0;
            pg->idx_count = 0;
            pg->inl_count = 0;
        }
        break;
    case 0x1800u: /* ARRAY_ELEMENT16 */
        if (pg->prim && pg->idx_count + 2 <= MAX_INDICES) {
            pg->idx[pg->idx_count++] = param & 0xFFFFu;
            pg->idx[pg->idx_count++] = param >> 16;
        }
        break;
    case 0x1808u: /* ARRAY_ELEMENT32 */
        if (pg->prim && pg->idx_count < MAX_INDICES)
            pg->idx[pg->idx_count++] = param;
        break;
    case 0x1810u: /* DRAW_ARRAYS */
        if (pg->prim) {
            uint32_t first = param & 0x00FFFFFFu;
            uint32_t count = (param >> 24) + 1u;
            for (uint32_t i = 0; i < count && pg->raw_count < MAX_RAW_VERTS; i++)
                fetch_array_vert(pg, first + i, &pg->raw[pg->raw_count++]);
        }
        break;
    case 0x1818u: /* INLINE_ARRAY */
        if (pg->prim && pg->inl_count < MAX_INLINE)
            pg->inl[pg->inl_count++] = param;
        break;
    default:
        break;
    }
}

void nv2a_pgraph_flip(Nv2aPgraph *pg, uint32_t pcrtc_start)
{
    if (!pg || !pg->cb.on_flip)
        return;
    uint32_t w = pg->clip_w ? pg->clip_w : 640;
    uint32_t h = pg->clip_h ? pg->clip_h : 480;
    uint32_t pitch = pg->surf_pitch ? pg->surf_pitch : w * 4;
    pg->cb.on_flip(pg->cb_user, pcrtc_start ? pcrtc_start : pg->color_offset, w, h, pitch);
}
