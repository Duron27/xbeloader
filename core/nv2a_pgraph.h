/* Portable, endian-neutral NV2A PGRAPH state tracker & draw batch extractor.
 * No Vulkan or platform headers here: outputs decoded triangle lists, clear
 * rects, texture descriptors, and flip notifications through Nv2aCallbacks. */
#ifndef XB360_NV2A_PGRAPH_H
#define XB360_NV2A_PGRAPH_H
#include <stdint.h>
#include "guest.h"

typedef struct Nv2aVert {
    float x, y, z, w;      /* clip-space position (Vulkan NDC: y down, z 0..1) */
    float r, g, b, a;      /* diffuse color 0..1 */
    float u, v;            /* texcoord 0 (normalized 0..1) */
} Nv2aVert;

typedef struct Nv2aTexDesc {
    int enabled;
    uint32_t offset;       /* physical offset in guest RAM */
    uint32_t palette;      /* physical offset of 256-entry ARGB palette (0x0B) */
    uint32_t fmt;          /* NV097_SET_TEXTURE_FORMAT color format (bits 14:8) */
    uint32_t width;
    uint32_t height;
    uint32_t pitch;        /* bytes per row (for linear formats) */
    uint32_t address;      /* wrap modes */
    int swizzled;
} Nv2aTexDesc;

typedef struct Nv2aDrawBatch {
    const Nv2aVert *verts; /* triangle list (count is a multiple of 3) */
    uint32_t count;
    Nv2aTexDesc tex0;
    uint32_t color_offset;
    uint32_t surface_w, surface_h;
    int blend_enable;
    uint32_t blend_src, blend_dst;
    int depth_test, depth_write;
    uint32_t depth_func;
    int cull_enable;
    uint32_t cull_face, front_face;
    int alpha_test;
    uint32_t alpha_func, alpha_ref;
} Nv2aDrawBatch;

typedef struct Nv2aCallbacks {
    void (*on_clear)(void *user, uint32_t color_argb, uint32_t flags,
                     uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                     uint32_t color_offset, uint32_t surf_w, uint32_t surf_h);
    void (*on_draw)(void *user, const Nv2aDrawBatch *batch);
    void (*on_flip)(void *user, uint32_t fb_offset, uint32_t width, uint32_t height, uint32_t pitch);
} Nv2aCallbacks;

typedef struct Nv2aPgraph Nv2aPgraph;

Nv2aPgraph *nv2a_pgraph_create(const Guest *g);
void nv2a_pgraph_destroy(Nv2aPgraph *pg);
void nv2a_pgraph_set_callbacks(Nv2aPgraph *pg, const Nv2aCallbacks *cb, void *user);
void nv2a_pgraph_method(Nv2aPgraph *pg, uint32_t subch, uint32_t method, uint32_t param);
void nv2a_pgraph_flip(Nv2aPgraph *pg, uint32_t pcrtc_start);

/* Decodes an NV2A texture from guest RAM into width*height*4 RGBA8 bytes.
 * Returns 1 on success, 0 if format/address is invalid. */
int nv2a_decode_texture_rgba8(const Guest *g, const Nv2aTexDesc *t, uint8_t *out_rgba);

#endif
