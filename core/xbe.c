#include "xbe.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "le.h"

/* Header field offsets (Caustik's XBE format notes; same as xboxrecomp). */
enum {
    H_MAGIC = 0x000,
    H_BASE = 0x104,
    H_HEADERS_SIZE = 0x108,
    H_IMAGE_SIZE = 0x10C,
    H_CERT = 0x118,
    H_NUM_SECTIONS = 0x11C,
    H_SECTIONS = 0x120,
    H_ENTRY = 0x128,
    H_TLS = 0x12C,
    H_STACK_COMMIT = 0x130,
    H_HEAP_RESERVE = 0x134,
    H_HEAP_COMMIT = 0x138,
    H_THUNK = 0x158,
    H_NUM_LIBS = 0x160,
    H_LIBS = 0x164,
    H_MIN = 0x178,

    SEC_SIZE = 0x38,
    LIB_SIZE = 0x10,

    C_TITLE_ID = 0x08,
    C_TITLE_NAME = 0x0C,  /* 40 UTF-16LE units */
    C_MEDIA = 0x9C,
    C_REGION = 0xA0,
    C_VERSION = 0xAC,
    C_MIN = 0xB0,
};

static const uint32_t ENTRY_KEY_RETAIL = 0xA8FC57ABu, ENTRY_KEY_DEBUG = 0x94859D4Bu;
static const uint32_t THUNK_KEY_RETAIL = 0x5B6D40B6u, THUNK_KEY_DEBUG = 0xEFB1F152u;

static int fail(char *err, size_t n, const char *fmt, ...)
{
    if (err && n) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, n, fmt, ap);
        va_end(ap);
    }
    return -1;
}

/* File pointer for header VA va with len bytes, or NULL. Header VAs point into
 * the first headers_size bytes, which load at base. */
static const uint8_t *hdr_at(const Xbe *x, const uint8_t *file, size_t size, uint32_t va, uint32_t len)
{
    if (va < x->base)
        return NULL;
    uint32_t off = va - x->base;
    if (off >= x->headers_size || len > x->headers_size - off || off > size || len > size - off)
        return NULL;
    return file + off;
}

static void utf16le_to_utf8(const uint8_t *src, unsigned units, char *dst, size_t dst_size)
{
    size_t o = 0;
    for (unsigned i = 0; i < units; i++) {
        uint32_t c = le16(src + 2 * i);
        if (c == 0)
            break;
        char buf[3];
        size_t n;
        if (c < 0x80) {
            buf[0] = (char)c;
            n = 1;
        } else if (c < 0x800) {
            buf[0] = (char)(0xC0 | c >> 6);
            buf[1] = (char)(0x80 | (c & 0x3F));
            n = 2;
        } else {  /* surrogates pass through as-is; titles are BMP text */
            buf[0] = (char)(0xE0 | c >> 12);
            buf[1] = (char)(0x80 | (c >> 6 & 0x3F));
            buf[2] = (char)(0x80 | (c & 0x3F));
            n = 3;
        }
        if (o + n >= dst_size)
            break;
        memcpy(dst + o, buf, n);
        o += n;
    }
    dst[o] = 0;
}

static void copy_cstr(char *dst, size_t dst_size, const uint8_t *src, size_t max)
{
    size_t i = 0;
    for (; i < max && i + 1 < dst_size && src[i]; i++)
        dst[i] = (char)src[i];
    dst[i] = 0;
}

int xbe_parse(const uint8_t *file, size_t size, Xbe *x, char *err, size_t err_size)
{
    memset(x, 0, sizeof *x);
    if (size < H_MIN || memcmp(file + H_MAGIC, "XBEH", 4) != 0)
        return fail(err, err_size, "not an XBE (no XBEH magic)");

    x->base = le32(file + H_BASE);
    x->headers_size = le32(file + H_HEADERS_SIZE);
    x->image_size = le32(file + H_IMAGE_SIZE);
    x->tls_va = le32(file + H_TLS);
    x->stack_commit = le32(file + H_STACK_COMMIT);
    x->heap_reserve = le32(file + H_HEAP_RESERVE);
    x->heap_commit = le32(file + H_HEAP_COMMIT);
    if (x->headers_size < H_MIN || x->headers_size > size)
        return fail(err, err_size, "bad header size 0x%X", (unsigned)x->headers_size);
    if (x->base >= GUEST_RAM_SIZE || x->image_size > GUEST_RAM_SIZE - x->base)
        return fail(err, err_size, "image 0x%08X+0x%X does not fit 64 MB", (unsigned)x->base,
                    (unsigned)x->image_size);

    /* The entry point is XORed with a retail or debug key; the one that lands
     * inside the image is right. The thunk table uses the matching key. */
    uint32_t enc = le32(file + H_ENTRY);
    uint32_t e = enc ^ ENTRY_KEY_RETAIL;
    if (e >= x->base && e < x->base + x->image_size) {
        x->entry = e;
        x->thunk_va = le32(file + H_THUNK) ^ THUNK_KEY_RETAIL;
    } else {
        e = enc ^ ENTRY_KEY_DEBUG;
        if (!(e >= x->base && e < x->base + x->image_size))
            return fail(err, err_size, "entry 0x%08X decodes outside the image", (unsigned)enc);
        x->entry = e;
        x->thunk_va = le32(file + H_THUNK) ^ THUNK_KEY_DEBUG;
        x->debug = 1;
    }

    const uint8_t *cert = hdr_at(x, file, size, le32(file + H_CERT), C_MIN);
    if (cert) {
        x->title_id = le32(cert + C_TITLE_ID);
        utf16le_to_utf8(cert + C_TITLE_NAME, 40, x->title, sizeof x->title);
        x->media = le32(cert + C_MEDIA);
        x->region = le32(cert + C_REGION);
        x->version = le32(cert + C_VERSION);
    }

    x->num_sections = le32(file + H_NUM_SECTIONS);
    if (x->num_sections > XBE_MAX_SECTIONS)
        return fail(err, err_size, "%u sections (max %u)", (unsigned)x->num_sections, XBE_MAX_SECTIONS);
    const uint8_t *sh = hdr_at(x, file, size, le32(file + H_SECTIONS), x->num_sections * SEC_SIZE);
    if (!sh && x->num_sections)
        return fail(err, err_size, "section table outside the headers");
    for (uint32_t i = 0; i < x->num_sections; i++, sh += SEC_SIZE) {
        XbeSection *s = &x->sections[i];
        s->flags = le32(sh + 0x00);
        s->va = le32(sh + 0x04);
        s->vsize = le32(sh + 0x08);
        s->raw = le32(sh + 0x0C);
        s->raw_size = le32(sh + 0x10);
        const uint8_t *name = hdr_at(x, file, size, le32(sh + 0x14), 1);
        if (name)
            copy_cstr(s->name, sizeof s->name, name, x->headers_size - (uint32_t)(name - file));
    }

    uint32_t nlibs = le32(file + H_NUM_LIBS);
    const uint8_t *lb = hdr_at(x, file, size, le32(file + H_LIBS), nlibs * LIB_SIZE);
    if (lb && nlibs <= XBE_MAX_LIBS) {
        x->num_libs = nlibs;
        for (uint32_t i = 0; i < nlibs; i++, lb += LIB_SIZE) {
            XbeLib *l = &x->libs[i];
            copy_cstr(l->name, sizeof l->name, lb, 8);
            l->major = le16(lb + 8);
            l->minor = le16(lb + 10);
            l->build = le16(lb + 12);
            l->flags = le16(lb + 14);
        }
    }
    return 0;
}

int xbe_load(Xbe *x, const uint8_t *file, size_t size, Guest *g, char *err, size_t err_size)
{
    uint8_t *dst = guest_ptr(g, x->base, x->headers_size);
    if (!dst)
        return fail(err, err_size, "headers do not fit guest RAM");
    memcpy(dst, file, x->headers_size);

    for (uint32_t i = 0; i < x->num_sections; i++) {
        const XbeSection *s = &x->sections[i];
        uint8_t *p = guest_ptr(g, s->va, s->vsize);
        if (!p)
            return fail(err, err_size, "section %s 0x%08X+0x%X outside guest RAM", s->name, (unsigned)s->va,
                        (unsigned)s->vsize);
        if (s->raw > size || s->raw_size > size - s->raw)
            return fail(err, err_size, "section %s raw data past end of file (truncated XBE?)", s->name);
        uint32_t n = s->raw_size < s->vsize ? s->raw_size : s->vsize;
        memcpy(p, file + s->raw, n);
        memset(p + n, 0, s->vsize - n);
    }

    /* Kernel thunk table: ordinals with bit 31 set, zero-terminated. The loader
     * later overwrites each slot with the address of our implementation. */
    x->num_imports = 0;
    for (uint32_t va = x->thunk_va;; va += 4) {
        if (!guest_ptr(g, va, 4))
            return fail(err, err_size, "kernel thunk table at 0x%08X runs out of RAM", (unsigned)x->thunk_va);
        uint32_t v = guest_rd32(g, va);
        if (v == 0)
            break;
        if (!(v & 0x80000000u))
            return fail(err, err_size, "thunk 0x%08X is not an ordinal (0x%08X)", (unsigned)va, (unsigned)v);
        if (x->num_imports == XBE_MAX_IMPORTS)
            return fail(err, err_size, "more than %u kernel imports", XBE_MAX_IMPORTS);
        x->imports[x->num_imports++] = (uint16_t)(v & 0xFFFF);
    }
    return 0;
}
