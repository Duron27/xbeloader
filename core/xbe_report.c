#include "xbe_report.h"

#include <stdarg.h>
#include <stdio.h>

static void put(char *buf, size_t size, size_t *o, const char *fmt, ...)
{
    if (*o >= size)
        return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *o, size - *o, fmt, ap);
    va_end(ap);
    if (n > 0)
        *o += (size_t)n < size - *o ? (size_t)n : size - *o - 1;
}

uint32_t xbe_image_hash(const Xbe *x, const Guest *g)
{
    /* FNV-1a over the loaded image, so the 360 and PC loads can be compared. */
    const uint8_t *p = guest_ptr(g, x->base, x->image_size);
    uint32_t h = 2166136261u;
    if (!p)
        return 0;
    for (uint32_t i = 0; i < x->image_size; i++)
        h = (h ^ p[i]) * 16777619u;
    return h;
}

size_t xbe_report(const Xbe *x, const Guest *g, char *buf, size_t size)
{
    size_t o = 0;
    buf[0] = 0;
    put(buf, size, &o, "%s\n", x->title[0] ? x->title : "(untitled)");
    put(buf, size, &o, "title id %08X  version %u  region %X  %s keys\n", (unsigned)x->title_id,
        (unsigned)x->version, (unsigned)x->region, x->debug ? "debug" : "retail");
    put(buf, size, &o, "base %08X  image %u KB  entry %08X  thunks %08X\n", (unsigned)x->base,
        (unsigned)(x->image_size >> 10), (unsigned)x->entry, (unsigned)x->thunk_va);
    put(buf, size, &o, "stack %u KB  heap %u/%u KB  kernel imports %u\n", (unsigned)(x->stack_commit >> 10),
        (unsigned)(x->heap_commit >> 10), (unsigned)(x->heap_reserve >> 10), (unsigned)x->num_imports);
    if (g)
        put(buf, size, &o, "image hash %08X\n", (unsigned)xbe_image_hash(x, g));

    put(buf, size, &o, "\n%u sections:\n", (unsigned)x->num_sections);
    for (uint32_t i = 0; i < x->num_sections; i++) {
        const XbeSection *s = &x->sections[i];
        put(buf, size, &o, "  %-15s %08X %8X  %c%c%c\n", s->name, (unsigned)s->va, (unsigned)s->vsize,
            s->flags & XBE_SEC_EXECUTABLE ? 'x' : '-', s->flags & XBE_SEC_WRITABLE ? 'w' : '-',
            s->flags & XBE_SEC_PRELOAD ? 'p' : '-');
    }

    put(buf, size, &o, "\nlibraries:");
    for (uint32_t i = 0; i < x->num_libs; i++)
        put(buf, size, &o, "%s %s %u.%u.%u", i % 4 ? "," : "\n ", x->libs[i].name, x->libs[i].major,
            x->libs[i].minor, x->libs[i].build);
    put(buf, size, &o, "\n");
    return o;
}
