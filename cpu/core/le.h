/* Little-endian loads and stores for guest (OG Xbox) memory.
 *
 * Every guest word is little-endian. Building the value from bytes is
 * endian-neutral C: GCC turns these into a plain load on x86 and a byte-reversed
 * load/store (lwbrx/stwbrx, lhbrx/sthbrx) on PowerPC. */
#ifndef XB360_LE_H
#define XB360_LE_H

#include <stdint.h>

static inline uint16_t le16(const void *p)
{
    const uint8_t *b = (const uint8_t *)p;
    return (uint16_t)(b[0] | b[1] << 8);
}

static inline uint32_t le32(const void *p)
{
    const uint8_t *b = (const uint8_t *)p;
    return (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
}

static inline void st_le16(void *p, uint16_t v)
{
    uint8_t *b = (uint8_t *)p;
    b[0] = (uint8_t)v;
    b[1] = (uint8_t)(v >> 8);
}

static inline void st_le32(void *p, uint32_t v)
{
    uint8_t *b = (uint8_t *)p;
    b[0] = (uint8_t)v;
    b[1] = (uint8_t)(v >> 8);
    b[2] = (uint8_t)(v >> 16);
    b[3] = (uint8_t)(v >> 24);
}

#endif
