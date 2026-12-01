/* Guest RAM: the Xbox's 64 MB as one host block, reached by base + offset.
 *
 * The 360 (xsdk) has no fixed or file-backed mappings, so guest addresses can't
 * be host addresses as on PC. Instead guest VA v lives at ram + v. The Xbox's
 * contiguous mirror at 0x80000000 maps to the same bytes. */
#ifndef XB360_GUEST_H
#define XB360_GUEST_H

#include <stddef.h>
#include <stdint.h>

#include "le.h"

enum {
    GUEST_RAM_SIZE = 64u << 20,
    GUEST_CONTIG_BASE = 0x80000000u,
    GUEST_TILED_BASE = 0xF0000000u,
};

typedef struct Guest {
    uint8_t *ram;      /* GUEST_RAM_SIZE bytes, zeroed */
    uint8_t *krnl_pe;  /* optional 4 KB fake xboxkrnl.exe PE header at 0x80010000 */
    /* Optional MMIO callbacks for accesses outside RAM (NV2A, OHCI, APU, AC97...).
     * Return 1 if handled, 0 to fault. */
    int (*mmio_read)(void *user, uint32_t va, int sz, uint32_t *out);
    int (*mmio_write)(void *user, uint32_t va, int sz, uint32_t val);
    void *mmio_user;
    /* XB_GUEST_FLAT only: 1 when va (>= 0xFD000000) is a device register
     * right now, so the access goes to mmio_read/mmio_write. */
    int (*mmio_owns)(uint32_t va);
} Guest;

/* Allocates and zeroes guest RAM. 0 on success, -1 on failure. */
int guest_open(Guest *g);
void guest_close(Guest *g);

/* Host pointer for guest VA va with len bytes readable, or NULL if any of it is
 * outside RAM (or its contiguous/tiled mirrors). */
#if defined(XB_GUEST_TABLE)
/* The xboxrecomp runtime's guest address table (xbox_va.h): one offset per
 * 1 MB chunk, so RAM, its mirrors and the device apertures can be separate
 * host blocks (the Xbox 360, and the PC build that tests it). NULL for an
 * unmapped chunk or a live device register. */
extern ptrdiff_t g_xbox_va_off[4096];
extern unsigned char g_xbox_va_mapped[4096];
static inline uint8_t *guest_ptr(const Guest *g, uint32_t va, uint32_t len)
{
    (void)len;
    if (va < 0x10000u || !g_xbox_va_mapped[va >> 20])
        return NULL;
    if (va >= 0xFD000000u && g->mmio_owns && g->mmio_owns(va))
        return NULL;
    return (uint8_t *)((uintptr_t)va + g_xbox_va_off[va >> 20]);
}
#elif defined(XB_GUEST_FLAT)
/* PC on the xboxrecomp runtime (xbeloader, interpreted CPU): the runtime maps
 * guest memory at its own addresses, so guest VA == host address. NULL for
 * the unmapped low 64 KB (a guest NULL dereference stops as a fault instead
 * of crashing the host) and for live device registers. */
static inline uint8_t *guest_ptr(const Guest *g, uint32_t va, uint32_t len)
{
    (void)len;
    if (va < 0x10000u)
        return NULL;
    if (va >= 0xFD000000u && g->mmio_owns && g->mmio_owns(va))
        return NULL;
    return (uint8_t *)(uintptr_t)va;
}
#else
static inline uint8_t *guest_ptr(const Guest *g, uint32_t va, uint32_t len)
{
    if (va >= GUEST_CONTIG_BASE) {
        if (va - GUEST_CONTIG_BASE < GUEST_RAM_SIZE) {
            if (g->krnl_pe && va >= 0x80010000u && va < 0x80011000u && len <= 0x80011000u - va)
                return g->krnl_pe + (va - 0x80010000u);
            va -= GUEST_CONTIG_BASE;
        } else if (va >= GUEST_TILED_BASE && va - GUEST_TILED_BASE < GUEST_RAM_SIZE) {
            va -= GUEST_TILED_BASE;
        } else {
            return NULL;
        }
    }
    if (va >= GUEST_RAM_SIZE || len > GUEST_RAM_SIZE - va)
        return NULL;
    return g->ram + va;
}
#endif

static inline uint32_t guest_rd32(const Guest *g, uint32_t va)
{
    const uint8_t *p = guest_ptr(g, va, 4);
    return p ? le32(p) : 0;
}

static inline void guest_wr32(const Guest *g, uint32_t va, uint32_t v)
{
    uint8_t *p = guest_ptr(g, va, 4);
    if (p)
        st_le32(p, v);
}

#endif
