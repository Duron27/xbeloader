/* Portable hardware MMIO layer for OG Xbox devices:
 *   0xFD000000..0xFDFFFFFF  NV2A GPU (PMC/PFIFO/PTIMER/PFB/PGRAPH/PCRTC/PRAMIN/USER)
 *   0xFE800000..0xFE87FFFF  MCPX APU (48 kHz counter + register file)
 *   0xFEC00000..0xFEC00FFF  AC'97 bus master / codec status
 *   0xFED00000..0xFED0FFFF  OHCI USB0 / USB1 host controllers
 *   0xFEF00000..0xFEF00FFF  nForce Ethernet MAC (stub)
 *   0xFF000000..0xFFFFFFFF  Flash ROM (stub)
 *
 * Endian-neutral: all multi-byte guest RAM and PRAMIN accesses go through le32. */
#include <stdlib.h>
#include <string.h>
#include "xk_int.h"

enum {
    NV2A_BASE       = 0xFD000000u,
    NV2A_SIZE       = 0x01000000u,
    NV2A_PRAMIN     = 0x00700000u,
    NV2A_PRAMIN_SZ  = 0x00100000u,
    NV2A_IRQ_VEC    = 0x33u,

    /* NV2A register offsets */
    NV_PMC_BOOT_0               = 0x000000u,
    NV_PMC_INTR_0               = 0x000100u,
    NV_PMC_INTR_EN_0            = 0x000140u,
    NV_PBUS_INTR_0              = 0x001100u,
    NV_PFIFO_INTR_0             = 0x002100u,
    NV_PFIFO_INTR_EN_0          = 0x002140u,
    NV_PFIFO_RAMHT              = 0x002210u,
    NV_PFIFO_RUNOUT_STATUS      = 0x002400u,
    NV_PFIFO_CACHE1_STATUS      = 0x003214u,
    NV_PFIFO_CACHE1_DMA_PUSH    = 0x003220u,
    NV_PFIFO_CACHE1_DMA_PUT     = 0x003240u,
    NV_PFIFO_CACHE1_DMA_GET     = 0x003244u,
    NV_PFIFO_CACHE1_REF         = 0x003248u,
    NV_PFIFO_CACHE1_DMA_SUBR    = 0x00324Cu,
    NV_PTIMER_TIME_0            = 0x009400u,
    NV_PTIMER_TIME_1            = 0x009410u,
    NV_PFB_CFG0                 = 0x100200u,
    NV_PFB_CSTATUS              = 0x10020Cu,
    NV_PFB_FLUSH                = 0x100410u,
    NV_PGRAPH_INTR              = 0x400100u,
    NV_PGRAPH_NSOURCE           = 0x400108u,
    NV_PGRAPH_INTR_EN           = 0x400140u,
    NV_PGRAPH_STATUS            = 0x400700u,
    NV_PGRAPH_TRAPPED_ADDR      = 0x400704u,
    NV_PGRAPH_TRAPPED_DATA_LOW  = 0x400708u,
    NV_PGRAPH_FIFO              = 0x400720u,
    NV_PGRAPH_INCREMENT         = 0x400728u,
    NV_PGRAPH_KICKOFF_LATCH     = 0x400B10u,
    NV_PCRTC_INTR_0             = 0x600100u,
    NV_PCRTC_INTR_EN_0          = 0x600140u,
    NV_PCRTC_START              = 0x600800u,
    NV_PCRTC_RASTER             = 0x600808u,
    NV_USER_DMA_PUT             = 0x800040u,
    NV_USER_DMA_GET             = 0x800044u,
    NV_USER_REF                 = 0x800048u,

    /* PMC_INTR_0 bits */
    PMC_INTR_PFIFO              = 1u << 8,
    PMC_INTR_PGRAPH             = 1u << 12,
    PMC_INTR_PCRTC              = 1u << 24,

    REG_TABLE_SIZE              = 4096,
    REG_TABLE_MASK              = REG_TABLE_SIZE - 1,
    VBLANK_PERIOD_NS            = 16666667u,
};

typedef struct RegSlot {
    uint32_t off;     /* 0xFFFFFFFF = empty */
    uint32_t val;
} RegSlot;

typedef struct OhciState {
    uint32_t control;
    uint32_t cmd_status;
    uint32_t intr_status;
    uint32_t intr_enable;
    uint32_t hcca;
    uint32_t period_cur;
    uint32_t ctrl_head;
    uint32_t ctrl_cur;
    uint32_t bulk_head;
    uint32_t bulk_cur;
    uint32_t done_head;
    uint32_t fm_interval;
    uint32_t periodic_start;
    uint32_t ls_threshold;
    uint32_t rh_desc_a;
    uint32_t rh_desc_b;
    uint32_t rh_status;
    uint32_t port_status[4];
} OhciState;

typedef struct XkMmio XkMmio;

struct XkMmio {
    Xk *k;
    uint8_t *pramin;                  /* 1 MB NV2A PRAMIN (0xFD700000..0xFD7FFFFF) */
    RegSlot nv_regs[REG_TABLE_SIZE];  /* sparse 32-bit NV2A register backing */
    RegSlot mcpx_regs[REG_TABLE_SIZE];/* sparse 32-bit APU/AC97 backing */

    /* NV2A active state */
    uint32_t pmc_intr_en;
    uint32_t pfifo_intr, pfifo_intr_en;
    uint32_t pgraph_intr, pgraph_intr_en, pgraph_nsource;
    uint32_t pgraph_trapped_addr, pgraph_trapped_data;
    uint32_t pgraph_fifo;
    uint32_t pgraph_kick_latch;
    uint32_t pcrtc_intr, pcrtc_intr_en, pcrtc_start;

    uint32_t dma_put, dma_get, dma_ref, dma_subr;
    uint32_t dma_push;
    int gr_trap_active;
    int kicking;

    /* PGRAPH method state */
    uint32_t ctx_dma_sem;
    uint32_t sem_offset;
    uint32_t ctx_dma_report;
    uint32_t flip_read, flip_write, flip_modulo;

    /* VBlank & OHCI 1 kHz frame timing */
    uint64_t next_vblank_ns;
    uint64_t last_vblank_insns;
    uint64_t next_ohci_ns;

    /* Two OHCI USB controllers: 0xFED00000, 0xFED08000 */
    OhciState ohci[2];

    Nv2aPgraph *pgraph;
    XkGpuStats stats;
};

/* ── sparse 32-bit register table ─────────────────────────── */

static uint32_t reg_get(const RegSlot *tab, uint32_t off)
{
    uint32_t i = (off * 2654435761u) >> 20;
    for (uint32_t n = 0; n < REG_TABLE_SIZE; n++) {
        uint32_t idx = (i + n) & REG_TABLE_MASK;
        if (tab[idx].off == 0xFFFFFFFFu)
            return 0;
        if (tab[idx].off == off)
            return tab[idx].val;
    }
    return 0;
}

static void reg_set(RegSlot *tab, uint32_t off, uint32_t val)
{
    uint32_t i = (off * 2654435761u) >> 20;
    for (uint32_t n = 0; n < REG_TABLE_SIZE; n++) {
        uint32_t idx = (i + n) & REG_TABLE_MASK;
        if (tab[idx].off == 0xFFFFFFFFu || tab[idx].off == off) {
            tab[idx].off = off;
            tab[idx].val = val;
            return;
        }
    }
}

/* ── NV2A RAMHT & DMA object lookup in PRAMIN ─────────────── */

static uint32_t nv2a_dma_resolve(const XkMmio *m, uint32_t handle, uint32_t offset)
{
    uint32_t ramht, ht_base, ht_size, bits, hash, h;
    uint32_t ent_handle, ctx, inst, flags, limit, frame, addr;

    if (!handle || !m->pramin)
        return 0;
    ramht = reg_get(m->nv_regs, NV_PFIFO_RAMHT);
    ht_base = ((ramht >> 4) & 0x1Fu) << 12;
    ht_size = 1u << (((ramht >> 16) & 3u) + 12);
    bits = 0;
    for (uint32_t s = ht_size; s > 1; s >>= 1)
        bits++;
    if (bits < 2)
        return 0;
    bits--;
    for (hash = 0, h = handle; h; h >>= bits)
        hash ^= h & ((1u << bits) - 1);
    if (ht_base + hash * 8 + 8 > NV2A_PRAMIN_SZ)
        return 0;
    ent_handle = le32(m->pramin + ht_base + hash * 8);
    ctx = le32(m->pramin + ht_base + hash * 8 + 4);
    if (ent_handle != handle || !(ctx & 0x80000000u))
        return 0;
    inst = (ctx & 0xFFFFu) << 4;
    if (inst + 12 > NV2A_PRAMIN_SZ)
        return 0;
    flags = le32(m->pramin + inst);
    limit = le32(m->pramin + inst + 4);
    frame = le32(m->pramin + inst + 8);
    if (offset > limit || limit - offset < 3)
        return 0;
    addr = ((frame & 0xFFFFF000u) | (flags >> 20)) + offset;
    return addr & 0x03FFFFFFu;
}

static uint32_t nv2a_pmc_intr0(const XkMmio *m)
{
    uint32_t v = 0;
    if (m->pfifo_intr & m->pfifo_intr_en) v |= PMC_INTR_PFIFO;
    if (m->pgraph_intr & m->pgraph_intr_en) v |= PMC_INTR_PGRAPH;
    if (m->pcrtc_intr & m->pcrtc_intr_en) v |= PMC_INTR_PCRTC;
    return v;
}

static void nv2a_maybe_raise_irq(XkMmio *m)
{
    if ((m->pmc_intr_en & 1u) && nv2a_pmc_intr0(m))
        xk_raise_irq(m->k, NV2A_IRQ_VEC);
}

/* ── NV2A pushbuffer execution ────────────────────────────── */

static void nv2a_exec_method(XkMmio *m, uint32_t subch, uint32_t method, uint32_t param)
{
    m->stats.methods++;

    if (method == 0x0050u) {
        m->dma_ref = param;
        return;
    }
    if (subch == 5 && method == 0x0310u) {
        /* XDK D3D KickOff latch */
        m->pgraph_kick_latch = param;
        return;
    }
    if (subch != 0)
        return;

    switch (method) {
    case 0x0100u: /* NV097_NO_OPERATION: non-zero traps to D3D ISR as a software method */
        if (param) {
            m->stats.traps++;
            m->pgraph_trapped_addr = (subch << 16) | (method & 0x1FFCu);
            m->pgraph_trapped_data = param;
            m->pgraph_nsource |= (1u << 1);          /* ILLEGAL_MTHD */
            m->pgraph_intr |= (1u << 20);            /* ERROR */
            m->pgraph_fifo = 0;
            m->gr_trap_active = 1;
            m->dma_push |= (1u << 12);               /* SUSPENDED */
            nv2a_maybe_raise_irq(m);
            if (m->k->dpc_count)
                xk_run_dpcs(m->k);
            m->gr_trap_active = 0;
            m->dma_push &= ~(1u << 12);
            m->pgraph_fifo = 1;
        }
        break;
    case 0x0120u: m->flip_read = param; break;
    case 0x0124u: m->flip_write = param; break;
    case 0x0128u: m->flip_modulo = param; break;
    case 0x012Cu: /* FLIP_INCREMENT_WRITE */
        if (m->flip_modulo)
            m->flip_write = (m->flip_write + 1) % m->flip_modulo;
        m->stats.flips++;
        if (m->pgraph)
            nv2a_pgraph_flip(m->pgraph, m->pcrtc_start);
        {
            /* A VSync-paced flip completes on VBlank: deliver any due VBlank
             * right here (between frames, not mid-draw on the next frame) and
             * yield the current slice so higher-priority VBlank waiters run
             * immediately as KiDispatchInterrupt would. */
            uint64_t now = xk_now(m->k);
            if (now >= m->next_vblank_ns) {
                m->next_vblank_ns = now + VBLANK_PERIOD_NS;
                m->last_vblank_insns = xk_insn_count(m->k);
                m->pcrtc_intr |= 1u;
                m->stats.vblanks++;
                nv2a_maybe_raise_irq(m);
                if (m->k->dpc_count)
                    xk_run_dpcs(m->k);
                if (m->k->cur)
                    m->k->cur->cpu.stop = X86_STOP_BUDGET;
            }
        }
        break;
    case 0x0130u: /* FLIP_STALL */
        m->flip_read = m->flip_write;
        break;
    case 0x01A4u: m->ctx_dma_sem = param; break;
    case 0x01A8u: m->ctx_dma_report = param; break;
    case 0x17FCu: /* SET_BEGIN_END */
        if (param) m->stats.draws++;
        break;
    case 0x17D0u: { /* GET_REPORT */
        uint32_t off = param & 0x00FFFFFFu;
        uint32_t va = nv2a_dma_resolve(m, m->ctx_dma_report, off);
        if (va) {
            uint64_t ns = xk_now(m->k);
            xk_wr32(m->k, va + 0, (uint32_t)ns);
            xk_wr32(m->k, va + 4, (uint32_t)(ns >> 32));
            xk_wr32(m->k, va + 8, 1);
            xk_wr32(m->k, va + 12, 0);
        }
        break;
    }
    case 0x1D6Cu: m->sem_offset = param; break;
    case 0x1D70u: { /* BACK_END_WRITE_SEMAPHORE_RELEASE */
        uint32_t va = nv2a_dma_resolve(m, m->ctx_dma_sem, m->sem_offset);
        if (va)
            xk_wr32(m->k, va, param);
        m->stats.semaphores++;
        break;
    }
    case 0x1D94u: /* CLEAR_SURFACE */
        m->stats.clears++;
        if (m->pgraph)
            nv2a_pgraph_method(m->pgraph, subch, method, param);
        break;
    default:
        if (m->pgraph)
            nv2a_pgraph_method(m->pgraph, subch, method, param);
        break;
    }
    if (method == 0x17FCu && m->pgraph)
        nv2a_pgraph_method(m->pgraph, subch, method, param);
}

static void nv2a_kick(XkMmio *m)
{
    uint32_t pc, put, steps = 0;
    if (m->kicking)
        return;
    m->kicking = 1;
    m->stats.kicks++;

    pc = m->dma_get & 0x03FFFFFCu;
    put = m->dma_put & 0x03FFFFFCu;
    while (pc != put && steps < 262144u) {
        uint32_t hdr = guest_rd32(m->k->g, pc);
        steps++;
        if ((hdr & 0xE0000003u) == 0x20000001u || (hdr & 0xE0000003u) == 0x00000001u) {
            /* Jump */
            uint32_t target = hdr & 0x1FFFFFFCu;
            pc = target & 0x03FFFFFCu;
            m->dma_get = pc;
            continue;
        }
        if ((hdr & 0x00000003u) == 0x00000002u) {
            /* Subroutine call */
            m->dma_subr = ((pc + 4) & 0xFFFFFFFCu) | 1u;
            pc = (hdr & 0xFFFFFFFCu) & 0x03FFFFFCu;
            m->dma_get = pc;
            continue;
        }
        if (hdr == 0x00020000u) {
            /* Subroutine return */
            if (m->dma_subr & 1u) {
                pc = (m->dma_subr & 0xFFFFFFFCu) & 0x03FFFFFCu;
                m->dma_subr = 0;
                m->dma_get = pc;
                continue;
            }
            pc = (pc + 4) & 0x03FFFFFCu;
            m->dma_get = pc;
            continue;
        }
        if ((hdr & 0xE0030003u) == 0x00000000u || (hdr & 0xE0030003u) == 0x40000000u) {
            uint32_t count = (hdr >> 18) & 0x7FFu;
            uint32_t subch = (hdr >> 13) & 7u;
            uint32_t method = hdr & 0x1FFCu;
            int noninc = (hdr & 0x40000000u) != 0;
            pc = (pc + 4) & 0x03FFFFFCu;
            for (uint32_t i = 0; i < count && steps < 262144u; i++, steps++) {
                uint32_t param = guest_rd32(m->k->g, pc);
                pc = (pc + 4) & 0x03FFFFFCu;
                m->dma_get = pc;
                nv2a_exec_method(m, subch, method, param);
                if (!noninc)
                    method += 4;
            }
            put = m->dma_put & 0x03FFFFFCu;
            continue;
        }
        /* Unknown header word: advance to avoid spinning. */
        pc = (pc + 4) & 0x03FFFFFCu;
        m->dma_get = pc;
    }
    m->dma_get = m->dma_put;
    m->kicking = 0;
}

/* ── NV2A 32-bit register read/write ──────────────────────── */

static uint32_t nv2a_rd32(XkMmio *m, uint32_t off)
{
    switch (off) {
    case NV_PMC_BOOT_0:             return 0x02A000A3u;
    case NV_PMC_INTR_0:             return nv2a_pmc_intr0(m);
    case NV_PMC_INTR_EN_0:          return m->pmc_intr_en;
    case NV_PBUS_INTR_0:            return 0;
    case NV_PFIFO_INTR_0:           return m->pfifo_intr;
    case NV_PFIFO_INTR_EN_0:        return m->pfifo_intr_en;
    case NV_PFIFO_RUNOUT_STATUS:    return 0x00000010u; /* LOW_MARK (empty) */
    case NV_PFIFO_CACHE1_STATUS:    return m->gr_trap_active ? 0u : 0x00000010u;
    case NV_PFIFO_CACHE1_DMA_PUSH:  return m->dma_push;
    case NV_PFIFO_CACHE1_DMA_PUT:   return m->dma_put;
    case NV_PFIFO_CACHE1_DMA_GET:   return m->dma_get;
    case NV_PFIFO_CACHE1_REF:       return m->dma_ref;
    case NV_PFIFO_CACHE1_DMA_SUBR:  return m->dma_subr;
    case NV_PTIMER_TIME_0:          return (uint32_t)xk_now(m->k);
    case NV_PTIMER_TIME_1:          return (uint32_t)(xk_now(m->k) >> 32);
    case NV_PFB_CFG0:               return 0x03070003u;
    case NV_PFB_CSTATUS:            return 0x03FFC000u; /* 64 MB */
    case NV_PFB_FLUSH:              return reg_get(m->nv_regs, off) & ~0x00010000u;
    case NV_PGRAPH_INTR:            return m->pgraph_intr;
    case NV_PGRAPH_NSOURCE:         return m->pgraph_nsource;
    case NV_PGRAPH_INTR_EN:         return m->pgraph_intr_en;
    case NV_PGRAPH_STATUS:          return 0;
    case NV_PGRAPH_TRAPPED_ADDR:    return m->pgraph_trapped_addr;
    case NV_PGRAPH_TRAPPED_DATA_LOW:return m->pgraph_trapped_data;
    case NV_PGRAPH_FIFO:            return m->pgraph_fifo;
    case NV_PGRAPH_KICKOFF_LATCH:   return m->pgraph_kick_latch;
    case NV_PCRTC_INTR_0:           return m->pcrtc_intr;
    case NV_PCRTC_INTR_EN_0:        return m->pcrtc_intr_en;
    case NV_PCRTC_START:            return m->pcrtc_start;
    case NV_PCRTC_RASTER:
        return (uint32_t)((xk_now(m->k) % VBLANK_PERIOD_NS) * 525u / VBLANK_PERIOD_NS);
    case NV_USER_DMA_PUT:           return m->dma_put;
    case NV_USER_DMA_GET:           return m->dma_get;
    case NV_USER_REF:               return m->dma_ref;
    default:                        return reg_get(m->nv_regs, off);
    }
}

static void nv2a_wr32(XkMmio *m, uint32_t off, uint32_t val)
{
    switch (off) {
    case NV_PMC_INTR_EN_0:          m->pmc_intr_en = val; return;
    case NV_PFIFO_INTR_0:           m->pfifo_intr &= ~val; return;
    case NV_PFIFO_INTR_EN_0:        m->pfifo_intr_en = val; return;
    case NV_PFIFO_CACHE1_DMA_PUSH:  m->dma_push = val; return;
    case NV_PFIFO_CACHE1_DMA_PUT:
        m->dma_put = val;
        if ((m->dma_push & 1u) && m->dma_put != m->dma_get)
            nv2a_kick(m);
        return;
    case NV_PFIFO_CACHE1_DMA_GET:   m->dma_get = val; return;
    case NV_PFIFO_CACHE1_REF:       m->dma_ref = val; return;
    case NV_PFIFO_CACHE1_DMA_SUBR:  m->dma_subr = val; return;
    case NV_PFB_FLUSH:              reg_set(m->nv_regs, off, val & ~0x00010000u); return;
    case NV_PGRAPH_INTR:            m->pgraph_intr &= ~val; return;
    case NV_PGRAPH_NSOURCE:         m->pgraph_nsource &= ~val; return;
    case NV_PGRAPH_INTR_EN:         m->pgraph_intr_en = val; return;
    case NV_PGRAPH_FIFO:            m->pgraph_fifo = val; return;
    case NV_PGRAPH_INCREMENT:
        if (val & 1u)
            m->flip_read = m->flip_write;
        return;
    case NV_PGRAPH_KICKOFF_LATCH:   m->pgraph_kick_latch = val; return;
    case NV_PCRTC_INTR_0:           m->pcrtc_intr &= ~val; return;
    case NV_PCRTC_INTR_EN_0:        m->pcrtc_intr_en = val; return;
    case NV_PCRTC_START:
        m->pcrtc_start = val;
        m->stats.pcrtc_start = val;
        return;
    case NV_USER_DMA_PUT:
        m->dma_put = val;
        if (m->dma_put != m->dma_get)
            nv2a_kick(m);
        return;
    case NV_USER_DMA_GET:           m->dma_get = val; return;
    case NV_USER_REF:               m->dma_ref = val; return;
    default:                        reg_set(m->nv_regs, off, val); return;
    }
}

/* ── OHCI USB host controller (0xFED00000 / 0xFED08000) ───── */

static void ohci_reset(OhciState *o)
{
    memset(o, 0, sizeof *o);
    o->fm_interval = 0x00002EDFu;
    o->ls_threshold = 0x00000628u;
    o->rh_desc_a = 0x01000004u; /* 4 ports, no power switching */
    for (int i = 0; i < 4; i++)
        o->port_status[i] = 0x00000100u; /* PPS = powered, no device yet */
}

static uint32_t ohci_rd32(XkMmio *m, int idx, uint32_t off)
{
    OhciState *o = &m->ohci[idx];
    switch (off) {
    case 0x00: return 0x00000010u; /* HcRevision 1.0 */
    case 0x04: return o->control;
    case 0x08: return o->cmd_status;
    case 0x0C: return o->intr_status;
    case 0x10: return o->intr_enable;
    case 0x14: return o->intr_enable;
    case 0x18: return o->hcca;
    case 0x1C: return o->period_cur;
    case 0x20: return o->ctrl_head;
    case 0x24: return o->ctrl_cur;
    case 0x28: return o->bulk_head;
    case 0x2C: return o->bulk_cur;
    case 0x30: return o->done_head;
    case 0x34: return o->fm_interval;
    case 0x38: return (o->fm_interval & 0x3FFFu) - (uint32_t)((xk_now(m->k) / 83u) % ((o->fm_interval & 0x3FFFu) + 1u));
    case 0x3C: return (uint32_t)(xk_now(m->k) / 1000000u) & 0xFFFFu; /* 1 kHz frame number */
    case 0x40: return o->periodic_start;
    case 0x44: return o->ls_threshold;
    case 0x48: return o->rh_desc_a;
    case 0x4C: return o->rh_desc_b;
    case 0x50: return o->rh_status;
    case 0x54: case 0x58: case 0x5C: case 0x60:
        return o->port_status[(off - 0x54) / 4];
    default: return 0;
    }
}

static void ohci_wr32(XkMmio *m, int idx, uint32_t off, uint32_t val)
{
    OhciState *o = &m->ohci[idx];
    switch (off) {
    case 0x04: o->control = val; break;
    case 0x08:
        if (val & 1u) {
            ohci_reset(o);
            o->control = (o->control & ~0xC0u) | 0xC0u; /* USBSUSPEND after reset */
        }
        if (val & 8u) {
            o->control &= ~0x100u; /* OCR clears InterruptRouting */
            o->intr_status |= 0x40000000u; /* OC */
        }
        /* CLF/BLF/HCR/OCR complete immediately */
        o->cmd_status = val & ~0x0Fu;
        break;
    case 0x0C: o->intr_status &= ~val; break;
    case 0x10: o->intr_enable |= val; break;
    case 0x14: o->intr_enable &= ~val; break;
    case 0x18: o->hcca = val & ~0xFFu; break;
    case 0x1C: o->period_cur = val; break;
    case 0x20: o->ctrl_head = val; break;
    case 0x24: o->ctrl_cur = val; break;
    case 0x28: o->bulk_head = val; break;
    case 0x2C: o->bulk_cur = val; break;
    case 0x30: o->done_head = val; break;
    case 0x34: o->fm_interval = val; break;
    case 0x40: o->periodic_start = val; break;
    case 0x44: o->ls_threshold = val; break;
    case 0x48: o->rh_desc_a = (o->rh_desc_a & 0xFFu) | (val & ~0xFFu); break;
    case 0x4C: o->rh_desc_b = val; break;
    case 0x50:
        if (val & 0x00010000u) o->rh_status |= 0x00010000u;
        break;
    case 0x54: case 0x58: case 0x5C: case 0x60: {
        uint32_t *ps = &o->port_status[(off - 0x54) / 4];
        *ps &= ~(val & 0x001F0000u); /* W1C change bits */
        if (val & 0x00000100u) *ps |= 0x00000100u; /* SetPortPower */
        if (val & 0x00000200u) *ps &= ~0x00000100u; /* ClearPortPower */
        break;
    }
    default: break;
    }
}

/* ── top-level MMIO dispatch (byte/word/dword) ────────────── */

static int read_aligned32(XkMmio *m, uint32_t va, uint32_t *out)
{
    if (va >= NV2A_BASE && va < NV2A_BASE + NV2A_SIZE) {
        uint32_t off = va - NV2A_BASE;
        if (off >= NV2A_PRAMIN && off + 4 <= NV2A_PRAMIN + NV2A_PRAMIN_SZ)
            *out = le32(m->pramin + (off - NV2A_PRAMIN));
        else
            *out = nv2a_rd32(m, off);
        return 1;
    }
    if (va >= 0xFED00000u && va < 0xFED10000u) {
        int idx = (va >= 0xFED08000u) ? 1 : 0;
        *out = ohci_rd32(m, idx, va & 0x7FFFu);
        return 1;
    }
    if (va >= 0xFE800000u && va < 0xFE880000u) {
        if (va == 0xFE820010u) {
            /* APU 48 kHz free-running sample counter */
            *out = (uint32_t)((xk_now(m->k) * 48ull) / 1000000ull);
        } else {
            *out = reg_get(m->mcpx_regs, va - 0xFE800000u);
        }
        return 1;
    }
    if (va >= 0xFEC00000u && va < 0xFEC01000u) {
        uint32_t off = va - 0xFEC00000u;
        /* 0xFEC00130: codec status = 0 until APU DSP handshake is wired */
        *out = reg_get(m->mcpx_regs, 0x400000u + off);
        return 1;
    }
    if (va >= 0xFEF00000u && va < 0xFEF01000u) {
        *out = 0; /* NVNet stub */
        return 1;
    }
    if (va >= 0xFF000000u) {
        *out = 0; /* Flash ROM stub */
        return 1;
    }
    return 0;
}

static int write_aligned32(XkMmio *m, uint32_t va, uint32_t val)
{
    if (va >= NV2A_BASE && va < NV2A_BASE + NV2A_SIZE) {
        uint32_t off = va - NV2A_BASE;
        if (off >= NV2A_PRAMIN && off + 4 <= NV2A_PRAMIN + NV2A_PRAMIN_SZ)
            st_le32(m->pramin + (off - NV2A_PRAMIN), val);
        else
            nv2a_wr32(m, off, val);
        return 1;
    }
    if (va >= 0xFED00000u && va < 0xFED10000u) {
        int idx = (va >= 0xFED08000u) ? 1 : 0;
        ohci_wr32(m, idx, va & 0x7FFFu, val);
        return 1;
    }
    if (va >= 0xFE800000u && va < 0xFE880000u) {
        reg_set(m->mcpx_regs, va - 0xFE800000u, val);
        return 1;
    }
    if (va >= 0xFEC00000u && va < 0xFEC01000u) {
        uint32_t off = va - 0xFEC00000u;
        /* AC'97 channel control bytes (+0x10B, +0x11B, +0x12B): bit 1 (RR) clears immediately */
        if (off == 0x108u || off == 0x118u || off == 0x128u)
            val &= ~(0x02u << 24);
        reg_set(m->mcpx_regs, 0x400000u + off, val);
        return 1;
    }
    if (va >= 0xFEF00000u && va < 0xFEF01000u)
        return 1;
    if (va >= 0xFF000000u)
        return 1;
    return 0;
}

static int mmio_read_cb(void *user, uint32_t va, int sz, uint32_t *out)
{
    XkMmio *m = user;
    /* Direct byte/word reads into NV2A PRAMIN */
    if (va >= NV2A_BASE + NV2A_PRAMIN && va + (uint32_t)sz <= NV2A_BASE + NV2A_PRAMIN + NV2A_PRAMIN_SZ) {
        const uint8_t *p = m->pramin + (va - (NV2A_BASE + NV2A_PRAMIN));
        m->stats.mmio_reads++;
        *out = sz == 1 ? p[0] : sz == 2 ? le16(p) : le32(p);
        return 1;
    }
    uint32_t aligned = va & ~3u, v = 0;
    if (!read_aligned32(m, aligned, &v))
        return 0;
    m->stats.mmio_reads++;
    int shift = (int)((va & 3u) * 8u);
    uint32_t mask = sz == 1 ? 0xFFu : sz == 2 ? 0xFFFFu : 0xFFFFFFFFu;
    *out = (v >> shift) & mask;
    return 1;
}

static int mmio_write_cb(void *user, uint32_t va, int sz, uint32_t val)
{
    XkMmio *m = user;
    if (va >= NV2A_BASE + NV2A_PRAMIN && va + (uint32_t)sz <= NV2A_BASE + NV2A_PRAMIN + NV2A_PRAMIN_SZ) {
        uint8_t *p = m->pramin + (va - (NV2A_BASE + NV2A_PRAMIN));
        m->stats.mmio_writes++;
        if (sz == 1) p[0] = (uint8_t)val;
        else if (sz == 2) st_le16(p, (uint16_t)val);
        else st_le32(p, val);
        return 1;
    }
    uint32_t aligned = va & ~3u;
    if (sz == 4 && (va & 3u) == 0) {
        if (!write_aligned32(m, aligned, val))
            return 0;
        m->stats.mmio_writes++;
        return 1;
    }
    uint32_t cur = 0;
    if (!read_aligned32(m, aligned, &cur))
        return 0;
    int shift = (int)((va & 3u) * 8u);
    uint32_t mask = (sz == 1 ? 0xFFu : 0xFFFFu) << shift;
    cur = (cur & ~mask) | ((val << shift) & mask);
    if (!write_aligned32(m, aligned, cur))
        return 0;
    m->stats.mmio_writes++;
    return 1;
}

/* ── lifecycle & 60 Hz VBlank tick ────────────────────────── */

XkMmio *xk_mmio_create(Xk *k)
{
    XkMmio *m = calloc(1, sizeof *m);
    if (!m)
        return NULL;
    m->pramin = calloc(1, NV2A_PRAMIN_SZ);
    if (!m->pramin) {
        free(m);
        return NULL;
    }
    m->k = k;
    for (uint32_t i = 0; i < REG_TABLE_SIZE; i++) {
        m->nv_regs[i].off = 0xFFFFFFFFu;
        m->mcpx_regs[i].off = 0xFFFFFFFFu;
    }
    m->pgraph_fifo = 1;
    m->next_vblank_ns = VBLANK_PERIOD_NS;
    m->next_ohci_ns = 1000000ull;
    ohci_reset(&m->ohci[0]);
    ohci_reset(&m->ohci[1]);

    m->pgraph = nv2a_pgraph_create(k->g);
    if (!m->pgraph) {
        free(m->pramin);
        free(m);
        return NULL;
    }
    k->g->mmio_read = mmio_read_cb;
    k->g->mmio_write = mmio_write_cb;
    k->g->mmio_user = m;
    return m;
}

void xk_mmio_destroy(XkMmio *m)
{
    if (!m) return;
    if (m->k && m->k->g && m->k->g->mmio_user == m) {
        m->k->g->mmio_read = NULL;
        m->k->g->mmio_write = NULL;
        m->k->g->mmio_user = NULL;
    }
    nv2a_pgraph_destroy(m->pgraph);
    free(m->pramin);
    free(m);
}

void xk_mmio_tick(Xk *k, uint64_t now_ns)
{
    XkMmio *m = k->mmio;
    if (!m)
        return;
    if (now_ns >= m->next_ohci_ns) {
        static const uint32_t ohci_irq[2] = { 0x31u, 0x39u };
        uint16_t fn = (uint16_t)(now_ns / 1000000ull);
        m->next_ohci_ns = now_ns + 1000000ull;
        for (int i = 0; i < 2; i++) {
            OhciState *o = &m->ohci[i];
            if ((o->control & 0xC0u) == 0x80u) { /* USBOPERATIONAL */
                if (o->hcca)
                    xk_wr16(k, o->hcca + 0x80u, fn);
                o->intr_status |= 0x04u; /* StartOfFrame */
                if ((o->intr_enable & 0x80000000u) && (o->intr_status & o->intr_enable & 0x7FFFFFFFu))
                    xk_raise_irq(k, ohci_irq[i]);
            }
        }
    }
    if (now_ns >= m->next_vblank_ns) {
        /* When running on a slow interpreter, wall-clock 16.6 ms can elapse in
         * fewer instructions than a single frame's draw sequence. Require a
         * minimum instruction gap unless all threads are currently waiting. */
        int any_ready = 0;
        for (int i = 0; i < XK_MAX_THREADS; i++)
            if (k->threads[i].state == TH_READY) { any_ready = 1; break; }
        uint64_t insns = xk_insn_count(k);
        if (!any_ready || insns - m->last_vblank_insns >= 200000ull) {
            m->next_vblank_ns = now_ns + VBLANK_PERIOD_NS;
            m->last_vblank_insns = insns;
            m->stats.vblanks++;
            m->pcrtc_intr |= 1u;
            nv2a_maybe_raise_irq(m);
        }
    }
}

void xk_mmio_set_fb(Xk *k, uint32_t fb)
{
    if (k && k->mmio) {
        k->mmio->pcrtc_start = fb;
        k->mmio->stats.pcrtc_start = fb;
    }
}

void xk_mmio_set_gpu(Xk *k, const Nv2aCallbacks *cb, void *user)
{
    if (k && k->mmio && k->mmio->pgraph)
        nv2a_pgraph_set_callbacks(k->mmio->pgraph, cb, user);
}

void xk_mmio_stats(const XkMmio *m, XkGpuStats *out)
{
    if (m && out)
        *out = m->stats;
}
