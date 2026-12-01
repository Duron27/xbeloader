/* Memory: a page allocator over the 64 MB, virtual-memory reservations,
 * contiguous memory, the pool, and the kernel's own structures.
 *
 * Every guest address is backed (guest RAM is one block), so reserving and
 * committing are the same here: a reservation takes its pages at once and a
 * commit inside it only answers success. */
#include <string.h>
#include "xk_int.h"

enum {
    MEM_COMMIT = 0x1000, MEM_RESERVE = 0x2000, MEM_DECOMMIT = 0x4000,
    MEM_RELEASE = 0x8000, MEM_FREE = 0x10000, MEM_PRIVATE = 0x20000,
    MEM_TOP_DOWN = 0x100000,
    PAGE_READWRITE = 0x04,
    VM_GRANULE = 0x10000,           /* reservations start on 64 KB, as on NT */
    POOL_LIMIT = 2048,              /* larger blocks take whole pages */
};

/* ── pages ────────────────────────────────────────────────── */

static void mark(Xk *k, uint32_t va, uint32_t size, uint8_t v)
{
    uint32_t p = va / XK_PAGE, e = (va + size + XK_PAGE - 1) / XK_PAGE;
    for (; p < e && p < XK_PAGES; p++)
        k->page_used[p] = v;
}

void xk_mem_init(Xk *k)
{
    memset(k->page_used, 0, sizeof k->page_used);
    mark(k, 0, 0x10000, 1);                                /* null page and below */
    mark(k, k->x->base, k->x->image_size, 1);
    mark(k, XK_SYS_BASE, XK_SYS_END - XK_SYS_BASE, 1);
    k->sys_next = XK_SYS_BASE;
}

uint32_t xk_sys_alloc(Xk *k, uint32_t size)
{
    uint32_t va = (k->sys_next + 15) & ~15u;
    if (va + size > XK_SYS_END)
        return 0;
    k->sys_next = va + size;
    xk_zero(k, va, size);
    return va;
}

uint32_t xk_pages_alloc(Xk *k, uint32_t size, uint32_t lo, uint32_t hi, uint32_t align)
{
    uint32_t n = (size + XK_PAGE - 1) / XK_PAGE, step, p, q;
    if (!n) n = 1;
    if (align < XK_PAGE) align = XK_PAGE;
    step = align / XK_PAGE;
    lo = (lo + align - 1) & ~(align - 1);
    if (hi > GUEST_RAM_SIZE) hi = GUEST_RAM_SIZE;
    for (p = lo / XK_PAGE; p + n <= hi / XK_PAGE; p += step) {
        for (q = 0; q < n && !k->page_used[p + q]; q++)
            ;
        if (q == n) {
            mark(k, p * XK_PAGE, n * XK_PAGE, 1);
            xk_zero(k, p * XK_PAGE, n * XK_PAGE);
            return p * XK_PAGE;
        }
    }
    return 0;
}

static uint32_t pages_alloc_top(Xk *k, uint32_t size, uint32_t align)
{
    uint32_t n = (size + XK_PAGE - 1) / XK_PAGE, step = align / XK_PAGE, p, q;
    for (p = (XK_SYS_BASE / XK_PAGE - n) / step * step; p >= 16; p -= step) {
        for (q = 0; q < n && !k->page_used[p + q]; q++)
            ;
        if (q == n) {
            mark(k, p * XK_PAGE, n * XK_PAGE, 1);
            xk_zero(k, p * XK_PAGE, n * XK_PAGE);
            return p * XK_PAGE;
        }
        if (p < step) break;
    }
    return 0;
}

void xk_pages_free(Xk *k, uint32_t va, uint32_t size)
{
    mark(k, va, size, 0);
}

static uint32_t free_pages(const Xk *k)
{
    uint32_t n = 0;
    for (uint32_t p = 0; p < XK_PAGES; p++)
        n += !k->page_used[p];
    return n;
}

/* ── regions (NtAllocateVirtualMemory and friends) ────────── */

static XkRegion *region_at(Xk *k, uint32_t va)
{
    for (int i = 0; i < k->num_regions; i++)
        if (va >= k->regions[i].base && va - k->regions[i].base < k->regions[i].size)
            return &k->regions[i];
    return NULL;
}

static XkRegion *region_add(Xk *k, uint32_t base, uint32_t size)
{
    if (k->num_regions >= XK_MAX_REGIONS)
        return NULL;
    k->regions[k->num_regions].base = base;
    k->regions[k->num_regions].size = size;
    k->regions[k->num_regions].alloc_base = base;
    return &k->regions[k->num_regions++];
}

static void region_drop(Xk *k, XkRegion *r)
{
    xk_pages_free(k, r->base, r->size);
    *r = k->regions[--k->num_regions];
}

static int range_free(const Xk *k, uint32_t va, uint32_t size)
{
    for (uint32_t p = va / XK_PAGE; p < (va + size) / XK_PAGE; p++)
        if (p >= XK_PAGES || k->page_used[p])
            return 0;
    return 1;
}

/* NtAllocateVirtualMemory(PVOID *BaseAddress, ULONG ZeroBits, PSIZE_T RegionSize,
 *                         ULONG AllocationType, ULONG Protect) */
static void NtAllocateVirtualMemory(Xk *k, XkThread *t)
{
    uint32_t pbase = xk_arg(t, 0), psize = xk_arg(t, 2), type = xk_arg(t, 3);
    uint32_t base = xk_rd32(k, pbase), size = xk_rd32(k, psize), end;
    XkRegion *r;

    if (!size) { xk_ret(t, ST_INVALID_PARAMETER); return; }
    if (base) {
        end = (base + size + XK_PAGE - 1) & ~(XK_PAGE - 1);
        base &= ~(XK_PAGE - 1);
        r = region_at(k, base);
        if (r) {
            /* a commit (or re-reservation) inside what is already ours */
            if (end > r->base + r->size) { xk_ret(t, ST_CONFLICTING_ADDRESSES); return; }
            xk_wr32(k, pbase, base);
            xk_wr32(k, psize, end - base);
            xk_ret(t, ST_SUCCESS);
            return;
        }
        if (type & MEM_RESERVE)
            base &= ~(VM_GRANULE - 1u);
        if (!range_free(k, base, end - base)) { xk_ret(t, ST_CONFLICTING_ADDRESSES); return; }
        mark(k, base, end - base, 1);
        xk_zero(k, base, end - base);
        region_add(k, base, end - base);
        xk_wr32(k, pbase, base);
        xk_wr32(k, psize, end - base);
        xk_ret(t, ST_SUCCESS);
        return;
    }
    size = (size + XK_PAGE - 1) & ~(XK_PAGE - 1);
    base = (type & MEM_TOP_DOWN) ? pages_alloc_top(k, size, VM_GRANULE)
                                 : xk_pages_alloc(k, size, 0x10000, XK_SYS_BASE, VM_GRANULE);
    if (!base || !region_add(k, base, size)) {
        if (base) xk_pages_free(k, base, size);
        xk_ret(t, ST_NO_MEMORY);
        return;
    }
    xk_wr32(k, pbase, base);
    xk_wr32(k, psize, size);
    xk_ret(t, ST_SUCCESS);
}

/* NtFreeVirtualMemory(PVOID *BaseAddress, PSIZE_T RegionSize, ULONG FreeType) */
static void NtFreeVirtualMemory(Xk *k, XkThread *t)
{
    uint32_t pbase = xk_arg(t, 0), psize = xk_arg(t, 1), type = xk_arg(t, 2);
    XkRegion *r = region_at(k, xk_rd32(k, pbase));
    if (!r) { xk_ret(t, ST_INVALID_PARAMETER); return; }
    xk_wr32(k, pbase, r->base);
    if (type & MEM_RELEASE) {
        xk_wr32(k, psize, r->size);
        region_drop(k, r);
    }
    xk_ret(t, ST_SUCCESS);
}

/* NtQueryVirtualMemory(PVOID BaseAddress, PMEMORY_BASIC_INFORMATION Buffer) */
static void NtQueryVirtualMemory(Xk *k, XkThread *t)
{
    uint32_t va = xk_arg(t, 0) & ~(XK_PAGE - 1), mbi = xk_arg(t, 1), end;
    XkRegion *r;
    if (va >= XK_SYS_BASE) {
        xk_ret(t, ST_INVALID_PARAMETER);
        return;
    }
    xk_zero(k, mbi, 28);
    xk_wr32(k, mbi + 0, va);
    r = region_at(k, va);
    if (r) {
        xk_wr32(k, mbi + 4, r->base);
        xk_wr32(k, mbi + 8, PAGE_READWRITE);
        xk_wr32(k, mbi + 12, r->base + r->size - va);
        xk_wr32(k, mbi + 16, MEM_COMMIT);
        xk_wr32(k, mbi + 20, PAGE_READWRITE);
        xk_wr32(k, mbi + 24, MEM_PRIVATE);
    } else {
        uint8_t used = k->page_used[va / XK_PAGE];
        for (end = va; end < XK_SYS_BASE && k->page_used[end / XK_PAGE] == used; end += XK_PAGE)
            ;
        xk_wr32(k, mbi + 12, end > va ? end - va : XK_PAGE);
        xk_wr32(k, mbi + 16, used ? MEM_COMMIT : MEM_FREE);
        xk_wr32(k, mbi + 20, used ? PAGE_READWRITE : 1);
    }
    xk_ret(t, ST_SUCCESS);
}

/* ── contiguous and system memory ─────────────────────────── */

static uint32_t contig_alloc(Xk *k, uint32_t size, uint32_t lo, uint32_t hi, uint32_t align)
{
    uint32_t va;
    if (hi == 0 || hi > GUEST_RAM_SIZE - 1) hi = GUEST_RAM_SIZE - 1;
    va = xk_pages_alloc(k, size, lo, hi + 1, align ? align : XK_PAGE);
    if (!va || !region_add(k, va, (size + XK_PAGE - 1) & ~(XK_PAGE - 1)))
        return 0;
    return GUEST_CONTIG_BASE | va;
}

static void MmAllocateContiguousMemory(Xk *k, XkThread *t)
{
    xk_ret(t, contig_alloc(k, xk_arg(t, 0), 0, 0, XK_PAGE));
}

/* (NumberOfBytes, LowestAcceptableAddress, HighestAcceptableAddress, Alignment, Protect) */
static void MmAllocateContiguousMemoryEx(Xk *k, XkThread *t)
{
    xk_ret(t, contig_alloc(k, xk_arg(t, 0), xk_arg(t, 1), xk_arg(t, 2), xk_arg(t, 3)));
}

static void MmFreeContiguousMemory(Xk *k, XkThread *t)
{
    XkRegion *r = region_at(k, xk_arg(t, 0) & (GUEST_RAM_SIZE - 1));
    if (r) region_drop(k, r);
}

static void MmAllocateSystemMemory(Xk *k, XkThread *t)
{
    uint32_t size = xk_arg(t, 0), va = xk_pages_alloc(k, size, 0x10000, XK_SYS_BASE, XK_PAGE);
    if (va && !region_add(k, va, (size + XK_PAGE - 1) & ~(XK_PAGE - 1))) va = 0;
    xk_ret(t, va);
}

static void MmFreeSystemMemory(Xk *k, XkThread *t)
{
    XkRegion *r = region_at(k, xk_arg(t, 0));
    if (r) region_drop(k, r);
    xk_ret(t, xk_arg(t, 1));
}

static void MmGetPhysicalAddress(Xk *k, XkThread *t)
{
    (void)k;
    xk_ret(t, xk_arg(t, 0) & (GUEST_RAM_SIZE - 1));
}

static void MmQueryAllocationSize(Xk *k, XkThread *t)
{
    XkRegion *r = region_at(k, xk_arg(t, 0) & (GUEST_RAM_SIZE - 1));
    xk_ret(t, r ? r->size : 0);
}

static void MmQueryAddressProtect(Xk *k, XkThread *t) { (void)k; xk_ret(t, PAGE_READWRITE); }
static void MmNoop(Xk *k, XkThread *t) { (void)k; xk_ret(t, 0); }

/* MmQueryStatistics(PMM_STATISTICS) */
static void MmQueryStatistics(Xk *k, XkThread *t)
{
    uint32_t s = xk_arg(t, 0), avail = free_pages(k), committed = 0;
    for (int i = 0; i < k->num_regions; i++)
        committed += k->regions[i].size;
    xk_zero(k, s + 4, 32);
    xk_wr32(k, s + 4, XK_PAGES);
    xk_wr32(k, s + 8, avail);
    xk_wr32(k, s + 12, committed);
    xk_wr32(k, s + 16, committed);
    xk_wr32(k, s + 32, k->x->image_size / XK_PAGE);
    xk_ret(t, ST_SUCCESS);
}

/* MmMapIoSpace(PhysicalAddress, NumberOfBytes, Protect): device registers are
 * left where the hardware has them. */
static void MmMapIoSpace(Xk *k, XkThread *t) { (void)k; xk_ret(t, xk_arg(t, 0)); }

/* ── pool ─────────────────────────────────────────────────── */

/* Small blocks: power-of-two classes carved from pages, a 16-byte header
 * holding the class (or, for page-sized blocks, the byte count). */
static uint32_t s_free[8];   /* 16 .. 2048 */

static int size_class(uint32_t n)
{
    int c = 0;
    uint32_t s = 16;
    while (s < n) { s <<= 1; c++; }
    return c;
}

uint32_t xk_pool_alloc(Xk *k, uint32_t size)
{
    uint32_t need = size + 16, va;
    if (need > POOL_LIMIT) {
        va = xk_pages_alloc(k, need, 0x10000, XK_SYS_BASE, XK_PAGE);
        if (!va) return 0;
        xk_wr32(k, va, 0x80000000u | need);
        xk_wr32(k, va + 4, size);
        return va + 16;
    }
    {
        int c = size_class(need);
        uint32_t bs = 16u << c;
        if (!s_free[c]) {
            uint32_t page = xk_pages_alloc(k, XK_PAGE, 0x10000, XK_SYS_BASE, XK_PAGE);
            if (!page) return 0;
            for (uint32_t o = 0; o + bs <= XK_PAGE; o += bs) {
                xk_wr32(k, page + o + 8, s_free[c]);
                s_free[c] = page + o;
            }
        }
        va = s_free[c];
        s_free[c] = xk_rd32(k, va + 8);
        xk_zero(k, va, bs);
        xk_wr32(k, va, (uint32_t)c);
        xk_wr32(k, va + 4, size);
        return va + 16;
    }
}

void xk_pool_free(Xk *k, uint32_t va)
{
    uint32_t h, hdr = va - 16;
    if (va < 16) return;
    h = xk_rd32(k, hdr);
    if (h & 0x80000000u) {
        xk_pages_free(k, hdr, h & 0x7FFFFFFFu);
    } else if (h < 8) {
        xk_wr32(k, hdr + 8, s_free[h]);
        s_free[h] = hdr;
    }
}

uint32_t xk_pool_size(Xk *k, uint32_t va) { return va >= 16 ? xk_rd32(k, va - 12) : 0; }

static void ExAllocatePool(Xk *k, XkThread *t) { xk_ret(t, xk_pool_alloc(k, xk_arg(t, 0))); }
static void ExAllocatePoolWithTag(Xk *k, XkThread *t) { xk_ret(t, xk_pool_alloc(k, xk_arg(t, 0))); }
static void ExFreePool(Xk *k, XkThread *t) { xk_pool_free(k, xk_arg(t, 0)); }
static void ExQueryPoolBlockSize(Xk *k, XkThread *t) { xk_ret(t, xk_pool_size(k, xk_arg(t, 0))); }

/* MmClaimGpuInstanceMemory(SIZE_T NumberOfBytes, SIZE_T *NumberOfBytesReturned) */
static void MmClaimGpuInstanceMemory(Xk *k, XkThread *t)
{
    uint32_t bytes = xk_arg(t, 0), pad_va = xk_arg(t, 1), va;
    if (bytes == 0 || bytes == 0xFFFFFFFFu)
        bytes = 0x10000u;
    if (pad_va)
        xk_wr32(k, pad_va, 0);
    va = xk_pages_alloc(k, bytes, 0x10000u, XK_SYS_BASE, 0x10000u);
    xk_ret(t, va ? GUEST_CONTIG_BASE + va : 0);
}

/* MmCreateKernelStack(ULONG NumberOfBytes, BOOLEAN DebuggerThread) -> top of stack */
static void MmCreateKernelStack(Xk *k, XkThread *t)
{
    uint32_t size = xk_arg(t, 0), va;
    if (!size) size = 0x3000u;
    size = (size + XK_PAGE - 1) & ~(XK_PAGE - 1);
    va = xk_pages_alloc(k, size, 0x10000u, XK_SYS_BASE, XK_PAGE);
    xk_ret(t, va ? va + size : 0);
}

/* MmDeleteKernelStack(PVOID StackBase (top), PVOID StackLimit (bottom)) */
static void MmDeleteKernelStack(Xk *k, XkThread *t)
{
    uint32_t top = xk_arg(t, 0), bot = xk_arg(t, 1);
    if (bot && top > bot)
        xk_pages_free(k, bot, top - bot);
    xk_ret(t, 0);
}

void xk_register_mem(Xk *k)
{
    (void)k;
    memset(s_free, 0, sizeof s_free);
    xk_register("NtAllocateVirtualMemory", NtAllocateVirtualMemory);
    xk_register("NtFreeVirtualMemory", NtFreeVirtualMemory);
    xk_register("NtQueryVirtualMemory", NtQueryVirtualMemory);
    xk_register("MmAllocateContiguousMemory", MmAllocateContiguousMemory);
    xk_register("MmAllocateContiguousMemoryEx", MmAllocateContiguousMemoryEx);
    xk_register("MmFreeContiguousMemory", MmFreeContiguousMemory);
    xk_register("MmAllocateSystemMemory", MmAllocateSystemMemory);
    xk_register("MmFreeSystemMemory", MmFreeSystemMemory);
    xk_register("MmGetPhysicalAddress", MmGetPhysicalAddress);
    xk_register("MmQueryAllocationSize", MmQueryAllocationSize);
    xk_register("MmQueryAddressProtect", MmQueryAddressProtect);
    xk_register("MmSetAddressProtect", MmNoop);
    xk_register("MmPersistContiguousMemory", MmNoop);
    xk_register("MmLockUnlockBufferPages", MmNoop);
    xk_register("MmLockUnlockPhysicalPage", MmNoop);
    xk_register("MmQueryStatistics", MmQueryStatistics);
    xk_register("MmMapIoSpace", MmMapIoSpace);
    xk_register("MmUnmapIoSpace", MmNoop);
    xk_register("MmClaimGpuInstanceMemory", MmClaimGpuInstanceMemory);
    xk_register("MmCreateKernelStack", MmCreateKernelStack);
    xk_register("MmDeleteKernelStack", MmDeleteKernelStack);
    xk_register("ExAllocatePool", ExAllocatePool);
    xk_register("ExAllocatePoolWithTag", ExAllocatePoolWithTag);
    xk_register("ExFreePool", ExFreePool);
    xk_register("ExQueryPoolBlockSize", ExQueryPoolBlockSize);
}
