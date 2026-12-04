/* Kernel internals shared by the xk_*.c files. */
#ifndef XB360_XK_INT_H
#define XB360_XK_INT_H
#include <stdarg.h>
#include <stdio.h>
#include "xk.h"
#include "xk_ordinals.h"
#include "x86.h"

enum {
    XK_WINDOW = 0xFE000000u,          /* thunk slot i -> XK_WINDOW + 4 * i */
    XK_TRAP_BASE = XK_WINDOW + 4 * XBE_MAX_IMPORTS,
    XK_TRAP_THREAD_EXIT = XK_TRAP_BASE,      /* a thread's start routine returned */
    XK_TRAP_CALL_RETURN = XK_TRAP_BASE + 4,  /* a kernel-made guest call returned */
    XK_WINDOW_SIZE = 4 * XBE_MAX_IMPORTS + 16,

    XK_PAGE = 0x1000u,
    XK_PAGES = GUEST_RAM_SIZE / XK_PAGE,
    /* The kernel's own structures: the top megabyte of RAM. */
    XK_SYS_BASE = GUEST_RAM_SIZE - (1u << 20),
    XK_SYS_END = GUEST_RAM_SIZE,
};

enum {
    XK_MAX_THREADS = 64,
    XK_MAX_HANDLES = 4096,
    XK_MAX_REGIONS = 1024,
    XK_MAX_LINKS = 64,
    XK_MAX_WAIT = 64,
    XK_MAX_TIMERS = 256,
    XK_MAX_DPCS = 256,

    XK_QUANTUM = 20000,               /* instructions before a thread yields */
};

/* NTSTATUS values used here */
enum {
    ST_SUCCESS = 0x00000000u,
    ST_WAIT_0 = 0x00000000u,
    ST_TIMEOUT = 0x00000102u,
    ST_PENDING = 0x00000103u,
    ST_ALERTED = 0x00000101u,
    ST_USER_APC = 0x000000C0u,
    ST_OBJECT_NAME_EXISTS = 0x40000000u,
    ST_BUFFER_OVERFLOW = 0x80000005u,
    ST_NO_MORE_FILES = 0x80000006u,
    ST_UNSUCCESSFUL = 0xC0000001u,
    ST_NOT_IMPLEMENTED = 0xC0000002u,
    ST_INVALID_HANDLE = 0xC0000008u,
    ST_INVALID_PARAMETER = 0xC000000Du,
    ST_NO_SUCH_FILE = 0xC000000Fu,
    ST_END_OF_FILE = 0xC0000011u,
    ST_NO_MEMORY = 0xC0000017u,
    ST_CONFLICTING_ADDRESSES = 0xC0000018u,
    ST_ACCESS_DENIED = 0xC0000022u,
    ST_BUFFER_TOO_SMALL = 0xC0000023u,
    ST_OBJECT_TYPE_MISMATCH = 0xC0000024u,
    ST_OBJECT_NAME_INVALID = 0xC0000033u,
    ST_OBJECT_NAME_NOT_FOUND = 0xC0000034u,
    ST_OBJECT_NAME_COLLISION = 0xC0000035u,
    ST_OBJECT_PATH_NOT_FOUND = 0xC000003Au,
    ST_SHARING_VIOLATION = 0xC0000043u,
    ST_MUTANT_NOT_OWNED = 0xC0000046u,
    ST_SEMAPHORE_LIMIT_EXCEEDED = 0xC0000047u,
    ST_DISK_FULL = 0xC000007Fu,
    ST_FILE_IS_A_DIRECTORY = 0xC00000BAu,
    ST_NOT_SUPPORTED = 0xC00000BBu,
    ST_INVALID_DEVICE_REQUEST = 0xC0000010u,
    ST_NOT_A_DIRECTORY = 0xC0000103u,
    ST_CANNOT_DELETE = 0xC0000121u,
    ST_DIRECTORY_NOT_EMPTY = 0xC0000101u,
};

/* Dispatcher object types (DISPATCHER_HEADER.Type) */
enum {
    KOBJ_EVENT_NOTIFICATION = 0,
    KOBJ_EVENT_SYNCHRONIZATION = 1,
    KOBJ_MUTANT = 2,
    KOBJ_PROCESS = 3,
    KOBJ_QUEUE = 4,
    KOBJ_SEMAPHORE = 5,
    KOBJ_THREAD = 6,
    KOBJ_TIMER_NOTIFICATION = 8,
    KOBJ_TIMER_SYNCHRONIZATION = 9,
};

typedef enum XkThreadState {
    TH_FREE = 0,
    TH_READY,
    TH_WAITING,
    TH_SUSPENDED,
    TH_DONE,
} XkThreadState;

typedef struct XkThread {
    X86 cpu;
    XkThreadState state;
    int id;                     /* index + 1; also the guest's thread id */
    int priority;               /* 0..31, higher runs first */
    uint32_t kthread;           /* guest KTHREAD (ETHREAD) */
    uint32_t pcr;               /* guest KPCR this thread sees through fs */
    uint32_t stack_base, stack_top;  /* guest stack pages (base < top) */
    int suspend_count;
    /* A wait in progress: objects, kind, deadline. */
    uint32_t wait_obj[XK_MAX_WAIT];
    int wait_count;
    int wait_all;
    int wait_alertable;
    uint64_t wait_deadline_ns;  /* 0: none */
    int wait_delay;             /* KeDelayExecutionThread: a timeout is success */
    uint32_t wait_cs;           /* a critical section to own once woken */
    uint64_t runs;              /* times scheduled; tie-break for round robin */
} XkThread;

typedef enum XkHandleKind {
    HK_FREE = 0,
    HK_OBJECT,       /* a guest dispatcher object (event, semaphore, thread...) */
    HK_FILE,         /* host file or directory */
    HK_SYMLINK,
} XkHandleKind;

typedef struct XkFile {
    FILE *fp;                    /* NULL for a directory or a device */
    char host[512];
    int is_dir;
    int is_volume;               /* the root of a drive opened as a volume */
    int is_cache;                /* Partition3..5 (X/Y/Z utility cache) */
    int is_dvd;                  /* \Device\CdRom0 */
    uint64_t pos;
    /* directory enumeration */
    void *dir;                   /* DIR * */
    char pattern[256];
} XkFile;

typedef struct XkHandle {
    XkHandleKind kind;
    uint32_t object;             /* guest object VA (HK_OBJECT) */
    XkFile *file;                /* HK_FILE */
    int link;                    /* HK_SYMLINK: index into links */
} XkHandle;

typedef struct XkRegion {
    uint32_t base, size;         /* reserved range, page aligned */
    uint32_t alloc_base;         /* the reservation it came from */
} XkRegion;

typedef struct XkLink {          /* \??\X: -> device path */
    char name[64];               /* lower case, e.g. "\\??\\d:" */
    char target[256];
} XkLink;

typedef struct XkTimer {
    uint32_t ktimer;             /* guest KTIMER */
    uint64_t due_ns;
    uint64_t period_ns;          /* 0: one shot */
    uint32_t dpc;                /* guest KDPC to queue, 0 none */
} XkTimer;

struct Xk {
    Guest *g;
    Xbe *x;
    XkHost host;
    uint64_t start_ns;

    uint8_t page_used[XK_PAGES];
    uint32_t sys_next;           /* bump pointer in XK_SYS_BASE.. */

    XkThread threads[XK_MAX_THREADS];
    XkThread *cur;
    int next_thread_id;
    XkHandle handles[XK_MAX_HANDLES];
    XkRegion regions[XK_MAX_REGIONS];
    int num_regions;
    XkLink links[XK_MAX_LINKS];
    XkTimer timers[XK_MAX_TIMERS];
    uint32_t dpc_queue[XK_MAX_DPCS];
    int dpc_count;
    int irql;                    /* the one CPU's IRQL (0 passive, 2 dispatch) */

    /* kernel data */
    uint32_t kdata;              /* page holding the data exports */
    uint32_t kprocess;
    uint32_t obj_type[16];       /* object-type objects by KOBJ_* (and files) */
    uint32_t tick_count_va;
    uint32_t idle_pcr;

    /* the contexts kernel-made guest calls run on (DPCs, timers, ISRs) */
    XkThread call_threads[4];
    uint32_t callstack_top;
    int in_call;
    uint64_t call_insns;

    /* connected hardware interrupts (guest KINTERRUPT VAs) */
    uint32_t irqs[16];
    int num_irqs;

    /* hardware MMIO state (NV2A, OHCI, APU, AC97, ...) */
    struct XkMmio *mmio;

    uint64_t calls;
    void (*trace)(void *, uint64_t, unsigned, const char *, uint32_t, uint32_t);
    void *trace_user;
    char failure[256];
    uint8_t warned[XK_MAX_ORDINAL];
    int exit_requested;
};

/* Handler for one kernel export. Arguments are read with xk_arg; the result
 * goes in eax (and edx). The dispatcher pops the stdcall arguments. */
typedef void (*XkFn)(Xk *k, XkThread *t);

/* xk.c */
void xk_log(Xk *k, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
uint64_t xk_now(const Xk *k);       /* ns since boot */
static inline uint32_t xk_arg(const XkThread *t, int i)
{
    return guest_rd32(t->cpu.g, t->cpu.r[X86_ESP] + 4 + 4 * (uint32_t)i);
}
static inline void xk_ret(XkThread *t, uint32_t v) { t->cpu.r[X86_EAX] = v; }
uint32_t xk_rd32(Xk *k, uint32_t va);
void xk_wr32(Xk *k, uint32_t va, uint32_t v);
uint16_t xk_rd16(Xk *k, uint32_t va);
void xk_wr16(Xk *k, uint32_t va, uint16_t v);
uint8_t xk_rd8(Xk *k, uint32_t va);
void xk_wr8(Xk *k, uint32_t va, uint8_t v);
void xk_zero(Xk *k, uint32_t va, uint32_t len);
void xk_list_init(Xk *k, uint32_t head);
/* Runs guest function va(args...) to completion on the call context (stdcall
 * or cdecl alike: the stack is reset afterwards). Returns eax. */
uint32_t xk_call_guest(Xk *k, uint32_t va, int nargs, const uint32_t *args);
/* Waits: puts t to sleep on objects; the scheduler finishes the wait. */
void xk_wait(Xk *k, XkThread *t, const uint32_t *objs, int n, int wait_all,
             int alertable, uint32_t timeout_va);
/* Signals checked by waiters at the next schedule; wakes nothing directly. */
void xk_thread_exit(Xk *k, XkThread *t, uint32_t status);
/* Finishes every wait that can finish now (after a pulse, say). */
void xk_satisfy_waits(Xk *k);
XkThread *xk_thread_by_kthread(Xk *k, uint32_t kthread);
int64_t xk_system_time(Xk *k);
void xk_pop_bytes(int bytes);   /* override the stack bytes this call pops */
XkThread *xk_new_thread(Xk *k, uint32_t start, uint32_t ctx1, uint32_t ctx2,
                        uint32_t stack_size, uint32_t tls_size, int suspended,
                        uint32_t kthread);
int xk_handle_new(Xk *k, XkHandleKind kind);   /* handle index, 0 if full */
XkHandle *xk_handle(Xk *k, uint32_t h);
uint32_t xk_handle_value(int index);
void xk_set_timer(Xk *k, uint32_t ktimer, int64_t due, uint32_t period_ms, uint32_t dpc);
int xk_cancel_timer(Xk *k, uint32_t ktimer);
void xk_queue_dpc(Xk *k, uint32_t kdpc, uint32_t arg1, uint32_t arg2);
void xk_run_dpcs(Xk *k);
int xk_irq_connect(Xk *k, uint32_t kinterrupt);
int xk_irq_disconnect(Xk *k, uint32_t kinterrupt);
void xk_raise_irq(Xk *k, uint32_t vector);

/* xk_mmio.c */
struct XkMmio *xk_mmio_create(Xk *k);
void xk_mmio_destroy(struct XkMmio *m);
void xk_mmio_tick(Xk *k, uint64_t now_ns);
void xk_mmio_set_fb(Xk *k, uint32_t fb);
void xk_mmio_set_gpu(Xk *k, const Nv2aCallbacks *cb, void *user);
void xk_mmio_stats(const struct XkMmio *m, XkGpuStats *out);

/* xk_mem.c */
void xk_mem_init(Xk *k);
uint32_t xk_sys_alloc(Xk *k, uint32_t size);           /* kernel structures */
uint32_t xk_pages_alloc(Xk *k, uint32_t size, uint32_t lo, uint32_t hi, uint32_t align);
void xk_pages_free(Xk *k, uint32_t va, uint32_t size);
uint32_t xk_pool_alloc(Xk *k, uint32_t size);
void xk_pool_free(Xk *k, uint32_t va);
uint32_t xk_pool_size(Xk *k, uint32_t va);
void xk_register_mem(Xk *k);

/* xk_calls.c, xk_file.c: fill the handler table */
void xk_register_calls(Xk *k);
void xk_register_files(Xk *k);
void xk_register(const char *name, XkFn fn);
void xk_files_close(Xk *k, XkHandle *h);
#endif
