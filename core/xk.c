/* Kernel core: set-up, the kernel-call dispatcher, threads and the
 * scheduler, waits, timers and DPCs.
 *
 * Everything runs on one host thread. A guest thread is an X86 context; a
 * kernel call stops the interpreter at the thunk window, the handler runs,
 * and the scheduler picks who runs next. A wait leaves the thread asleep and
 * the scheduler finishes it, checking the guest's own dispatcher objects
 * (the SignalState in their headers), highest priority first, so the
 * object's side effects (an auto-reset event clearing, a semaphore count
 * dropping) go to the thread the console would have woken. */
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "xk_int.h"

static XkFn s_fn[XK_MAX_ORDINAL];

void xk_register(const char *name, XkFn fn)
{
    for (int o = 1; o < XK_MAX_ORDINAL; o++)
        if (xk_ordinals[o].name && !strcmp(xk_ordinals[o].name, name)) {
            s_fn[o] = fn;
            return;
        }
    fprintf(stderr, "xk: no export named %s\n", name);
}

void xk_log(Xk *k, const char *fmt, ...)
{
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (k->host.log)
        k->host.log(k->host.user, line);
}

uint64_t xk_now(const Xk *k)
{
    return k->host.now_ns(k->host.user) - k->start_ns;
}

/* ── guest memory ─────────────────────────────────────────── */

uint32_t xk_rd32(Xk *k, uint32_t va) { return guest_rd32(k->g, va); }
void xk_wr32(Xk *k, uint32_t va, uint32_t v) { guest_wr32(k->g, va, v); }
uint16_t xk_rd16(Xk *k, uint32_t va)
{
    const uint8_t *p = guest_ptr(k->g, va, 2);
    return p ? (uint16_t)(p[0] | p[1] << 8) : 0;
}
void xk_wr16(Xk *k, uint32_t va, uint16_t v)
{
    uint8_t *p = guest_ptr(k->g, va, 2);
    if (p) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
}
uint8_t xk_rd8(Xk *k, uint32_t va)
{
    const uint8_t *p = guest_ptr(k->g, va, 1);
    return p ? *p : 0;
}
void xk_wr8(Xk *k, uint32_t va, uint8_t v)
{
    uint8_t *p = guest_ptr(k->g, va, 1);
    if (p) *p = v;
}
void xk_zero(Xk *k, uint32_t va, uint32_t len)
{
    uint8_t *p = guest_ptr(k->g, va, len);
    if (p) memset(p, 0, len);
}
void xk_list_init(Xk *k, uint32_t head)
{
    xk_wr32(k, head, head);
    xk_wr32(k, head + 4, head);
}

static void list_insert_tail(Xk *k, uint32_t head, uint32_t entry)
{
    uint32_t blink = xk_rd32(k, head + 4);
    xk_wr32(k, entry, head);
    xk_wr32(k, entry + 4, blink);
    xk_wr32(k, blink, entry);
    xk_wr32(k, head + 4, entry);
}

static void list_remove(Xk *k, uint32_t entry)
{
    uint32_t flink = xk_rd32(k, entry), blink = xk_rd32(k, entry + 4);
    if (!flink || !blink)
        return;
    xk_wr32(k, blink, flink);
    xk_wr32(k, flink + 4, blink);
    xk_wr32(k, entry, 0);
    xk_wr32(k, entry + 4, 0);
}

/* ── time ─────────────────────────────────────────────────── */

static uint64_t rdtsc_cb(void *user)
{
    /* the Pentium III's 733.33 MHz */
    return xk_now((Xk *)user) * 11 / 15;
}

/* ── handles ──────────────────────────────────────────────── */

uint32_t xk_handle_value(int index) { return (uint32_t)index << 2; }

int xk_handle_new(Xk *k, XkHandleKind kind)
{
    for (int i = 1; i < XK_MAX_HANDLES; i++)
        if (k->handles[i].kind == HK_FREE) {
            memset(&k->handles[i], 0, sizeof k->handles[i]);
            k->handles[i].kind = kind;
            return i;
        }
    return 0;
}

XkHandle *xk_handle(Xk *k, uint32_t h)
{
    uint32_t i = h >> 2;
    if ((h & 3) || i == 0 || i >= XK_MAX_HANDLES || k->handles[i].kind == HK_FREE)
        return NULL;
    return &k->handles[i];
}

/* ── threads ──────────────────────────────────────────────── */

/* ETHREAD offsets this kernel fills (Xbox layout) */
enum {
    KT_SIZE = 0x200,
    KT_MUTANT_LIST = 0x10,
    KT_STACK_BASE = 0x1C,
    KT_STACK_LIMIT = 0x20,
    KT_TLS_DATA = 0x28,
    KT_STATE = 0x2C,
    KT_PRIORITY = 0x32,
    KT_APC_LIST = 0x34,
    KT_PROCESS = 0x44,
    KT_THREAD_LIST = 0x104,
    ET_EXIT_STATUS = 0x120,
    ET_UNIQUE_THREAD = 0x130,
    PCR_SIZE = 0x300,
    PCR_SELF = 0x1C,
    PCR_PRCB = 0x20,
    PCR_IRQL = 0x24,
    PCR_CURRENT_THREAD = 0x28,
};

XkThread *xk_new_thread(Xk *k, uint32_t start, uint32_t ctx1, uint32_t ctx2,
                        uint32_t stack_size, uint32_t tls_size, int suspended,
                        uint32_t kthread)
{
    XkThread *t = NULL;
    uint32_t base, top, data, size, kt, pcr;
    int i;

    for (i = 0; i < XK_MAX_THREADS; i++)
        if (k->threads[i].state == TH_FREE || k->threads[i].state == TH_DONE) {
            if (k->threads[i].state == TH_DONE && k->threads[i].stack_base)
                xk_pages_free(k, k->threads[i].stack_base,
                              k->threads[i].stack_top - k->threads[i].stack_base);
            t = &k->threads[i];
            break;
        }
    if (!t)
        return NULL;
    stack_size = (stack_size ? stack_size : 0x10000u);
    if (stack_size < 0x4000u) stack_size = 0x4000u;
    stack_size = (stack_size + tls_size + XK_PAGE - 1) & ~(XK_PAGE - 1);
    base = xk_pages_alloc(k, stack_size, 0x10000u, XK_SYS_BASE, XK_PAGE);
    if (!base)
        return NULL;
    top = base + stack_size;
    kt = kthread ? kthread : xk_sys_alloc(k, KT_SIZE);
    pcr = xk_sys_alloc(k, PCR_SIZE);
    if (!kt || !pcr) {
        xk_pages_free(k, base, stack_size);
        return NULL;
    }
    memset(t, 0, sizeof *t);
    t->id = ++k->next_thread_id;
    t->priority = 8;
    t->kthread = kt;
    t->pcr = pcr;
    t->stack_base = base;
    t->stack_top = top;

    /* TLS at the top of the stack, as the kernel lays it out: TlsData points
     * at it and NtTib.StackBase (fs:[4]) just past it, so the image's
     * negative TLS index reaches the same dword both ways. A thread made
     * with none still gets a small block (XAPI's startup writes to it). */
    size = tls_size ? tls_size : 16;
    data = (top - size) & ~0xFu;
    xk_zero(k, data, top - data);

    xk_zero(k, kt, KT_SIZE);
    xk_wr8(k, kt + 0, KOBJ_THREAD);
    xk_wr8(k, kt + 2, KT_SIZE / 4);
    xk_list_init(k, kt + 8);
    xk_list_init(k, kt + KT_MUTANT_LIST);
    xk_wr32(k, kt + KT_STACK_BASE, top);
    xk_wr32(k, kt + KT_STACK_LIMIT, base);
    xk_wr32(k, kt + KT_TLS_DATA, data);
    xk_wr8(k, kt + KT_PRIORITY, (uint8_t)t->priority);
    xk_list_init(k, kt + KT_APC_LIST);
    xk_list_init(k, kt + KT_APC_LIST + 8);
    xk_wr32(k, kt + KT_PROCESS, k->kprocess);
    list_insert_tail(k, k->kprocess + 8, kt + KT_THREAD_LIST);
    xk_wr32(k, kt + ET_EXIT_STATUS, 0x103);  /* STILL_ACTIVE */
    xk_wr32(k, kt + ET_UNIQUE_THREAD, (uint32_t)t->id);

    xk_zero(k, pcr, PCR_SIZE);
    xk_wr32(k, pcr + 0x00, 0xFFFFFFFFu);      /* no SEH frames */
    xk_wr32(k, pcr + 0x04, data + size);      /* StackBase */
    xk_wr32(k, pcr + 0x08, base);             /* StackLimit */
    xk_wr32(k, pcr + 0x18, pcr);              /* NtTib.Self */
    xk_wr32(k, pcr + PCR_SELF, pcr);
    xk_wr32(k, pcr + PCR_PRCB, pcr + PCR_CURRENT_THREAD);
    xk_wr32(k, pcr + PCR_CURRENT_THREAD, kt);

    x86_init(&t->cpu, k->g);
    t->cpu.kernel_base = XK_WINDOW;
    t->cpu.kernel_size = XK_WINDOW_SIZE;
    t->cpu.fs_base = pcr;
    t->cpu.rdtsc = rdtsc_cb;
    t->cpu.user = k;
    t->cpu.eip = start;
    t->cpu.r[X86_ESP] = (((top - size) & ~0xFu) - 16) - 12;
    xk_wr32(k, t->cpu.r[X86_ESP] + 0, XK_TRAP_THREAD_EXIT);
    xk_wr32(k, t->cpu.r[X86_ESP] + 4, ctx1);
    xk_wr32(k, t->cpu.r[X86_ESP] + 8, ctx2);
    t->state = suspended ? TH_SUSPENDED : TH_READY;
    t->suspend_count = suspended ? 1 : 0;
    return t;
}

void xk_thread_exit(Xk *k, XkThread *t, uint32_t status)
{
    xk_wr32(k, t->kthread + ET_EXIT_STATUS, status);
    xk_wr32(k, t->kthread + 4, 1);            /* the thread object signals */
    list_remove(k, t->kthread + KT_THREAD_LIST);
    t->state = TH_DONE;
}

/* ── waits ────────────────────────────────────────────────── */

static int obj_signaled(Xk *k, XkThread *t, uint32_t o)
{
    uint8_t type = xk_rd8(k, o);
    int32_t state = (int32_t)xk_rd32(k, o + 4);
    if (type == KOBJ_MUTANT)
        return state > 0 || xk_rd32(k, o + 0x18) == t->kthread;
    return state > 0;
}

static void obj_consume(Xk *k, XkThread *t, uint32_t o)
{
    uint8_t type = xk_rd8(k, o);
    int32_t state = (int32_t)xk_rd32(k, o + 4);
    switch (type) {
    case KOBJ_EVENT_SYNCHRONIZATION:
    case KOBJ_TIMER_SYNCHRONIZATION:
        xk_wr32(k, o + 4, 0);
        break;
    case KOBJ_SEMAPHORE:
        xk_wr32(k, o + 4, (uint32_t)(state - 1));
        break;
    case KOBJ_MUTANT:
        xk_wr32(k, o + 4, (uint32_t)(state - 1));
        if (xk_rd32(k, o + 0x18) != t->kthread) {
            xk_wr32(k, o + 0x18, t->kthread);
            list_insert_tail(k, t->kthread + KT_MUTANT_LIST, o + 0x10);
        }
        break;
    default:
        break;
    }
}

static void wait_done(Xk *k, XkThread *t)
{
    if (t->wait_cs) {                 /* RtlEnterCriticalSection's waiter */
        xk_wr32(k, t->wait_cs + 0x18, t->kthread);
        xk_wr32(k, t->wait_cs + 0x14, 1);
        t->wait_cs = 0;
    }
    t->wait_count = 0;
    t->wait_delay = 0;
    t->wait_deadline_ns = 0;
}

static int wait_try_inner(Xk *k, XkThread *t, uint64_t now);

/* Ready if its wait is over: writes the wait's status into eax. */
static int wait_try(Xk *k, XkThread *t, uint64_t now)
{
    if (!wait_try_inner(k, t, now))
        return 0;
    if (t->wait_delay && t->cpu.r[X86_EAX] == ST_TIMEOUT)
        xk_ret(t, ST_SUCCESS);
    wait_done(k, t);
    return 1;
}

static int wait_try_inner(Xk *k, XkThread *t, uint64_t now)
{
    int i;
    if (t->wait_all) {
        for (i = 0; i < t->wait_count; i++)
            if (!obj_signaled(k, t, t->wait_obj[i]))
                break;
        if (i == t->wait_count && t->wait_count) {
            for (i = 0; i < t->wait_count; i++)
                obj_consume(k, t, t->wait_obj[i]);
            xk_ret(t, ST_WAIT_0);
            return 1;
        }
    } else {
        for (i = 0; i < t->wait_count; i++)
            if (obj_signaled(k, t, t->wait_obj[i])) {
                obj_consume(k, t, t->wait_obj[i]);
                xk_ret(t, ST_WAIT_0 + (uint32_t)i);
                return 1;
            }
    }
    if (t->wait_deadline_ns && now >= t->wait_deadline_ns) {
        xk_ret(t, ST_TIMEOUT);
        return 1;
    }
    return 0;
}

/* 100 ns units: negative relative, positive absolute system time */
static uint64_t deadline_from(Xk *k, int64_t v)
{
    uint64_t now = xk_now(k);
    if (v < 0)
        return now + (uint64_t)(-v) * 100u + 1;
    if (v == 0)
        return now ? now : 1;
    /* absolute: against the system clock kept in boot_filetime */
    {
        extern int64_t xk_system_time(Xk *k);
        int64_t rel = v - xk_system_time(k);
        return now + (rel > 0 ? (uint64_t)rel * 100u : 0) + 1;
    }
}

void xk_wait(Xk *k, XkThread *t, const uint32_t *objs, int n, int wait_all,
             int alertable, uint32_t timeout_va)
{
    if (n > XK_MAX_WAIT) n = XK_MAX_WAIT;
    memcpy(t->wait_obj, objs, sizeof(uint32_t) * (size_t)n);
    t->wait_count = n;
    t->wait_all = wait_all;
    t->wait_alertable = alertable;
    t->wait_deadline_ns = 0;
    if (timeout_va) {
        int64_t v = (int64_t)((uint64_t)xk_rd32(k, timeout_va)
                              | (uint64_t)xk_rd32(k, timeout_va + 4) << 32);
        t->wait_deadline_ns = deadline_from(k, v);
    }
    /* Satisfied at once? Then no sleep at all (a zero timeout polls). */
    if (wait_try(k, t, xk_now(k)))
        return;
    if (k->in_call) {
        xk_log(k, "xk: a DPC tried to wait; returning a timeout");
        xk_ret(t, ST_TIMEOUT);
        return;
    }
    t->state = TH_WAITING;
}

void xk_satisfy_waits(Xk *k)
{
    uint64_t now = xk_now(k);
    for (int prio = 31; prio >= 0; prio--)
        for (int i = 0; i < XK_MAX_THREADS; i++) {
            XkThread *t = &k->threads[i];
            if (t->priority == prio && t->state == TH_WAITING && wait_try(k, t, now))
                t->state = TH_READY;
        }
}

XkThread *xk_thread_by_kthread(Xk *k, uint32_t kthread)
{
    for (int i = 0; i < XK_MAX_THREADS; i++)
        if (k->threads[i].state != TH_FREE && k->threads[i].kthread == kthread)
            return &k->threads[i];
    return NULL;
}

/* ── timers and DPCs ──────────────────────────────────────── */

void xk_set_timer(Xk *k, uint32_t ktimer, int64_t due, uint32_t period_ms, uint32_t dpc)
{
    int i, free_i = -1;
    xk_cancel_timer(k, ktimer);
    for (i = 0; i < XK_MAX_TIMERS; i++)
        if (!k->timers[i].ktimer) { free_i = i; break; }
    xk_wr32(k, ktimer + 4, 0);                /* not signaled until due */
    xk_wr8(k, ktimer + 3, 1);                 /* Inserted */
    xk_wr32(k, ktimer + 0x20, dpc);
    xk_wr32(k, ktimer + 0x24, period_ms);
    if (free_i < 0) {
        xk_log(k, "xk: timer table full");
        return;
    }
    k->timers[free_i].ktimer = ktimer;
    k->timers[free_i].due_ns = deadline_from(k, due);
    k->timers[free_i].period_ns = (uint64_t)period_ms * 1000000u;
    k->timers[free_i].dpc = dpc;
}

int xk_cancel_timer(Xk *k, uint32_t ktimer)
{
    for (int i = 0; i < XK_MAX_TIMERS; i++)
        if (k->timers[i].ktimer == ktimer) {
            k->timers[i].ktimer = 0;
            xk_wr8(k, ktimer + 3, 0);
            return 1;
        }
    return 0;
}

void xk_queue_dpc(Xk *k, uint32_t kdpc, uint32_t arg1, uint32_t arg2)
{
    if (xk_rd8(k, kdpc + 2))                  /* already queued */
        return;
    if (k->dpc_count >= XK_MAX_DPCS) {
        xk_log(k, "xk: DPC queue full");
        return;
    }
    xk_wr8(k, kdpc + 2, 1);
    xk_wr32(k, kdpc + 0x14, arg1);
    xk_wr32(k, kdpc + 0x18, arg2);
    k->dpc_queue[k->dpc_count++] = kdpc;
}

static void service_timers(Xk *k, uint64_t now)
{
    for (int i = 0; i < XK_MAX_TIMERS; i++) {
        XkTimer *tm = &k->timers[i];
        if (!tm->ktimer || now < tm->due_ns)
            continue;
        xk_wr32(k, tm->ktimer + 4, 1);
        if (tm->dpc)
            xk_queue_dpc(k, tm->dpc, (uint32_t)(tm->due_ns / 100u),
                         (uint32_t)((tm->due_ns / 100u) >> 32));
        if (tm->period_ns) {
            tm->due_ns += tm->period_ns;
            if (tm->due_ns < now)
                tm->due_ns = now + tm->period_ns;
        } else {
            xk_wr8(k, tm->ktimer + 3, 0);
            tm->ktimer = 0;
        }
    }
}

void xk_run_dpcs(Xk *k)
{
    int saved = k->irql, guard = 0;
    while (k->dpc_count && guard++ < 64) {
        uint32_t dpc = k->dpc_queue[0], args[4];
        memmove(k->dpc_queue, k->dpc_queue + 1, sizeof(uint32_t) * (size_t)--k->dpc_count);
        xk_wr8(k, dpc + 2, 0);
        args[0] = dpc;
        args[1] = xk_rd32(k, dpc + 0x10);
        args[2] = xk_rd32(k, dpc + 0x14);
        args[3] = xk_rd32(k, dpc + 0x18);
        k->irql = 2;
        xk_call_guest(k, xk_rd32(k, dpc + 0x0C), 4, args);
    }
    k->irql = saved;
}

int xk_irq_connect(Xk *k, uint32_t kinterrupt)
{
    for (int i = 0; i < k->num_irqs; i++)
        if (k->irqs[i] == kinterrupt)
            return 1;
    if (k->num_irqs >= 16)
        return 0;
    k->irqs[k->num_irqs++] = kinterrupt;
    return 1;
}

int xk_irq_disconnect(Xk *k, uint32_t kinterrupt)
{
    for (int i = 0; i < k->num_irqs; i++) {
        if (k->irqs[i] == kinterrupt) {
            memmove(&k->irqs[i], &k->irqs[i + 1],
                    sizeof(uint32_t) * (size_t)(--k->num_irqs - i));
            return 1;
        }
    }
    return 0;
}

void xk_raise_irq(Xk *k, uint32_t vector)
{
    for (int i = 0; i < k->num_irqs; i++) {
        uint32_t ki = k->irqs[i];
        if (xk_rd32(k, ki + 0x08) != vector)
            continue;
        uint32_t fn = xk_rd32(k, ki + 0x00);
        uint32_t ctx = xk_rd32(k, ki + 0x04);
        if (fn) {
            uint32_t args[2] = { ki, ctx };
            int saved = k->irql;
            uint8_t irql = xk_rd8(k, ki + 0x0C);
            if (irql > k->irql) k->irql = irql;
            xk_call_guest(k, fn, 2, args);
            k->irql = saved;
        }
    }
}

/* ── dispatch ─────────────────────────────────────────────── */

static int s_pop_override = -1;
void xk_pop_bytes(int bytes) { s_pop_override = bytes; }


static void dispatch(Xk *k, XkThread *t)
{
    X86 *c = &t->cpu;
    uint32_t slot = (c->eip - XK_WINDOW) / 4, ordinal, esp = c->r[X86_ESP];
    uint32_t ret = xk_rd32(k, esp);
    const XkOrdinal *info;

    if (c->eip == XK_TRAP_THREAD_EXIT) {
        xk_thread_exit(k, t, c->r[X86_EAX]);
        return;
    }
    if (slot >= k->x->num_imports) {
        snprintf(k->failure, sizeof k->failure, "call into the kernel window at %08X", c->eip);
        t->state = TH_DONE;
        return;
    }
    ordinal = k->x->imports[slot];
    info = ordinal < XK_MAX_ORDINAL ? &xk_ordinals[ordinal] : NULL;
    k->calls++;
    if (k->trace)
        k->trace(k->trace_user, k->calls, ordinal, info && info->name ? info->name : "?", esp, ret);
    s_pop_override = -1;
    c->r[X86_EAX] = 0;
    if (ordinal < XK_MAX_ORDINAL && s_fn[ordinal]) {
        s_fn[ordinal](k, t);
    } else if (ordinal < XK_MAX_ORDINAL && !k->warned[ordinal]) {
        k->warned[ordinal] = 1;
        xk_log(k, "xk: %s (ordinal %u) not implemented; returning 0",
               info && info->name ? info->name : "?", ordinal);
    }
    if (t->state == TH_DONE && c->eip != ret)
        return;                               /* the call ended the thread */
    c->r[X86_ESP] = esp + 4 + (uint32_t)(s_pop_override >= 0 ? s_pop_override
                    : (info && !(info->flags & XK_CDECL) ? info->stack_bytes : 0));
    c->eip = ret;
}

/* Guest calls the kernel makes (DPCs, ISRs, KeSynchronizeExecution): on their
 * own context and stack slice, with the current thread's fs. */
uint32_t xk_call_guest(Xk *k, uint32_t va, int nargs, const uint32_t *args)
{
    XkThread *ct;
    X86 *c;
    uint32_t esp;
    int i;

    if (!va || k->in_call >= 4)
        return 0;
    ct = &k->call_threads[k->in_call];
    c = &ct->cpu;
    memset(ct, 0, sizeof *ct);
    x86_init(c, k->g);
    c->kernel_base = XK_WINDOW;
    c->kernel_size = XK_WINDOW_SIZE;
    c->rdtsc = rdtsc_cb;
    c->user = k;
    ct->state = TH_READY;
    ct->kthread = k->cur ? k->cur->kthread : 0;
    c->fs_base = k->cur ? k->cur->pcr : k->idle_pcr;
    esp = (k->callstack_top - (uint32_t)k->in_call * 0x3000u) - 4 * (uint32_t)nargs - 4;
    for (i = 0; i < nargs; i++)
        xk_wr32(k, esp + 4 + 4 * (uint32_t)i, args[i]);
    xk_wr32(k, esp, XK_TRAP_CALL_RETURN);
    c->r[X86_ESP] = esp;
    c->eip = va;
    k->in_call++;
    for (;;) {
        X86Stop st = x86_run(c, 50000000ull);
        if (st == X86_STOP_KERNEL && c->eip == XK_TRAP_CALL_RETURN)
            break;
        if (st == X86_STOP_KERNEL) {
            dispatch(k, ct);
            continue;
        }
        snprintf(k->failure, sizeof k->failure, "kernel call to %08X stopped: %s at %08X",
                 va, x86_stop_name(st), c->stop_eip);
        xk_log(k, "xk: %s", k->failure);
        break;
    }
    k->call_insns += c->icount;
    k->in_call--;
    return c->r[X86_EAX];
}

/* ── scheduler ────────────────────────────────────────────── */

static XkThread *pick(Xk *k, uint64_t now, uint64_t *next_event)
{
    XkThread *best = NULL;
    int prio;
    *next_event = UINT64_MAX;
    /* waits first, highest priority first, so contended objects go to the
     * thread the console would wake */
    for (prio = 31; prio >= 0; prio--)
        for (int i = 0; i < XK_MAX_THREADS; i++) {
            XkThread *t = &k->threads[i];
            if (t->priority != prio || t->state != TH_WAITING)
                continue;
            if (wait_try(k, t, now))
                t->state = t->suspend_count > 0 ? TH_SUSPENDED : TH_READY;
            else if (t->wait_deadline_ns && t->wait_deadline_ns < *next_event)
                *next_event = t->wait_deadline_ns;
        }
    for (int i = 0; i < XK_MAX_THREADS; i++) {
        XkThread *t = &k->threads[i];
        if (t->state != TH_READY)
            continue;
        if (!best || t->priority > best->priority
                || (t->priority == best->priority && t->runs < best->runs))
            best = t;
    }
    for (int i = 0; i < XK_MAX_TIMERS; i++)
        if (k->timers[i].ktimer && k->timers[i].due_ns < *next_event)
            *next_event = k->timers[i].due_ns;
    return best;
}

int64_t xk_system_time(Xk *k);

XkResult xk_run(Xk *k, uint64_t max_insns)
{
    uint64_t done = 0;

    while (done < max_insns) {
        uint64_t now = xk_now(k), next, before;
        XkThread *t;
        X86Stop st;
        int alive = 0;

        xk_wr32(k, k->tick_count_va, (uint32_t)(now / 1000000u));
        xk_mmio_tick(k, now);
        service_timers(k, now);
        if (k->dpc_count)
            xk_run_dpcs(k);
        if (k->exit_requested)
            return XK_EXITED;
        t = pick(k, now, &next);
        if (!t) {
            for (int i = 0; i < XK_MAX_THREADS; i++)
                if (k->threads[i].state == TH_WAITING || k->threads[i].state == TH_SUSPENDED
                        || k->threads[i].state == TH_READY)
                    alive = 1;
            if (!alive)
                return XK_EXITED;
            if (next == UINT64_MAX) {
                /* everyone waits on something only an interrupt could signal */
                if (k->host.idle_ns) k->host.idle_ns(k->host.user, 1000000u);
            } else if (next > now && k->host.idle_ns) {
                uint64_t ns = next - now;
                k->host.idle_ns(k->host.user, ns > 2000000u ? 2000000u : ns);
            }
            return XK_RUNNING;
        }
        k->cur = t;
        t->runs++;
        before = t->cpu.icount;
        st = x86_run(&t->cpu, XK_QUANTUM < max_insns - done ? XK_QUANTUM : max_insns - done);
        done += t->cpu.icount - before + 1;
        if (st == X86_STOP_KERNEL) {
            dispatch(k, t);
            if (k->failure[0] && t->state == TH_DONE)
                return XK_FAILED;
        } else if (st == X86_STOP_INT && t->cpu.stop_info == 0x2Du) {
            /* NT/Xbox DebugService (int 2Dh, followed by a 1-byte int3 pad):
             * eax==1 prints ANSI buffer (ecx, edx). Skip past int 2Dh + optional 0xCC. */
            if (t->cpu.r[X86_EAX] == 1 && t->cpu.r[X86_ECX]) {
                char msg[256];
                uint32_t p = t->cpu.r[X86_ECX], len = t->cpu.r[X86_EDX];
                if (len >= sizeof msg) len = sizeof msg - 1;
                for (uint32_t i = 0; i < len; i++) msg[i] = (char)xk_rd8(k, p + i);
                msg[len] = 0;
                while (len > 0 && (msg[len - 1] == '\n' || msg[len - 1] == '\r')) msg[--len] = 0;
                if (len) xk_log(k, "dbg: %s", msg);
            }
            uint32_t next = t->cpu.stop_eip + 2;
            if (xk_rd8(k, next) == 0xCCu)
                next++;
            t->cpu.eip = next;
        } else if (st == X86_STOP_INT3) {
            /* No kernel debugger attached: continue past DbgBreakPoint/int3. */
            t->cpu.eip = t->cpu.stop_eip + 1;
        } else if (st != X86_STOP_BUDGET) {
            snprintf(k->failure, sizeof k->failure, "thread %d: %s at %08X (fault address %08X, info %X)",
                     t->id, x86_stop_name(st), t->cpu.stop_eip, t->cpu.fault_addr, t->cpu.stop_info);
            return XK_FAILED;
        }
    }
    return XK_RUNNING;
}

/* ── set-up ───────────────────────────────────────────────── */

static int64_t s_boot_filetime;

int64_t xk_system_time(Xk *k)
{
    return s_boot_filetime + (int64_t)(xk_now(k) / 100u);
}

static void put_ansi_string(Xk *k, uint32_t str, uint32_t buf, const char *text)
{
    uint32_t n = (uint32_t)strlen(text);
    uint8_t *p = guest_ptr(k->g, buf, n + 1);
    if (p) memcpy(p, text, n + 1);
    xk_wr16(k, str, (uint16_t)n);
    xk_wr16(k, str + 2, (uint16_t)(n + 1));
    xk_wr32(k, str + 4, buf);
}

/* Data exports, laid out in one page; the thunk of each holds its address. */
static uint32_t data_export(Xk *k, unsigned ordinal)
{
    uint32_t d = k->kdata;
    switch (ordinal) {
    case 16: return k->obj_type[KOBJ_EVENT_NOTIFICATION];   /* ExEventObjectType */
    case 22: return k->obj_type[KOBJ_MUTANT];               /* ExMutantObjectType */
    case 30: return k->obj_type[KOBJ_SEMAPHORE];            /* ExSemaphoreObjectType */
    case 31: return k->obj_type[KOBJ_TIMER_NOTIFICATION];   /* ExTimerObjectType */
    case 40: return d + 0x000;     /* HalDiskCachePartitionCount */
    case 41: return d + 0x010;     /* HalDiskModelNumber */
    case 42: return d + 0x020;     /* HalDiskSerialNumber */
    case 64: return k->obj_type[KOBJ_QUEUE];                /* IoCompletionObjectType */
    case 70: return k->obj_type[10];                        /* IoDeviceObjectType */
    case 71: return k->obj_type[11];                        /* IoFileObjectType */
    case 156: return d + 0x030;    /* KeTickCount */
    case 157: return d + 0x034;    /* KeTimeIncrement */
    case 164: return d + 0x038;    /* LaunchDataPage */
    case 259: return k->obj_type[KOBJ_THREAD];              /* PsThreadObjectType */
    case 322: return d + 0x040;    /* XboxHardwareInfo */
    case 323: return d + 0x050;    /* XboxHDKey */
    case 324: return d + 0x060;    /* XboxKrnlVersion */
    case 325: return d + 0x070;    /* XboxSignatureKey */
    case 326: return d + 0x080;    /* XeImageFileName */
    case 353: return d + 0x090;    /* XboxLANKey */
    case 354: return d + 0x100;    /* XboxAlternateSignatureKeys */
    case 355: return d + 0x200;    /* XePublicKeyData */
    case 356: return d + 0x320;    /* HalBootSMCVideoMode */
    case 357: return d + 0x400;    /* IdexChannelObject */
    default: return 0;
    }
}

static void kernel_data_init(Xk *k)
{
    uint32_t d = k->kdata;
    xk_zero(k, d, XK_PAGE);
    xk_wr32(k, d + 0x000, 3);                              /* X, Y, Z caches */
    put_ansi_string(k, d + 0x010, d + 0x600, "XBOX360 VIRTUAL HDD");
    put_ansi_string(k, d + 0x020, d + 0x640, "XB0000000000");
    xk_wr32(k, d + 0x034, 10000);                          /* 1 ms in 100 ns */
    xk_wr32(k, d + 0x040, 0);                              /* retail */
    xk_wr8(k, d + 0x044, 0xA1);                            /* NV2A A1 */
    xk_wr8(k, d + 0x045, 0xB1);                            /* MCPX B1 */
    xk_wr16(k, d + 0x060, 1);
    xk_wr16(k, d + 0x064, 5849);
    put_ansi_string(k, d + 0x080, d + 0x700,
                    k->host.image_device_path ? k->host.image_device_path
                                              : "\\Device\\CdRom0\\default.xbe");
    /* IdexChannelObject: its device queue's list is walked by file close */
    xk_list_init(k, d + 0x400 + 0x28);
    k->tick_count_va = d + 0x030;
}

Xk *xk_create(Guest *g, Xbe *x, const XkHost *host)
{
    Xk *k = calloc(1, sizeof *k);
    XkThread *t;
    uint32_t i;

    if (!k)
        return NULL;
    k->g = g;
    k->x = x;
    k->host = *host;
    k->start_ns = host->now_ns(host->user);
    /* FILETIME of now: 100 ns since 1601 */
    s_boot_filetime = ((int64_t)time(NULL) + 11644473600ll) * 10000000ll;

    xk_register_calls(k);
    xk_register_mem(k);
    xk_register_files(k);
    xk_mem_init(k);

    k->kdata = xk_sys_alloc(k, XK_PAGE);
    {
        /* Fake xboxkrnl.exe PE header at 0x80010000 (separate from the XBE
         * header at 0x00010000): e_lfanew = 0x80, NumberOfSections = 0. */
        uint32_t pe = xk_sys_alloc(k, XK_PAGE);
        xk_wr16(k, pe + 0x00, 0x5A4Du);
        xk_wr32(k, pe + 0x3C, 0x80u);
        xk_wr32(k, pe + 0x80, 0x00004550u);
        g->krnl_pe = guest_ptr(g, pe, XK_PAGE);
    }
    for (i = 0; i < 16; i++) {
        k->obj_type[i] = xk_sys_alloc(k, 0x40);
        xk_wr32(k, k->obj_type[i], 0x10000u + i);          /* tells them apart */
    }
    k->kprocess = xk_sys_alloc(k, 0x40);
    xk_wr8(k, k->kprocess, KOBJ_PROCESS);
    xk_list_init(k, k->kprocess + 0x00);                   /* ReadyListHead */
    xk_list_init(k, k->kprocess + 0x08);                   /* ThreadListHead */
    xk_wr32(k, k->kprocess + 0x14, 60);                    /* ThreadQuantum */
    xk_wr8(k, k->kprocess + 0x18, 8);                      /* BasePriority */
    kernel_data_init(k);
    k->idle_pcr = xk_sys_alloc(k, PCR_SIZE);
    k->callstack_top = xk_sys_alloc(k, 0x10000) + 0x10000 - 16;
    k->mmio = xk_mmio_create(k);
    if (!k->mmio) {
        free(k);
        return NULL;
    }

    for (i = 0; i < x->num_imports; i++) {
        unsigned o = x->imports[i];
        uint32_t va = (o < XK_MAX_ORDINAL && (xk_ordinals[o].flags & XK_DATA))
                    ? data_export(k, o) : 0;
        xk_wr32(k, x->thunk_va + 4 * i, va ? va : XK_WINDOW + 4 * i);
    }

    t = xk_new_thread(k, x->entry, 0, 0, x->stack_commit, 0, 0, 0);
    if (!t) {
        free(k);
        return NULL;
    }
    return k;
}

void xk_destroy(Xk *k)
{
    if (!k) return;
    xk_mmio_destroy(k->mmio);
    k->mmio = NULL;
    for (int i = 0; i < XK_MAX_HANDLES; i++)
        if (k->handles[i].kind == HK_FILE)
            xk_files_close(k, &k->handles[i]);
    free(k);
}

uint64_t xk_call_count(const Xk *k) { return k->calls; }

uint64_t xk_insn_count(const Xk *k)
{
    uint64_t total = k->call_insns;
    for (int i = 0; i < XK_MAX_THREADS; i++)
        total += k->threads[i].cpu.icount;
    return total;
}

void xk_gpu_stats(const Xk *k, XkGpuStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (k && k->mmio)
        xk_mmio_stats(k->mmio, out);
}

void xk_set_gpu(Xk *k, const Nv2aCallbacks *cb, void *user)
{
    if (k && k->mmio)
        xk_mmio_set_gpu(k, cb, user);
}

const char *xk_failure(const Xk *k) { return k->failure; }
void xk_set_trace(Xk *k, void (*fn)(void *, uint64_t, unsigned, const char *, uint32_t, uint32_t),
                  void *user)
{
    k->trace = fn;
    k->trace_user = user;
}
