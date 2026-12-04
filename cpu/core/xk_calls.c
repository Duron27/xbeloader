/* Kernel exports other than memory and files: threads, IRQL, DPCs and
 * timers, dispatcher objects and waits, critical sections, strings, time,
 * settings, objects and handles, interlocked operations, HAL and debug. */
#include <string.h>
#include <ctype.h>
#include <stdlib.h>
#include "xk_int.h"

#define ARG(i) xk_arg(t, (i))
#define FASTCALL_ECX (t->cpu.r[X86_ECX])
#define FASTCALL_EDX (t->cpu.r[X86_EDX])

static uint64_t rd64(Xk *k, uint32_t va)
{
    return (uint64_t)xk_rd32(k, va) | (uint64_t)xk_rd32(k, va + 4) << 32;
}

static void wr64(Xk *k, uint32_t va, uint64_t v)
{
    xk_wr32(k, va, (uint32_t)v);
    xk_wr32(k, va + 4, (uint32_t)(v >> 32));
}

static void ret64(XkThread *t, uint64_t v)
{
    t->cpu.r[X86_EAX] = (uint32_t)v;
    t->cpu.r[X86_EDX] = (uint32_t)(v >> 32);
}

/* A handle (or pseudo handle) to the guest object it names, 0 if none. */
static uint32_t object_of(Xk *k, XkThread *t, uint32_t h)
{
    XkHandle *hd;
    if (h == 0xFFFFFFFEu)
        return t->kthread;
    hd = xk_handle(k, h);
    if (!hd) return 0;
    if (hd->kind == HK_OBJECT) return hd->object;
    return 0;
}

static uint32_t new_object_handle(Xk *k, uint32_t obj)
{
    int i = xk_handle_new(k, HK_OBJECT);
    if (!i) return 0;
    k->handles[i].object = obj;
    return xk_handle_value(i);
}

static void dispatcher_init(Xk *k, uint32_t o, uint8_t type, uint8_t size, int32_t state)
{
    xk_wr8(k, o + 0, type);
    xk_wr8(k, o + 1, 0);
    xk_wr8(k, o + 2, size);
    xk_wr8(k, o + 3, 0);
    xk_wr32(k, o + 4, (uint32_t)state);
    xk_list_init(k, o + 8);
}

/* ── threads ──────────────────────────────────────────────── */

/* PsCreateSystemThreadEx(PHANDLE ThreadHandle, ULONG ThreadExtensionSize,
 *   ULONG KernelStackSize, ULONG TlsDataSize, PULONG ThreadId,
 *   PVOID StartContext1, PVOID StartContext2, BOOLEAN CreateSuspended,
 *   BOOLEAN DebuggerThread, PKSYSTEM_ROUTINE StartRoutine) */
static void PsCreateSystemThreadEx(Xk *k, XkThread *t)
{
    XkThread *n = xk_new_thread(k, ARG(9), ARG(5), ARG(6), ARG(2), ARG(3),
                                ARG(7) & 0xFF, 0);
    uint32_t h;
    if (!n) { xk_ret(t, ST_NO_MEMORY); return; }
    n->priority = t->priority;
    h = new_object_handle(k, n->kthread);
    if (ARG(0)) xk_wr32(k, ARG(0), h);
    if (ARG(4)) xk_wr32(k, ARG(4), (uint32_t)n->id);
    xk_ret(t, ST_SUCCESS);
}

/* PsCreateSystemThread(PHANDLE, PULONG ThreadId, StartRoutine, StartContext, DebuggerThread) */
static void PsCreateSystemThread(Xk *k, XkThread *t)
{
    XkThread *n = xk_new_thread(k, ARG(2), ARG(3), 0, 0, 0, 0, 0);
    if (!n) { xk_ret(t, ST_NO_MEMORY); return; }
    if (ARG(0)) xk_wr32(k, ARG(0), new_object_handle(k, n->kthread));
    if (ARG(1)) xk_wr32(k, ARG(1), (uint32_t)n->id);
    xk_ret(t, ST_SUCCESS);
}

static void PsTerminateSystemThread(Xk *k, XkThread *t)
{
    xk_thread_exit(k, t, ARG(0));
}

static void KeGetCurrentThread(Xk *k, XkThread *t) { (void)k; xk_ret(t, t->kthread); }

static int prio_clamp(int p) { return p < 0 ? 0 : p > 31 ? 31 : p; }

/* KeSetBasePriorityThread(PKTHREAD, LONG Increment) -> old increment */
static void KeSetBasePriorityThread(Xk *k, XkThread *t)
{
    XkThread *o = xk_thread_by_kthread(k, ARG(0));
    if (!o) return;
    xk_ret(t, (uint32_t)(o->priority - 8));
    o->priority = prio_clamp(8 + (int32_t)ARG(1));
    xk_wr8(k, o->kthread + 0x32, (uint8_t)o->priority);
}

static void KeQueryBasePriorityThread(Xk *k, XkThread *t)
{
    XkThread *o = xk_thread_by_kthread(k, ARG(0));
    xk_ret(t, o ? (uint32_t)(o->priority - 8) : 0);
}

/* KeSetPriorityThread(PKTHREAD, KPRIORITY) -> old priority */
static void KeSetPriorityThread(Xk *k, XkThread *t)
{
    XkThread *o = xk_thread_by_kthread(k, ARG(0));
    if (!o) return;
    xk_ret(t, (uint32_t)o->priority);
    o->priority = prio_clamp((int32_t)ARG(1));
}

static void ReturnZero(Xk *k, XkThread *t) { (void)k; xk_ret(t, 0); }

static int resume(XkThread *o)
{
    int old = o->suspend_count;
    if (o->suspend_count > 0 && --o->suspend_count == 0 && o->state == TH_SUSPENDED)
        o->state = TH_READY;
    return old;
}

static void KeResumeThread(Xk *k, XkThread *t)
{
    XkThread *o = xk_thread_by_kthread(k, ARG(0));
    xk_ret(t, o ? (uint32_t)resume(o) : 0);
}

static void KeSuspendThread(Xk *k, XkThread *t)
{
    XkThread *o = xk_thread_by_kthread(k, ARG(0));
    if (!o) return;
    xk_ret(t, (uint32_t)o->suspend_count++);
    if (o->state == TH_READY) o->state = TH_SUSPENDED;
}

/* NtResumeThread(HANDLE, PULONG PreviousSuspendCount) */
static void NtResumeThread(Xk *k, XkThread *t)
{
    XkThread *o = xk_thread_by_kthread(k, object_of(k, t, ARG(0)));
    int old;
    if (!o) { xk_ret(t, ST_INVALID_HANDLE); return; }
    old = resume(o);
    if (ARG(1)) xk_wr32(k, ARG(1), (uint32_t)old);
    xk_ret(t, ST_SUCCESS);
}

static void NtSuspendThread(Xk *k, XkThread *t)
{
    XkThread *o = xk_thread_by_kthread(k, object_of(k, t, ARG(0)));
    if (!o) { xk_ret(t, ST_INVALID_HANDLE); return; }
    if (ARG(1)) xk_wr32(k, ARG(1), (uint32_t)o->suspend_count);
    o->suspend_count++;
    if (o->state == TH_READY) o->state = TH_SUSPENDED;
    xk_ret(t, ST_SUCCESS);
}

/* ── IRQL ─────────────────────────────────────────────────── */

static void set_irql(Xk *k, XkThread *t, int irql)
{
    k->irql = irql;
    xk_wr8(k, t->pcr + 0x24, (uint8_t)irql);
}

static void KfRaiseIrql(Xk *k, XkThread *t)
{
    xk_ret(t, (uint32_t)k->irql);
    set_irql(k, t, FASTCALL_ECX & 0xFF);
}

static void KfLowerIrql(Xk *k, XkThread *t) { set_irql(k, t, FASTCALL_ECX & 0xFF); }

static void KeRaiseIrqlToDpcLevel(Xk *k, XkThread *t)
{
    xk_ret(t, (uint32_t)k->irql);
    set_irql(k, t, 2);
}

static void KeRaiseIrqlToSynchLevel(Xk *k, XkThread *t)
{
    xk_ret(t, (uint32_t)k->irql);
    set_irql(k, t, 0x1C);
}

static void KeGetCurrentIrql(Xk *k, XkThread *t) { xk_ret(t, (uint32_t)k->irql); }

/* ── DPCs, timers, interrupts ─────────────────────────────── */

/* KeInitializeDpc(PKDPC, PKDEFERRED_ROUTINE, PVOID DeferredContext) */
static void KeInitializeDpc(Xk *k, XkThread *t)
{
    uint32_t d = ARG(0);
    xk_zero(k, d, 0x1C);
    xk_wr16(k, d, 19);                        /* DpcObject */
    xk_wr32(k, d + 0x0C, ARG(1));
    xk_wr32(k, d + 0x10, ARG(2));
}

/* KeInsertQueueDpc(PKDPC, SystemArgument1, SystemArgument2) */
static void KeInsertQueueDpc(Xk *k, XkThread *t)
{
    int was = xk_rd8(k, ARG(0) + 2);
    xk_queue_dpc(k, ARG(0), ARG(1), ARG(2));
    xk_ret(t, !was);
}

static void KeRemoveQueueDpc(Xk *k, XkThread *t)
{
    int was = xk_rd8(k, ARG(0) + 2);
    for (int i = 0; i < k->dpc_count; i++)
        if (k->dpc_queue[i] == ARG(0)) {
            memmove(k->dpc_queue + i, k->dpc_queue + i + 1,
                    sizeof(uint32_t) * (size_t)(k->dpc_count - i - 1));
            k->dpc_count--;
            break;
        }
    xk_wr8(k, ARG(0) + 2, 0);
    xk_ret(t, (uint32_t)was);
}

/* KeInitializeTimerEx(PKTIMER, TIMER_TYPE) */
static void KeInitializeTimerEx(Xk *k, XkThread *t)
{
    uint32_t tm = ARG(0);
    xk_zero(k, tm, 0x28);
    dispatcher_init(k, tm, (uint8_t)(KOBJ_TIMER_NOTIFICATION + (ARG(1) & 1)), 10, 0);
}

/* KeSetTimer(PKTIMER, LARGE_INTEGER DueTime, PKDPC) */
static void KeSetTimer(Xk *k, XkThread *t)
{
    int was = xk_rd8(k, ARG(0) + 3);
    xk_set_timer(k, ARG(0), (int64_t)((uint64_t)ARG(1) | (uint64_t)ARG(2) << 32), 0, ARG(3));
    xk_ret(t, (uint32_t)was);
}

/* KeSetTimerEx(PKTIMER, LARGE_INTEGER DueTime, LONG Period, PKDPC) */
static void KeSetTimerEx(Xk *k, XkThread *t)
{
    int was = xk_rd8(k, ARG(0) + 3);
    xk_set_timer(k, ARG(0), (int64_t)((uint64_t)ARG(1) | (uint64_t)ARG(2) << 32), ARG(3), ARG(4));
    xk_ret(t, (uint32_t)was);
}

static void KeCancelTimer(Xk *k, XkThread *t) { xk_ret(t, (uint32_t)xk_cancel_timer(k, ARG(0))); }

/* KeInitializeInterrupt(PKINTERRUPT, ServiceRoutine, ServiceContext, Vector, Irql, Mode, ShareVector) */
static void KeInitializeInterrupt(Xk *k, XkThread *t)
{
    uint32_t i = ARG(0);
    xk_zero(k, i, 0x70);
    xk_wr32(k, i + 0x00, ARG(1));
    xk_wr32(k, i + 0x04, ARG(2));
    xk_wr32(k, i + 0x08, ARG(3));
    xk_wr8(k, i + 0x0C, (uint8_t)ARG(4));
    xk_wr8(k, i + 0x0E, (uint8_t)ARG(5));
}

static void KeConnectInterrupt(Xk *k, XkThread *t)
{
    xk_ret(t, (uint32_t)xk_irq_connect(k, ARG(0)));
}

static void KeDisconnectInterrupt(Xk *k, XkThread *t)
{
    xk_ret(t, (uint32_t)xk_irq_disconnect(k, ARG(0)));
}

/* KeSynchronizeExecution(PKINTERRUPT, PKSYNCHRONIZE_ROUTINE, PVOID Context) */
static void KeSynchronizeExecution(Xk *k, XkThread *t)
{
    uint32_t fn = ARG(1), ctx = ARG(2);
    xk_ret(t, fn ? (xk_call_guest(k, fn, 1, &ctx) & 0xFFu) : 0);
}

/* ── dispatcher objects ───────────────────────────────────── */

/* KeInitializeEvent(PRKEVENT, EVENT_TYPE, BOOLEAN State) */
static void KeInitializeEvent(Xk *k, XkThread *t)
{
    dispatcher_init(k, ARG(0), (uint8_t)(ARG(1) & 1), 4, (int32_t)(ARG(2) & 0xFF));
}

/* KeSetEvent(PRKEVENT, KPRIORITY Increment, BOOLEAN Wait) -> previous state */
static void KeSetEvent(Xk *k, XkThread *t)
{
    xk_ret(t, xk_rd32(k, ARG(0) + 4));
    xk_wr32(k, ARG(0) + 4, 1);
}

static void KeResetEvent(Xk *k, XkThread *t)
{
    xk_ret(t, xk_rd32(k, ARG(0) + 4));
    xk_wr32(k, ARG(0) + 4, 0);
}

static void KePulseEvent(Xk *k, XkThread *t)
{
    xk_ret(t, xk_rd32(k, ARG(0) + 4));
    xk_wr32(k, ARG(0) + 4, 1);
    xk_satisfy_waits(k);
    xk_wr32(k, ARG(0) + 4, 0);
}

/* KeInitializeSemaphore(PRKSEMAPHORE, LONG Count, LONG Limit) */
static void KeInitializeSemaphore(Xk *k, XkThread *t)
{
    dispatcher_init(k, ARG(0), KOBJ_SEMAPHORE, 5, (int32_t)ARG(1));
    xk_wr32(k, ARG(0) + 0x10, ARG(2));
}

/* KeReleaseSemaphore(PRKSEMAPHORE, KPRIORITY, LONG Adjustment, BOOLEAN Wait) */
static void KeReleaseSemaphore(Xk *k, XkThread *t)
{
    uint32_t s = ARG(0), old = xk_rd32(k, s + 4);
    xk_wr32(k, s + 4, old + ARG(2));
    xk_ret(t, old);
}

/* KeInitializeMutant(PRKMUTANT, BOOLEAN InitialOwner) */
static void KeInitializeMutant(Xk *k, XkThread *t)
{
    uint32_t m = ARG(0);
    dispatcher_init(k, m, KOBJ_MUTANT, 8, (ARG(1) & 0xFF) ? 0 : 1);
    xk_wr32(k, m + 0x10, 0);
    xk_wr32(k, m + 0x14, 0);
    xk_wr32(k, m + 0x18, (ARG(1) & 0xFF) ? t->kthread : 0);
    xk_wr8(k, m + 0x1C, 0);
}

static uint32_t mutant_release(Xk *k, XkThread *t, uint32_t m)
{
    int32_t state = (int32_t)xk_rd32(k, m + 4);
    (void)t;
    xk_wr32(k, m + 4, (uint32_t)(state + 1));
    if (state + 1 > 0) {
        uint32_t e = m + 0x10, flink = xk_rd32(k, e), blink = xk_rd32(k, e + 4);
        if (flink && blink) {
            xk_wr32(k, blink, flink);
            xk_wr32(k, flink + 4, blink);
            xk_wr32(k, e, 0);
            xk_wr32(k, e + 4, 0);
        }
        xk_wr32(k, m + 0x18, 0);
    }
    return (uint32_t)state;
}

/* KeReleaseMutant(PRKMUTANT, KPRIORITY, BOOLEAN Abandoned, BOOLEAN Wait) */
static void KeReleaseMutant(Xk *k, XkThread *t) { xk_ret(t, mutant_release(k, t, ARG(0))); }

/* ── waits ────────────────────────────────────────────────── */

/* KeWaitForSingleObject(PVOID Object, WaitReason, WaitMode, Alertable, PLARGE_INTEGER Timeout) */
static void KeWaitForSingleObject(Xk *k, XkThread *t)
{
    uint32_t o = ARG(0);
    xk_wait(k, t, &o, 1, 0, ARG(3) & 0xFF, ARG(4));
}

/* KeWaitForMultipleObjects(Count, Object[], WaitType, WaitReason, WaitMode,
 *                          Alertable, Timeout, WaitBlockArray) */
static void KeWaitForMultipleObjects(Xk *k, XkThread *t)
{
    uint32_t objs[XK_MAX_WAIT], n = ARG(0);
    if (n > XK_MAX_WAIT) n = XK_MAX_WAIT;
    for (uint32_t i = 0; i < n; i++)
        objs[i] = xk_rd32(k, ARG(1) + 4 * i);
    xk_wait(k, t, objs, (int)n, ARG(2) == 0, ARG(5) & 0xFF, ARG(6));
}

/* KeDelayExecutionThread(WaitMode, Alertable, PLARGE_INTEGER Interval) */
static void KeDelayExecutionThread(Xk *k, XkThread *t)
{
    t->runs++;                                /* a zero delay yields */
    t->wait_delay = 1;
    xk_wait(k, t, NULL, 0, 0, ARG(1) & 0xFF, ARG(2));
    if (t->state != TH_WAITING) t->wait_delay = 0;
}

/* A file handle waited on is signaled (I/O here is synchronous). */
static int wait_handles(Xk *k, XkThread *t, uint32_t *objs, const uint32_t *hs, int n)
{
    static uint32_t s_signaled;
    for (int i = 0; i < n; i++) {
        XkHandle *h = xk_handle(k, hs[i]);
        objs[i] = object_of(k, t, hs[i]);
        if (!objs[i] && h && h->kind == HK_FILE) {
            if (!s_signaled) {
                s_signaled = xk_sys_alloc(k, 0x10);
                dispatcher_init(k, s_signaled, KOBJ_EVENT_NOTIFICATION, 4, 1);
            }
            objs[i] = s_signaled;
        }
        if (!objs[i])
            return 0;
    }
    return 1;
}

/* NtWaitForSingleObject(HANDLE, BOOLEAN Alertable, PLARGE_INTEGER Timeout) */
static void NtWaitForSingleObject(Xk *k, XkThread *t)
{
    uint32_t h = ARG(0), o;
    if (!wait_handles(k, t, &o, &h, 1)) { xk_ret(t, ST_INVALID_HANDLE); return; }
    xk_wait(k, t, &o, 1, 0, ARG(1) & 0xFF, ARG(2));
}

/* NtWaitForSingleObjectEx(HANDLE, WaitMode, Alertable, Timeout) */
static void NtWaitForSingleObjectEx(Xk *k, XkThread *t)
{
    uint32_t h = ARG(0), o;
    if (!wait_handles(k, t, &o, &h, 1)) { xk_ret(t, ST_INVALID_HANDLE); return; }
    xk_wait(k, t, &o, 1, 0, ARG(2) & 0xFF, ARG(3));
}

/* NtWaitForMultipleObjectsEx(Count, Handles[], WaitType, WaitMode, Alertable, Timeout) */
static void NtWaitForMultipleObjectsEx(Xk *k, XkThread *t)
{
    uint32_t hs[XK_MAX_WAIT], objs[XK_MAX_WAIT], n = ARG(0);
    if (n > XK_MAX_WAIT) n = XK_MAX_WAIT;
    for (uint32_t i = 0; i < n; i++)
        hs[i] = xk_rd32(k, ARG(1) + 4 * i);
    if (!wait_handles(k, t, objs, hs, (int)n)) { xk_ret(t, ST_INVALID_HANDLE); return; }
    xk_wait(k, t, objs, (int)n, ARG(2) == 0, ARG(4) & 0xFF, ARG(5));
}

static void NtYieldExecution(Xk *k, XkThread *t) { (void)k; t->runs++; xk_ret(t, ST_SUCCESS); }

/* ── Nt objects ───────────────────────────────────────────── */

/* NtCreateEvent(PHANDLE, POBJECT_ATTRIBUTES, EVENT_TYPE, BOOLEAN InitialState) */
static void NtCreateEvent(Xk *k, XkThread *t)
{
    uint32_t o = xk_pool_alloc(k, 0x10);
    dispatcher_init(k, o, (uint8_t)(ARG(2) & 1), 4, (int32_t)(ARG(3) & 0xFF));
    xk_wr32(k, ARG(0), new_object_handle(k, o));
    xk_ret(t, ST_SUCCESS);
}

static void event_op(Xk *k, XkThread *t, int op)
{
    uint32_t o = object_of(k, t, ARG(0)), old;
    if (!o) { xk_ret(t, ST_INVALID_HANDLE); return; }
    old = xk_rd32(k, o + 4);
    if (op == 2) {
        xk_wr32(k, o + 4, 1);
        xk_satisfy_waits(k);
        xk_wr32(k, o + 4, 0);
    } else {
        xk_wr32(k, o + 4, (uint32_t)op);
    }
    if (op != 0 && ARG(1)) xk_wr32(k, ARG(1), old);
    xk_ret(t, ST_SUCCESS);
}

static void NtSetEvent(Xk *k, XkThread *t) { event_op(k, t, 1); }
static void NtClearEvent(Xk *k, XkThread *t) { event_op(k, t, 0); }
static void NtPulseEvent(Xk *k, XkThread *t) { event_op(k, t, 2); }

/* NtCreateSemaphore(PHANDLE, POBJECT_ATTRIBUTES, LONG Initial, LONG Maximum) */
static void NtCreateSemaphore(Xk *k, XkThread *t)
{
    uint32_t o = xk_pool_alloc(k, 0x14);
    dispatcher_init(k, o, KOBJ_SEMAPHORE, 5, (int32_t)ARG(2));
    xk_wr32(k, o + 0x10, ARG(3));
    xk_wr32(k, ARG(0), new_object_handle(k, o));
    xk_ret(t, ST_SUCCESS);
}

/* NtReleaseSemaphore(HANDLE, LONG ReleaseCount, PLONG PreviousCount) */
static void NtReleaseSemaphore(Xk *k, XkThread *t)
{
    uint32_t o = object_of(k, t, ARG(0)), old;
    if (!o) { xk_ret(t, ST_INVALID_HANDLE); return; }
    old = xk_rd32(k, o + 4);
    if ((int32_t)(old + ARG(1)) > (int32_t)xk_rd32(k, o + 0x10)) {
        xk_ret(t, ST_SEMAPHORE_LIMIT_EXCEEDED);
        return;
    }
    xk_wr32(k, o + 4, old + ARG(1));
    if (ARG(2)) xk_wr32(k, ARG(2), old);
    xk_ret(t, ST_SUCCESS);
}

/* NtCreateMutant(PHANDLE, POBJECT_ATTRIBUTES, BOOLEAN InitialOwner) */
static void NtCreateMutant(Xk *k, XkThread *t)
{
    uint32_t o = xk_pool_alloc(k, 0x20);
    dispatcher_init(k, o, KOBJ_MUTANT, 8, (ARG(2) & 0xFF) ? 0 : 1);
    xk_wr32(k, o + 0x18, (ARG(2) & 0xFF) ? t->kthread : 0);
    xk_wr32(k, ARG(0), new_object_handle(k, o));
    xk_ret(t, ST_SUCCESS);
}

/* NtReleaseMutant(HANDLE, PLONG PreviousCount) */
static void NtReleaseMutant(Xk *k, XkThread *t)
{
    uint32_t o = object_of(k, t, ARG(0)), old;
    if (!o) { xk_ret(t, ST_INVALID_HANDLE); return; }
    if (xk_rd32(k, o + 0x18) != t->kthread) { xk_ret(t, ST_MUTANT_NOT_OWNED); return; }
    old = mutant_release(k, t, o);
    if (ARG(1)) xk_wr32(k, ARG(1), old);
    xk_ret(t, ST_SUCCESS);
}

/* NtCreateTimer(PHANDLE, POBJECT_ATTRIBUTES, TIMER_TYPE) */
static void NtCreateTimer(Xk *k, XkThread *t)
{
    uint32_t o = xk_pool_alloc(k, 0x28);
    dispatcher_init(k, o, (uint8_t)(KOBJ_TIMER_NOTIFICATION + (ARG(2) & 1)), 10, 0);
    xk_wr32(k, ARG(0), new_object_handle(k, o));
    xk_ret(t, ST_SUCCESS);
}

/* NtSetTimerEx(HANDLE, PLARGE_INTEGER DueTime, ApcRoutine, ApcMode, ApcContext,
 *              BOOLEAN Resume, LONG Period, PBOOLEAN PreviousState) */
static void NtSetTimerEx(Xk *k, XkThread *t)
{
    uint32_t o = object_of(k, t, ARG(0));
    if (!o) { xk_ret(t, ST_INVALID_HANDLE); return; }
    if (ARG(7)) xk_wr8(k, ARG(7), (uint8_t)xk_rd32(k, o + 4));
    if (ARG(2)) xk_log(k, "xk: NtSetTimerEx with an APC routine (not delivered)");
    xk_set_timer(k, o, (int64_t)rd64(k, ARG(1)), ARG(6), 0);
    xk_ret(t, ST_SUCCESS);
}

/* NtCancelTimer(HANDLE, PBOOLEAN CurrentState) */
static void NtCancelTimer(Xk *k, XkThread *t)
{
    uint32_t o = object_of(k, t, ARG(0));
    if (!o) { xk_ret(t, ST_INVALID_HANDLE); return; }
    if (ARG(1)) xk_wr8(k, ARG(1), (uint8_t)xk_rd32(k, o + 4));
    xk_cancel_timer(k, o);
    xk_ret(t, ST_SUCCESS);
}

static void NtClose(Xk *k, XkThread *t)
{
    XkHandle *h = xk_handle(k, ARG(0));
    if (!h) { xk_ret(t, ST_INVALID_HANDLE); return; }
    if (h->kind == HK_FILE) xk_files_close(k, h);
    memset(h, 0, sizeof *h);
    xk_ret(t, ST_SUCCESS);
}

/* NtDuplicateObject(HANDLE Source, PHANDLE Target, DWORD Options) */
static void NtDuplicateObject(Xk *k, XkThread *t)
{
    uint32_t o = object_of(k, t, ARG(0));
    if (!o) { xk_ret(t, ST_INVALID_HANDLE); return; }
    xk_wr32(k, ARG(1), new_object_handle(k, o));
    if (ARG(2) & 1) {                         /* DUPLICATE_CLOSE_SOURCE */
        XkHandle *h = xk_handle(k, ARG(0));
        if (h) memset(h, 0, sizeof *h);
    }
    xk_ret(t, ST_SUCCESS);
}

/* ObReferenceObjectByHandle(HANDLE, POBJECT_TYPE, PVOID *Object) */
static void ObReferenceObjectByHandle(Xk *k, XkThread *t)
{
    uint32_t o = object_of(k, t, ARG(0));
    if (!o) { xk_ret(t, ST_INVALID_HANDLE); return; }
    xk_wr32(k, ARG(2), o);
    xk_ret(t, ST_SUCCESS);
}

static void ObfReference(Xk *k, XkThread *t) { (void)k; (void)t; }

/* ── critical sections ────────────────────────────────────── */
/* RTL_CRITICAL_SECTION: a synchronization event (0x10), LockCount 0x10,
 * RecursionCount 0x14, OwningThread 0x18. */

static void RtlInitializeCriticalSection(Xk *k, XkThread *t)
{
    uint32_t cs = ARG(0);
    dispatcher_init(k, cs, KOBJ_EVENT_SYNCHRONIZATION, 4, 0);
    xk_wr32(k, cs + 0x10, 0xFFFFFFFFu);
    xk_wr32(k, cs + 0x14, 0);
    xk_wr32(k, cs + 0x18, 0);
}

static void RtlEnterCriticalSection(Xk *k, XkThread *t)
{
    uint32_t cs = ARG(0), lock = xk_rd32(k, cs + 0x10) + 1;
    xk_wr32(k, cs + 0x10, lock);
    if (lock == 0) {
        xk_wr32(k, cs + 0x18, t->kthread);
        xk_wr32(k, cs + 0x14, 1);
    } else if (xk_rd32(k, cs + 0x18) == t->kthread) {
        xk_wr32(k, cs + 0x14, xk_rd32(k, cs + 0x14) + 1);
    } else {
        t->wait_cs = cs;
        xk_wait(k, t, &cs, 1, 0, 0, 0);
    }
}

static void RtlLeaveCriticalSection(Xk *k, XkThread *t)
{
    uint32_t cs = ARG(0), rec = xk_rd32(k, cs + 0x14) - 1, lock;
    xk_wr32(k, cs + 0x14, rec);
    lock = xk_rd32(k, cs + 0x10) - 1;
    xk_wr32(k, cs + 0x10, lock);
    if (rec == 0) {
        xk_wr32(k, cs + 0x18, 0);
        if ((int32_t)lock >= 0)
            xk_wr32(k, cs + 4, 1);            /* hand it to a waiter */
    }
}

static void RtlTryEnterCriticalSection(Xk *k, XkThread *t)
{
    uint32_t cs = ARG(0);
    if (xk_rd32(k, cs + 0x10) == 0xFFFFFFFFu) {
        xk_wr32(k, cs + 0x10, 0);
        xk_wr32(k, cs + 0x18, t->kthread);
        xk_wr32(k, cs + 0x14, 1);
        xk_ret(t, 1);
    } else if (xk_rd32(k, cs + 0x18) == t->kthread) {
        xk_wr32(k, cs + 0x10, xk_rd32(k, cs + 0x10) + 1);
        xk_wr32(k, cs + 0x14, xk_rd32(k, cs + 0x14) + 1);
        xk_ret(t, 1);
    } else {
        xk_ret(t, 0);
    }
}

/* ── strings ──────────────────────────────────────────────── */

static uint32_t gstrlen(Xk *k, uint32_t s, int wide)
{
    uint32_t n = 0;
    if (!s) return 0;
    if (wide) while (xk_rd16(k, s + 2 * n)) n++;
    else while (xk_rd8(k, s + n)) n++;
    return n;
}

/* RtlInitAnsiString(PANSI_STRING Dest, PCSZ Source) */
static void RtlInitAnsiString(Xk *k, XkThread *t)
{
    uint32_t d = ARG(0), s = ARG(1), n = gstrlen(k, s, 0);
    xk_wr16(k, d, (uint16_t)n);
    xk_wr16(k, d + 2, (uint16_t)(s ? n + 1 : 0));
    xk_wr32(k, d + 4, s);
}

static void RtlInitUnicodeString(Xk *k, XkThread *t)
{
    uint32_t d = ARG(0), s = ARG(1), n = gstrlen(k, s, 1);
    xk_wr16(k, d, (uint16_t)(2 * n));
    xk_wr16(k, d + 2, (uint16_t)(s ? 2 * n + 2 : 0));
    xk_wr32(k, d + 4, s);
}

static int str_compare(Xk *k, uint32_t a, uint32_t b, int ci, int wide)
{
    uint32_t la = xk_rd16(k, a), lb = xk_rd16(k, b), pa = xk_rd32(k, a + 4), pb = xk_rd32(k, b + 4);
    uint32_t n = wide ? (la < lb ? la : lb) / 2 : (la < lb ? la : lb);
    for (uint32_t i = 0; i < n; i++) {
        int ca = wide ? xk_rd16(k, pa + 2 * i) : xk_rd8(k, pa + i);
        int cb = wide ? xk_rd16(k, pb + 2 * i) : xk_rd8(k, pb + i);
        if (ci && ca < 128 && cb < 128) { ca = toupper(ca); cb = toupper(cb); }
        if (ca != cb) return ca - cb;
    }
    return (int)la - (int)lb;
}

/* RtlEqualString(PSTRING, PSTRING, BOOLEAN CaseInsensitive) */
static void RtlEqualString(Xk *k, XkThread *t)
{
    xk_ret(t, xk_rd16(k, ARG(0)) == xk_rd16(k, ARG(1))
              && !str_compare(k, ARG(0), ARG(1), ARG(2) & 0xFF, 0));
}

static void RtlEqualUnicodeString(Xk *k, XkThread *t)
{
    xk_ret(t, xk_rd16(k, ARG(0)) == xk_rd16(k, ARG(1))
              && !str_compare(k, ARG(0), ARG(1), ARG(2) & 0xFF, 1));
}

static void RtlCompareString(Xk *k, XkThread *t)
{
    xk_ret(t, (uint32_t)str_compare(k, ARG(0), ARG(1), ARG(2) & 0xFF, 0));
}

static void RtlCompareUnicodeString(Xk *k, XkThread *t)
{
    xk_ret(t, (uint32_t)str_compare(k, ARG(0), ARG(1), ARG(2) & 0xFF, 1));
}

/* RtlCopyString(PSTRING Dest, PSTRING Source) */
static void RtlCopyString(Xk *k, XkThread *t)
{
    uint32_t d = ARG(0), s = ARG(1), n, max;
    if (!s) { xk_wr16(k, d, 0); return; }
    n = xk_rd16(k, s); max = xk_rd16(k, d + 2);
    if (n > max) n = max;
    for (uint32_t i = 0; i < n; i++)
        xk_wr8(k, xk_rd32(k, d + 4) + i, xk_rd8(k, xk_rd32(k, s + 4) + i));
    xk_wr16(k, d, (uint16_t)n);
}

/* RtlAnsiStringToUnicodeString(PUNICODE_STRING Dest, PSTRING Source, BOOLEAN Allocate) */
static void RtlAnsiStringToUnicodeString(Xk *k, XkThread *t)
{
    uint32_t d = ARG(0), s = ARG(1), n = xk_rd16(k, s), buf;
    if (ARG(2) & 0xFF) {
        buf = xk_pool_alloc(k, 2 * n + 2);
        xk_wr32(k, d + 4, buf);
        xk_wr16(k, d + 2, (uint16_t)(2 * n + 2));
    } else {
        buf = xk_rd32(k, d + 4);
        if (2 * n > xk_rd16(k, d + 2)) { xk_ret(t, ST_BUFFER_OVERFLOW); return; }
    }
    for (uint32_t i = 0; i < n; i++)
        xk_wr16(k, buf + 2 * i, xk_rd8(k, xk_rd32(k, s + 4) + i));
    if (2 * n + 2 <= xk_rd16(k, d + 2)) xk_wr16(k, buf + 2 * n, 0);
    xk_wr16(k, d, (uint16_t)(2 * n));
    xk_ret(t, ST_SUCCESS);
}

/* RtlUnicodeStringToAnsiString(PSTRING Dest, PUNICODE_STRING Source, BOOLEAN Allocate) */
static void RtlUnicodeStringToAnsiString(Xk *k, XkThread *t)
{
    uint32_t d = ARG(0), s = ARG(1), n = xk_rd16(k, s) / 2, buf;
    if (ARG(2) & 0xFF) {
        buf = xk_pool_alloc(k, n + 1);
        xk_wr32(k, d + 4, buf);
        xk_wr16(k, d + 2, (uint16_t)(n + 1));
    } else {
        buf = xk_rd32(k, d + 4);
        if (n > xk_rd16(k, d + 2)) { xk_ret(t, ST_BUFFER_OVERFLOW); return; }
    }
    for (uint32_t i = 0; i < n; i++) {
        uint16_t c = xk_rd16(k, xk_rd32(k, s + 4) + 2 * i);
        xk_wr8(k, buf + i, c < 256 ? (uint8_t)c : '?');
    }
    if (n + 1 <= xk_rd16(k, d + 2)) xk_wr8(k, buf + n, 0);
    xk_wr16(k, d, (uint16_t)n);
    xk_ret(t, ST_SUCCESS);
}

static void RtlFreeString(Xk *k, XkThread *t)
{
    xk_pool_free(k, xk_rd32(k, ARG(0) + 4));
    xk_wr32(k, ARG(0) + 4, 0);
}

/* RtlNtStatusToDosError(NTSTATUS) */
static void RtlNtStatusToDosError(Xk *k, XkThread *t)
{
    static const uint32_t map[][2] = {
        { 0x00000000, 0 }, { 0x00000103, 997 }, { 0x00000102, 258 },
        { 0x80000005, 234 }, { 0x80000006, 18 }, { 0xC0000001, 31 },
        { 0xC0000002, 1 }, { 0xC0000008, 6 }, { 0xC000000D, 87 },
        { 0xC000000F, 2 }, { 0xC0000010, 1 }, { 0xC0000011, 38 },
        { 0xC0000017, 8 }, { 0xC0000018, 487 }, { 0xC0000022, 5 },
        { 0xC0000023, 122 }, { 0xC0000024, 6 }, { 0xC0000033, 123 },
        { 0xC0000034, 2 }, { 0xC0000035, 183 }, { 0xC000003A, 3 },
        { 0xC0000043, 32 }, { 0xC000007F, 112 }, { 0xC00000BA, 5 },
        { 0xC00000BB, 50 }, { 0xC0000101, 145 }, { 0xC0000103, 267 },
        { 0xC0000121, 5 }, { 0xC0000046, 288 }, { 0xC0000047, 298 },
    };
    uint32_t s = ARG(0);
    (void)k;
    if ((s & 0xFFFF0000u) == 0x80070000u || (s & 0xFFFF0000u) == 0xC0070000u) {
        xk_ret(t, s & 0xFFFF);
        return;
    }
    for (size_t i = 0; i < sizeof map / sizeof map[0]; i++)
        if (map[i][0] == s) { xk_ret(t, map[i][1]); return; }
    xk_ret(t, 317);                           /* ERROR_MR_MID_NOT_FOUND */
}

/* ── memory helpers ───────────────────────────────────────── */

static void RtlCompareMemory(Xk *k, XkThread *t)
{
    uint32_t a = ARG(0), b = ARG(1), n = ARG(2), i;
    for (i = 0; i < n && xk_rd8(k, a + i) == xk_rd8(k, b + i); i++)
        ;
    xk_ret(t, i);
}

static void RtlCompareMemoryUlong(Xk *k, XkThread *t)
{
    uint32_t a = ARG(0), n = ARG(1) & ~3u, v = ARG(2), i;
    for (i = 0; i < n && xk_rd32(k, a + i) == v; i += 4)
        ;
    xk_ret(t, i);
}

static void RtlFillMemory(Xk *k, XkThread *t)
{
    uint8_t *p = guest_ptr(k->g, ARG(0), ARG(1));
    if (p) memset(p, ARG(2) & 0xFF, ARG(1));
}

static void RtlFillMemoryUlong(Xk *k, XkThread *t)
{
    for (uint32_t i = 0; i + 4 <= ARG(1); i += 4)
        xk_wr32(k, ARG(0) + i, ARG(2));
}

static void RtlZeroMemory(Xk *k, XkThread *t) { xk_zero(k, ARG(0), ARG(1)); }

static void RtlMoveMemory(Xk *k, XkThread *t)
{
    uint8_t *d = guest_ptr(k->g, ARG(0), ARG(2)), *s = guest_ptr(k->g, ARG(1), ARG(2));
    if (d && s) memmove(d, s, ARG(2));
}

/* ── time ─────────────────────────────────────────────────── */

static void KeQuerySystemTime(Xk *k, XkThread *t) { wr64(k, ARG(0), (uint64_t)xk_system_time(k)); }

/* the ACPI timer the kernel's performance counter runs on */
#define ACPI_HZ 3375000u
static void KeQueryPerformanceCounter(Xk *k, XkThread *t)
{
    uint64_t ns = xk_now(k);
    ret64(t, ns / 1000000000u * ACPI_HZ + ns % 1000000000u * ACPI_HZ / 1000000000u);
}
static void KeQueryPerformanceFrequency(Xk *k, XkThread *t) { (void)k; ret64(t, ACPI_HZ); }
static void KeQueryInterruptTime(Xk *k, XkThread *t) { ret64(t, xk_now(k) / 100u); }

static int leap(int y) { return (y % 4 == 0 && y % 100) || y % 400 == 0; }
static const int s_mdays[12] = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };

/* RtlTimeToTimeFields(PLARGE_INTEGER Time, PTIME_FIELDS) */
static void RtlTimeToTimeFields(Xk *k, XkThread *t)
{
    uint64_t v = rd64(k, ARG(0)), days = v / 864000000000ull, rem = v % 864000000000ull;
    uint32_t f = ARG(1);
    int y = 1601, m = 0;
    xk_wr16(k, f + 14, (uint16_t)((days + 1) % 7));          /* Weekday: 1601-01-01 was Monday */
    while (days >= (uint64_t)(leap(y) ? 366 : 365)) { days -= leap(y) ? 366 : 365; y++; }
    while (days >= (uint64_t)(s_mdays[m] + (m == 1 && leap(y)))) { days -= (uint64_t)(s_mdays[m] + (m == 1 && leap(y))); m++; }
    xk_wr16(k, f + 0, (uint16_t)y);
    xk_wr16(k, f + 2, (uint16_t)(m + 1));
    xk_wr16(k, f + 4, (uint16_t)(days + 1));
    xk_wr16(k, f + 6, (uint16_t)(rem / 36000000000ull));
    xk_wr16(k, f + 8, (uint16_t)(rem / 600000000ull % 60));
    xk_wr16(k, f + 10, (uint16_t)(rem / 10000000ull % 60));
    xk_wr16(k, f + 12, (uint16_t)(rem / 10000ull % 1000));
}

/* RtlTimeFieldsToTime(PTIME_FIELDS, PLARGE_INTEGER Time) -> BOOLEAN */
static void RtlTimeFieldsToTime(Xk *k, XkThread *t)
{
    uint32_t f = ARG(0);
    int y = xk_rd16(k, f), m = xk_rd16(k, f + 2), d = xk_rd16(k, f + 4);
    uint64_t days = 0;
    if (y < 1601 || m < 1 || m > 12 || d < 1 || d > 31) { xk_ret(t, 0); return; }
    for (int i = 1601; i < y; i++) days += leap(i) ? 366 : 365;
    for (int i = 0; i < m - 1; i++) days += (uint64_t)(s_mdays[i] + (i == 1 && leap(y)));
    days += (uint64_t)(d - 1);
    wr64(k, ARG(1), days * 864000000000ull + xk_rd16(k, f + 6) * 36000000000ull
                    + xk_rd16(k, f + 8) * 600000000ull + xk_rd16(k, f + 10) * 10000000ull
                    + xk_rd16(k, f + 12) * 10000ull);
    xk_ret(t, 1);
}

/* ── settings, HAL ────────────────────────────────────────── */

/* ExQueryNonVolatileSetting(ULONG ValueIndex, PULONG Type, PVOID Value,
 *                           ULONG ValueLength, PULONG ResultLength) */
static void ExQueryNonVolatileSetting(Xk *k, XkThread *t)
{
    uint32_t idx = ARG(0), v;
    switch (idx) {
    case 0x003: v = 1; break;                  /* XC_LANGUAGE: English */
    case 0x004: v = 0x00010000u; break;        /* XC_VIDEO: widescreen */
    case 0x005: v = 0; break;                  /* XC_AUDIO: stereo */
    case 0x007: v = 0; break;                  /* XC_PARENTAL_CONTROL_GAMES */
    case 0x008: v = 0; break;                  /* XC_PARENTAL_CONTROL_PASSWORD */
    case 0x009: v = 0; break;                  /* XC_PARENTAL_CONTROL_MOVIES */
    case 0x103: v = 0x00400100u; break;        /* XC_FACTORY_AV_REGION: NTSC-M */
    case 0x104: v = 1; break;                  /* XC_FACTORY_GAME_REGION: North America */
    default: v = 0; break;
    }
    if (ARG(1)) xk_wr32(k, ARG(1), 4);         /* REG_DWORD */
    if (ARG(2) && ARG(3) >= 4) xk_wr32(k, ARG(2), v);
    else if (ARG(2) && ARG(3)) xk_zero(k, ARG(2), ARG(3));
    if (ARG(4)) xk_wr32(k, ARG(4), 4);
    xk_ret(t, ST_SUCCESS);
}

static void HalReturnToFirmware(Xk *k, XkThread *t)
{
    xk_log(k, "xk: HalReturnToFirmware(%u): the title asked to leave", ARG(0));
    k->exit_requested = 1;
    xk_thread_exit(k, t, 0);
}

/* HalReadSMCTrayState(PULONG State, PULONG Count) */
static void HalReadSMCTrayState(Xk *k, XkThread *t)
{
    if (ARG(0)) xk_wr32(k, ARG(0), 0x60);     /* closed, media present */
    if (ARG(1)) xk_wr32(k, ARG(1), 1);
    xk_ret(t, ST_SUCCESS);
}

/* HalReadSMBusValue(Address, Command, BOOLEAN ReadWord, PULONG DataValue) */
static void HalReadSMBusValue(Xk *k, XkThread *t)
{
    if (ARG(3)) xk_wr32(k, ARG(3), 0);
    xk_ret(t, ST_SUCCESS);
}

/* HalReadWritePCISpace(Bus, Slot, Register, Buffer, Length, Write) */
static void HalReadWritePCISpace(Xk *k, XkThread *t)
{
    uint32_t buf = ARG(3), len = ARG(4), is_write = ARG(5);
    if (!is_write && buf && len)
        xk_zero(k, buf, len);
}

/* HalGetInterruptVector(ULONG BusInterruptLevel, PKIRQL Irql) */
static void HalGetInterruptVector(Xk *k, XkThread *t)
{
    if (ARG(1)) xk_wr8(k, ARG(1), (uint8_t)(26 - ARG(0)));
    xk_ret(t, 0x30 + ARG(0));
}

static uint32_t s_av_mode;

/* AvSendTVEncoderOption(RegisterBase, Option, Param, PULONG Result) */
static void AvSendTVEncoderOption(Xk *k, XkThread *t)
{
    uint32_t opt = ARG(1), r = 0;
    switch (opt) {
    case 1: r = s_av_mode; break;                                   /* QUERY_MODE */
    case 2: s_av_mode = ARG(2); break;                              /* SET_MODE */
    case 6: r = 0x00410104u; break;                                 /* QUERY_AVPACK: HDTV|NTSC-M|60Hz|WIDESCREEN */
    case 8: r = 0x00000100u; break;                                 /* QUERY_ENCODER_TYPE: Conexant */
    case 9: case 15: r = 0x004B0000u; break;                        /* QUERY_AV_CAPABILITIES / MODE_CAPS */
    default: break;
    }
    if (ARG(3)) xk_wr32(k, ARG(3), r);
}

/* AvSetDisplayMode(RegisterBase, Step, Mode, Format, Pitch, FrameBuffer) */
static void AvSetDisplayMode(Xk *k, XkThread *t)
{
    s_av_mode = ARG(2);
    if (ARG(5))
        xk_mmio_set_fb(k, ARG(5));
    xk_ret(t, ST_SUCCESS);
}

/* ── interlocked (fastcall) ───────────────────────────────── */

static void InterlockedCompareExchange(Xk *k, XkThread *t)
{
    uint32_t d = FASTCALL_ECX, old = xk_rd32(k, d), cmp = ARG(0);
    if (old == cmp) xk_wr32(k, d, FASTCALL_EDX);
    xk_ret(t, old);
    xk_pop_bytes(4);
}

static void InterlockedIncrement(Xk *k, XkThread *t)
{
    uint32_t v = xk_rd32(k, FASTCALL_ECX) + 1;
    xk_wr32(k, FASTCALL_ECX, v);
    xk_ret(t, v);
}

static void InterlockedDecrement(Xk *k, XkThread *t)
{
    uint32_t v = xk_rd32(k, FASTCALL_ECX) - 1;
    xk_wr32(k, FASTCALL_ECX, v);
    xk_ret(t, v);
}

static void InterlockedExchange(Xk *k, XkThread *t)
{
    xk_ret(t, xk_rd32(k, FASTCALL_ECX));
    xk_wr32(k, FASTCALL_ECX, FASTCALL_EDX);
}

static void InterlockedExchangeAdd(Xk *k, XkThread *t)
{
    uint32_t old = xk_rd32(k, FASTCALL_ECX);
    xk_wr32(k, FASTCALL_ECX, old + FASTCALL_EDX);
    xk_ret(t, old);
}

/* SLIST_HEADER: Next 0, Depth 4 (16 bits), Sequence 6 (16 bits) */
static void InterlockedPushEntrySList(Xk *k, XkThread *t)
{
    uint32_t h = FASTCALL_ECX, e = FASTCALL_EDX, first = xk_rd32(k, h);
    xk_wr32(k, e, first);
    xk_wr32(k, h, e);
    xk_wr16(k, h + 4, (uint16_t)(xk_rd16(k, h + 4) + 1));
    xk_wr16(k, h + 6, (uint16_t)(xk_rd16(k, h + 6) + 1));
    xk_ret(t, first);
}

static void InterlockedPopEntrySList(Xk *k, XkThread *t)
{
    uint32_t h = FASTCALL_ECX, first = xk_rd32(k, h);
    if (first) {
        xk_wr32(k, h, xk_rd32(k, first));
        xk_wr16(k, h + 4, (uint16_t)(xk_rd16(k, h + 4) - 1));
        xk_wr16(k, h + 6, (uint16_t)(xk_rd16(k, h + 6) + 1));
    }
    xk_ret(t, first);
}

static void InterlockedFlushSList(Xk *k, XkThread *t)
{
    uint32_t h = FASTCALL_ECX;
    xk_ret(t, xk_rd32(k, h));
    xk_wr32(k, h, 0);
    xk_wr16(k, h + 4, 0);
}

/* ExInterlockedAddLargeStatistic(PLARGE_INTEGER Addend (ecx), ULONG Increment (edx)) */
static void ExInterlockedAddLargeStatistic(Xk *k, XkThread *t)
{
    wr64(k, FASTCALL_ECX, rd64(k, FASTCALL_ECX) + FASTCALL_EDX);
}

/* ExInterlockedCompareExchange64(PLONGLONG Destination, LONGLONG Exchange, ULONG Comparand) */
static void ExInterlockedCompareExchange64(Xk *k, XkThread *t)
{
    uint32_t dst = ARG(0);
    uint64_t exchange = (uint64_t)ARG(1) | ((uint64_t)ARG(2) << 32);
    uint64_t comparand = (uint64_t)ARG(3);
    uint64_t old = rd64(k, dst);
    if (old == comparand)
        wr64(k, dst, exchange);
    ret64(t, old);
}

/* ── debug, exceptions, sections ──────────────────────────── */

/* DbgPrint(PCSZ Format, ...): %s %d %i %u %x %X %c %p, with width/flags skipped */
static void DbgPrint(Xk *k, XkThread *t)
{
    char out[512];
    uint32_t f = ARG(0), a = 1;
    size_t n = 0;
    for (int c; (c = xk_rd8(k, f)) != 0 && n + 32 < sizeof out; f++) {
        if (c != '%') { out[n++] = (char)c; continue; }
        f++;
        while (strchr("-+ #0123456789.lhI", xk_rd8(k, f)) && xk_rd8(k, f)) f++;
        c = xk_rd8(k, f);
        if (c == 's') {
            uint32_t s = ARG(a++);
            for (int ch; s && (ch = xk_rd8(k, s)) && n + 1 < sizeof out - 1; s++)
                out[n++] = (char)ch;
        } else if (c == 'c') {
            out[n++] = (char)ARG(a++);
        } else if (c == '%') {
            out[n++] = '%';
        } else if (c) {
            n += (size_t)snprintf(out + n, sizeof out - n, c == 'd' || c == 'i' ? "%d"
                                  : c == 'u' ? "%u" : c == 'X' ? "%X" : "%x", ARG(a++));
        } else {
            break;
        }
    }
    while (n && (out[n - 1] == '\n' || out[n - 1] == '\r')) n--;
    out[n] = 0;
    xk_log(k, "[DbgPrint] %s", out);
}

static void RtlRaiseException(Xk *k, XkThread *t)
{
    xk_log(k, "xk: RtlRaiseException code %08X (exception dispatch not written yet)",
           xk_rd32(k, ARG(0)));
}

/* RtlUnwind(TargetFrame, TargetIp, ExceptionRecord, ReturnValue): drops the
 * frames above the target. Handlers on the way are not called yet. */
static void RtlUnwind(Xk *k, XkThread *t)
{
    if (ARG(0))
        xk_wr32(k, t->pcr, ARG(0));
}

static void KeBugCheck(Xk *k, XkThread *t)
{
    snprintf(k->failure, sizeof k->failure, "KeBugCheck(%08X)", ARG(0));
    xk_thread_exit(k, t, 0);
}

/* XeLoadSection(PXBEIMAGE_SECTION): every section is loaded at start-up;
 * keep the reference count the title reads. */
static void XeLoadSection(Xk *k, XkThread *t)
{
    uint32_t s = ARG(0);
    xk_wr32(k, s + 0x1C, xk_rd32(k, s + 0x1C) + 1);
    xk_ret(t, ST_SUCCESS);
}

static void XeUnloadSection(Xk *k, XkThread *t)
{
    uint32_t s = ARG(0), n = xk_rd32(k, s + 0x1C);
    if (n) xk_wr32(k, s + 0x1C, n - 1);
    xk_ret(t, ST_SUCCESS);
}

static uint32_t s_fsc_pages = 16;

static void FscGetCacheSize(Xk *k, XkThread *t) { (void)k; xk_ret(t, s_fsc_pages); }
static void FscSetCacheSize(Xk *k, XkThread *t) { (void)k; s_fsc_pages = ARG(0); xk_ret(t, ST_SUCCESS); }

/* IoCreateDevice(DriverObject, ExtensionSize, DeviceName, DeviceType, Delete, OutDeviceObject) */
static void IoCreateDevice(Xk *k, XkThread *t)
{
    enum { DEV_OBJ_SIZE = 0x38 };
    uint32_t ext = ARG(1), type = ARG(3), out = ARG(5), obj;
    if (!out) { xk_ret(t, ST_INVALID_PARAMETER); return; }
    obj = xk_pool_alloc(k, DEV_OBJ_SIZE + ext);
    if (!obj) { xk_ret(t, ST_NO_MEMORY); return; }
    xk_zero(k, obj, DEV_OBJ_SIZE + ext);
    xk_wr16(k, obj + 0x02, DEV_OBJ_SIZE);
    xk_wr32(k, obj + 0x04, 1);
    xk_wr32(k, obj + 0x08, ARG(0));
    xk_wr32(k, obj + 0x18, ext ? obj + DEV_OBJ_SIZE : 0);
    xk_wr8(k, obj + 0x1C, (uint8_t)type);
    xk_wr8(k, obj + 0x1D, 1);
    xk_wr32(k, out, obj);
    xk_ret(t, ST_SUCCESS);
}

static void IoDeleteDevice(Xk *k, XkThread *t)
{
    xk_pool_free(k, ARG(0));
    xk_ret(t, ST_SUCCESS);
}

void xk_register_calls(Xk *k)
{
    (void)k;
    xk_register("PsCreateSystemThreadEx", PsCreateSystemThreadEx);
    xk_register("PsCreateSystemThread", PsCreateSystemThread);
    xk_register("PsTerminateSystemThread", PsTerminateSystemThread);
    xk_register("KeGetCurrentThread", KeGetCurrentThread);
    xk_register("KeSetBasePriorityThread", KeSetBasePriorityThread);
    xk_register("KeQueryBasePriorityThread", KeQueryBasePriorityThread);
    xk_register("KeSetPriorityThread", KeSetPriorityThread);
    xk_register("KeSetDisableBoostThread", ReturnZero);
    xk_register("KeBoostPriorityThread", ReturnZero);
    xk_register("KeResumeThread", KeResumeThread);
    xk_register("KeSuspendThread", KeSuspendThread);
    xk_register("NtResumeThread", NtResumeThread);
    xk_register("NtSuspendThread", NtSuspendThread);
    xk_register("KeAlertThread", ReturnZero);
    xk_register("KfRaiseIrql", KfRaiseIrql);
    xk_register("KfLowerIrql", KfLowerIrql);
    xk_register("KeRaiseIrqlToDpcLevel", KeRaiseIrqlToDpcLevel);
    xk_register("KeRaiseIrqlToSynchLevel", KeRaiseIrqlToSynchLevel);
    xk_register("KeGetCurrentIrql", KeGetCurrentIrql);
    xk_register("KeInitializeDpc", KeInitializeDpc);
    xk_register("KeInsertQueueDpc", KeInsertQueueDpc);
    xk_register("KeRemoveQueueDpc", KeRemoveQueueDpc);
    xk_register("KeInitializeTimerEx", KeInitializeTimerEx);
    xk_register("KeSetTimer", KeSetTimer);
    xk_register("KeSetTimerEx", KeSetTimerEx);
    xk_register("KeCancelTimer", KeCancelTimer);
    xk_register("KeInitializeInterrupt", KeInitializeInterrupt);
    xk_register("KeConnectInterrupt", KeConnectInterrupt);
    xk_register("KeDisconnectInterrupt", KeDisconnectInterrupt);
    xk_register("KeSynchronizeExecution", KeSynchronizeExecution);
    xk_register("KeInitializeEvent", KeInitializeEvent);
    xk_register("KeSetEvent", KeSetEvent);
    xk_register("KeResetEvent", KeResetEvent);
    xk_register("KePulseEvent", KePulseEvent);
    xk_register("KeInitializeSemaphore", KeInitializeSemaphore);
    xk_register("KeReleaseSemaphore", KeReleaseSemaphore);
    xk_register("KeInitializeMutant", KeInitializeMutant);
    xk_register("KeReleaseMutant", KeReleaseMutant);
    xk_register("KeWaitForSingleObject", KeWaitForSingleObject);
    xk_register("KeWaitForMultipleObjects", KeWaitForMultipleObjects);
    xk_register("KeDelayExecutionThread", KeDelayExecutionThread);
    xk_register("NtWaitForSingleObject", NtWaitForSingleObject);
    xk_register("NtWaitForSingleObjectEx", NtWaitForSingleObjectEx);
    xk_register("NtWaitForMultipleObjectsEx", NtWaitForMultipleObjectsEx);
    xk_register("NtYieldExecution", NtYieldExecution);
    xk_register("NtCreateEvent", NtCreateEvent);
    xk_register("NtSetEvent", NtSetEvent);
    xk_register("NtClearEvent", NtClearEvent);
    xk_register("NtPulseEvent", NtPulseEvent);
    xk_register("NtCreateSemaphore", NtCreateSemaphore);
    xk_register("NtReleaseSemaphore", NtReleaseSemaphore);
    xk_register("NtCreateMutant", NtCreateMutant);
    xk_register("NtReleaseMutant", NtReleaseMutant);
    xk_register("NtCreateTimer", NtCreateTimer);
    xk_register("NtSetTimerEx", NtSetTimerEx);
    xk_register("NtCancelTimer", NtCancelTimer);
    xk_register("NtClose", NtClose);
    xk_register("NtDuplicateObject", NtDuplicateObject);
    xk_register("ObReferenceObjectByHandle", ObReferenceObjectByHandle);
    xk_register("ObfReferenceObject", ObfReference);
    xk_register("ObfDereferenceObject", ObfReference);
    xk_register("RtlInitializeCriticalSection", RtlInitializeCriticalSection);
    xk_register("RtlEnterCriticalSection", RtlEnterCriticalSection);
    xk_register("RtlLeaveCriticalSection", RtlLeaveCriticalSection);
    xk_register("RtlTryEnterCriticalSection", RtlTryEnterCriticalSection);
    xk_register("RtlInitAnsiString", RtlInitAnsiString);
    xk_register("RtlInitUnicodeString", RtlInitUnicodeString);
    xk_register("RtlEqualString", RtlEqualString);
    xk_register("RtlEqualUnicodeString", RtlEqualUnicodeString);
    xk_register("RtlCompareString", RtlCompareString);
    xk_register("RtlCompareUnicodeString", RtlCompareUnicodeString);
    xk_register("RtlCopyString", RtlCopyString);
    xk_register("RtlAnsiStringToUnicodeString", RtlAnsiStringToUnicodeString);
    xk_register("RtlUnicodeStringToAnsiString", RtlUnicodeStringToAnsiString);
    xk_register("RtlFreeAnsiString", RtlFreeString);
    xk_register("RtlFreeUnicodeString", RtlFreeString);
    xk_register("RtlNtStatusToDosError", RtlNtStatusToDosError);
    xk_register("RtlCompareMemory", RtlCompareMemory);
    xk_register("RtlCompareMemoryUlong", RtlCompareMemoryUlong);
    xk_register("RtlFillMemory", RtlFillMemory);
    xk_register("RtlFillMemoryUlong", RtlFillMemoryUlong);
    xk_register("RtlZeroMemory", RtlZeroMemory);
    xk_register("RtlMoveMemory", RtlMoveMemory);
    xk_register("KeQuerySystemTime", KeQuerySystemTime);
    xk_register("KeQueryPerformanceCounter", KeQueryPerformanceCounter);
    xk_register("KeQueryPerformanceFrequency", KeQueryPerformanceFrequency);
    xk_register("KeQueryInterruptTime", KeQueryInterruptTime);
    xk_register("KeStallExecutionProcessor", ReturnZero);
    xk_register("RtlTimeToTimeFields", RtlTimeToTimeFields);
    xk_register("RtlTimeFieldsToTime", RtlTimeFieldsToTime);
    xk_register("ExQueryNonVolatileSetting", ExQueryNonVolatileSetting);
    xk_register("ExSaveNonVolatileSetting", ReturnZero);
    xk_register("HalReturnToFirmware", HalReturnToFirmware);
    xk_register("HalRegisterShutdownNotification", ReturnZero);
    xk_register("HalReadSMCTrayState", HalReadSMCTrayState);
    xk_register("HalReadSMBusValue", HalReadSMBusValue);
    xk_register("HalWriteSMBusValue", ReturnZero);
    xk_register("HalReadWritePCISpace", HalReadWritePCISpace);
    xk_register("HalGetInterruptVector", HalGetInterruptVector);
    xk_register("HalIsResetOrShutdownPending", ReturnZero);
    xk_register("HalEnableSecureTrayEject", ReturnZero);
    xk_register("AvSendTVEncoderOption", AvSendTVEncoderOption);
    xk_register("AvGetSavedDataAddress", ReturnZero);
    xk_register("AvSetSavedDataAddress", ReturnZero);
    xk_register("AvSetDisplayMode", AvSetDisplayMode);
    xk_register("InterlockedCompareExchange", InterlockedCompareExchange);
    xk_register("InterlockedIncrement", InterlockedIncrement);
    xk_register("InterlockedDecrement", InterlockedDecrement);
    xk_register("InterlockedExchange", InterlockedExchange);
    xk_register("InterlockedExchangeAdd", InterlockedExchangeAdd);
    xk_register("InterlockedPushEntrySList", InterlockedPushEntrySList);
    xk_register("InterlockedPopEntrySList", InterlockedPopEntrySList);
    xk_register("InterlockedFlushSList", InterlockedFlushSList);
    xk_register("ExInterlockedAddLargeStatistic", ExInterlockedAddLargeStatistic);
    xk_register("ExInterlockedCompareExchange64", ExInterlockedCompareExchange64);
    xk_register("DbgPrint", DbgPrint);
    xk_register("DbgBreakPoint", ReturnZero);
    xk_register("RtlRaiseException", RtlRaiseException);
    xk_register("RtlUnwind", RtlUnwind);
    xk_register("KeBugCheck", KeBugCheck);
    xk_register("KeBugCheckEx", KeBugCheck);
    xk_register("XeLoadSection", XeLoadSection);
    xk_register("XeUnloadSection", XeUnloadSection);
    xk_register("FscGetCacheSize", FscGetCacheSize);
    xk_register("FscSetCacheSize", FscSetCacheSize);
    xk_register("FscInvalidateIdleBlocks", ReturnZero);
    xk_register("IoCreateDevice", IoCreateDevice);
    xk_register("IoDeleteDevice", IoDeleteDevice);
}
