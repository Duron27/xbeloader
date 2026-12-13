/*
 * interp_cpu.c - run an XBE's x86 code in the portable interpreter
 * (cpu/core/x86.c) on the xboxrecomp runtime. Same interface as
 * native_cpu.c (native_cpu.h), so main.c and the runtime cannot tell the two
 * apart; build with -DXBELOADER_CPU=interp.
 *
 * This is the Xbox 360 configuration, run on the PC first: the 360 cannot
 * execute x86, so there the interpreter (later a JIT) is the only CPU. On the
 * PC it runs against the very same runtime as native mode, which makes native
 * xbeloader the reference for every difference.
 *
 *   guest memory   the runtime's native layout (guest VA == host address);
 *                  the core is built with XB_GUEST_FLAT. Device registers go
 *                  through xbox_MmioRead/Write instead of faulting.
 *   kernel calls   the bridge filled the import thunks with its synthetic VAs
 *                  (0xFE000000 + slot * 4). The interpreter stops before
 *                  fetching there and we call the bridge exactly as
 *                  native_kernel_call does.
 *   guest calls    recomp_lookup(va) returns a host trampoline that enters
 *                  interp_call(va); the routine returns to INTERP_RETURN_VA,
 *                  which also stops the interpreter.
 *
 * One host thread per guest thread, as natively; each has its own X86 state.
 */
#define _GNU_SOURCE
#include "native_cpu.h"

#ifdef _WIN32
#include "platform/win_shim/win_posix.h"   /* pthread, mmap, ... over Win32 */
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define gettid() ((int)GetCurrentThreadId())
/* SuspendThread is Win32's own there (the kernel's _WIN32 backend): nothing
 * to park for. */
#define w32_SuspendPending() 0
#define w32_SuspendPark()    ((void)0)
#else
#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <ucontext.h>
#if defined(__XSDK__) || defined(__ORBIS__)
#define gettid() ((int)(uintptr_t)pthread_self())
#endif
#include <unistd.h>
#endif

#include "kernel.h"
#include "win32_compat.h"
#include "xbox_memory_layout.h"

#include "guest.h"
#include "x86.h"

typedef void (*recomp_func_t)(void);

extern RECOMP_TLS uint32_t g_eax, g_ecx, g_edx, g_esp;
extern RECOMP_TLS uint32_t g_ebx, g_esi, g_edi, g_ebp;
extern recomp_func_t recomp_lookup_kernel(uint32_t xbox_va);
extern uint32_t xbox_VblankCount(void);

#include "xbox_va.h"

#define G32(va) (xbox_le32((const void *)(xbox_va_ptr((uint32_t)(va)))))

/* The kernel's synthetic thunk VAs start at 0xFE000000; the return sentinel
 * sits where native mode's gate page is. Nothing is ever fetched from either:
 * the interpreter stops on entering the window. */
#define INTERP_KWIN_BASE   0xFE000000u
#define INTERP_RETURN_VA   (NATIVE_GATE_VA + 0x60u)
#define INTERP_KWIN_SIZE   (INTERP_RETURN_VA + 4u - INTERP_KWIN_BASE)

/* Instructions per x86_run slice: how often a thread looks at a pending
 * SuspendThread when it makes no kernel calls. */
#if defined(__ORBIS__) || defined(__XSDK__)
#define INTERP_SLICE  100000u
#else
#define INTERP_SLICE  20000u
#endif

#define MAX_DEPTH 16

#if defined(__XSDK__) || defined(__ORBIS__)
/* Xbox 360 (x86 -> PowerPC JIT) and PS4 (x86-32 -> x86-64 JIT): guest code
 * runs on cpu/jit, handing any unhandled instruction to the interpreter.
 * One guest thread at a time inside it (s_jit_lock); slices end at kernel
 * calls, so a thread holds it for at most INTERP_SLICE instructions.
 * RECOMP_JIT=0: interpreter only. */
#include "jit.h"
#include "xdk_hooks.h"
#if defined(__XSDK__)
#include <xsdk/jit.h>
__asm__(".section .jit,\"awx\",@nobits\n.balign 0x10000\n.skip 0x2000000\n.previous\n");
#endif
static int s_jit;
/* The JIT lock, handed over in arrival order (a ticket lock). A plain mutex
 * goes back to the thread that just let it go: a thread ending one slice
 * takes the next at once, and two busy guest threads (one title's video and
 * audio decoders) held the main thread off for half a second at a time --
 * the menu's stutter. Here a thread wanting it back queues behind those
 * already waiting. RECOMP_JIT_FAIR=0: the plain mutex. */
/*
 * Turns, not slices. Handing the lock over at every kernel call cost the
 * caller a trip round the queue -- ~0.4 ms behind the others' slices -- and
 * a vblank DPC that runs 20 us spent 0.8 ms waiting; the main thread, which
 * makes kernel calls all frame, waited 90% of a stall. A thread's turn now
 * lasts s_jit_quantum_ns: when it stops for a kernel call that cannot block,
 * or at the end of a slice, the lock stays reserved for it for
 * s_jit_reserve_ns and it takes it straight back. A call that can block, or
 * a turn used up, hands over at once; a reservation not taken back in time
 * (a bridge blocked where it usually does not) is ended by the next waiter.
 * RECOMP_JIT_QUANTUM_US (default 1000; 0 = hand over at every stop, as
 * before), RECOMP_JIT_RESERVE_US (default 200).
 */
#if defined(__XSDK__)
enum { JL_FREE, JL_HELD, JL_RESERVED };
static pthread_mutex_t s_jit_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t s_jit_turn = PTHREAD_COND_INITIALIZER;
static volatile int s_jl_held, s_jit_waiters, s_jit_sleepers;
static int s_jit_fair = -1, s_jl_state;
static uint64_t s_jl_turn0, s_jit_quantum_ns, s_jit_spin_ns;
static __thread int t_jit_held;     /* this thread currently holds s_jit_lock */
static uint64_t jl_now(void);
extern int xbox_KernelSlotMayBlock(uint32_t slot);

static void jit_lock(void)
{
    if (s_jit_fair < 0) {
        const char *e = getenv("RECOMP_JIT_FAIR");
        const char *q = getenv("RECOMP_JIT_QUANTUM_US");
        const char *sp = getenv("RECOMP_JIT_SPIN_US");
        s_jit_quantum_ns = (q && *q ? strtoull(q, NULL, 10) : 1000) * 1000ull;
#if defined(__XSDK__)
        s_jit_spin_ns = (sp && *sp ? strtoull(sp, NULL, 10) : 1200) * 1000ull;
#else
        s_jit_spin_ns = (sp && *sp ? strtoull(sp, NULL, 10) : 200) * 1000ull;
#endif
        s_jit_fair = !(e && e[0] == '0');
    }
    /* Fast path: uncontended atomic acquire (no mutex or condvar). */
    if (__atomic_exchange_n(&s_jl_held, 1, __ATOMIC_ACQUIRE) == 0) {
        s_jl_state = JL_HELD;
        s_jl_turn0 = jl_now();
        return;
    }
    __atomic_add_fetch(&s_jit_waiters, 1, __ATOMIC_SEQ_CST);
    for (;;) {
        if (s_jit_spin_ns) {
            uint64_t t_end = jl_now() + s_jit_spin_ns;
            unsigned k = 0;
            for (;;) {
                if (__atomic_load_n(&s_jl_held, __ATOMIC_RELAXED) == 0
                    && __atomic_exchange_n(&s_jl_held, 1, __ATOMIC_ACQUIRE) == 0) {
                    __atomic_sub_fetch(&s_jit_waiters, 1, __ATOMIC_SEQ_CST);
                    s_jl_state = JL_HELD;
                    s_jl_turn0 = jl_now();
                    return;
                }
                if ((++k & 63u) == 0 && jl_now() >= t_end)
                    break;
#if defined(__XSDK__) || defined(__powerpc__) || defined(__PPC__)
                __asm__ volatile("or 1,1,1\n\tor 2,2,2" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
                __asm__ volatile("pause" ::: "memory");
#endif
            }
        }
        pthread_mutex_lock(&s_jit_lock);
        __atomic_add_fetch(&s_jit_sleepers, 1, __ATOMIC_SEQ_CST);
        while (__atomic_exchange_n(&s_jl_held, 1, __ATOMIC_ACQUIRE) != 0)
            pthread_cond_wait(&s_jit_turn, &s_jit_lock);
        __atomic_sub_fetch(&s_jit_sleepers, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_unlock(&s_jit_lock);
        __atomic_sub_fetch(&s_jit_waiters, 1, __ATOMIC_SEQ_CST);
        s_jl_state = JL_HELD;
        s_jl_turn0 = jl_now();
        return;
    }
}

/* Release the JIT lock. If yield != 0 and another thread is waiting, pause
 * briefly so an awake waiter on another hardware thread can take it before we
 * re-acquire, preventing starvation without waiting on sleeping condvars. */
static void jit_unlock_turn(int yield)
{
    s_jl_state = JL_FREE;
    __atomic_store_n(&s_jl_held, 0, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&s_jit_sleepers, __ATOMIC_SEQ_CST) > 0) {
        pthread_mutex_lock(&s_jit_lock);
        pthread_cond_signal(&s_jit_turn);
        pthread_mutex_unlock(&s_jit_lock);
    }
    if (yield && s_jit_fair && __atomic_load_n(&s_jit_waiters, __ATOMIC_RELAXED) > 0) {
        uint64_t t_end = jl_now() + 50000ull; /* 50 us handoff window */
        unsigned k = 0;
        while (__atomic_load_n(&s_jl_held, __ATOMIC_RELAXED) == 0
               && __atomic_load_n(&s_jit_waiters, __ATOMIC_RELAXED) > 0) {
            if ((++k & 31u) == 0) {
                if (jl_now() >= t_end)
                    break;
                sched_yield();
            }
#if defined(__XSDK__) || defined(__powerpc__) || defined(__PPC__)
            __asm__ volatile("or 1,1,1\n\tor 2,2,2" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
            __asm__ volatile("pause" ::: "memory");
#endif
        }
    }
}

static void jit_unlock(void)
{
    jit_unlock_turn(0);
}
#else
enum { JL_FREE, JL_HELD, JL_RESERVED };
static pthread_mutex_t s_jit_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t s_jit_turn = PTHREAD_COND_INITIALIZER;
static unsigned s_jit_next, s_jit_serving;
static volatile int s_jit_waiters;
static int s_jit_fair = -1, s_jl_state;
static const void *s_jl_owner;
static uint64_t s_jl_turn0, s_jl_until, s_jit_quantum_ns, s_jit_reserve_ns, s_jit_spin_ns;
static __thread char t_jl_token;    /* its address names the thread */
static __thread int t_jl_retook;    /* took the lock back from a reservation */
static __thread int t_jit_held;     /* this thread currently holds s_jit_lock */
static uint64_t jl_now(void);
extern int xbox_KernelSlotMayBlock(uint32_t slot);

static void jit_lock(void)
{
    unsigned me;
    if (s_jit_fair < 0) {
        const char *e = getenv("RECOMP_JIT_FAIR");
        const char *q = getenv("RECOMP_JIT_QUANTUM_US");
        const char *r = getenv("RECOMP_JIT_RESERVE_US");
        s_jit_quantum_ns = (q && *q ? strtoull(q, NULL, 10) : 1000) * 1000ull;
        s_jit_reserve_ns = (r && *r ? strtoull(r, NULL, 10) : 200) * 1000ull;
        {
            const char *sp = getenv("RECOMP_JIT_SPIN_US");
            s_jit_spin_ns = (sp && *sp ? strtoull(sp, NULL, 10) : 200) * 1000ull;
        }
        s_jit_fair = !(e && e[0] == '0');
    }
    pthread_mutex_lock(&s_jit_lock);
    if (!s_jit_fair)
        return;                     /* held: the mutex is the lock */
    t_jl_retook = 0;
    if (s_jl_state == JL_RESERVED && s_jl_owner == &t_jl_token) {
        s_jl_state = JL_HELD;       /* our turn goes on */
        t_jl_retook = 1;
        pthread_mutex_unlock(&s_jit_lock);
        return;
    }
    me = s_jit_next++;
    if (!(me == s_jit_serving && s_jl_state == JL_FREE)) {
        __atomic_add_fetch(&s_jit_waiters, 1, __ATOMIC_SEQ_CST);
        for (;;) {
            if (s_jl_state == JL_RESERVED && me == s_jit_serving + 1
                && jl_now() >= s_jl_until) {
                s_jit_serving++;        /* its holder did not come back in time */
                s_jl_state = JL_FREE;
                pthread_cond_broadcast(&s_jit_turn);
            }
            if (me == s_jit_serving && s_jl_state == JL_FREE)
                break;
            /* Next in line (or already served, the lock about to be free):
             * spin a while with the mutex let go before sleeping. Sampled on
             * the 360, the lock sat free with a waiter 50-60% of the time:
             * the cond-var wake took longer than the turns it was waiting
             * for. Only one guest thread runs at a time, so the spinning
             * hardware thread had nothing else to do. RECOMP_JIT_SPIN_US
             * (default 200; 0 = always sleep). */
            if (s_jit_spin_ns && (me == s_jit_serving || me == s_jit_serving + 1)) {
                uint64_t t_end = jl_now() + s_jit_spin_ns;
                unsigned k = 0;
                pthread_mutex_unlock(&s_jit_lock);
                for (;;) {
                    unsigned sv = __atomic_load_n(&s_jit_serving, __ATOMIC_ACQUIRE);
                    int st = __atomic_load_n(&s_jl_state, __ATOMIC_ACQUIRE);
                    if ((me == sv && st == JL_FREE)
                        || (st == JL_RESERVED && me == sv + 1))
                        break;
                    if (me != sv && me != sv + 1)
                        break;
                    if ((++k & 63u) == 0 && jl_now() >= t_end)
                        break;
#if defined(__XSDK__) || defined(__powerpc__) || defined(__PPC__)
                    __asm__ volatile("or 1,1,1\n\tor 2,2,2" ::: "memory");  /* low then normal SMT priority */
#elif defined(__x86_64__) || defined(__i386__)
                    __asm__ volatile("pause" ::: "memory");
#endif
                }
                pthread_mutex_lock(&s_jit_lock);
                if (me == s_jit_serving && s_jl_state == JL_FREE)
                    break;
                if (!(s_jl_state == JL_RESERVED && me == s_jit_serving + 1)
                    && jl_now() < t_end)
                    continue;
            }
            if (me == s_jit_serving + 1) {
                /* next in line: watch the holder's reservation, which is made
                 * without waking anyone */
                struct timespec ts;
                uint64_t now = jl_now();
                uint64_t left = (s_jl_state == JL_RESERVED && s_jl_until > now
                                 ? s_jl_until - now : s_jit_reserve_ns) + 50000;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += (long)(left % 1000000000ull);
                ts.tv_sec += (time_t)(left / 1000000000ull) + ts.tv_nsec / 1000000000L;
                ts.tv_nsec %= 1000000000L;
                pthread_cond_timedwait(&s_jit_turn, &s_jit_lock, &ts);
            } else {
                pthread_cond_wait(&s_jit_turn, &s_jit_lock);
            }
        }
        __atomic_sub_fetch(&s_jit_waiters, 1, __ATOMIC_SEQ_CST);
    }
    s_jl_state = JL_HELD;
    s_jl_owner = &t_jl_token;
    s_jl_turn0 = jl_now();
    pthread_mutex_unlock(&s_jit_lock);
}

/* keep: the turn may go on if there is time left in it. */
static void jit_unlock_turn(int keep)
{
    if (!s_jit_fair) {
        pthread_mutex_unlock(&s_jit_lock);
        return;
    }
    pthread_mutex_lock(&s_jit_lock);
    if (keep && s_jit_quantum_ns && s_jit_next != s_jit_serving + 1) {
        uint64_t now = jl_now();
        if (now - s_jl_turn0 < s_jit_quantum_ns) {
            s_jl_state = JL_RESERVED;
            s_jl_until = now + s_jit_reserve_ns;
            pthread_mutex_unlock(&s_jit_lock);
            return;
        }
    } else if (keep && s_jit_quantum_ns) {
        /* nobody waiting: keep it without a deadline to watch */
        s_jl_state = JL_RESERVED;
        s_jl_until = jl_now() + s_jit_reserve_ns;
        pthread_mutex_unlock(&s_jit_lock);
        return;
    }
    s_jit_serving++;
    s_jl_state = JL_FREE;
    s_jl_owner = NULL;
    if (s_jit_next != s_jit_serving)
        pthread_cond_broadcast(&s_jit_turn);
    pthread_mutex_unlock(&s_jit_lock);
}

/* For the short critical sections outside run_slice: a thread that took the
 * lock back from its reservation leaves it reserved again. */
static void jit_unlock(void)
{
    jit_unlock_turn(t_jl_retook);
}
#endif

static void jit_acquire(void)
{
    if (!t_jit_held) {
        jit_lock();
        t_jit_held = 1;
    }
}

static void jit_release(int yield)
{
    if (t_jit_held) {
        t_jit_held = 0;
        jit_unlock_turn(yield);
    }
}

static void jit_release_now(void)
{
    jit_release(0);
}

#if defined(__XSDK__)
static int jit_keep_across_ordinal(uint32_t ord)
{
    switch (ord) {
    /* Note: 277/294 (RtlEnter/LeaveCriticalSection) are handled in cs_fast()
     * when uncontended; any call reaching kernel_call() may block/wake and
     * must release the JIT lock first. */
    case 291:           /* RtlInitializeCriticalSection */
    case 51: case 52: case 53: case 54: case 55: /* Interlocked* */
    case 126: case 127: case 128: /* KeQueryPerformanceCounter/Freq/SystemTime */
    case 129: case 160: case 161: /* KeRaiseIrqlToDpcLevel, KfRaiseIrql, KfLowerIrql */
    case 173: case 175:           /* MmGetPhysicalAddress, MmLockUnlockBufferPages */
    case 279: case 289: case 290: case 301: case 302: case 304: case 305: /* Rtl* helpers */
        return 1;
    default:
        return 0;
    }
}
#else
static int jit_keep_across_ordinal(uint32_t ord)
{
    switch (ord) {
    case 277: case 278: /* RtlEnterCriticalSection* (calls xbox_GuestCpuBlocked if contended) */
    case 294: case 295: /* RtlLeaveCriticalSection* (calls xbox_GuestCpuBlocked before handoff) */
    case 291:           /* RtlInitializeCriticalSection */
    case 51: case 52: case 53: case 54: case 55: /* Interlocked* */
    case 126: case 127: case 128: /* KeQueryPerformanceCounter/Freq/SystemTime */
    case 279: case 289: case 290: case 301: case 302: case 304: case 305: /* Rtl* helpers */
        return 1;
    default:
        return 0;
    }
}
#endif

static uint64_t jl_now(void)
{
#if defined(__XSDK__)
    extern uint64_t xbox_HostNowNs(void);
    return xbox_HostNowNs();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

static void jit_code_written(uint32_t va, uint32_t len)
{
    int had = t_jit_held;
    if (!had) jit_lock();
    jit_invalidate(va, len);
    if (!had) jit_unlock();
}

static void jit_mem_changed_hook(void)
{
    int had = t_jit_held;
    if (!had) jit_lock();
    jit_mem_changed();
    if (!had) jit_unlock();
}

static void jit_dump_line(const char *line) { fprintf(stderr, "%s\n", line); }

static void jit_setup(void)
{
    const char *e = getenv("RECOMP_JIT");
    void *base = NULL;
    size_t bytes = 0;
    if (e && atoi(e) == 0) {
        fprintf(stderr, "[jit] off (RECOMP_JIT=0): interpreter only\n");
        return;
    }
    if (getenv("RECOMP_JIT_DEBUG") && atoi(getenv("RECOMP_JIT_DEBUG")))
        jit_set_debug(1);
#if defined(__XSDK__)
    xsdk_jit_pool(&base, &bytes);
    if (!bytes || jit_init(base, bytes)) {
        fprintf(stderr, "[jit] off: no code pool (%u bytes at %p)\n", (unsigned)bytes, base);
        return;
    }
#elif defined(__ORBIS__)
    bytes = 32u << 20;
    base = mmap(NULL, bytes, PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) base = NULL;
    if (!base || jit_init(base, bytes)) {
        fprintf(stderr, "[jit] off: failed to allocate %u KB RWX code pool\n", (unsigned)(bytes >> 10));
        return;
    }
#endif
    g_xbox_code_written = jit_code_written;
    g_xbox_mem_changed = jit_mem_changed_hook;
#if defined(__ORBIS__) || defined(__XSDK__)
    g_xbox_before_block = jit_release_now;
#endif
    s_jit = 1;
    e = getenv("RECOMP_JIT_FAST_FP");
#if defined(__XSDK__)
    /* On Xbox 360 default to FAST_FP=1 (full 53-bit doubles, no per-op NaN
     * branches). =3 is hybrid VMX x87 (m32-only blocks in single-precision
     * VMX): faster per block, but it hangs one title in a GPU wait and
     * halves its frame rate there, so it is opt-in. =2 full VMX x87, =0
     * strict NaN bailouts. */
    {
        int fpm = e ? atoi(e) : 1;
        if (fpm > 0) {
            jit_options |= JIT_OPT_FAST_FP;
            if (fpm == 2)
                jit_options |= JIT_OPT_X87_VMX;
            else if (fpm >= 3)
                jit_options |= JIT_OPT_X87_HYBRID;
        }
    }
#else
    if (e && atoi(e)) {
        jit_options |= JIT_OPT_FAST_FP;
        if (atoi(e) >= 2)
            jit_options |= JIT_OPT_X87_VMX;
    }
#endif
#if defined(__XSDK__)
    e = getenv("RECOMP_JIT_PRELOAD");
    if (e && e[0] == '0')
        jit_bench_flags |= JIT_BENCH_NO_PRELOAD;
    e = getenv("RECOMP_JIT_PROF");
    if (e && atoi(e)) {
        jit_options |= JIT_OPT_PROF;
        fprintf(stderr, "[jit] block profile on (RECOMP_JIT_PROF)\n");
    }
    e = getenv("RECOMP_JIT_PTIME");
    if (e && atoi(e) && (jit_options & JIT_OPT_PROF)) {
        jit_ptime = 1;
        fprintf(stderr, "[jit] per-block timer on (RECOMP_JIT_PTIME)\n");
    }
#endif
#if defined(__ORBIS__)
    fprintf(stderr, "[jit] x86 -> x86-64 JIT on: %u KB code pool at %p\n",
            (unsigned)(bytes >> 10), base);
#else
    fprintf(stderr, "[jit] x86 -> PowerPC JIT on: %u KB code pool at %p%s\n", (unsigned)(bytes >> 10), base,
            (jit_options & JIT_OPT_X87_HYBRID) ? ", hybrid VMX/FPR x87 (RECOMP_JIT_FAST_FP=3)"
          : (jit_options & JIT_OPT_X87_VMX) ? ", fast FP + VMX x87 (RECOMP_JIT_FAST_FP=2)"
          : (jit_options & JIT_OPT_FAST_FP) ? ", fast FP (RECOMP_JIT_FAST_FP=1)" : "");
#endif
}

/* ── Critical-section fast path (RECOMP_CS_MODE=guest) ──────
 * The same as the PS4 native loader's (native_cpu.c, cs_emit_enter/leave):
 * RtlEnterCriticalSection and RtlLeaveCriticalSection on a guest-bytes lock
 * that is free, or already this thread's, or released with nobody waiting,
 * are done here on the guest's RTL_CRITICAL_SECTION and the guest goes on
 * without leaving the run loop -- no bridge call, no JIT lock handoff.
 * Anything else (a wait, a wake, an unannounced lock) goes to the kernel as
 * before. Byte for byte what kernel_rtl.c's guest mode does on those paths;
 * the owner is the same g_fs_base it uses. */
unsigned xbox_kernel_slot_ordinal(int slot);
int xbox_cs_guest_mode(void);
static int s_cs_fast = -1;
static uint32_t s_cs_enter_slot = ~0u, s_cs_leave_slot = ~0u;
#if defined(__XSDK__)
static uint32_t s_qpc_slot = ~0u, s_qpf_slot = ~0u, s_qst_slot = ~0u;
#endif

#if defined(__XSDK__)
static void cs_fast_setup(void)
{
    uint32_t i;
    const char *e = getenv("RECOMP_CS_FAST");
    for (i = 0; i < 512; i++) {
        unsigned o = xbox_kernel_slot_ordinal((int)i);
        if (o == 277) s_cs_enter_slot = i;
        if (o == 294) s_cs_leave_slot = i;
        if (o == 126) s_qpc_slot = i;
        if (o == 127) s_qpf_slot = i;
        if (o == 128) s_qst_slot = i;
    }
    if (!xbox_cs_guest_mode() || (e && e[0] == '0')) {
        s_cs_enter_slot = s_cs_leave_slot = ~0u;
    }
    s_cs_fast = 1;
    fprintf(stderr, "[interp] fast kcall path on (cs %u/%u, clock %u/%u/%u)\n",
            s_cs_enter_slot, s_cs_leave_slot, s_qpc_slot, s_qpf_slot, s_qst_slot);
}
#else
static void cs_fast_setup(void)
{
    uint32_t i;
    const char *e = getenv("RECOMP_CS_FAST");
    if (!xbox_cs_guest_mode() || (e && e[0] == '0')) {
        s_cs_fast = 0;
        return;
    }
    for (i = 0; i < 512; i++) {
        unsigned o = xbox_kernel_slot_ordinal((int)i);
        if (o == 277) s_cs_enter_slot = i;
        if (o == 294) s_cs_leave_slot = i;
    }
    s_cs_fast = 1;
    fprintf(stderr, "[interp] critical-section fast path on (slots %u/%u)\n",
            s_cs_enter_slot, s_cs_leave_slot);
}
#endif

/* 1: done, the guest continues at its return address. */
static int cs_fast(X86 *c)
{
    uint32_t slot, esp, va, me;
    uint8_t *g, *lock, *rec, *owner;
    if (c->eip < INTERP_KWIN_BASE || c->eip == INTERP_RETURN_VA)
        return 0;
    if (s_cs_fast < 0)
        cs_fast_setup();
    if (!s_cs_fast)
        return 0;
    slot = (c->eip - INTERP_KWIN_BASE) / 4u;
#if defined(__XSDK__)
    /* KeQuerySystemTime / KeQueryPerformanceCounter / -Frequency answered here */
    if (slot == s_qst_slot) {
        LARGE_INTEGER li;
        esp = c->r[X86_ESP];
        va = G32(esp + 4);
        if (va < 0x10000u || va >= 0xF0000000u)
            return 0;
        xbox_KeQuerySystemTime(&li);
        {
            uint64_t v = (uint64_t)li.QuadPart;
            uint8_t *p = (uint8_t *)XBOX_VA8(va);
            xbox_st_le32(p, (uint32_t)v);
            xbox_st_le32(p + 4, (uint32_t)(v >> 32));
        }
        c->r[X86_EAX] = 0;
        c->eip = G32(esp);
        c->r[X86_ESP] = esp + 8;
        return 1;
    }
    if (slot == s_qpc_slot || slot == s_qpf_slot) {
        LARGE_INTEGER li = slot == s_qpc_slot
                         ? xbox_KeQueryPerformanceCounter()
                         : xbox_KeQueryPerformanceFrequency();
        esp = c->r[X86_ESP];
        c->r[X86_EAX] = (uint32_t)li.LowPart;
        c->r[X86_EDX] = (uint32_t)li.HighPart;
        c->eip = G32(esp);
        c->r[X86_ESP] = esp + 4;
        return 1;
    }
#endif
    if (slot != s_cs_enter_slot && slot != s_cs_leave_slot)
        return 0;
    me = g_fs_base;
    esp = c->r[X86_ESP];
    va = G32(esp + 4);
    if (!me || va < 0x10000u || va >= 0xF0000000u)
        return 0;
    g = (uint8_t *)XBOX_VA8(va);
    if (xbox_le32(g) != 0x00040001u)                /* CS_GUEST_MARKER */
        return 0;
    lock = g + 0x10; rec = g + 0x14; owner = g + 0x18;
    if (slot == s_cs_enter_slot) {
        if (xbox_atomic_cas32(lock, 0xFFFFFFFFu, 0) == 0xFFFFFFFFu) {
            xbox_st_le32(owner, me);
            xbox_st_le32(rec, 1);
        } else if (xbox_le32(owner) == me) {
            xbox_atomic_add32(lock, 1);
            xbox_st_le32(rec, xbox_le32(rec) + 1);
        } else {
            return 0;                               /* contended: wait in the kernel */
        }
    } else {
        uint32_t n;
        if (xbox_le32(owner) != me)
            return 0;
        n = xbox_le32(rec);
        if (n > 1) {
            xbox_st_le32(rec, n - 1);
            xbox_atomic_add32(lock, 0xFFFFFFFFu);
        } else if (n == 1) {
            xbox_st_le32(owner, 0);
            xbox_st_le32(rec, 0);
            if (xbox_atomic_cas32(lock, 0, 0xFFFFFFFFu) != 0) {
                xbox_st_le32(owner, me);            /* a waiter: the kernel wakes it */
                xbox_st_le32(rec, 1);
                return 0;
            }
        } else {
            return 0;
        }
    }
    c->eip = G32(esp);
    c->r[X86_ESP] = esp + 8;                        /* return address + the argument */
    return 1;
}

#if defined(__XSDK__)
/* The kernel calls cs_fast answers (the time, uncontended critical
 * sections), as JIT hooks on their thunks: answered without leaving the
 * JIT, which costs a full save and restore of the guest state. One title
 * asks for the time ~100k times a second. RECOMP_JIT_KHOOKS=0: off. */
static int hk_kernel_fast(X86 *c, void *user)
{
    c->eip = (uint32_t)(uintptr_t)user;
    return cs_fast(c);
}
static void jit_kernel_fast_hooks(void)
{
    const char *e = getenv("RECOMP_JIT_KHOOKS");
    unsigned slots[5], i, n = 0;
    if (e && atoi(e) == 0)
        return;
    if (s_cs_fast < 0)
        cs_fast_setup();
    if (!s_cs_fast)
        return;
    slots[n++] = s_qst_slot;
    slots[n++] = s_qpc_slot;
    slots[n++] = s_qpf_slot;
    slots[n++] = s_cs_enter_slot;
    slots[n++] = s_cs_leave_slot;
    for (i = 0; i < n; i++) {
        uint32_t va;
        if (slots[i] == ~0u)
            continue;
        va = INTERP_KWIN_BASE + slots[i] * 4u;
        jit_hook_add(va, hk_kernel_fast, (void *)(uintptr_t)va);
    }
    fprintf(stderr, "[jit] kernel fast calls run in the JIT (RECOMP_JIT_KHOOKS)\n");
}
#endif

static void stall_where(X86 *c, int where);
static uint64_t stall_now(void);
static void stall_hold(X86 *c, uint64_t ns);
static void stall_wait(X86 *c, uint64_t ns);
static void stall_budget_eip(X86 *c, uint64_t ns);

/* This thread's time waiting for and holding the JIT lock, and slices. */
static __thread uint64_t t_wait_ns, t_hold_ns, t_slices;

static int s_stall_prof_on = -1;
#if defined(__XSDK__)
static int stall_prof_enabled(void)
{
    if (s_stall_prof_on < 0) {
        const char *a = getenv("RECOMP_STALL_PROF");
        const char *b = getenv("RECOMP_ISR_STATS");
        const char *c = getenv("RECOMP_SAMPLE_PROF");
        const char *d = getenv("RECOMP_INTERP_STATS");
        s_stall_prof_on = (a && a[0] == '1') || (b && b[0] == '1')
                       || (c && c[0] && strcmp(c, "0") != 0)
                       || (d && atoi(d) != 0);
    }
    return s_stall_prof_on;
}
#else
static int stall_prof_enabled(void)
{
    if (s_stall_prof_on < 0) {
        const char *a = getenv("RECOMP_STALL_PROF");
        const char *b = getenv("RECOMP_ISR_STATS");
        s_stall_prof_on = (a && a[0] == '1') || (b && b[0] == '1');
    }
    return s_stall_prof_on;
}
#endif

#if defined(__XSDK__)
static X86Stop run_slice(X86 *c, uint64_t n)
{
    X86Stop s;
    unsigned k = 0;
    if (!s_jit)
        return x86_run(c, n);
    if (!stall_prof_enabled()) {
        jit_acquire();
        do s = jit_run(c, n);
        while (s == X86_STOP_KERNEL && ++k < 256 && cs_fast(c));
        return s;
    }
    stall_where(c, 1);
    {
        uint64_t w0 = stall_now(), t0;
        jit_acquire();
        stall_where(c, 4);
        t0 = stall_now();
        do s = jit_run(c, n);
        while (s == X86_STOP_KERNEL && ++k < 256 && cs_fast(c));
        stall_hold(c, stall_now() - t0);
        t_wait_ns += t0 - w0;
        stall_wait(c, t0 - w0);
        if (s == X86_STOP_BUDGET)
            stall_budget_eip(c, stall_now() - t0);
        t_hold_ns += stall_now() - t0;
        t_slices++;
    }
    stall_where(c, 0);
    return s;
}
#else
static X86Stop run_slice(X86 *c, uint64_t n)
{
    X86Stop s;
    if (!s_jit)
        return x86_run(c, n);
#if defined(__ORBIS__)
    if (!stall_prof_enabled()) {
        jit_acquire();
        return jit_run(c, n);
    }
    stall_where(c, 1);
    {
        uint64_t w0 = stall_now(), t0;
        jit_acquire();
        stall_where(c, 4);
        t0 = stall_now();
        s = jit_run(c, n);
        stall_hold(c, stall_now() - t0);
        t_wait_ns += t0 - w0;
        stall_wait(c, t0 - w0);
        if (s == X86_STOP_BUDGET)
            stall_budget_eip(c, stall_now() - t0);
        t_hold_ns += stall_now() - t0;
        t_slices++;
    }
    stall_where(c, 0);
    return s;
#else
    stall_where(c, 1);
    {
        uint64_t w0 = stall_now(), t0;
        jit_lock();
        stall_where(c, 4);
        t0 = stall_now();
        {
            unsigned k = 0;
            do s = jit_run(c, n);
            while (s == X86_STOP_KERNEL && ++k < 256 && cs_fast(c));
        }
        stall_hold(c, stall_now() - t0);
        t_wait_ns += t0 - w0;
        stall_wait(c, t0 - w0);
        if (s == X86_STOP_BUDGET)
            stall_budget_eip(c, stall_now() - t0);
        t_hold_ns += stall_now() - t0;
        t_slices++;
    }
    stall_where(c, 0);
    if (s == X86_STOP_BUDGET
        || (s == X86_STOP_KERNEL && c->eip >= INTERP_KWIN_BASE
            && c->eip != INTERP_RETURN_VA    /* a callback done: often for good */
            && !xbox_KernelSlotMayBlock((c->eip - INTERP_KWIN_BASE) / 4u))) {
        jit_unlock_turn(1);
        return s;
    }
    jit_unlock_turn(0);
    return s;
#endif
}
#endif
#else
#define run_slice x86_run
#endif

/* RECOMP_SAMPLE_PROF (sp_reporter): kernel calls by thunk slot */
#define SP_KSLOTS 512
static volatile uint32_t s_sp_kcount[SP_KSLOTS];
static volatile uint32_t s_sp_lock[3][2];   /* JIT lock state x anyone waiting */
static int s_sp_on;

typedef struct InterpThread InterpThread;
struct InterpThread {
    X86 cpu;
    /* RECOMP_STALL_PROF: where this thread is, for the sampler (stall_sampler) */
    volatile int where;              /* 0 guest code, 1 waiting for the JIT, 2 kernel call */
    volatile uint32_t kslot;         /* the kernel call's thunk slot */
    int sid;                         /* index in s_sthreads */
    uint32_t first_va;               /* the first guest routine it called */
    uint64_t stat_t0, stat_i0;       /* RECOMP_INTERP_STATS */
    uint32_t stat_eips[8];
    unsigned stat_n, stat_kcalls;
    uint32_t stat_gpu[2][20];        /* GPU thread state at each sample: all, spinning */
    int depth;
    uint32_t entry_esp[MAX_DEPTH];   /* guest esp at each nested interp_call */
    jmp_buf *level[MAX_DEPTH];       /* to unwind a call that never returns */
    uint32_t unwind_to;              /* depth a longjmp is unwinding to */
};
static void stall_register(InterpThread *t);
/* cpu is the first member: the thread from its X86 */
static void stall_where(X86 *c, int where) { ((InterpThread *)c)->where = where; }
/* the longest single hold of the JIT lock since the last stall report */
static volatile uint64_t s_hold_max;
static volatile int s_hold_sid = -1;
static unsigned s_holds_5ms;
static uint64_t stall_now(void)
{
#if defined(__XSDK__)
    extern uint64_t xbox_HostNowNs(void);
    return xbox_HostNowNs();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}
static uint64_t s_hold_tot[16], s_hold_n[16], s_wait_tot[16], s_win0;
/* The eip at each slice that ran out of budget: a sample per INTERP_SLICE
 * instructions, exact where the sampler's eip (stale inside chained JIT
 * code) is not. */
#define BEIP_RING 65536
static struct { uint64_t t; uint32_t eip, us; int sid; } s_beip[BEIP_RING];
static volatile uint32_t s_beip_head;
static int s_beip_on = -1;
static void stall_budget_eip(X86 *c, uint64_t ns)
{
    uint32_t h;
    if (s_beip_on < 0) {
        const char *e = getenv("RECOMP_STALL_PROF");
        s_beip_on = e && e[0] == '1';
    }
    if (!s_beip_on)
        return;
    h = __sync_fetch_and_add(&s_beip_head, 1) & (BEIP_RING - 1);
    s_beip[h].t = stall_now();
    s_beip[h].eip = c->eip;
    s_beip[h].sid = ((InterpThread *)c)->sid;
    s_beip[h].us = (uint32_t)(ns / 1000);
}
static void stall_wait(X86 *c, uint64_t ns)
{
    int sid = ((InterpThread *)c)->sid;
    if (sid >= 0 && sid < 16) s_wait_tot[sid] += ns;
}
static void stall_hold(X86 *c, uint64_t ns)
{
    int sid = ((InterpThread *)c)->sid;
    if (sid >= 0 && sid < 16) { s_hold_tot[sid] += ns; s_hold_n[sid]++; }
    if (ns > 5000000ull) s_holds_5ms++;
    if (ns > s_hold_max) { s_hold_max = ns; s_hold_sid = ((InterpThread *)c)->sid; }
}

static Guest s_guest;
static int s_stats;
static __thread InterpThread *t_self;

/* ── Guest hooks ─────────────────────────────────────────── */

static int g_mmio_rd(void *user, uint32_t va, int sz, uint32_t *out)
{
    uint64_t v;
    (void)user;
    if (!xbox_MmioRead(va, sz, &v))
        return 0;
    *out = (uint32_t)v;
    return 1;
}

static int g_mmio_wr(void *user, uint32_t va, int sz, uint32_t val)
{
    (void)user;
    return xbox_MmioWrite(va, sz, val);
}

/* The console's 733.33 MHz counter, on the host's monotonic clock (what
 * native mode's rdtsc trap answers). */
static uint64_t guest_tsc(void *user)
{
    struct timespec ts;
    (void)user;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 733333333ull
         + (uint64_t)ts.tv_nsec * 733333333ull / 1000000000ull;
}

/* See io_in8 in native_cpu.c: 0x80C0 bit 5 is the video field. */
static uint32_t guest_io_in(void *user, uint32_t port, int size)
{
    (void)user;
    if (size == 1 && port == 0x80C0)
        return (xbox_VblankCount() & 1u) << 5;
    return 0;
}

/* The TIB this thread's guest code sees through fs: (see native_cpu.c). */
static uint32_t guest_tib(void)
{
    return g_fs_base == XBOX_TIB_MAIN ? g_xbox_tib_main : g_fs_base;
}

static InterpThread *self(void)
{
    InterpThread *t = t_self;
    if (t)
        return t;
    {
        /* 16-aligned (X86's xmm: the 360 JIT keeps them in VMX registers);
         * never freed, like the rest of a thread's state */
        char *raw = (char *)calloc(1, sizeof *t + 15);
        t = raw ? (InterpThread *)(((uintptr_t)raw + 15) & ~(uintptr_t)15) : NULL;
    }
    if (!t) {
        fprintf(stderr, "[interp] out of memory for thread state\n");
        abort();
    }
    x86_init(&t->cpu, &s_guest);
    t->cpu.kernel_base = INTERP_KWIN_BASE;
    t->cpu.kernel_size = INTERP_KWIN_SIZE;
    t->cpu.rdtsc = guest_tsc;
    t->cpu.io_in = guest_io_in;
    t->cpu.fcw = 0x027F;            /* XDK CRT: 53-bit precision, masked */
    t->cpu.mxcsr = 0x1F80;
    t_self = t;
    stall_register(t);
    return t;
}

/* ── Diagnostics ─────────────────────────────────────────── */

static void report_stop(const X86 *c, const char *why)
{
    static volatile int reported;
    int i;
    if (__atomic_exchange_n(&reported, 1, __ATOMIC_SEQ_CST))
        return;
    fprintf(stderr, "[CRASH] %s in guest code at eip=0x%08X (stop %s, info 0x%X, address 0x%08X)\n",
            why, c->stop_eip, x86_stop_name(c->stop), c->stop_info, c->fault_addr);
#if defined(__XSDK__) || defined(__ORBIS__)
    if (s_jit)
        jit_debug_dump(jit_dump_line);
#endif
    fprintf(stderr, "  eax=%08X ecx=%08X edx=%08X ebx=%08X\n"
                    "  esp=%08X ebp=%08X esi=%08X edi=%08X eflags=%08X fs=%08X\n",
            c->r[X86_EAX], c->r[X86_ECX], c->r[X86_EDX], c->r[X86_EBX],
            c->r[X86_ESP], c->r[X86_EBP], c->r[X86_ESI], c->r[X86_EDI],
            c->eflags, c->fs_base);
    if (c->stop_eip >= 0x10000u && c->stop_eip < 0xF0000000u) {
        fprintf(stderr, "  code:");
        for (i = 0; i < 12; i++)
            fprintf(stderr, " %02X", *XBOX_VA8(c->stop_eip + i));
        fprintf(stderr, "\n");
    }
    if (c->r[X86_ESP] >= 0x10000u && c->r[X86_ESP] < 0xF0000000u) {
        fprintf(stderr, "  stack:");
        for (i = 0; i < 12; i++)
            fprintf(stderr, " %08X", G32(c->r[X86_ESP] + i * 4));
        fprintf(stderr, "\n");
    }
    fflush(stderr);
}

/* int 2Dh, the NT debug service (see emulate_privileged in native_cpu.c). */
static void debug_service(X86 *c)
{
    uint32_t eip = c->stop_eip;
    if (c->r[X86_EAX] == 1 && c->r[X86_ECX] >= 0x10000u) {
        const char *s = (const char *)XBOX_VA8(c->r[X86_ECX]);
        uint32_t n = c->r[X86_EDX] & 0xFFFF, i;
        const uint16_t hdr[2] = { xbox_le16(s), xbox_le16(s + 2) };   /* ANSI_STRING lengths */
        uint32_t buf = xbox_le32((const void *)((s + 4)));
        char line[512];
        if (hdr[0] && hdr[0] <= hdr[1] && buf >= 0x10000u && buf < 0xF0000000u) {
            s = (const char *)XBOX_VA8(buf);
            n = hdr[0];
        }
        if (n >= sizeof line) n = sizeof line - 1;
        for (i = 0; i < n; i++)
            line[i] = (s[i] == '\n' || s[i] == '\r' || (unsigned char)s[i] >= 0x20) ? s[i] : '.';
        while (i && (line[i - 1] == '\n' || line[i - 1] == '\r')) i--;
        line[i] = 0;
        fprintf(stderr, "[DbgPrint] %s\n", line);
    }
    c->r[X86_EAX] = 0;
    c->eip = eip + (*XBOX_VA8(eip + 2) == 0xCC ? 3 : 2);
}

/* ── Kernel calls ────────────────────────────────────────── */

static void kernel_call(InterpThread *t)
{
    X86 *c = &t->cpu;
    uint32_t slot_va = c->eip;
    uint32_t ret = G32(c->r[X86_ESP]);
    uint32_t ebx = c->r[X86_EBX], esi = c->r[X86_ESI];
    uint32_t edi = c->r[X86_EDI], ebp = c->r[X86_EBP];
    recomp_func_t fn;

    g_esp = c->r[X86_ESP];
    g_ecx = c->r[X86_ECX]; g_edx = c->r[X86_EDX]; g_ebx = ebx;
    g_esi = esi; g_edi = edi; g_ebp = ebp;
    g_eax = 0;
    fn = recomp_lookup_kernel(slot_va);
    t->kslot = (slot_va - 0xFE000000u) / 4u;
    t->where = 2;
    if (s_sp_on && t->kslot < SP_KSLOTS)
        __sync_fetch_and_add(&s_sp_kcount[t->kslot], 1);
    if (fn) {
        fn();
    } else {
        fprintf(stderr, "[interp] call into the kernel window at 0x%08X: no export\n", slot_va);
        g_esp += 4;
    }
    t->where = 0;
    if (t->depth == 1 && w32_SuspendPending() && xbox_IrqlIsPassive()) {
#if defined(__XSDK__) || defined(__ORBIS__)
        jit_release(0);
#endif
        w32_SuspendPark();
    }
    c->r[X86_EAX] = g_eax;
    c->r[X86_EDX] = g_edx;
    c->r[X86_ECX] = g_ecx;
    c->r[X86_EBX] = ebx; c->r[X86_ESI] = esi;
    c->r[X86_EDI] = edi; c->r[X86_EBP] = ebp;
    c->r[X86_ESP] = g_esp;      /* past the return address and stdcall args */
    c->eip = ret;
    c->fs_base = guest_tib();   /* the bridge may have set up this thread's TIB */
}

/* A nested call that will never return (see native_kernel_call): an
 * exception handler the kernel called finished by jumping into a frame of an
 * outer level. Hand the guest state to the outermost level it is now inside
 * and drop the host frames in between. */
static void maybe_unwind(InterpThread *t)
{
    uint32_t esp = t->cpu.r[X86_ESP];
    int d = t->depth;
    while (d > 1 && d <= MAX_DEPTH) {
        uint32_t e = t->entry_esp[d - 1];
        if (!(esp > e && esp - e < 0x100000u))
            break;
        d--;
    }
    if (d != t->depth) {
#if defined(__XSDK__) || defined(__ORBIS__)
        jit_release(0);
#endif
        t->unwind_to = (uint32_t)d;
        longjmp(*t->level[d - 1], 1);
    }
}

/* ── Guest calls (recomp ABI in, interpreter out) ─────────── */

static uint64_t now_ns(void)
{
#if defined(__XSDK__)
    extern uint64_t xbox_HostNowNs(void);
    return xbox_HostNowNs();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

/* RECOMP_STALL_PROF=1: a thread samples every guest thread's state each
 * millisecond into a ring; xbox_stall_report (called by the Vulkan back end
 * for a frame that ran long) prints what the guest was doing meanwhile. */
#define STALL_THREADS 32
#define STALL_RING 65536
typedef struct { uint64_t t; uint32_t eip, kslot; uint8_t sid, where, gpu; } StallSample;
static InterpThread *s_sthreads[STALL_THREADS];
static int s_nsthreads;
static StallSample *s_sring;
static volatile uint32_t s_shead;
#if defined(__XSDK__) || defined(__ORBIS__)
extern volatile int g_jit_translating __attribute__((weak));
#endif

static void *stall_sampler(void *arg)
{
    (void)arg;
    for (;;) {
        struct timespec d = { 0, 1000000 };
        uint64_t now = now_ns();
        int i, n = s_nsthreads;
        for (i = 0; i < n; i++) {
            InterpThread *t = s_sthreads[i];
            StallSample *e = &s_sring[s_shead++ & (STALL_RING - 1)];
            int w = t->where;
#if defined(__XSDK__) || defined(__ORBIS__)
            if (w == 4 && &g_jit_translating && g_jit_translating)
                w = 3;              /* translating (or another thread is, while this one runs) */
#endif
            e->t = now; e->sid = (uint8_t)i; e->where = (uint8_t)w;
            e->kslot = t->kslot; e->eip = t->cpu.eip;
            { extern volatile int g_nv2a_gpu_state; int g = g_nv2a_gpu_state; e->gpu = (uint8_t)(g < 0 ? 0 : g > 31 ? 31 : g); }
        }
#if defined(__XSDK__) || defined(__ORBIS__)
        if (s_sp_on) {
            int st = s_jl_state;
            __sync_fetch_and_add(&s_sp_lock[st >= 0 && st < 3 ? st : 0][s_jit_waiters > 0], 1);
        }
#endif
        nanosleep(&d, NULL);
    }
    return NULL;
}

/* For the kernel's ISR/DPC statistics (RECOMP_ISR_STATS): this thread's
 * guest instructions, and the JIT's interpreted instructions, slow-path and
 * MMIO accesses so far. */
void xbox_guest_counters(uint64_t out[4])
{
    InterpThread *t = t_self;
    (void)t;
#if defined(__XSDK__) || defined(__ORBIS__)
    out[0] = t_slices;
    out[1] = t_wait_ns;
    out[2] = t_hold_ns;
    out[3] = g_jit_stats.mmio;
#else
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

#if defined(__XSDK__)
void xbox_stall_report(double t0_s, double t1_s)
{
    uint64_t a = (uint64_t)(t0_s * 1e9), b = (uint64_t)(t1_s * 1e9);
    uint32_t head = s_shead, i, k;
    /* per thread: counts of guest / jit wait / translating, and kernel slots */
    struct { unsigned n[4]; uint32_t ks[8], kc[8], eip[4]; unsigned ne; } h[STALL_THREADS];
    unsigned gpu[32];
    if (!s_sring)
        return;
    memset(h, 0, sizeof h);
    memset(gpu, 0, sizeof gpu);
    for (i = 0; i < STALL_RING && i < head; i++) {
        const StallSample *e = &s_sring[(head - 1 - i) & (STALL_RING - 1)];
        if (e->t < a) break;
        if (e->t > b || e->sid >= STALL_THREADS) continue;
        if (e->sid == 0) gpu[e->gpu]++;
        if (e->where == 2) {
            for (k = 0; k < 8 && h[e->sid].kc[k] && h[e->sid].ks[k] != e->kslot; k++) ;
            if (k < 8) { h[e->sid].ks[k] = e->kslot; h[e->sid].kc[k]++; }
        } else {
            h[e->sid].n[e->where == 4 ? 2 : e->where & 3]++;
            if (e->where == 4 && h[e->sid].ne < 4) h[e->sid].eip[h[e->sid].ne++] = e->eip;
        }
    }
    {
        char out[2048];
        int pos = 0;
#define STALL_ADD(...) do { \
    if (pos < (int)sizeof out - 1) { \
        int w_ = snprintf(out + pos, sizeof out - (size_t)pos, __VA_ARGS__); \
        if (w_ > 0) pos += (w_ < (int)sizeof out - 1 - pos) ? w_ : (int)sizeof out - 1 - pos; \
    } \
} while (0)
        STALL_ADD("[stall] %.0f ms frame: longest JIT hold %.1f ms by t%d, holds over 5 ms %u",
                  (t1_s - t0_s) * 1e3, s_hold_max / 1e6, s_hold_sid, s_holds_5ms);
        s_hold_max = 0; s_hold_sid = -1; s_holds_5ms = 0;
        {
            uint64_t now = stall_now();
            STALL_ADD(" | window %.0f ms", s_win0 ? (now - s_win0) / 1e6 : 0.0);
            s_win0 = now;
        }
        {
            /* the main thread's slices in the window, by 256-byte region */
            enum { NB = 64 };
            uint32_t key[NB], cnt[NB], tot = 0, j, n = 0, head2 = s_beip_head;
            for (j = 0; j < BEIP_RING && j < head2; j++) {
                uint32_t q = (head2 - 1 - j) & (BEIP_RING - 1), kk;
                if (s_beip[q].t < a) break;
                if (s_beip[q].t > b || s_beip[q].sid != 0) continue;
                kk = s_beip[q].eip & ~0xFFu;
                tot++;
                for (k = 0; k < n && key[k] != kk; k++) ;
                if (k == n && n < NB) { key[n] = kk; cnt[n++] = 0; }
                if (k < n) cnt[k] += s_beip[q].us;
            }
            STALL_ADD(" | t0 slices %u, ms by region:", tot);
            for (j = 0; j < 12 && n; j++) {
                uint32_t best = 0;
                for (k = 1; k < n; k++) if (cnt[k] > cnt[best]) best = k;
                if (!cnt[best]) break;
                STALL_ADD(" %08X:%u", key[best], cnt[best] / 1000);
                cnt[best] = 0;
            }
        }
        STALL_ADD(" | gpu");
        for (k = 0; k < 32; k++)
            if (gpu[k]) STALL_ADD(" s%u:%u", k, gpu[k]);
        for (i = 0; i < (uint32_t)s_nsthreads && i < STALL_THREADS; i++) {
            unsigned tot = h[i].n[0] + h[i].n[1] + h[i].n[2] + h[i].n[3];
            for (k = 0; k < 8; k++) tot += h[i].kc[k];
            if (!tot) continue;
            if (i < 16) {
                STALL_ADD(" | t%u held %.0f ms in %llu, waited %.0f ms", i, s_hold_tot[i] / 1e6, (unsigned long long)s_hold_n[i], s_wait_tot[i] / 1e6);
                s_hold_tot[i] = s_hold_n[i] = s_wait_tot[i] = 0;
            }
            STALL_ADD(" (%08X) jit %u other %u jitwait %u xlate %u", s_sthreads[i]->first_va, h[i].n[2], h[i].n[0], h[i].n[1], h[i].n[3]);
            for (k = 0; k < 8 && h[i].kc[k]; k++)
                STALL_ADD(" k%u:%u", h[i].ks[k], h[i].kc[k]);
            if (h[i].ne) STALL_ADD(" eip %08X", h[i].eip[0]);
        }
        STALL_ADD("\n");
#undef STALL_ADD
        fwrite(out, 1, (size_t)pos, stderr);
    }
}
#else
void xbox_stall_report(double t0_s, double t1_s)
{
    uint64_t a = (uint64_t)(t0_s * 1e9), b = (uint64_t)(t1_s * 1e9);
    uint32_t head = s_shead, i, k;
    /* per thread: counts of guest / jit wait / translating, and kernel slots */
    struct { unsigned n[4]; uint32_t ks[8], kc[8], eip[4]; unsigned ne; } h[STALL_THREADS];
    unsigned gpu[32];
    if (!s_sring)
        return;
    memset(h, 0, sizeof h);
    memset(gpu, 0, sizeof gpu);
    for (i = 0; i < STALL_RING && i < head; i++) {
        const StallSample *e = &s_sring[(head - 1 - i) & (STALL_RING - 1)];
        if (e->t < a) break;
        if (e->t > b || e->sid >= STALL_THREADS) continue;
        if (e->sid == 0) gpu[e->gpu]++;
        if (e->where == 2) {
            for (k = 0; k < 8 && h[e->sid].kc[k] && h[e->sid].ks[k] != e->kslot; k++) ;
            if (k < 8) { h[e->sid].ks[k] = e->kslot; h[e->sid].kc[k]++; }
        } else {
            h[e->sid].n[e->where == 4 ? 2 : e->where & 3]++;
            if (e->where == 4 && h[e->sid].ne < 4) h[e->sid].eip[h[e->sid].ne++] = e->eip;
        }
    }
    fprintf(stderr, "[stall] %.0f ms frame: longest JIT hold %.1f ms by t%d, holds over 5 ms %u",
            (t1_s - t0_s) * 1e3, s_hold_max / 1e6, s_hold_sid, s_holds_5ms);
    s_hold_max = 0; s_hold_sid = -1; s_holds_5ms = 0;
    {
        uint64_t now = stall_now();
        fprintf(stderr, " | window %.0f ms", s_win0 ? (now - s_win0) / 1e6 : 0.0);
        s_win0 = now;
    }
    {
        /* the main thread's slices in the window, by 256-byte region */
        enum { NB = 64 };
        uint32_t key[NB], cnt[NB], tot = 0, j, n = 0, head2 = s_beip_head;
        for (j = 0; j < BEIP_RING && j < head2; j++) {
            uint32_t q = (head2 - 1 - j) & (BEIP_RING - 1), kk;
            if (s_beip[q].t < a) break;
            if (s_beip[q].t > b || s_beip[q].sid != 0) continue;
            kk = s_beip[q].eip & ~0xFFu;
            tot++;
            for (k = 0; k < n && key[k] != kk; k++) ;
            if (k == n && n < NB) { key[n] = kk; cnt[n++] = 0; }
            if (k < n) cnt[k] += s_beip[q].us;
        }
        fprintf(stderr, " | t0 slices %u, ms by region:", tot);
        for (j = 0; j < 12 && n; j++) {
            uint32_t best = 0;
            for (k = 1; k < n; k++) if (cnt[k] > cnt[best]) best = k;
            if (!cnt[best]) break;
            fprintf(stderr, " %08X:%u", key[best], cnt[best] / 1000);
            cnt[best] = 0;
        }
    }
    fprintf(stderr, " | gpu");
    for (k = 0; k < 32; k++)
        if (gpu[k]) fprintf(stderr, " s%u:%u", k, gpu[k]);
    for (i = 0; i < (uint32_t)s_nsthreads && i < STALL_THREADS; i++) {
        unsigned tot = h[i].n[0] + h[i].n[1] + h[i].n[2] + h[i].n[3];
        for (k = 0; k < 8; k++) tot += h[i].kc[k];
        if (!tot) continue;
        if (i < 16) {
            fprintf(stderr, " | t%u held %.0f ms in %llu, waited %.0f ms", i, s_hold_tot[i] / 1e6, (unsigned long long)s_hold_n[i], s_wait_tot[i] / 1e6);
            s_hold_tot[i] = s_hold_n[i] = s_wait_tot[i] = 0;
        }
        fprintf(stderr, " (%08X) jit %u other %u jitwait %u xlate %u", s_sthreads[i]->first_va, h[i].n[2], h[i].n[0], h[i].n[1], h[i].n[3]);
        for (k = 0; k < 8 && h[i].kc[k]; k++)
            fprintf(stderr, " k%u:%u", h[i].ks[k], h[i].kc[k]);
        if (h[i].ne) fprintf(stderr, " eip %08X", h[i].eip[0]);
    }
    fprintf(stderr, "\n");
}
#endif

/* ── RECOMP_SAMPLE_PROF: where the time goes, every 10 s ─────
 *
 * The same switch and [SPROF] lines as the PS4 native loader's, from the
 * stall sampler's ring: every guest thread is sampled each millisecond, so
 * this is wall time -- a thread blocked in KeWaitForSingleObject shows up
 * there, which is the point. Per thread: share in guest code, JIT code,
 * waiting for the JIT, translating, and in kernel calls by ordinal; the
 * hottest guest EIPs; and kernel calls per second by ordinal. */
unsigned xbox_kernel_slot_ordinal(int slot);

static void *sp_reporter(void *arg)
{
    enum { NE = 4096 };
    static uint32_t ekey[NE], ecnt[NE];
    uint32_t last = 0;
    uint64_t t_last = now_ns();
    (void)arg;
    for (;;) {
        struct timespec d = { 10, 0 };
        uint32_t head, i, k, total = 0;
        unsigned per[STALL_THREADS][5], kord[STALL_THREADS][6], kn[STALL_THREADS][6];
        uint64_t now;
        double secs;
        nanosleep(&d, NULL);
        head = s_shead;
        now = now_ns();
        secs = (now - t_last) / 1e9;
        t_last = now;
        memset(per, 0, sizeof per); memset(kord, 0, sizeof kord); memset(kn, 0, sizeof kn);
        memset(ekey, 0, sizeof ekey); memset(ecnt, 0, sizeof ecnt);
        if (head - last > STALL_RING)
            last = head - STALL_RING;
        for (i = last; i != head; i++) {
            const StallSample *e = &s_sring[i & (STALL_RING - 1)];
            unsigned w = e->where < 5 ? e->where : 0, sid = e->sid;
            if (sid >= STALL_THREADS)
                continue;
            total++;
            per[sid][w]++;
            if (w == 2) {
                unsigned ord = xbox_kernel_slot_ordinal((int)e->kslot);
                for (k = 0; k < 6 && kn[sid][k] && kord[sid][k] != ord; k++) ;
                if (k < 6) { kord[sid][k] = ord; kn[sid][k]++; }
            } else if (w == 0 || w == 4) {
                uint32_t h = (e->eip * 2654435761u) >> 20 & (NE - 1), j;
                for (j = 0; j < 16; j++, h = (h + 1) & (NE - 1))
                    if (ekey[h] == e->eip + 1 || !ekey[h]) { ekey[h] = e->eip + 1; ecnt[h]++; break; }
            }
        }
        last = head;
        if (!total)
            continue;
        fprintf(stderr, "[SPROF] %.1f s: %u samples over %d guest threads (wall time:"
                " each thread every ms)\n", secs, total, s_nsthreads);
        for (i = 0; i < (uint32_t)s_nsthreads && i < STALL_THREADS; i++) {
            unsigned n = per[i][0] + per[i][1] + per[i][2] + per[i][3] + per[i][4];
            if (!n)
                continue;
            fprintf(stderr, "[SPROF]  t%u (%08X): guest %.0f%% jit %.0f%% jitwait %.0f%%"
                    " xlate %.0f%% kernel %.0f%%", i, s_sthreads[i]->first_va,
                    100.0 * per[i][0] / n, 100.0 * per[i][4] / n, 100.0 * per[i][1] / n,
                    100.0 * per[i][3] / n, 100.0 * per[i][2] / n);
            for (k = 0; k < 6 && kn[i][k]; k++)
                fprintf(stderr, " ord%u=%.0f%%", kord[i][k], 100.0 * kn[i][k] / n);
            fprintf(stderr, "\n");
        }
        for (k = 0; k < 20; k++) {
            uint32_t best = 0, j;
            for (j = 1; j < NE; j++) if (ecnt[j] > ecnt[best]) best = j;
            if (!ecnt[best]) break;
            fprintf(stderr, "[SPROF]  title %08X %5.2f%%\n", ekey[best] - 1, 100.0 * ecnt[best] / total);
            ecnt[best] = 0;
        }
        {
            uint32_t kc[SP_KSLOTS], ksum = 0, j;
            for (j = 0; j < SP_KSLOTS; j++) { kc[j] = __sync_lock_test_and_set(&s_sp_kcount[j], 0); ksum += kc[j]; }
            fprintf(stderr, "[SPROF]  kernel calls: %u (%.0f/s)\n", ksum, ksum / secs);
            {
                uint32_t L[3][2], ls = 0, a, w;
                for (a = 0; a < 3; a++) for (w = 0; w < 2; w++) { L[a][w] = __sync_lock_test_and_set(&s_sp_lock[a][w], 0); ls += L[a][w]; }
                if (ls)
                    fprintf(stderr, "[SPROF]  JIT lock (wall): held %.0f%% (waiters %.0f%%), reserved %.0f%% (waiters %.0f%%),"
                            " free %.0f%% (waiters %.0f%%)\n",
                            100.0 * (L[1][0] + L[1][1]) / ls, 100.0 * L[1][1] / ls,
                            100.0 * (L[2][0] + L[2][1]) / ls, 100.0 * L[2][1] / ls,
                            100.0 * (L[0][0] + L[0][1]) / ls, 100.0 * L[0][1] / ls);
            }
            for (k = 0; k < 15; k++) {
                uint32_t best = 0;
                for (j = 1; j < SP_KSLOTS; j++) if (kc[j] > kc[best]) best = j;
                if (!kc[best]) break;
                fprintf(stderr, "[SPROF]  kcall ord %u: %u (%.0f/s)\n",
                        xbox_kernel_slot_ordinal((int)best), kc[best], kc[best] / secs);
                kc[best] = 0;
            }
        }
        fflush(stderr);
    }
    return NULL;
}

static void stall_register(InterpThread *t)
{
    static int on = -1;
    static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    if (on < 0) {
        const char *e = getenv("RECOMP_STALL_PROF");
        const char *sp = getenv("RECOMP_SAMPLE_PROF");
        s_sp_on = sp && sp[0] && strcmp(sp, "0") != 0;
        on = (e && e[0] == '1') || s_sp_on;
    }
    if (!on)
        return;
    pthread_mutex_lock(&m);
    if (!s_sring) {
        pthread_t th;
        s_sring = (StallSample *)calloc(STALL_RING, sizeof *s_sring);
        if (s_sring) {
            pthread_create(&th, NULL, stall_sampler, NULL);
            if (s_sp_on) {
                pthread_create(&th, NULL, sp_reporter, NULL);
                fprintf(stderr, "[SPROF] sampling every guest thread each ms, report every 10 s\n");
            }
        }
    }
    if (s_nsthreads < STALL_THREADS) {
        t->sid = s_nsthreads;
        s_sthreads[s_nsthreads] = t;
        s_nsthreads++;
    }
    pthread_mutex_unlock(&m);
}

static int s_trace;   /* RECOMP_INTERP_TRACE: instructions left to trace */

#if defined(__XSDK__)
static char   s_jrep_buf[8192];
static size_t s_jrep_len;
static void jit_buf_line(const char *line)
{
    size_t n = strlen(line);
    if (s_jrep_len + n + 1 < sizeof s_jrep_buf) {
        memcpy(s_jrep_buf + s_jrep_len, line, n);
        s_jrep_buf[s_jrep_len + n] = '\n';
        s_jrep_len += n + 1;
    }
}
static void stderr_write_chunked(const char *p, size_t n)
{
    size_t off = 0;
    while (off < n) {
        size_t lim = n - off > 1024 ? 1024 : n - off;
        size_t chunk = lim;
        if (off + lim < n) {
            size_t j = lim;
            while (j > 0 && p[off + j - 1] != '\n') j--;
            if (j > 0) chunk = j;
        }
        fwrite(p + off, 1, chunk, stderr);
        off += chunk;
    }
}
#endif

/* RECOMP_INTERP_STATS=1: every 2 s per thread, its speed and where it is. */
#if defined(__XSDK__)
static void stats_slice(InterpThread *t)
{
    uint64_t now;
    char out[1280];
    int pos = 0;
#if defined(__XSDK__) || defined(__ORBIS__)
    char *jcopy = NULL;
    size_t jlen = 0;
#endif
    {
        /* the GPU thread's state as this guest thread sees it (nv2a_backend.h) */
        extern volatile int g_nv2a_gpu_state;
        int st = g_nv2a_gpu_state;
        if (st < 0 || st >= 20) st = 19;
        t->stat_gpu[0][st]++;
        if (t->stat_n && t->stat_eips[(t->stat_n - 1) & 7] == t->cpu.eip)
            t->stat_gpu[1][st]++;
    }
    t->stat_eips[t->stat_n++ & 7] = t->cpu.eip;
    if ((t->stat_n & 63) != 0)
        return;
    now = now_ns();
    if (!t->stat_t0) {
        t->stat_t0 = now;
        t->stat_i0 = t->cpu.icount;
        return;
    }
    if (now - t->stat_t0 < 2000000000ull)
        return;
#define STAT_ADD(...) do { \
    if (pos < (int)sizeof out - 1) { \
        int w_ = snprintf(out + pos, sizeof out - (size_t)pos, __VA_ARGS__); \
        if (w_ > 0) pos += (w_ < (int)sizeof out - 1 - pos) ? w_ : (int)sizeof out - 1 - pos; \
    } \
} while (0)
    STAT_ADD("[interp] tid %d: %.1f MIPS, %u kernel calls, eips %08X %08X %08X %08X\n"
             "[interp]   eax %08X ecx %08X edx %08X ebx %08X esp %08X ebp %08X esi %08X edi %08X\n",
             (int)gettid(), (double)(t->cpu.icount - t->stat_i0) * 1000.0 / (double)(now - t->stat_t0),
             t->stat_kcalls, t->stat_eips[0], t->stat_eips[1], t->stat_eips[2], t->stat_eips[3],
             t->cpu.r[0], t->cpu.r[1], t->cpu.r[2], t->cpu.r[3],
             t->cpu.r[4], t->cpu.r[5], t->cpu.r[6], t->cpu.r[7]);
    {
        int k, i;
        for (k = 0; k < 2; k++) {
            STAT_ADD("[interp]   gpu state (%s):", k ? "guest spinning" : "all samples");
            for (i = 0; i < 20; i++)
                if (t->stat_gpu[k][i]) STAT_ADD(" %d=%u", i, t->stat_gpu[k][i]);
            STAT_ADD("\n");
        }
        memset(t->stat_gpu, 0, sizeof t->stat_gpu);
    }
#if defined(__XSDK__) || defined(__ORBIS__)
    if (s_jit) {
        STAT_ADD("[jit] %llu blocks, %llu insns translated / %llu interpreted, %llu entries, %llu flushes, %llu code writes, %llu refound, %llu hooks\n",
                 (unsigned long long)g_jit_stats.blocks, (unsigned long long)g_jit_stats.insns_jit,
                 (unsigned long long)g_jit_stats.insns_interp, (unsigned long long)g_jit_stats.enters,
                 (unsigned long long)g_jit_stats.flushes, (unsigned long long)g_jit_stats.smc,
                 (unsigned long long)g_jit_stats.refound, (unsigned long long)g_jit_stats.hooks);
        jit_acquire();
        s_jrep_len = 0;
        jit_report(jit_buf_line);
        if (s_jrep_len) {
            jcopy = (char *)malloc(s_jrep_len);
            if (jcopy) {
                memcpy(jcopy, s_jrep_buf, s_jrep_len);
                jlen = s_jrep_len;
            }
            s_jrep_len = 0;
        }
        /* Release the JIT lock before blocking on stderr/netlog I/O so other
         * guest threads (and audio) never stall behind stats logging. */
        jit_release(0);
    }
    stderr_write_chunked(out, (size_t)pos);
    if (jcopy) {
        stderr_write_chunked(jcopy, jlen);
        free(jcopy);
    }
#else
    fwrite(out, 1, (size_t)pos, stderr);
#endif
#undef STAT_ADD
    t->stat_t0 = now;
    t->stat_i0 = t->cpu.icount;
    t->stat_kcalls = 0;
}
#else
static void stats_slice(InterpThread *t)
{
    uint64_t now;
    {
        /* the GPU thread's state as this guest thread sees it (nv2a_backend.h) */
        extern volatile int g_nv2a_gpu_state;
        int st = g_nv2a_gpu_state;
        if (st < 0 || st >= 20) st = 19;
        t->stat_gpu[0][st]++;
        if (t->stat_n && t->stat_eips[(t->stat_n - 1) & 7] == t->cpu.eip)
            t->stat_gpu[1][st]++;
    }
    t->stat_eips[t->stat_n++ & 7] = t->cpu.eip;
    if ((t->stat_n & 63) != 0)
        return;
    now = now_ns();
    if (!t->stat_t0) {
        t->stat_t0 = now;
        t->stat_i0 = t->cpu.icount;
        return;
    }
    if (now - t->stat_t0 < 2000000000ull)
        return;
    fprintf(stderr, "[interp] tid %d: %.1f MIPS, %u kernel calls, eips %08X %08X %08X %08X\n",
            (int)gettid(), (double)(t->cpu.icount - t->stat_i0) * 1000.0 / (double)(now - t->stat_t0),
            t->stat_kcalls, t->stat_eips[0], t->stat_eips[1], t->stat_eips[2], t->stat_eips[3]);
    fprintf(stderr, "[interp]   eax %08X ecx %08X edx %08X ebx %08X esp %08X ebp %08X esi %08X edi %08X\n",
            t->cpu.r[0], t->cpu.r[1], t->cpu.r[2], t->cpu.r[3],
            t->cpu.r[4], t->cpu.r[5], t->cpu.r[6], t->cpu.r[7]);
    {
        int k, i;
        for (k = 0; k < 2; k++) {
            fprintf(stderr, "[interp]   gpu state (%s):", k ? "guest spinning" : "all samples");
            for (i = 0; i < 20; i++)
                if (t->stat_gpu[k][i]) fprintf(stderr, " %d=%u", i, t->stat_gpu[k][i]);
            fprintf(stderr, "\n");
        }
        memset(t->stat_gpu, 0, sizeof t->stat_gpu);
    }
#if defined(__XSDK__) || defined(__ORBIS__)
    if (s_jit)
        fprintf(stderr, "[jit] %llu blocks, %llu insns translated / %llu interpreted, %llu entries, %llu flushes, %llu code writes, %llu refound, %llu hooks\n",
                (unsigned long long)g_jit_stats.blocks, (unsigned long long)g_jit_stats.insns_jit,
                (unsigned long long)g_jit_stats.insns_interp, (unsigned long long)g_jit_stats.enters,
                (unsigned long long)g_jit_stats.flushes, (unsigned long long)g_jit_stats.smc,
                (unsigned long long)g_jit_stats.refound, (unsigned long long)g_jit_stats.hooks);
    if (s_jit) {
        int had = t_jit_held;
        if (!had) jit_lock();
        jit_report(jit_dump_line);
        if (!had) jit_unlock();
    }
#endif
    t->stat_t0 = now;
    t->stat_i0 = t->cpu.icount;
    t->stat_kcalls = 0;
}
#endif

/* Runs the guest until it returns to INTERP_RETURN_VA at this level. */
#if defined(__XSDK__)
static void run_level(InterpThread *t)
{
    X86 *c = &t->cpu;
#if defined(__XSDK__) || defined(__ORBIS__)
    unsigned fast_kcalls = 0;
#endif
    for (;;) {
        X86Stop s;
        /* RECOMP_INTERP_TRACE=N: the first N instructions, one at a time,
         * with the registers before each (bring-up on a new host). */
        if (s_trace > 0) {
            s_trace--;
            fprintf(stderr, "[trace] %08X eax %08X ecx %08X edx %08X ebx %08X esp %08X ebp %08X esi %08X edi %08X\n",
                    c->eip, c->r[0], c->r[1], c->r[2], c->r[3], c->r[4], c->r[5], c->r[6], c->r[7]);
            s = x86_run(c, 1);
        } else {
            s = run_slice(c, INTERP_SLICE);
        }
        switch (s) {
        case X86_STOP_BUDGET:
#if defined(__XSDK__) || defined(__ORBIS__)
            if (s_jit) {
                if (__atomic_load_n(&s_jit_waiters, __ATOMIC_RELAXED) > 0
                    && jl_now() - s_jl_turn0 >= s_jit_quantum_ns)
                    jit_release(1);
#if defined(__ORBIS__)
                {
                    static unsigned s_bud_rep;
                    if ((++s_bud_rep & 63u) == 0) {
                        static uint64_t s_last_jit_rep;
                        uint64_t now = now_ns();
                        if (!s_last_jit_rep) s_last_jit_rep = now;
                        if (now - s_last_jit_rep >= 5000000000ull) {
                            s_last_jit_rep = now;
                            jit_release(0);
                            jit_report(jit_dump_line);
                        }
                    }
                }
#endif
            }
#endif
            if (s_stats)
                stats_slice(t);
            if (t->depth == 1 && w32_SuspendPending() && xbox_IrqlIsPassive()) {
#if defined(__XSDK__) || defined(__ORBIS__)
                jit_release(0);
#endif
                w32_SuspendPark();
            }
            continue;
        case X86_STOP_KERNEL:
            if (c->eip == INTERP_RETURN_VA)
                return;
#if defined(__XSDK__) || defined(__ORBIS__)
            if (cs_fast(c)) {
                if (__atomic_load_n(&s_jit_waiters, __ATOMIC_RELAXED) > 0
                    && jl_now() - s_jl_turn0 >= s_jit_quantum_ns)
                    jit_release(1);
                continue;
            }
            if (s_jit) {
                uint32_t slot = (c->eip - INTERP_KWIN_BASE) / 4u;
                uint32_t ord = xbox_KernelSlotOrdinal(slot);
                if (jit_keep_across_ordinal(ord)) {
                    if (__atomic_load_n(&s_jit_waiters, __ATOMIC_RELAXED) > 0
                        && (++fast_kcalls & 63u) == 0
                        && jl_now() - s_jl_turn0 >= s_jit_quantum_ns) {
                        jit_release(1);
                    }
                } else {
                    jit_release(0);
                }
            }
#endif
            kernel_call(t);
            t->stat_kcalls++;
            if (t->depth > 1)
                maybe_unwind(t);
            continue;
        case X86_STOP_INT:
#if defined(__XSDK__) || defined(__ORBIS__)
            jit_release(0);
#endif
            if (c->stop_info == 0x2D) {
                debug_service(c);
                continue;
            }
            report_stop(c, "software interrupt");
            abort();
        case X86_STOP_HLT:
#if defined(__XSDK__) || defined(__ORBIS__)
            jit_release(0);
#endif
            c->eip = c->stop_eip + 1;
            sched_yield();
            continue;
        case X86_STOP_INT3:
            report_stop(c, "breakpoint (int3)");
            abort();
        case X86_STOP_FAULT:
            report_stop(c, "Segmentation fault");
            abort();
        case X86_STOP_UNSUPPORTED:
            report_stop(c, "unsupported instruction");
            abort();
        case X86_STOP_UD:
            report_stop(c, "invalid opcode");
            abort();
        case X86_STOP_DIVIDE:
            report_stop(c, "divide error");
            abort();
        default:
            report_stop(c, "unexpected stop");
            abort();
        }
    }
}
#else
static void run_level(InterpThread *t)
{
    X86 *c = &t->cpu;
#if defined(__ORBIS__)
    unsigned fast_kcalls = 0;
#endif
    for (;;) {
        X86Stop s;
        /* RECOMP_INTERP_TRACE=N: the first N instructions, one at a time,
         * with the registers before each (bring-up on a new host). */
        if (s_trace > 0) {
            s_trace--;
            fprintf(stderr, "[trace] %08X eax %08X ecx %08X edx %08X ebx %08X esp %08X ebp %08X esi %08X edi %08X\n",
                    c->eip, c->r[0], c->r[1], c->r[2], c->r[3], c->r[4], c->r[5], c->r[6], c->r[7]);
            s = x86_run(c, 1);
        } else {
            s = run_slice(c, INTERP_SLICE);
        }
        switch (s) {
        case X86_STOP_BUDGET:
#if defined(__ORBIS__)
            if (s_jit) {
                static unsigned s_bud_rep;
                if (__atomic_load_n(&s_jit_waiters, __ATOMIC_RELAXED) > 0)
                    jit_release(0);
                if ((++s_bud_rep & 63u) == 0) {
                    static uint64_t s_last_jit_rep;
                    uint64_t now = now_ns();
                    if (!s_last_jit_rep) s_last_jit_rep = now;
                    if (now - s_last_jit_rep >= 5000000000ull) {
                        s_last_jit_rep = now;
                        jit_release(0);
                        jit_report(jit_dump_line);
                    }
                }
            }
#endif
            if (s_stats)
                stats_slice(t);
            if (t->depth == 1 && w32_SuspendPending() && xbox_IrqlIsPassive()) {
#if defined(__ORBIS__)
                jit_release(0);
#endif
                w32_SuspendPark();
            }
            continue;
        case X86_STOP_KERNEL:
            if (c->eip == INTERP_RETURN_VA)
                return;
#if defined(__XSDK__) || defined(__ORBIS__)
            if (cs_fast(c))
                continue;
#endif
#if defined(__ORBIS__)
            if (s_jit) {
                uint32_t slot = (c->eip - INTERP_KWIN_BASE) / 4u;
                uint32_t ord = xbox_KernelSlotOrdinal(slot);
                if (jit_keep_across_ordinal(ord)) {
                    if (__atomic_load_n(&s_jit_waiters, __ATOMIC_RELAXED) > 0
                        && (++fast_kcalls & 63u) == 0
                        && jl_now() - s_jl_turn0 >= s_jit_quantum_ns) {
                        jit_release(0);
                    }
                } else {
                    jit_release(!xbox_KernelSlotMayBlock(slot));
                }
            }
#endif
            kernel_call(t);
            t->stat_kcalls++;
            if (t->depth > 1)
                maybe_unwind(t);
            continue;
        case X86_STOP_INT:
#if defined(__ORBIS__)
            jit_release(0);
#endif
            if (c->stop_info == 0x2D) {
                debug_service(c);
                continue;
            }
            report_stop(c, "software interrupt");
            abort();
        case X86_STOP_HLT:
#if defined(__ORBIS__)
            jit_release(0);
#endif
            c->eip = c->stop_eip + 1;
            sched_yield();
            continue;
        case X86_STOP_INT3:
            report_stop(c, "breakpoint (int3)");
            abort();
        case X86_STOP_FAULT:
            report_stop(c, "Segmentation fault");
            abort();
        case X86_STOP_UNSUPPORTED:
            report_stop(c, "unsupported instruction");
            abort();
        case X86_STOP_UD:
            report_stop(c, "invalid opcode");
            abort();
        case X86_STOP_DIVIDE:
            report_stop(c, "divide error");
            abort();
        default:
            report_stop(c, "unexpected stop");
            abort();
        }
    }
}
#endif

/* The caller pushed the arguments and a dummy return address at g_esp and
 * set the register globals; on return g_esp is what the routine's own ret
 * left, exactly as for a recompiled function. */
#if defined(__XSDK__)
/* ── RECOMP_JIT_BENCH=1: time a hot loop's JIT code on the hardware ──
 * Before the game's first instruction: one title's audio twiddle loop
 * (0x73FF6-0x74043, x87, 24 instructions an iteration) on made-up data in
 * the unused guest stack below ESP, with some of the JIT's checks left out
 * by turns (jit_bench_flags), next to what a load-hit-store costs and what
 * gcc makes of similar math. Then every translation is dropped and the
 * scratch zeroed: the game starts as it would have. */
#define BENCH_EIP 0x73FF6u
#define BENCH_END 0x74043u
#define BENCH_N 256u
static uint32_t bench_pal(unsigned i) { unsigned b = 0x10 + (i * 37) % 0xE0; return 0x3F00003Fu | b << 8 | b << 16; }
static uint32_t s_bench_esi, s_bench_ebp;
static void bench_data(void)
{
    unsigned i;
    for (i = 0; i < 2 * BENCH_N; i++) xbox_wr32(s_bench_esi + 4 * i, bench_pal(i));
    xbox_wr32(s_bench_ebp - 0xC, bench_pal(1000));
    xbox_wr32(s_bench_ebp - 0x8, bench_pal(1001));
    xbox_wr32(s_bench_ebp - 0x4, bench_pal(1002));
    xbox_wr32(s_bench_ebp + 0xC, bench_pal(1003));
    xbox_wr32(s_bench_ebp + 0x10, 0x3FF0F03Fu);    /* 1.88: a stable oscillator */
}
static X86 s_bench_c;
static uint16_t s_bench_cw = 0x023F;
static double bench_run(unsigned reps, uint64_t *interp)
{
    X86 *c = &s_bench_c;
    uint64_t t, tot = 0, i0 = g_jit_stats.insns_interp;
    unsigned r;
    for (r = 0; r < reps; r++) {
        X86Stop s;
        bench_data();
        x86_init(c, &s_guest);
        c->kernel_base = BENCH_END;
        c->kernel_size = 1;
        c->eip = BENCH_EIP;
        c->r[X86_EAX] = BENCH_N;
        c->r[X86_ESI] = s_bench_esi;
        c->r[X86_EBP] = s_bench_ebp;
        c->r[X86_ESP] = s_bench_ebp - 0x100;
        c->fcw = s_bench_cw;
        c->mxcsr = 0x1F80;
        c->fpu_top = 6;
        c->st[6] = 0.7;
        c->st[7] = 0.35;
        c->fempty = 0x3F;
        c->fint_ok = 0;
        t = stall_now();
        s = jit_run(c, 1u << 30);
        tot += stall_now() - t;
        if (s != X86_STOP_KERNEL || c->eip != BENCH_END) {
            fprintf(stderr, "[bench] stopped %d at %08X\n", (int)s, c->eip);
            return -1;
        }
    }
    *interp = g_jit_stats.insns_interp - i0;
    return (double)tot / reps / BENCH_N;
}
static double bench_variant(unsigned flags, const char *what)
{
    uint64_t in;
    double ns;
    jit_bench_flags = flags;
    jit_flush();
    bench_run(20, &in);             /* translate, warm the caches */
    ns = bench_run(400, &in);
    fprintf(stderr, "[bench] %-34s %7.1f ns/iteration (%5.0f cycles at 3.2 GHz), %llu interpreted\n",
            what, ns, ns * 3.2, (unsigned long long)in);
    return ns;
}
/* what one store + reload of the same word costs, by a chain of dependent float adds */
static void bench_lhs(void)
{
    static uint32_t buf[8] __attribute__((aligned(64)));
    uint32_t v = 0x3F800000u;
    double acc = 0;
    uint64_t t0, t1, t2;
    unsigned i, n = 2000000;
    float f;
    buf[1] = v;
    t0 = stall_now();
    for (i = 0; i < n; i++) {
        __asm__ volatile("stw %1,0(%2)\n\tlfs %0,4(%2)" : "=f"(f) : "r"(v), "b"(buf) : "memory");
        acc += f;
    }
    t1 = stall_now();
    for (i = 0; i < n; i++) {
        __asm__ volatile("stw %1,0(%2)\n\tlfs %0,0(%2)" : "=f"(f) : "r"(v), "b"(buf) : "memory");
        acc += f;
    }
    t2 = stall_now();
    fprintf(stderr, "[bench] store + load elsewhere %.1f ns, store + load same word %.1f ns: a load-hit-store %.0f cycles (%g)\n",
            (double)(t1 - t0) / n, (double)(t2 - t1) / n, ((double)(t2 - t1) - (double)(t1 - t0)) / n * 3.2, acc);
}
/* what the JIT's ways of checking a float cost: 8 compares a round, each
 * branched on; 8 into cr0-cr7 joined (cror) into one branch; the FPSCR read
 * once (mffs) and its flags tested; nothing (the fmuls alone) */
#define BENCH_CMP_N 1000000
static void bench_fcmp(void)
{
    static double one = 1.0, scale = 0.999999;
    double a = one, k = scale;
    uint64_t t[5];
    unsigned i;
    t[0] = stall_now();
    for (i = 0; i < BENCH_CMP_N; i++)
        __asm__ volatile("fmul %0,%0,%1\n\t"
                         "fcmpu 0,%0,%0\n\tbne- 0,1f\n\tfcmpu 0,%0,%0\n\tbne- 0,1f\n\t"
                         "fcmpu 0,%0,%0\n\tbne- 0,1f\n\tfcmpu 0,%0,%0\n\tbne- 0,1f\n\t"
                         "fcmpu 0,%0,%0\n\tbne- 0,1f\n\tfcmpu 0,%0,%0\n\tbne- 0,1f\n\t"
                         "fcmpu 0,%0,%0\n\tbne- 0,1f\n\tfcmpu 0,%0,%0\n\tbne- 0,1f\n1:"
                         : "+f"(a) : "f"(k) : "cr0");
    t[1] = stall_now();
    for (i = 0; i < BENCH_CMP_N; i++)
        __asm__ volatile("fmul %0,%0,%1\n\t"
                         "fcmpu 0,%0,%0\n\tfcmpu 1,%0,%0\n\tfcmpu 5,%0,%0\n\tfcmpu 6,%0,%0\n\t"
                         "fcmpu 7,%0,%0\n\tfcmpu 0,%0,%0\n\tfcmpu 1,%0,%0\n\tfcmpu 5,%0,%0\n\t"
                         "crand 2,2,6\n\tcrand 2,2,22\n\tcrand 2,2,26\n\tcrand 2,2,30\n\tbne- 0,1f\n1:"
                         : "+f"(a) : "f"(k) : "cr0", "cr1", "cr5", "cr6", "cr7");
    t[2] = stall_now();
    for (i = 0; i < BENCH_CMP_N; i++) {
        double fs;
        __asm__ volatile("fmul %0,%0,%2\n\tfmul %0,%0,%2\n\tfmul %0,%0,%2\n\tfmul %0,%0,%2\n\t"
                         "fmul %0,%0,%2\n\tfmul %0,%0,%2\n\tfmul %0,%0,%2\n\tfmul %0,%0,%2\n\t"
                         "mffs %1" : "+f"(a), "=f"(fs) : "f"(k));
    }
    t[3] = stall_now();
    for (i = 0; i < BENCH_CMP_N; i++)
        __asm__ volatile("fmul %0,%0,%1\n\tfmul %0,%0,%1\n\tfmul %0,%0,%1\n\tfmul %0,%0,%1\n\t"
                         "fmul %0,%0,%1\n\tfmul %0,%0,%1\n\tfmul %0,%0,%1\n\tfmul %0,%0,%1"
                         : "+f"(a) : "f"(k));
    t[4] = stall_now();
    for (i = 0; i < BENCH_CMP_N; i++)
        __asm__ volatile("fmul %0,%0,%1\n\tfmul %0,%0,%1\n\tfmul %0,%0,%1\n\tfmul %0,%0,%1\n\t"
                         "fmul %0,%0,%1\n\tfmul %0,%0,%1\n\tfmul %0,%0,%1\n\tfmul %0,%0,%1\n\t"
                         "fcmpu 0,%0,%0\n\tbne- 0,1f\n1:"
                         : "+f"(a) : "f"(k) : "cr0");
    {
        double r = 3.2 / BENCH_CMP_N;
        fprintf(stderr, "[bench] per round, cycles: 1 fmul + 8 compare-and-branch %.0f; 1 fmul + 8 compares, 1 branch %.0f;"
                " 8 dependent fmuls %.0f; + mffs %.0f; + 1 compare-and-branch %.0f (%g)\n",
                (t[1] - t[0]) * r, (t[2] - t[1]) * r, (t[4] - t[3]) * r, (t[3] - t[2]) * r, (double)(stall_now() - t[4]) * r, a);
    }
}
/* roughly the loop's work as gcc compiles it: big-endian floats, values in registers */
static __attribute__((noinline)) float bench_native_loop(float *b, unsigned n, float s3, float s4, float *fr)
{
    float w = fr[3], k = fr[4], m = fr[0], p;
    unsigned i;
    for (i = 0; i < n; i++) {
        float x = b[2 * i], y = b[2 * i + 1];
        b[2 * i] = x * s4 - y * w;
        b[2 * i + 1] = y * s3 + x * w;
        p = m - k * w;
        fr[1] = p;
        m = w;
        w = k * s3 + s4;
    }
    return w + p;
}
static void bench_native(void)
{
    static float b[2 * BENCH_N], fr[5];
    uint64_t t, tot = 0;
    unsigned r, i;
    float acc = 0;
    for (r = 0; r < 400; r++) {
        for (i = 0; i < 2 * BENCH_N; i++) b[i] = 0.5f + (float)(i % 7) * 0.1f;
        fr[0] = 0.6f; fr[3] = 0.7f; fr[4] = 1.88f;
        t = stall_now();
        acc += bench_native_loop(b, BENCH_N, 0.35f, 0.7f, fr);
        tot += stall_now() - t;
    }
    fprintf(stderr, "[bench] %-34s %7.1f ns/iteration (%5.0f cycles) (%g)\n", "gcc, similar math", (double)tot / 400 / BENCH_N,
            (double)tot / 400 / BENCH_N * 3.2, (double)acc);
}
/* small guest loops at code_va: the cost of the JIT's block linking, in
 * cycles per iteration (ecx iterations, stop at the byte after the loop) */
static void bench_loop(uint32_t code_va, const uint8_t *code, unsigned len, uint32_t stop, const char *what)
{
    X86 *c = &s_bench_c;
    unsigned i, r;
    uint64_t t, best = ~0ull;
    const unsigned iters = 100000;
    for (i = 0; i < len; i++) xbox_wr8(code_va + i, code[i]);
    jit_invalidate(code_va, 0x100);
    for (r = 0; r < 6; r++) {
        X86Stop st;
        x86_init(c, &s_guest);
        c->kernel_base = stop;
        c->kernel_size = 1;
        c->eip = code_va;
        c->r[X86_ECX] = iters;
        c->r[X86_ESP] = s_bench_ebp - 0x100;
        c->fcw = 0x027F;
        c->mxcsr = 0x1F80;
        c->fempty = 0xFF;
        t = stall_now();
        st = jit_run(c, 1u << 30);
        t = stall_now() - t;
        if (st != X86_STOP_KERNEL || c->eip != stop) {
            fprintf(stderr, "[bench] %s: stopped %d at %08X\n", what, (int)st, c->eip);
            return;
        }
        if (r && t < best) best = t;
    }
    fprintf(stderr, "[bench] %-40s %6.1f cycles/iteration\n", what, (double)best * 3.2 / iters);
}
static void bench_links(uint32_t base)
{
    uint32_t L = base + 0x1800, F = base + 0x1900, T = base + 0x1A00;   /* a page of its own: the stack page's pushes would count as code writes */
    /* dec ecx; jnz L */
    uint8_t loop[] = { 0x49, 0x75, 0xFD };
    /* L: call F (direct); dec ecx; jnz L        F: ret */
    uint8_t dcall[] = { 0xE8, 0, 0, 0, 0, 0x49, 0x75, 0xF8 };
    /* L: mov eax, F; call eax; dec ecx; jnz L */
    uint8_t icall[] = { 0xB8, 0, 0, 0, 0, 0xFF, 0xD0, 0x49, 0x75, 0xF6 };
    /* L: mov eax, T; jmp eax   T: dec ecx; jnz L (jnz to L = base+0x2800) */
    uint8_t ijmp[] = { 0xB8, 0, 0, 0, 0, 0xFF, 0xE0 };
    uint8_t tgt[] = { 0x49, 0x0F, 0x85, 0, 0, 0, 0 };
    uint32_t v;
#define LE32(p, x) ((p)[0] = (uint8_t)(x), (p)[1] = (uint8_t)((x) >> 8), (p)[2] = (uint8_t)((x) >> 16), (p)[3] = (uint8_t)((x) >> 24))
    xbox_wr8(F, 0xC3);
    bench_loop(L, loop, sizeof loop, L + sizeof loop, "loop (dec, jnz)");
    v = F - (L + 5); LE32(dcall + 1, v);
    bench_loop(L, dcall, sizeof dcall, L + sizeof dcall, "+ direct call / ret");
    LE32(icall + 1, F);
    bench_loop(L, icall, sizeof icall, L + sizeof icall, "+ indirect call / ret");
    LE32(ijmp + 1, T);
    v = L - (T + 7); LE32(tgt + 3, v);
#undef LE32
    {
        unsigned i;
        for (i = 0; i < sizeof tgt; i++) xbox_wr8(T + i, tgt[i]);
        jit_invalidate(T, 0x10);
    }
    bench_loop(L, ijmp, sizeof ijmp, T + sizeof tgt, "jmp eax (dispatcher) + jnz");
}
static void jit_bench(void)
{
    uint32_t base;
    const char *e = getenv("RECOMP_JIT_BENCH");
    if (!e || !atoi(e) || !s_jit)
        return;
    base = (g_esp - 0x4000) & ~0xFFFu;      /* 12 KB of stack the game has not used yet */
    s_bench_esi = base;
    s_bench_ebp = base + 0x2400;
    jit_lock();
    fprintf(stderr, "[bench] JIT timing on the hardware, scratch at 0x%08X\n", base);
    s_bench_cw = 0x023F;                /* double precision: one title's own control word */
    {
        unsigned saved = jit_options;
        jit_options = 0;
        bench_variant(0, "double precision (the game's)");
        jit_options = JIT_OPT_FAST_FP;
        bench_variant(0, "double, fast FP (MS-level checks)");
        jit_options = JIT_OPT_FAST_FP | JIT_OPT_X87_VMX;
        bench_variant(0, "VMX splatted x87 (FV mode)");
        jit_options = 0;
        s_bench_cw = 0x007F;
        bench_variant(0, "single precision");
        bench_variant(JIT_BENCH_NO_RESCHK | JIT_BENCH_NO_OPCHK, "single, no checks");
        jit_options = saved;
    }
    bench_links(base);
    bench_lhs();
    bench_fcmp();
    bench_native();
    jit_bench_flags = 0;
    jit_flush();
    {
        uint32_t a;
        for (a = base; a < base + 0x3000; a += 4) xbox_wr32(a, 0);
    }
    jit_unlock();
}
#else
static void jit_bench(void) {}
#endif

static void interp_call(uint32_t va)
{
    InterpThread *t = self();
    X86 *c = &t->cpu;
    uint32_t outer_r[8], outer_eip = c->eip, outer_fl = c->eflags, outer_fs = c->fs_base;
    jmp_buf here;
    int my_depth;

    memcpy(outer_r, c->r, sizeof outer_r);
    xbox_wr32(g_esp, INTERP_RETURN_VA);
    c->r[X86_EAX] = g_eax; c->r[X86_ECX] = g_ecx; c->r[X86_EDX] = g_edx;
    c->r[X86_EBX] = g_ebx; c->r[X86_ESI] = g_esi; c->r[X86_EDI] = g_edi;
    c->r[X86_EBP] = g_ebp; c->r[X86_ESP] = g_esp;
    c->eip = va;
    c->fs_base = guest_tib();
    if (t->depth >= MAX_DEPTH) {
        fprintf(stderr, "[interp] guest calls nested deeper than %d\n", MAX_DEPTH);
        abort();
    }
    {
        static int benched;
        if (!benched) { benched = 1; jit_bench(); }
    }
    if (!t->first_va) t->first_va = va;
    t->entry_esp[t->depth] = g_esp;
    t->level[t->depth] = &here;
    t->depth++;
    my_depth = t->depth;
#if defined(__XSDK__) || defined(__ORBIS__)
    int outer_jit_held = t_jit_held;
#endif
    if (setjmp(here)) {
        /* An inner level unwound to this one: the guest state in c is live,
         * and this level carries on with it. */
        t->depth = my_depth;
    }
    run_level(t);
#if defined(__XSDK__) || defined(__ORBIS__)
    if (!outer_jit_held)
        jit_release(0);
#endif
    t->depth--;
    g_eax = c->r[X86_EAX]; g_ecx = c->r[X86_ECX]; g_edx = c->r[X86_EDX];
    g_ebx = c->r[X86_EBX]; g_esi = c->r[X86_ESI]; g_edi = c->r[X86_EDI];
    g_ebp = c->r[X86_EBP]; g_esp = c->r[X86_ESP];
    /* FPU/SSE modes are thread state and stay; the integer registers are
     * the outer level's again. */
    memcpy(c->r, outer_r, sizeof outer_r);
    c->eip = outer_eip;
    c->eflags = outer_fl;
    c->fs_base = outer_fs;
}

/* ── Trampolines: recomp_func_t for a guest address ──────────
 *
 *   mov edi, va ; jmp [rip+0] ; .quad interp_call
 *
 * One per distinct address, kept forever. (On the 360 these become four
 * PowerPC instructions in the xsdk .jit pool.) */
#define TRAMP_SIZE   32
#define TRAMP_CHUNK  (1u << 20)
#define TRAMP_HASH   (1u << 16)

static pthread_mutex_t s_tramp_lock = PTHREAD_MUTEX_INITIALIZER;
static uint8_t *s_tramp_cur, *s_tramp_end;
static struct { uint32_t va; recomp_func_t fn; } s_tramp_map[TRAMP_HASH];
static unsigned s_tramp_count;

#if defined(__XSDK__)
/* The Xbox 360 can't run the x86-64 trampolines: there, each guest address
 * gets one of 4096 C functions instead, which calls interp_call with the
 * address its slot holds. (A PowerPC trampoline in xsdk's .jit pool can
 * replace this if 4096 ever runs out.) */
#define STUB_COUNT 4096u
static uint32_t s_stub_va[STUB_COUNT];
#define STUB_D(X, Y, Z) static void stub_##X##Y##Z(void) { interp_call(s_stub_va[0x##X##Y##Z]); }
#define STUB_P(X, Y, Z) stub_##X##Y##Z,
#define STUB_L1(M, X, Y) M(X,Y,0) M(X,Y,1) M(X,Y,2) M(X,Y,3) M(X,Y,4) M(X,Y,5) M(X,Y,6) M(X,Y,7) \
                         M(X,Y,8) M(X,Y,9) M(X,Y,a) M(X,Y,b) M(X,Y,c) M(X,Y,d) M(X,Y,e) M(X,Y,f)
#define STUB_L2(M, X) STUB_L1(M,X,0) STUB_L1(M,X,1) STUB_L1(M,X,2) STUB_L1(M,X,3) STUB_L1(M,X,4) \
                      STUB_L1(M,X,5) STUB_L1(M,X,6) STUB_L1(M,X,7) STUB_L1(M,X,8) STUB_L1(M,X,9) \
                      STUB_L1(M,X,a) STUB_L1(M,X,b) STUB_L1(M,X,c) STUB_L1(M,X,d) STUB_L1(M,X,e) STUB_L1(M,X,f)
#define STUB_L3(M) STUB_L2(M,0) STUB_L2(M,1) STUB_L2(M,2) STUB_L2(M,3) STUB_L2(M,4) STUB_L2(M,5) \
                   STUB_L2(M,6) STUB_L2(M,7) STUB_L2(M,8) STUB_L2(M,9) STUB_L2(M,a) STUB_L2(M,b) \
                   STUB_L2(M,c) STUB_L2(M,d) STUB_L2(M,e) STUB_L2(M,f)
STUB_L3(STUB_D)
static recomp_func_t const s_stubs[STUB_COUNT] = { STUB_L3(STUB_P) };
#endif

static recomp_func_t tramp_for(uint32_t va)
{
    unsigned h = (va * 2654435761u) & (TRAMP_HASH - 1);
    recomp_func_t fn = NULL;

    pthread_mutex_lock(&s_tramp_lock);
    for (;;) {
        if (s_tramp_map[h].va == va && s_tramp_map[h].fn) {
            fn = s_tramp_map[h].fn;
            break;
        }
        if (!s_tramp_map[h].fn)
            break;
        h = (h + 1) & (TRAMP_HASH - 1);
    }
#if defined(__XSDK__)
    if (!fn && s_tramp_count < STUB_COUNT) {
        s_stub_va[s_tramp_count] = va;
        fn = s_stubs[s_tramp_count];
        s_tramp_map[h].va = va;
        s_tramp_map[h].fn = fn;
        s_tramp_count++;
    }
    if (!fn)
        fprintf(stderr, "[interp] out of call stubs (%u) for guest 0x%08X\n", STUB_COUNT, va);
#else
    if (!fn && s_tramp_count < TRAMP_HASH * 3 / 4) {
        if (s_tramp_cur + TRAMP_SIZE > s_tramp_end) {
            void *m = mmap(NULL, TRAMP_CHUNK, PROT_READ | PROT_WRITE | PROT_EXEC,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (m != MAP_FAILED) {
                s_tramp_cur = (uint8_t *)m;
                s_tramp_end = s_tramp_cur + TRAMP_CHUNK;
            }
        }
        if (s_tramp_cur + TRAMP_SIZE <= s_tramp_end) {
            uint8_t *p = s_tramp_cur;
            uint64_t target = (uint64_t)(uintptr_t)interp_call;
            s_tramp_cur += TRAMP_SIZE;
#ifdef _WIN32
            p[0] = 0xB9; memcpy(p + 1, &va, 4);              /* mov ecx, va (Win64: 1st arg) */
#else
            p[0] = 0xBF; memcpy(p + 1, &va, 4);              /* mov edi, va */
#endif
            p[5] = 0xFF; p[6] = 0x25; memset(p + 7, 0, 4);    /* jmp [rip+0] */
            memcpy(p + 11, &target, 8);
            fn = (recomp_func_t)(void *)p;
            s_tramp_map[h].va = va;
            s_tramp_map[h].fn = fn;
            s_tramp_count++;
        }
    }
#endif
    pthread_mutex_unlock(&s_tramp_lock);
    return fn;
}

recomp_func_t recomp_lookup(uint32_t va)
{
    if (!va)
        return NULL;
    /* The kernel's synthetic thunk VAs: let recomp_lookup_kernel take them. */
    if (va >= INTERP_KWIN_BASE && va < INTERP_KWIN_BASE + XBOX_KERNEL_THUNK_TABLE_SIZE * 4u)
        return NULL;
    return tramp_for(va);
}

recomp_func_t recomp_lookup_manual(uint32_t va)
{
    (void)va;
    return NULL;
}

int recomp_dispatch_init(void) { return 1; }

/* ── Setup ───────────────────────────────────────────────── */

int native_ctx_is_guest(const void *ucontext)
{
    (void)ucontext;     /* guest code never runs on the host CPU */
    return 0;
}

/* SuspendThread on another thread signals it and waits for the ack; the
 * target parks at its next slice boundary or kernel call (INTERP_SLICE). */
#if !defined(__XSDK__) && !defined(_WIN32) && !defined(__ORBIS__)
static void suspend_signal(int sig, siginfo_t *si, void *ucv)
{
    (void)sig; (void)si; (void)ucv;
    w32_SuspendAck();
}
#endif

int native_cpu_init(void)
{
#if !defined(__XSDK__) && !defined(_WIN32) && !defined(__ORBIS__)
    struct sigaction sa;
#endif

    s_stats = getenv("RECOMP_INTERP_STATS") && atoi(getenv("RECOMP_INTERP_STATS"));
    s_trace = getenv("RECOMP_INTERP_TRACE") ? atoi(getenv("RECOMP_INTERP_TRACE")) : 0;
    memset(&s_guest, 0, sizeof s_guest);
    s_guest.mmio_read = g_mmio_rd;
    s_guest.mmio_write = g_mmio_wr;
    s_guest.mmio_owns = xbox_MmioOwns;

#if !defined(__XSDK__) && !defined(_WIN32) && !defined(__ORBIS__)
    /* A nudge for a thread blocked in a host call; xsdk has no signals, and
     * there a suspended thread parks at its next slice or kernel call. */
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = suspend_signal;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGRTMIN + 3, &sa, NULL) == 0)
        w32_SetSuspendSignal(SIGRTMIN + 3);
#endif

#if defined(__XSDK__) || defined(__ORBIS__)
    jit_setup();
    if (s_jit) {
        const char *he = getenv("RECOMP_XDK_HOOKS");
        if (!he || atoi(he) != 0)
            xdk_hooks_scan_xbe(&s_guest, jit_hook_add);
#if defined(__XSDK__)
        jit_kernel_fast_hooks();
#endif
    }
#endif
    self();
    fprintf(stderr, "[interp] x86 interpreter CPU; kernel window 0x%08X-0x%08X\n",
            INTERP_KWIN_BASE, INTERP_KWIN_BASE + INTERP_KWIN_SIZE);
    return 1;
}

void native_run_entry(uint32_t entry_va)
{
    recomp_func_t fn = tramp_for(entry_va);
    g_esp -= 4;
    xbox_wr32(g_esp, 0);                         /* the dummy return address */
    fn();
}
