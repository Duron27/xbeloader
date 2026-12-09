/*
 * native_cpu.c - native execution of 32-bit Xbox code in a 64-bit process.
 * See native_cpu.h for the design.
 *
 * Built with -fno-stack-protector: the signal wrapper runs before the host
 * fs base is back, and a canary read through fs: would land in the title's
 * TIB.
 */
#define _GNU_SOURCE
#include "native_cpu.h"
#include "platform/recomp_log.h"

#if !defined(__ORBIS__)
#include <asm/ldt.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <dlfcn.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#include "kernel.h"
#include "win32_compat.h"
#include "xbox_memory_layout.h"

typedef void (*recomp_func_t)(void);

extern RECOMP_TLS uint32_t g_eax, g_ecx, g_edx, g_esp;
extern RECOMP_TLS uint32_t g_ebx, g_esi, g_edi, g_ebp;
extern recomp_func_t recomp_lookup_kernel(uint32_t xbox_va);

#define G32(va) (*(volatile uint32_t *)(uintptr_t)(va))

/* Calls made where libc may not be usable (Linux: a signal handler before
 * the host fs base is back). The PS4 kernel hands every handler the host's
 * fs base, so libc is fine there. */
#if defined(__ORBIS__)
#define NATIVE_PS4 1
#define raw_write(fd, b, n)       ((void)write((fd), (b), (n)))
/* The guest views are mapped read-write-execute already, and an mprotect
 * there (4 KB-aligned on 16 KB pages) left the page without execute. */
#define raw_mprotect(a, n, p)     ((void)(a), (void)(n), (void)(p), 0)
#define raw_monotonic(ts)         clock_gettime(CLOCK_MONOTONIC, (ts))
#else
#define raw_write(fd, b, n)       ((void)syscall(SYS_write, (fd), (b), (n)))
#define raw_mprotect(a, n, p)     syscall(SYS_mprotect, (a), (n), (p))
#define raw_monotonic(ts)         syscall(SYS_clock_gettime, CLOCK_MONOTONIC, (ts))
#endif

/* ── Per-thread state ────────────────────────────────────────
 *
 * The asm below addresses these fields by offset; the static asserts keep
 * the two in step. The register block (16..76) is what a nested call saves
 * and restores around itself. */
typedef struct NativeThread {
    uint64_t cur_rsp;       /*  0: host rsp of the innermost native_enter */
    uint64_t host_fsbase;   /*  8: glibc's TLS */
    uint64_t guest_fsbase;  /* 16: the title's TIB */
    uint32_t eax, ecx, edx, ebx;   /* 24 28 32 36 */
    uint32_t esp, ebp, esi, edi;   /* 40 44 48 52 */
    uint32_t eip;           /* 56 */
    uint32_t host_mxcsr;    /* 60 */
    uint32_t guest_mxcsr;   /* 64 */
    uint16_t host_fcw;      /* 68 */
    uint16_t guest_fcw;     /* 70 */
    uint32_t pad;           /* 72 */
    /* C only from here */
    int      depth;
    void    *altstack;
    long     tid;           /* owner: a new thread inherits its creator's GS base */
    uint64_t gs_applied;    /* PS4: the TIB the thread's GS base holds */
    uint32_t entry_esp[16]; /* guest esp at each nested native_call (level-1) */
} NativeThread;

_Static_assert(offsetof(NativeThread, guest_fsbase) == 16, "layout");
_Static_assert(offsetof(NativeThread, eax) == 24, "layout");
_Static_assert(offsetof(NativeThread, esp) == 40, "layout");
_Static_assert(offsetof(NativeThread, eip) == 56, "layout");
_Static_assert(offsetof(NativeThread, host_mxcsr) == 60, "layout");
_Static_assert(offsetof(NativeThread, guest_mxcsr) == 64, "layout");
_Static_assert(offsetof(NativeThread, host_fcw) == 68, "layout");
_Static_assert(offsetof(NativeThread, guest_fcw) == 70, "layout");

#define NT_REGS_OFF  16
#define NT_REGS_LEN  (76 - 16)

uint16_t g_native_fs_sel;   /* LDT entry 0: flat 4 GB data, base from wrfsbase */

void native_enter(NativeThread *t);      /* asm */
extern char native_kgate64[], native_exit64[];

#if defined(NATIVE_PS4)
/* PS4 (no fsgsbase, no LDT). The title's fs is GDT selector 0x1B, whose
 * base the kernel loads from the low 32 bits of the thread's GS base when it
 * switches the thread in (native_apply_tib keeps that the TIB). Back in
 * 64-bit code the thread state comes from a table by thread id
 * (native_gate_thread: C that touches no TLS), and host fs is selector 0x13
 * with its base put back by sysarch(AMD64_SET_FSBASE). r12 is the gates'
 * scratch: native_enter saved the host's. */
__asm__(
    ".text\n"
    ".globl native_enter\n"
    ".type native_enter,@function\n"
    "native_enter:\n"
    "  push %rbx\n push %rbp\n push %r12\n push %r13\n push %r14\n push %r15\n"
    "  pushq 0(%rdi)\n"
    "  mov %rsp, 0(%rdi)\n"
    "  stmxcsr 60(%rdi)\n"
    "  fnstcw 68(%rdi)\n"
    "  mov %rdi, %r11\n"
    "  jmp native_resume\n"

    "native_resume:\n"
    "  ldmxcsr 64(%r11)\n"
    "  fldcw 70(%r11)\n"
    "  mov $0x3b, %eax\n"
    "  mov %eax, %ds\n"
    "  mov %eax, %es\n"
    /* AMD's sysret sets the SS selector but leaves its hidden attributes
     * as they were, and FreeBSD does not repair them: SS.B could be 0, and
     * the title's pushes then went through SP (a write at 0x0000FC10 for
     * esp 0x00F7FC14). Loading SS from the GDT makes it a 32-bit stack. */
    "  mov %eax, %ss\n"
    "  mov $0x1b, %eax\n"
    "  mov %eax, %fs\n"
    "  mov 40(%r11), %eax\n"
    "  sub $16, %rax\n"
    "  mov 56(%r11), %ecx\n"
    "  mov %rcx, 0(%rax)\n"
    "  movq $0x33, 8(%rax)\n"
    "  mov %rax, %rsp\n"
    "  mov 24(%r11), %eax\n"
    "  mov 28(%r11), %ecx\n"
    "  mov 32(%r11), %edx\n"
    "  mov 36(%r11), %ebx\n"
    "  mov 44(%r11), %ebp\n"
    "  mov 48(%r11), %esi\n"
    "  mov 52(%r11), %edi\n"
    "  cld\n"
    "  lretq\n"

    /* After a far call into 64-bit code: rsp is the guest esp with the far
     * frame (eip, cs) on top; fs is still the title's. Leaves r11 = r12 = t
     * with host fs back. */
    ".macro SAVE_GUEST\n"
    "  push %rax\n push %rcx\n push %rdx\n push %rsi\n push %rdi\n"
    "  mov %rsp, %r12\n"
    "  and $-16, %rsp\n"
    "  cld\n"
    "  call native_gate_thread\n"
    "  mov %r12, %rsp\n"
    "  mov %rax, %r11\n"
    "  pop %rdi\n mov %edi, 52(%r11)\n"
    "  pop %rsi\n mov %esi, 48(%r11)\n"
    "  pop %rdx\n mov %edx, 32(%r11)\n"
    "  pop %rcx\n mov %ecx, 28(%r11)\n"
    "  pop %rax\n mov %eax, 24(%r11)\n"
    "  mov %ebx, 36(%r11)\n"
    "  mov %ebp, 44(%r11)\n"
    "  lea 8(%rsp), %rax\n"
    "  mov %eax, 40(%r11)\n"
    "  stmxcsr 64(%r11)\n"
    "  fnstcw 70(%r11)\n"
    "  mov $0x13, %eax\n"
    "  mov %eax, %fs\n"
    "  mov %r11, %r12\n"
    "  mov $165, %eax\n"               /* sysarch(AMD64_SET_FSBASE, &t->host_fsbase) */
    "  mov $129, %edi\n"
    "  lea 8(%r12), %rsi\n"
    "  syscall\n"
    "  mov %r12, %r11\n"
    "  ldmxcsr 60(%r11)\n"
    "  fldcw 68(%r11)\n"
    ".endm\n"

    ".globl native_exit64\n"
    "native_exit64:\n"
    "  SAVE_GUEST\n"
    "  mov 0(%r11), %rsp\n"
    "  popq 0(%r11)\n"
    "  pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rbp\n pop %rbx\n"
    "  ret\n"

    ".globl native_kgate64\n"
    "native_kgate64:\n"
    "  SAVE_GUEST\n"
    "  mov 0(%r11), %rsp\n"
    "  and $-16, %rsp\n"
    "  mov %r11, %rdi\n"
    "  call native_kernel_call\n"
    "  mov %r12, %r11\n"
    "  jmp native_resume\n"
);
#else
__asm__(
    ".text\n"
    /* native_enter(t): save the host, become the guest described by t. */
    ".globl native_enter\n"
    ".type native_enter,@function\n"
    "native_enter:\n"
    "  push %rbx\n push %rbp\n push %r12\n push %r13\n push %r14\n push %r15\n"
    "  pushq 0(%rdi)\n"                  /* link to the outer level */
    "  mov %rsp, 0(%rdi)\n"
    "  rdfsbase %rax\n"
    "  mov %rax, 8(%rdi)\n"
    "  stmxcsr 60(%rdi)\n"
    "  fnstcw 68(%rdi)\n"
    "  mov %rdi, %r11\n"
    "  jmp native_resume\n"

    /* r11 = t: load the guest and far-return into 32-bit mode at t->eip. */
    "native_resume:\n"
    "  ldmxcsr 64(%r11)\n"
    "  fldcw 70(%r11)\n"
    "  mov $0x2b, %eax\n"
    "  mov %eax, %ds\n"
    "  mov %eax, %es\n"
    "  movzwl g_native_fs_sel(%rip), %eax\n"
    "  mov %eax, %fs\n"
    "  mov 16(%r11), %rax\n"
    "  wrfsbase %rax\n"
    "  mov 40(%r11), %eax\n"            /* guest esp, zero-extended */
    "  sub $16, %rax\n"
    "  mov 56(%r11), %ecx\n"
    "  mov %rcx, 0(%rax)\n"             /* lretq frame: rip, cs */
    "  movq $0x23, 8(%rax)\n"
    "  mov %rax, %rsp\n"
    "  mov 24(%r11), %eax\n"
    "  mov 28(%r11), %ecx\n"
    "  mov 32(%r11), %edx\n"
    "  mov 36(%r11), %ebx\n"
    "  mov 44(%r11), %ebp\n"
    "  mov 48(%r11), %esi\n"
    "  mov 52(%r11), %edi\n"
    "  cld\n"
    "  lretq\n"

    /* Save the guest's registers into t (r11) after a far call; the far
     * frame (eip, cs: 8 bytes) is on top of the guest stack. */
    ".macro SAVE_GUEST\n"
    "  rdgsbase %r11\n"
    "  mov %eax, 24(%r11)\n"
    "  mov %ecx, 28(%r11)\n"
    "  mov %edx, 32(%r11)\n"
    "  mov %ebx, 36(%r11)\n"
    "  mov %ebp, 44(%r11)\n"
    "  mov %esi, 48(%r11)\n"
    "  mov %edi, 52(%r11)\n"
    "  lea 8(%rsp), %rax\n"
    "  mov %eax, 40(%r11)\n"
    "  rdfsbase %rax\n"
    "  mov %rax, 16(%r11)\n"
    "  stmxcsr 64(%r11)\n"
    "  fnstcw 70(%r11)\n"
    "  mov 8(%r11), %rax\n"
    "  wrfsbase %rax\n"
    "  ldmxcsr 60(%r11)\n"
    "  fldcw 68(%r11)\n"
    ".endm\n"

    /* The guest routine returned (to the return stub, which far-called
     * here): unwind to the native_enter that started it. */
    ".globl native_exit64\n"
    "native_exit64:\n"
    "  SAVE_GUEST\n"
    "  mov 0(%r11), %rsp\n"
    "  popq 0(%r11)\n"
    "  pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rbp\n pop %rbx\n"
    "  ret\n"

    /* A kernel call: eax = slot. Run the bridge on the host stack below the
     * innermost native_enter frame, then resume the guest. */
    ".globl native_kgate64\n"
    "native_kgate64:\n"
    "  SAVE_GUEST\n"
    "  mov 0(%r11), %rsp\n"
    "  and $-16, %rsp\n"
    "  mov %r11, %rdi\n"
    "  call native_kernel_call\n"
    "  rdgsbase %r11\n"
    "  jmp native_resume\n"
);
#endif /* NATIVE_PS4 */

/* clone() copies the GS base, so a host thread the runtime creates after
 * this one entered the guest starts out pointing at its creator's state.
 * Using it is a cross-thread mixup that is quiet until it is not: the new
 * thread's native_enter stores its host fs base there, the creator's next
 * kernel gate loads it, and the creator's bridge then writes the register
 * globals into the other thread's TLS (Conker: the timer thread's g_esp
 * became the main thread's esp, and its DSOUND timer DPC ran on the main
 * thread's live frames). Only the owner's pointer counts. gettid() is a
 * raw syscall, safe in the signal wrapper before the fs base is back. */
#if defined(NATIVE_PS4)
/* Thread id -> state, read by the gates before host fs is back: no TLS, no
 * libc. Entries stay for the process's life (FreeBSD thread ids are not
 * reused soon); 4096 host threads is far past what a title makes. */
#define NT_TABLE 4096u
static struct { volatile long tid; NativeThread *volatile t; } s_nt_table[NT_TABLE];
static __thread NativeThread *s_nt_self;

static long nt_thread_id(void)
{
    long id = 0;
    xbox_fbsd_syscall3(XBOX_FBSD_SYS_thr_self, (long)&id, 0, 0);
    return id;
}

static void nt_register(NativeThread *t)
{
    unsigned h = (unsigned)((unsigned long)t->tid * 2654435761u) & (NT_TABLE - 1);
    for (unsigned n = 0; n < NT_TABLE; n++, h = (h + 1) & (NT_TABLE - 1)) {
        long cur = s_nt_table[h].tid;
        if (cur == 0 && __atomic_compare_exchange_n(&s_nt_table[h].tid, &cur, t->tid, 0,
                                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            __atomic_store_n(&s_nt_table[h].t, t, __ATOMIC_RELEASE);
            return;
        }
        if (cur == t->tid) {
            __atomic_store_n(&s_nt_table[h].t, t, __ATOMIC_RELEASE);
            return;
        }
    }
    fprintf(stderr, "[native] thread table full\n");
    abort();
}

NativeThread *native_gate_thread(void);
__attribute__((used)) NativeThread *native_gate_thread(void)
{
    long id = nt_thread_id();
    unsigned h = (unsigned)((unsigned long)id * 2654435761u) & (NT_TABLE - 1);
    for (unsigned n = 0; n < NT_TABLE; n++, h = (h + 1) & (NT_TABLE - 1)) {
        if (s_nt_table[h].tid == id)
            return s_nt_table[h].t;
        if (!s_nt_table[h].tid)
            break;
    }
    __builtin_trap();               /* guest code on a thread never entered */
}

static NativeThread *nt_get(void)
{
    return s_nt_self;
}

/* Make GDT selector 0x1B the thread's TIB: its GS base, which the kernel
 * copies into the descriptor only when it switches the thread in -- so
 * sleep once after a change. */
static void native_apply_tib(NativeThread *t)
{
    uint64_t gs = t->guest_fsbase;
    if (t->gs_applied == gs)
        return;
    xbox_fbsd_syscall3(XBOX_FBSD_SYS_sysarch, XBOX_FBSD_AMD64_SET_GSBASE, (long)&gs, 0);
    usleep(1);
    t->gs_applied = gs;
}
#else
static NativeThread *nt_get(void)
{
    uint64_t gs;
    NativeThread *t;
    __asm__ volatile("rdgsbase %0" : "=r"(gs));
    t = (NativeThread *)(uintptr_t)gs;
    if (t && t->tid != (long)syscall(SYS_gettid))
        return NULL;
    return t;
}
#endif

/* ── Time stamp counter ─────────────────────────────────────
 *
 * A title's QueryPerformanceCounter is an inline `rdtsc`, and it divides by
 * the console's clock, 733,333,333 Hz, compiled in. Run natively the guest
 * read the host's counter -- 4.5 GHz here -- and its clock ran six times
 * fast: frame timers and fixed-step game logic sped up with it. A thread
 * that runs guest code has rdtsc fault (PR_SET_TSC is per thread), and the
 * fault answers with a 733 MHz count on the host's monotonic clock. Host
 * code on the same thread (the vDSO's clock_gettime, a driver) gets the
 * real counter, read with the trap lifted for the one instruction.
 * RECOMP_TSC=host leaves rdtsc alone. */
#define XBOX_TSC_HZ 733333333ull

static int tsc_mode(void)
{
#if defined(NATIVE_PS4)
    return 0;           /* FreeBSD has no per-thread rdtsc trap: QPC is patched up front */
#endif
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("RECOMP_TSC");
        m = !(e && !strcmp(e, "host"));
    }
    return m;
}

/* Armed on the way into guest code (native_call, a kernel call's return),
 * lifted lazily: host code that reads the clock on a trapped thread traps
 * once, lifts it, and runs the instruction again. Host code reads the clock
 * far more often than titles do (Simpsons: 320,000 rdtsc a second from wait
 * loops against 10,000 of its own) and a trap each cost two thirds of the
 * frame rate; lifting it for every kernel call instead -- two prctl calls
 * each, on a title that makes hundreds of thousands -- made its loading
 * screens minutes long. */
static __thread int s_tsc_trapped;

/* The loader's own clock reads, on a thread with rdtsc trapped, go to the
 * kernel directly: the vDSO's clock_gettime reads the TSC, and each of those
 * trapped (16,000 a second from the kernel layer's waits on Simpsons).
 * Defined in the executable, so the runtime linked into it binds here;
 * libraries loaded later keep libc's and lift the trap on their first read. */
#if !defined(NATIVE_PS4)
int clock_gettime(clockid_t c, struct timespec *ts)
{
    static int (*real)(clockid_t, struct timespec *);
    if (s_tsc_trapped)
        return (int)syscall(SYS_clock_gettime, c, ts);
    if (!real)
        real = (int (*)(clockid_t, struct timespec *))dlsym(RTLD_NEXT, "clock_gettime");
    return real(c, ts);
}

int gettimeofday(struct timeval *restrict tv, void *restrict tz)
{
    static int (*real)(struct timeval *, void *);
    if (s_tsc_trapped)
        return (int)syscall(SYS_gettimeofday, tv, tz);
    if (!real)
        real = (int (*)(struct timeval *, void *))dlsym(RTLD_NEXT, "gettimeofday");
    return real(tv, tz);
}
#endif

/* ── cpuid ──────────────────────────────────────────────────
 *
 * A guest that runs cpuid natively sees the host CPU, not the console's
 * Pentium III, and the registers differ in more than the feature bits: leaf
 * 1's ebx is 0 on the console and carries the CLFLUSH size and logical CPU
 * count here (0x00100800). Return to Castle Wolfenstein's cpuid wrapper does
 * not save ebx, and its caller kept a zero in ebx across the call; with the
 * host's value it indexed heap 0x100800 and crashed loading the menu.
 *
 * So cpuid faults on a thread running guest code (ARCH_SET_CPUID, where the
 * CPU has CPUID faulting: Intel since Ivy Bridge, some AMD) and the fault
 * answers with the console's values, the ones the interpreter returns. It is
 * armed and lifted with the rdtsc trap; host code that runs cpuid on a
 * trapped thread lifts it and runs the instruction again.
 *
 * A CPU without CPUID faulting gets the image's cpuid instructions patched to
 * ud2 at load instead (cpuid_scan_image), each answered the same way. Only a
 * 0F A2 right after an instruction that loads eax -- the leaf, which every
 * cpuid needs -- or right before an rdtsc (a timing probe) counts as one, and
 * the handler answers only the addresses it patched. RECOMP_CPUID=host leaves cpuid alone; =patch forces patching. */
#if defined(__linux__) && !defined(NATIVE_PS4)
#ifndef ARCH_GET_CPUID
#define ARCH_GET_CPUID 0x1011
#define ARCH_SET_CPUID 0x1012
#endif
static int s_cpuid_mode = -1;           /* -1 unknown, 0 off, 1 fault, 2 patch */
static __thread int s_cpuid_trapped;
static uint32_t s_cpuid_sites[256];     /* patched to ud2, sorted */
static unsigned s_cpuid_nsites;

/* Pick the mode once, before guest code runs: fault if this CPU can. */
static int cpuid_mode(void)
{
    if (s_cpuid_mode < 0) {
        const char *e = getenv("RECOMP_CPUID");
        if (e && !strcmp(e, "host"))
            s_cpuid_mode = 0;
        else if (e && !strcmp(e, "patch"))
            s_cpuid_mode = 2;
        else if (syscall(SYS_arch_prctl, ARCH_SET_CPUID, 0) == 0) {
            syscall(SYS_arch_prctl, ARCH_SET_CPUID, 1);
            s_cpuid_mode = 1;
        } else
            s_cpuid_mode = 2;
    }
    return s_cpuid_mode;
}

static void cpuid_trap(int on)
{
    if (cpuid_mode() != 1 || s_cpuid_trapped == on)
        return;
    if (syscall(SYS_arch_prctl, ARCH_SET_CPUID, on ? 0 : 1) == 0)
        s_cpuid_trapped = on;
}

static int cpuid_patched_at(uint32_t va)
{
    unsigned lo = 0, hi = s_cpuid_nsites;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (s_cpuid_sites[mid] == va)
            return 1;
        if (s_cpuid_sites[mid] < va)
            lo = mid + 1;
        else
            hi = mid;
    }
    return 0;
}

/* Does an instruction that loads eax end at p? (the leaf, set up for cpuid) */
static int loads_eax_before(const uint8_t *p)
{
    return p[-5] == 0xB8                                            /* mov eax, imm32 */
        || (p[-3] == 0x8B && p[-2] == 0x45)                         /* mov eax, [ebp+d8] */
        || (p[-6] == 0x8B && p[-5] == 0x85)                         /* mov eax, [ebp+d32] */
        || (p[-4] == 0x8B && p[-3] == 0x44 && p[-2] == 0x24)        /* mov eax, [esp+d8] */
        || ((p[-2] == 0x33 || p[-2] == 0x31) && p[-1] == 0xC0)      /* xor eax, eax */
        || (p[-2] == 0x8B && (p[-1] & 0xF8) == 0xC0)                /* mov eax, r32 */
        || (p[-2] == 0x89 && (p[-1] & 0xC7) == 0xC0);               /* mov eax, r32 */
}

/* Patch mode: each cpuid in the image becomes ud2 (0F 0B). */
static void cpuid_scan_image(void)
{
    const uint32_t base = 0x10000u;
    uint32_t size, a;

    if (cpuid_mode() == 1)
        fprintf(stderr, "[native] cpuid: trapped (CPUID faulting)\n");
    if (cpuid_mode() != 2 || G32(base) != 0x48454258u)     /* "XBEH" */
        return;
    size = G32(base + 0x10C);                               /* SizeOfImage */
    if (size < 16 || size > 0x4000000u)
        return;
    for (a = base + 8; a + 2 <= base + size; a++) {
        uint8_t *p = (uint8_t *)(uintptr_t)a;
        /* or a serialising cpuid before rdtsc, a timing probe */
        if (p[0] != 0x0F || p[1] != 0xA2
                || !(loads_eax_before(p) || (p[2] == 0x0F && p[3] == 0x31)))
            continue;
        if (s_cpuid_nsites == sizeof s_cpuid_sites / sizeof s_cpuid_sites[0])
            break;
        raw_mprotect((uintptr_t)p & ~(uintptr_t)4095, 8192, PROT_READ | PROT_WRITE | PROT_EXEC);
        p[1] = 0x0B;
        s_cpuid_sites[s_cpuid_nsites++] = a;                /* ascending */
    }
    fprintf(stderr, "[native] cpuid: patched %u in the image to ud2\n", s_cpuid_nsites);
}

/* cpuid (0F A2) at a fault, or a patched one (0F 0B): 1 if handled. */
static int emulate_cpuid(ucontext_t *uc, int in_guest)
{
    greg_t *g = uc->uc_mcontext.gregs;
    const uint8_t *ip = in_guest ? (const uint8_t *)(uintptr_t)(uint32_t)g[REG_RIP]
                                 : (const uint8_t *)(uintptr_t)g[REG_RIP];
    uint32_t leaf, a = 0, b = 0, c = 0, d = 0;

    if (!s_cpuid_mode || (uintptr_t)ip < 0x10000u || ip[0] != 0x0F)
        return 0;
    if (ip[1] == 0x0B) {
        if (!in_guest || !cpuid_patched_at((uint32_t)g[REG_RIP]))
            return 0;
    } else if (ip[1] != 0xA2) {
        return 0;
    } else if (!in_guest) {
        /* Unconditionally, as for rdtsc: a clone inherits the trap with its
         * own flag clear. */
        s_cpuid_trapped = 0;
        syscall(SYS_arch_prctl, ARCH_SET_CPUID, 1);
        return 1;
    }
    leaf = (uint32_t)g[REG_RAX];
    if (leaf == 0) {
        a = 2;
        b = 0x756E6547; d = 0x49656E69; c = 0x6C65746E;    /* GenuineIntel */
    } else if (leaf == 1) {
        a = 0x0683;                     /* family 6, model 8, stepping 3 */
        d = 0x0383F9FF;                 /* fpu..cmov, mmx, fxsr, sse */
    }
    g[REG_RAX] = (greg_t)a;
    g[REG_RBX] = (greg_t)b;
    g[REG_RCX] = (greg_t)c;
    g[REG_RDX] = (greg_t)d;
    g[REG_RIP] += 2;
    return 1;
}
#else
static void cpuid_trap(int on) { (void)on; }
static int emulate_cpuid(ucontext_t *uc, int in_guest) { (void)uc; (void)in_guest; return 0; }
static void cpuid_scan_image(void) { }
#endif

static void tsc_trap(int on)
{
    cpuid_trap(on);
    if (!tsc_mode() || s_tsc_trapped == on)
        return;
    s_tsc_trapped = on;
#if !defined(NATIVE_PS4)
    syscall(SYS_prctl, PR_SET_TSC, on ? PR_TSC_SIGSEGV : PR_TSC_ENABLE, 0, 0, 0);
#endif
}

/* The console's counter: raw syscall, as the vDSO's would fault again. */
static uint64_t tsc_guest(void)
{
    static uint64_t origin;
    struct timespec ts;
    uint64_t ns;
    raw_monotonic(&ts);
    ns = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    if (!origin)
        __atomic_compare_exchange_n(&origin, &(uint64_t){0}, ns, 0,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    ns -= origin;
    return (uint64_t)(((unsigned __int128)ns * XBOX_TSC_HZ) / 1000000000ull);
}

/* The XDK's QueryPerformanceCounter, the one rdtsc a title calls in a loop
 * (Simpsons: 99.9% of its traps, 30,000 a second through a load, which is
 * where its loading screens went black for minutes):
 *
 *     mov ecx, [esp+4] ; rdtsc ; mov [ecx], eax ; mov [ecx+4], edx
 *     xor eax, eax ; inc eax ; ret 4
 *
 * Found by its bytes the first time its rdtsc traps, it is sent to a gate
 * instead (NATIVE_QPC_SLOT, answered in native_kernel_call): a kernel call
 * is a far call, a trap a signal. The rdtsc becomes a short jump -- a
 * two-byte store, so a thread fetching it sees one or the other -- to a
 * near jump to the gate, written first into the alignment padding (int3
 * bytes after a ret) within reach. No padding near: it keeps trapping. */
#define NATIVE_QPC_SLOT  0xFFFF0001u
#define NATIVE_QPC_STUB  (NATIVE_GATE_VA + 0x80u)

static const uint8_t k_qpc[] = { 0x8B, 0x4C, 0x24, 0x04, 0x0F, 0x31, 0x89, 0x01, 0x89, 0x51,
                                 0x04, 0x33, 0xC0, 0x40, 0xC2, 0x04, 0x00 };

/* No padding in reach (Crash Nitro Kart packs its functions): the jump to
 * the gate goes over the function's own first five bytes, the mov and the
 * rdtsc's first byte. In order, so no thread ever decodes half a jump: a
 * two-byte self-loop over the head first (a thread arriving there waits),
 * then bytes 2-4, then the jump's first two bytes over the loop. A thread
 * that had run the mov but not the rdtsc wakes on the jump's last byte;
 * qpc_resume_patched finishes its rdtsc. */
static uint32_t s_qpc_heads[16];
static int s_qpc_nheads;

static void qpc_patch_head(uint32_t a)
{
    uint8_t *f = (uint8_t *)(uintptr_t)(a - 4);
    int32_t rel = (int32_t)(NATIVE_QPC_STUB - (a - 4 + 5));
    uint8_t b[5];
    uintptr_t pg = (uintptr_t)f & ~(uintptr_t)4095;

    if (s_qpc_nheads == (int)(sizeof s_qpc_heads / sizeof s_qpc_heads[0]))
        return;
    b[0] = 0xE9;
    memcpy(b + 1, &rel, 4);
    s_qpc_heads[s_qpc_nheads] = a;
    __atomic_store_n(&s_qpc_nheads, s_qpc_nheads + 1, __ATOMIC_RELEASE);
    raw_mprotect(pg, 8192, PROT_READ | PROT_WRITE | PROT_EXEC);
    __atomic_store_n((uint16_t *)f, (uint16_t)0xFEEB, __ATOMIC_RELEASE);   /* jmp $ */
    f[2] = b[2]; f[3] = b[3]; f[4] = b[4];
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_store_n((uint16_t *)f, (uint16_t)(b[0] | b[1] << 8), __ATOMIC_RELEASE);
    {
        char m[112];
        int n = snprintf(m, sizeof m, "[native] QueryPerformanceCounter at 0x%08X sent to the gate (head)\n", a - 4);
        if (n > 0) raw_write(2, m, (size_t)n);
    }
}

/* A fault at a patched head's rdtsc address: a thread that had run the mov
 * before the patch. Answer its rdtsc and step past it. */
static int qpc_resume_patched(ucontext_t *uc)
{
    greg_t *g = uc->uc_mcontext.gregs;
    uint32_t rip = (uint32_t)g[REG_RIP];
    int k, n = __atomic_load_n(&s_qpc_nheads, __ATOMIC_ACQUIRE);
    for (k = 0; k < n; k++) {
        if (s_qpc_heads[k] == rip) {
            uint64_t v = tsc_guest();
            g[REG_RAX] = (greg_t)(uint32_t)v;
            g[REG_RDX] = (greg_t)(uint32_t)(v >> 32);
            g[REG_RIP] += 2;
            return 1;
        }
    }
    return 0;
}

static void qpc_patch(uint32_t a)
{
    static uint32_t seen[64];
    static int nseen;
    uint8_t *ip = (uint8_t *)(uintptr_t)a;
    int32_t d;
    int k;

    for (k = 0; k < nseen; k++)
        if (seen[k] == a)
            return;
    if (nseen < 64)
        seen[nseen++] = a;
    if (memcmp(ip - 4, k_qpc, sizeof k_qpc))
        return;
    /* Five int3 bytes after a ret (C3, or C2 imm16), within a short jump. */
    for (d = -120; d <= 120; d++) {
        uint8_t *q = ip + 2 + d;
        int n;
        if (q >= ip - 4 && q < ip + (int)sizeof k_qpc)
            continue;
        for (n = 0; n < 5 && q[n] == 0xCC; n++) ;
        if (n < 5)
            continue;
        if (!(q[-1] == 0xC3 || q[-1] == 0xCC || q[-3] == 0xC2))
            continue;
        {
            uintptr_t pg = ((uintptr_t)(q < ip ? q : ip)) & ~(uintptr_t)4095;
            int32_t rel = (int32_t)(NATIVE_QPC_STUB - ((uint32_t)(uintptr_t)q + 5));
            uint16_t jmp = (uint16_t)(0xEB | (uint16_t)((uint8_t)(int8_t)(q - (ip + 2))) << 8);
            raw_mprotect(pg, 8192, PROT_READ | PROT_WRITE | PROT_EXEC);
            q[0] = 0xE9;
            memcpy(q + 1, &rel, 4);
            __atomic_store_n((uint16_t *)ip, jmp, __ATOMIC_RELEASE);
        }
        {
            char b[96];
            int m = snprintf(b, sizeof b, "[native] QueryPerformanceCounter at 0x%08X sent to the gate\n", a - 4);
            if (m > 0) raw_write(2, b, (size_t)m);
        }
        return;
    }
    qpc_patch_head(a);
}

#if defined(NATIVE_PS4)
/* No rdtsc trap on the PS4: find the XDK's QueryPerformanceCounter in the
 * image up front and send each copy to the gate. Other rdtsc reads see the
 * host's counter. */
static void qpc_scan_image(void)
{
    const uint32_t base = 0x10000u;
    uint32_t size, a, n = 0;

    if (G32(base) != 0x48454258u)            /* "XBEH" */
        return;
    size = G32(base + 0x10C);                /* SizeOfImage */
    if (size < sizeof k_qpc || size > 0x4000000u)
        return;
    for (a = base; a + sizeof k_qpc <= base + size; a++) {
        const uint8_t *p = (const uint8_t *)(uintptr_t)a;
        if (p[0] == 0x8B && p[4] == 0x0F && p[5] == 0x31
                && !memcmp(p, k_qpc, sizeof k_qpc)) {
            qpc_patch(a + 4);
            n++;
        }
    }
    fprintf(stderr, "[native] %u QueryPerformanceCounter copies in the image\n", n);
}
#endif

/* rdtsc (0F 31) or rdtscp (0F 01 F9) at the fault: 1 if emulated. */
static int emulate_tsc(ucontext_t *uc, int in_guest)
{
    greg_t *g = uc->uc_mcontext.gregs;
    const uint8_t *ip = in_guest ? (const uint8_t *)(uintptr_t)(uint32_t)g[REG_RIP]
                                 : (const uint8_t *)(uintptr_t)g[REG_RIP];
    int len, p = ip[1] == 0x01;
    uint64_t v;
    uint32_t aux = 0;

    if ((uintptr_t)ip < 0x10000u || ip[0] != 0x0F)
        return 0;
    if (ip[1] == 0x31)
        len = 2;
    else if (ip[1] == 0x01 && ip[2] == 0xF9)
        len = 3;
    else
        return 0;
    if (in_guest) {
        v = tsc_guest();
        if (len == 2)
            qpc_patch((uint32_t)g[REG_RIP]);
    } else {
        /* Host code: lift the trap and run the instruction again, natively.
         * The way back into the guest arms it again. Unconditionally: a
         * thread a trapped one created inherits the trap (clone copies it)
         * with its own flag still clear, and a no-op here re-ran the
         * rdtsc into the same fault for ever. */
        s_tsc_trapped = 0;
#if !defined(NATIVE_PS4)
        syscall(SYS_prctl, PR_SET_TSC, PR_TSC_ENABLE, 0, 0, 0);
#endif
        return 1;
    }
    g[REG_RAX] = (greg_t)(uint32_t)v;
    g[REG_RDX] = (greg_t)(uint32_t)(v >> 32);
    if (p)
        g[REG_RCX] = (greg_t)aux;
    g[REG_RIP] += len;
    return 1;
}

/* This host thread's state, made on first use. */
static NativeThread *nt_self(void)
{
    NativeThread *t = nt_get();
    if (t)
        return t;
    t = (NativeThread *)calloc(1, sizeof *t);
    if (!t) {
        fprintf(stderr, "[native] out of memory for thread state\n");
        abort();
    }
#if defined(NATIVE_PS4)
    t->tid = nt_thread_id();
    xbox_fbsd_syscall3(XBOX_FBSD_SYS_sysarch, XBOX_FBSD_AMD64_GET_FSBASE,
                       (long)&t->host_fsbase, 0);
#else
    t->tid = (long)syscall(SYS_gettid);
#endif
    t->guest_mxcsr = 0x1F80;          /* power-on: all exceptions masked */
    t->guest_fcw = 0x027F;            /* XDK CRT: 53-bit precision, masked */
    /* Signals taken in guest code must not land on the title's stack: a
     * signal frame with AVX state is several KB and Xbox stacks are small. */
    {
        size_t sz = 256 * 1024;
        stack_t ss;
        t->altstack = malloc(sz);
        ss.ss_sp = t->altstack;
        ss.ss_size = sz;
        ss.ss_flags = 0;
        if (t->altstack)
            sigaltstack(&ss, NULL);
    }
#if defined(NATIVE_PS4)
    s_nt_self = t;
    nt_register(t);
#else
    __asm__ volatile("wrgsbase %0" :: "r"((uint64_t)(uintptr_t)t));
    {
        /* A trapped creator's trap came along with the clone. */
        int st = 0;
        if (syscall(SYS_prctl, PR_GET_TSC, &st, 0, 0, 0) == 0)
            s_tsc_trapped = st == PR_TSC_SIGSEGV;
        /* and the cpuid trap (ARCH_GET_CPUID is 0 while it faults) */
        if (syscall(SYS_arch_prctl, ARCH_GET_CPUID, 0, 0, 0, 0) == 0)
            s_cpuid_trapped = 1;
    }
#endif
    return t;
}

/* The TIB this thread's guest code sees through fs:. The bridge keeps it in
 * g_fs_base; a host thread the bridge did not give one still holds the TLS
 * initialiser (0x4000), which natively means the main TIB. */
static uint32_t guest_tib(void)
{
    return (!g_fs_base || g_fs_base == XBOX_TIB_MAIN) ? g_xbox_tib_main : g_fs_base;
}

/* ── Guest calls (recomp ABI in, native out) ───────────────── */

/* The caller pushed the arguments and a dummy return address at g_esp and
 * set the register globals; on return g_esp is what the routine's own ret
 * left, exactly as for a recompiled function. */
static void native_call(uint32_t va)
{
    NativeThread *t = nt_self();
    uint8_t outer[NT_REGS_LEN];

    memcpy(outer, (uint8_t *)t + NT_REGS_OFF, NT_REGS_LEN);
    G32(g_esp) = NATIVE_RETURN_VA;
    t->eax = g_eax; t->ecx = g_ecx; t->edx = g_edx; t->ebx = g_ebx;
    t->esi = g_esi; t->edi = g_edi; t->ebp = g_ebp;
    t->esp = g_esp;
    t->eip = va;
    t->guest_fsbase = guest_tib();
#if defined(NATIVE_PS4)
    native_apply_tib(t);
#endif
    if (t->depth < 16)
        t->entry_esp[t->depth] = g_esp;
    t->depth++;
    tsc_trap(1);
    native_enter(t);
    t->depth--;
    g_eax = t->eax; g_ecx = t->ecx; g_edx = t->edx; g_ebx = t->ebx;
    g_esi = t->esi; g_edi = t->edi; g_ebp = t->ebp;
    g_esp = t->esp;
    {
        uint32_t mx = t->guest_mxcsr; uint16_t cw = t->guest_fcw;
        memcpy((uint8_t *)t + NT_REGS_OFF, outer, NT_REGS_LEN);
        /* FPU modes are thread state, not call state: keep what the
         * routine set (a D3D init sets rounding/precision for good). */
        t->guest_mxcsr = mx; t->guest_fcw = cw;
    }
}

static int s_sp_on;
static void sp_count_kcall(uint32_t slot, uint32_t ret);

/* The last kernel calls, for the crash report: a corrupted callee-saved
 * register or a bad pointer handed to a helper is usually left by one of
 * the few calls just before the fault. Desktop only. */
#if defined(__linux__) && !defined(__ORBIS__) && !defined(__XSDK__)
#define KRING 48
static struct { void *t; uint32_t slot, ret, esp, eax, esp_out, a[4]; } s_kring[KRING];
static volatile uint32_t s_kring_n;
#endif

void native_kcall_ring_dump(void)
{
#if defined(__linux__) && !defined(__ORBIS__) && !defined(__XSDK__)
    uint32_t n = s_kring_n, i = n > KRING ? n - KRING : 0;
    fprintf(stderr, "  last kernel calls (oldest first):\n");
    for (; i < n; i++) {
        const typeof(s_kring[0]) *k = &s_kring[i % KRING];
        fprintf(stderr, "    t%04X slot %3u ret %08X esp %08X->%08X eax %08X args %08X %08X %08X %08X\n",
                (unsigned)(((uintptr_t)k->t >> 4) & 0xFFFF), k->slot, k->ret, k->esp,
                k->esp_out, k->eax, k->a[0], k->a[1], k->a[2], k->a[3]);
    }
#endif
}

/* Called from native_kgate64 on the host stack, host fs restored. */
void native_kernel_call(NativeThread *t);
void native_kernel_call(NativeThread *t)
{
    uint8_t saved[NT_REGS_LEN];
    uint32_t slot = t->eax;
    uint32_t ret = G32(t->esp);
    recomp_func_t fn;

    if (s_sp_on)
        sp_count_kcall(slot, ret);

    if (slot == NATIVE_QPC_SLOT) {          /* QueryPerformanceCounter(LARGE_INTEGER *) */
        uint64_t v = tsc_guest();
        uint32_t out = G32(t->esp + 4);
        G32(out) = (uint32_t)v;
        G32(out + 4) = (uint32_t)(v >> 32);
        t->eax = 1;
        t->esp += 8;
        t->eip = ret;
        return;
    }

#if defined(__linux__) && !defined(__ORBIS__) && !defined(__XSDK__)
    uint32_t kr = __atomic_fetch_add(&s_kring_n, 1, __ATOMIC_RELAXED) % KRING;
    s_kring[kr].t = t; s_kring[kr].slot = slot; s_kring[kr].ret = ret;
    s_kring[kr].esp = t->esp; s_kring[kr].esp_out = 0; s_kring[kr].eax = 0;
    { int ai; for (ai = 0; ai < 4; ai++) s_kring[kr].a[ai] = G32(t->esp + 4 + ai * 4); }
#endif
    memcpy(saved, (uint8_t *)t + NT_REGS_OFF, NT_REGS_LEN);
    g_esp = t->esp;
    g_ecx = t->ecx; g_edx = t->edx; g_ebx = t->ebx;
    g_esi = t->esi; g_edi = t->edi; g_ebp = t->ebp;
    g_eax = 0;
    fn = recomp_lookup_kernel(0xFE000000u + slot * 4u);
    if (fn) {
        fn();
    } else {
        fprintf(stderr, "[native] kernel stub for bad slot %u\n", slot);
        g_esp += 4;
    }
    /* A suspend that arrived while this thread was in host code lands here,
     * on its way back to the title (see suspend_signal). */
    if (t->depth == 1 && w32_SuspendPending() && xbox_IrqlIsPassive()
            && !xbox_CsHeld())      /* else: on return from the last Leave */
        w32_SuspendPark();
    tsc_trap(1);
    memcpy((uint8_t *)t + NT_REGS_OFF, saved, NT_REGS_LEN);
    t->eax = g_eax;
    t->edx = g_edx;
    t->ecx = g_ecx;
    t->esp = g_esp;       /* past the return address and stdcall args */
    t->eip = ret;
#if defined(__linux__) && !defined(__ORBIS__) && !defined(__XSDK__)
    if (s_kring[kr].t == t && s_kring[kr].slot == slot) {
        s_kring[kr].esp_out = g_esp; s_kring[kr].eax = g_eax;
    }
#endif

    /* A nested guest call that never returned. An exception handler the
     * kernel called (RtlRaiseException's dispatch) may finish by jumping
     * into the frame that catches -- a C++ catch does exactly that -- and
     * the guest goes on from there, above the stack the nested call started
     * on. Its native_enter frame, and the host frames of the kernel call
     * that made it, are dead: drop them, so the next kernel call runs below
     * the level the guest is really at and a later return lands there. */
    while (t->depth > 1 && t->depth <= 16) {
        uint32_t e = t->entry_esp[t->depth - 1];
        if (!(t->esp > e && t->esp - e < 0x100000u))
            break;
        t->cur_rsp = *(uint64_t *)(uintptr_t)t->cur_rsp;
        t->depth--;
    }
}

/* ── Trampolines: recomp_func_t for a guest address ──────────
 *
 *   mov edi, va ; jmp [rip+0] ; .quad native_call
 *
 * One per distinct address, kept forever (a title names a few thousand). */
#define TRAMP_SIZE   32
#define TRAMP_CHUNK  (1u << 20)
#define TRAMP_HASH   (1u << 16)

static pthread_mutex_t s_tramp_lock = PTHREAD_MUTEX_INITIALIZER;
static uint8_t *s_tramp_cur, *s_tramp_end;
static struct { uint32_t va; recomp_func_t fn; } s_tramp_map[TRAMP_HASH];
static unsigned s_tramp_count;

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
            uint64_t target = (uint64_t)(uintptr_t)native_call;
            s_tramp_cur += TRAMP_SIZE;
            p[0] = 0xBF; memcpy(p + 1, &va, 4);              /* mov edi, va */
            p[5] = 0xFF; p[6] = 0x25; memset(p + 7, 0, 4);    /* jmp [rip+0] */
            memcpy(p + 11, &target, 8);
            fn = (recomp_func_t)(void *)p;
            s_tramp_map[h].va = va;
            s_tramp_map[h].fn = fn;
            s_tramp_count++;
        }
    }
    pthread_mutex_unlock(&s_tramp_lock);
    return fn;
}

/* The two lookups the runtime asks a game target for. */
recomp_func_t recomp_lookup(uint32_t va)
{
    uint32_t stub_end = NATIVE_STUB_VA + XBOX_KERNEL_THUNK_TABLE_SIZE * NATIVE_STUB_STRIDE;

    if (!va)
        return NULL;
    /* The kernel's synthetic thunk VAs: let recomp_lookup_kernel take them. */
    if (va >= 0xFE000000u && va < 0xFE000000u + XBOX_KERNEL_THUNK_TABLE_SIZE * 4u)
        return NULL;
    /* Our own stubs, handed out through the thunk table (an export used as
     * a callback): straight to the bridge, no round trip through 32-bit. */
    if (va >= NATIVE_STUB_VA && va < stub_end)
        return recomp_lookup_kernel(0xFE000000u
                                    + (va - NATIVE_STUB_VA) / NATIVE_STUB_STRIDE * 4u);
    return tramp_for(va);
}

recomp_func_t recomp_lookup_manual(uint32_t va)
{
    (void)va;
    return NULL;
}

/* The recompiled targets build a flat table here; nothing to do natively. */
int recomp_dispatch_init(void) { return 1; }

/* ── Signals ─────────────────────────────────────────────────
 *
 * A signal that interrupts guest code arrives in 64-bit mode with the
 * title's TIB as the fs base, and glibc (errno, stdio, the stack canary)
 * reads its TLS through fs. Every handler the process registers goes through
 * native_sig_entry, which puts the host base back first and restores the
 * guest's on the way out. Linked with -Wl,--wrap=sigaction. */
typedef void (*sa3_t)(int, siginfo_t *, void *);
static struct sigaction s_user_act[65];

int native_ctx_is_guest(const void *ucv)
{
    const ucontext_t *uc = (const ucontext_t *)ucv;
    return (uc->uc_mcontext.gregs[REG_CSGSFS] & 0xFFFF) == NATIVE_CS32;
}

extern uint32_t xbox_VblankCount(void);

/* A byte read from an MCPX I/O port. Everything reads 0 except what a title
 * is known to act on.
 *
 * 0x80C0 is the ACPI/GPIO block's input register; bit 5 carries the video
 * encoder's field signal. XDK D3D's vblank handler reads it to set the
 * current field, and D3DDevice_GetDisplayFieldStatus reports it. Held at 0
 * the field read "odd" for ever, and a movie player that starts its clock on
 * an even field (Black's XMV intro) never started. On an interlaced
 * display the field flips every vblank, so it follows the vblank count. */
static uint8_t io_in8(uint32_t port)
{
    if (port == 0x80C0)
        return (uint8_t)((xbox_VblankCount() & 1u) << 5);
    return 0;
}

/* Instructions a title runs that are privileged on a PC: XDK code at ring 0
 * on the console. #GP in compatibility mode; skipped or given a neutral
 * answer. Returns 1 if handled. */
static int emulate_privileged(ucontext_t *uc)
{
    greg_t *g = uc->uc_mcontext.gregs;
    const uint8_t *ip = (const uint8_t *)(uintptr_t)(uint32_t)g[REG_RIP];
    int len = 0;

    /* A guest that jumped through a NULL pointer faults here too (si_addr is
     * 0 for both); there is no instruction to look at, and reading one would
     * turn the title's crash into a fault inside this handler. */
    if ((uint32_t)g[REG_RIP] < 0x10000u)
        return 0;
    switch (ip[0]) {
    case 0xCD:
        /* int 2Dh: the NT debug service (DbgPrint, DbgPrompt, symbol
         * loads), always followed by int3. With no debugger attached the
         * kernel returns STATUS_SUCCESS and resumes past the int3. eax is
         * the service: 1 print (ecx = text, edx = length), 2 prompt (no
         * input: 0 characters). */
        if (ip[1] != 0x2D)
            break;
        if ((uint32_t)g[REG_RAX] == 1 && (uint32_t)g[REG_RCX] >= 0x10000u) {
            const char *s = (const char *)(uintptr_t)(uint32_t)g[REG_RCX];
            uint32_t n = (uint32_t)g[REG_RDX] & 0xFFFF, i;
            /* The Xbox kernel passes ecx = a STRING (USHORT Length,
             * USHORT MaximumLength, PCHAR Buffer), not the text itself:
             * read as text it printed the header and whatever followed.
             * Take it as a STRING when it looks like one. */
            {
                const uint16_t *hdr = (const uint16_t *)s;
                uint32_t buf = *(const uint32_t *)(s + 4);
                if (hdr[0] && hdr[0] <= hdr[1] && buf >= 0x10000u && buf < 0xF0000000u) {
                    s = (const char *)(uintptr_t)buf;
                    n = hdr[0];
                }
            }
            char line[512];
            if (n >= sizeof line) n = sizeof line - 1;
            for (i = 0; i < n; i++) line[i] = (s[i] == '\n' || s[i] == '\r' || (unsigned char)s[i] >= 0x20) ? s[i] : '.';
            while (i && (line[i - 1] == '\n' || line[i - 1] == '\r')) i--;
            line[i] = 0;
            fprintf(stderr, "[DbgPrint] %s\n", line);
        }
        g[REG_RAX] = 0;
        g[REG_RIP] += ip[2] == 0xCC ? 3 : 2;
        return 1;
    case 0xFA: case 0xFB: len = 1; break;             /* cli / sti */
    case 0xF4: len = 1; sched_yield(); break;          /* hlt */
    case 0xE4: case 0xEC: {                            /* in al */
        uint32_t port = ip[0] == 0xE4 ? ip[1] : (uint32_t)(g[REG_RDX] & 0xFFFF);
        g[REG_RAX] = (g[REG_RAX] & ~0xFFll) | io_in8(port);
        len = ip[0] == 0xE4 ? 2 : 1;
        break;
    }
    case 0xE5: case 0xED:                              /* in eax */
        g[REG_RAX] = 0; len = ip[0] == 0xE5 ? 2 : 1; break;
    case 0xE6: case 0xE7: len = 2; break;              /* out imm8 */
    case 0xEE: case 0xEF: len = 1; break;              /* out dx */
    case 0x0F:
        if (ip[1] == 0x09 || ip[1] == 0x08 || ip[1] == 0x30) len = 2;   /* wbinvd invd wrmsr */
        else if (ip[1] == 0x32) { g[REG_RAX] = 0; g[REG_RDX] = 0; len = 2; }  /* rdmsr */
        else if (ip[1] == 0x01 && (ip[2] & 0x38) == 0x38) len = 3;       /* invlpg [reg] */
        break;
    default:
        break;
    }
    if (!len)
        return 0;
    {
        static int shown;
        if (shown++ < 8)
            RECOMP_VLOG("[native] emulated privileged %02X %02X at 0x%08X\n",
                    ip[0], ip[1], (uint32_t)g[REG_RIP]);
    }
    g[REG_RIP] += len;
    return 1;
}

extern int xbox_Nv2aGuardFault(void *ucv, uintptr_t addr);

/* A general-protection fault or privileged instruction (in/out, cli, hlt,
 * int 2Dh). Linux: SIGSEGV (or SIGILL) with si_addr NULL. FreeBSD/PS4:
 * SIGBUS with trap T_PROTFLT (9), or T_PRIVINFLT (1), si_addr = rip. */
static int is_gp_fault(int sig, const siginfo_t *si, const ucontext_t *uc)
{
#if defined(NATIVE_PS4)
    unsigned trap = (unsigned)(uc->uc_mcontext.gregs[REG_TRAPNO] & 0xFFFFFFFF);
    (void)si;
    return (sig == SIGBUS || sig == SIGSEGV || sig == SIGILL) && (trap == 9 || trap == 1);
#else
    (void)uc;
    return (sig == SIGSEGV || sig == SIGILL) && si->si_addr == NULL;
#endif
}

static void native_sig_entry(int sig, siginfo_t *si, void *ucv)
{
    NativeThread *t = nt_get();
    uint64_t fsb, host = 0;
    int swapped = 0, in_guest;
    uint32_t saved_esp = 0;

#if defined(NATIVE_PS4)
    /* The kernel enters every handler with the host's fs base. */
    fsb = 0;
    (void)host;
    if (0) {
#else
    __asm__ volatile("rdfsbase %0" : "=r"(fsb));
    if (t && t->host_fsbase && fsb != t->host_fsbase) {
#endif
        host = t->host_fsbase;
        __asm__ volatile("wrfsbase %0" :: "r"(host));
        swapped = 1;
    }

    /* g_esp is the guest esp only during a kernel call; between calls it is
     * whatever the last one left, above the frames the title has pushed
     * since. A handler that interrupted guest code can still run guest code:
     * an emulated MMIO write releases the dispatch gate, whose release point
     * drains DPCs onto g_esp. Point it below the interrupted esp for the
     * handler, so those frames land in free stack instead of over live ones
     * (Conker: DirectSound's timer DPC overwrote a std::string). The margin
     * covers a push the MMIO emulation completes. */
    in_guest = native_ctx_is_guest(ucv);
    if (in_guest) {
        saved_esp = g_esp;
        g_esp = ((uint32_t)((ucontext_t *)ucv)->uc_mcontext.gregs[REG_RSP] - 128) & ~0xFu;
    }

    if ((sig == SIGSEGV || sig == SIGILL) && in_guest
            && qpc_resume_patched((ucontext_t *)ucv)) {
        /* mid-QPC when its head was patched */
    } else if (sig == SIGSEGV && si->si_addr == NULL && tsc_mode()
            && emulate_tsc((ucontext_t *)ucv, in_guest)) {
        /* rdtsc on a trapped thread */
    } else if (((sig == SIGSEGV && si->si_addr == NULL) || (sig == SIGILL && in_guest))
            && emulate_cpuid((ucontext_t *)ucv, in_guest)) {
        /* cpuid on a trapped thread */
    } else {
    /* Anything else runs with rdtsc allowed: the handlers below can read the
     * clock (the vDSO's rdtsc), and a fault inside a SIGSEGV handler, with
     * SIGSEGV blocked, would kill the process. */
    int tsc_lift = s_tsc_trapped;
    if (tsc_lift)
        tsc_trap(0);
    if (in_guest && is_gp_fault(sig, si, (ucontext_t *)ucv)
            && emulate_privileged((ucontext_t *)ucv)) {
        /* handled */
    } else if (sig == SIGSEGV && in_guest
            && xbox_Nv2aGuardFault(ucv, (uintptr_t)si->si_addr)) {
        /* a register on the guarded PGRAPH page (write-1-to-clear INTR) */
    } else {
        struct sigaction *ua = &s_user_act[sig];
        if (ua->sa_flags & SA_SIGINFO) {
            if (ua->sa_sigaction)
                ua->sa_sigaction(sig, si, ucv);
        } else if (ua->sa_handler == SIG_DFL) {
            signal(sig, SIG_DFL);           /* return re-raises and dies */
        } else if (ua->sa_handler != SIG_IGN && ua->sa_handler) {
            ua->sa_handler(sig);
        }
    }
    if (tsc_lift)
        tsc_trap(1);
    }

    if (in_guest)
        g_esp = saved_esp;
#if !defined(NATIVE_PS4)
    if (swapped)
        __asm__ volatile("wrfsbase %0" :: "r"(fsb));
#else
    (void)swapped; (void)fsb;
#endif
}

#if defined(NATIVE_PS4)
/* orbis_signal_fix.h sends every sigaction() call here. */
#define __real_sigaction xbox_ps4_sigaction_raw
#define __wrap_sigaction xbox_ps4_sigaction
#else
int __real_sigaction(int, const struct sigaction *, struct sigaction *);
#endif
int __wrap_sigaction(int sig, const struct sigaction *act, struct sigaction *old);
int __wrap_sigaction(int sig, const struct sigaction *act, struct sigaction *old)
{
    struct sigaction prev_user;
    int r;

    if (sig <= 0 || sig > 64)
        return __real_sigaction(sig, act, old);
    prev_user = s_user_act[sig];
    if (act && (act->sa_flags & SA_SIGINFO
                ? act->sa_sigaction != NULL
                : (act->sa_handler != SIG_DFL && act->sa_handler != SIG_IGN))) {
        struct sigaction w = *act;
        s_user_act[sig] = *act;
        w.sa_sigaction = native_sig_entry;
        w.sa_flags = (act->sa_flags | SA_SIGINFO | SA_ONSTACK) & ~SA_RESETHAND;
        r = __real_sigaction(sig, &w, old);
    } else {
        if (act)
            memset(&s_user_act[sig], 0, sizeof s_user_act[sig]);
        r = __real_sigaction(sig, act, old);
    }
    if (r == 0 && old && old->sa_sigaction == native_sig_entry)
        *old = prev_user;
    return r;
}

/* ── Setup ─────────────────────────────────────────────────── */

static int make_fs_selector(void)
{
#if defined(NATIVE_PS4)
    g_native_fs_sel = NATIVE_FS32;    /* GDT GUGS32: base = low 32 bits of GS base */
    return 1;
#else
    struct user_desc d;
    memset(&d, 0, sizeof d);
    d.entry_number = 0;
    d.base_addr = 0;
    d.limit = 0xFFFFF;
    d.seg_32bit = 1;
    d.limit_in_pages = 1;
    d.useable = 1;
    if (syscall(SYS_modify_ldt, 1, &d, sizeof d) != 0) {
        fprintf(stderr, "[native] modify_ldt failed: %s\n", strerror(errno));
        return 0;
    }
    g_native_fs_sel = (0 << 3) | 4 | 3;   /* LDT index 0, RPL 3 */
    return 1;
#endif
}

static void put_far64_tramp(uint8_t *p, void *target)
{
    uint64_t a = (uint64_t)(uintptr_t)target;
    p[0] = 0x49; p[1] = 0xBB; memcpy(p + 2, &a, 8);   /* movabs r11, target */
    p[10] = 0x41; p[11] = 0xFF; p[12] = 0xE3;          /* jmp r11 */
}

/* ── Thread suspension ──────────────────────────────────────
 *
 * SuspendThread on another thread signals it (win32_compat.c). The Xbox
 * kernel suspends through an APC, which runs only at PASSIVE_LEVEL and never
 * in the middle of kernel code, so the thread parks here only if the signal
 * interrupted the title's own code at the top level (not a DPC or callback
 * the host is running, not at raised IRQL). Otherwise it acknowledges, and
 * native_kernel_call parks it on its way back to the title. */
static void suspend_signal(int sig, siginfo_t *si, void *ucv)
{
    NativeThread *t = nt_get();
    (void)sig; (void)si;
    if (w32_SuspendPending() && t && t->depth == 1
            && native_ctx_is_guest(ucv) && xbox_IrqlIsPassive()
            && !xbox_CsHeld())
        w32_SuspendPark();
    else
        w32_SuspendAck();
}

static void suspend_init(void)
{
    const char *e = getenv("RECOMP_SUSPEND");
    struct sigaction sa;
    if (e && !strcmp(e, "count")) {        /* the old counting-only SuspendThread */
        fprintf(stderr, "[native] SuspendThread of another thread only counts (RECOMP_SUSPEND=count)\n");
        return;
    }
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = suspend_signal;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGRTMIN + 3, &sa, NULL) == 0)
        w32_SetSuspendSignal(SIGRTMIN + 3);
}


/* ── Critical sections without the gate ──────────────────────
 *
 * With RECOMP_CS_MODE=guest a critical section lives in the title's own
 * RTL_CRITICAL_SECTION (kernel_rtl.c): LockCount at +0x10 (-1 free),
 * RecursionCount +0x14, OwningThread +0x18 = the owner's TIB, which every
 * thread has at fs:[0x1C] (KPCR.SelfPcr). The uncontended Enter and Leave
 * then need no host code at all, and a title that polls a lock -- Morrowind
 * takes and drops one ~400,000 times a second on two threads -- pays a
 * gate crossing (two system calls on the PS4) for each. These routines do
 * the same steps as the C in guest code and jump to the slot's ordinary
 * stub for everything else: a lock without the XDK's marker, one another
 * thread holds, or a Leave a waiter is queued behind. */
#define NATIVE_CS_FAST_VA  (NATIVE_GATE_VA + 0x200u)

int xbox_cs_guest_mode(void);
unsigned xbox_kernel_slot_ordinal(int slot);

static uint8_t *cs_emit(uint8_t *p, const char *hex)
{
    while (*hex) {
        unsigned v;
        if (*hex == ' ') { hex++; continue; }
        sscanf(hex, "%2x", &v);
        *p++ = (uint8_t)v;
        hex += 2;
    }
    return p;
}

/* jcc rel8 / jmp rel32 patching */
static void cs_rel8(uint8_t *jcc_end, uint8_t *target)
{
    jcc_end[-1] = (uint8_t)(int8_t)(target - jcc_end);
}

static uint8_t *cs_jmp(uint8_t *p, uint32_t target_va)
{
    uint32_t here = (uint32_t)(uintptr_t)p + 5u, rel = target_va - here;
    *p++ = 0xE9;
    memcpy(p, &rel, 4);
    return p + 4;
}

/* Returns the end of the code. VA == host address in the guest window. */
static uint8_t *cs_emit_enter(uint8_t *p, uint32_t stub_va)
{
    uint8_t *j_marker, *j_notfree, *j_notours, *notfree, *slow_pop, *slow;
    p = cs_emit(p, "8B 4C 24 04");                  /* mov ecx, [esp+4]        */
    p = cs_emit(p, "81 39 01 00 04 00");            /* cmp dword [ecx], marker */
    p = cs_emit(p, "75 00"); j_marker = p;          /* jne slow                */
    p = cs_emit(p, "64 8B 15 1C 00 00 00");         /* mov edx, fs:[0x1C]      */
    p = cs_emit(p, "53 31 DB");                     /* push ebx; xor ebx, ebx  */
    p = cs_emit(p, "B8 FF FF FF FF");               /* mov eax, -1             */
    p = cs_emit(p, "F0 0F B1 59 10");               /* lock cmpxchg [ecx+16],ebx */
    p = cs_emit(p, "75 00"); j_notfree = p;         /* jne notfree             */
    p = cs_emit(p, "89 51 18");                     /* mov [ecx+0x18], edx     */
    p = cs_emit(p, "C7 41 14 01 00 00 00");         /* mov dword [ecx+0x14], 1 */
    p = cs_emit(p, "5B C2 04 00");                  /* pop ebx; ret 4          */
    notfree = p;
    p = cs_emit(p, "39 51 18");                     /* cmp [ecx+0x18], edx     */
    p = cs_emit(p, "75 00"); j_notours = p;         /* jne slow_pop            */
    p = cs_emit(p, "F0 FF 41 10");                  /* lock inc dword [ecx+16] */
    p = cs_emit(p, "FF 41 14");                     /* inc dword [ecx+0x14]    */
    p = cs_emit(p, "5B C2 04 00");                  /* pop ebx; ret 4          */
    slow_pop = p;
    p = cs_emit(p, "5B");                           /* pop ebx                 */
    slow = p;
    p = cs_jmp(p, stub_va);
    cs_rel8(j_marker, slow);
    cs_rel8(j_notfree, notfree);
    cs_rel8(j_notours, slow_pop);
    return p;
}

static uint8_t *cs_emit_leave(uint8_t *p, uint32_t stub_va)
{
    uint8_t *j_marker, *j_notours, *j_recur, *j_waiter, *recur, *restore, *slow;
    p = cs_emit(p, "8B 4C 24 04");                  /* mov ecx, [esp+4]        */
    p = cs_emit(p, "81 39 01 00 04 00");            /* cmp dword [ecx], marker */
    p = cs_emit(p, "75 00"); j_marker = p;          /* jne slow                */
    p = cs_emit(p, "64 8B 15 1C 00 00 00");         /* mov edx, fs:[0x1C]      */
    p = cs_emit(p, "39 51 18");                     /* cmp [ecx+0x18], edx     */
    p = cs_emit(p, "75 00"); j_notours = p;         /* jne slow                */
    p = cs_emit(p, "83 79 14 01");                  /* cmp dword [ecx+0x14], 1 */
    p = cs_emit(p, "75 00"); j_recur = p;           /* jne recursive           */
    p = cs_emit(p, "53");                           /* push ebx                */
    p = cs_emit(p, "C7 41 18 00 00 00 00");         /* mov dword [ecx+0x18], 0 */
    p = cs_emit(p, "C7 41 14 00 00 00 00");         /* mov dword [ecx+0x14], 0 */
    p = cs_emit(p, "31 C0");                        /* xor eax, eax            */
    p = cs_emit(p, "BB FF FF FF FF");               /* mov ebx, -1             */
    p = cs_emit(p, "F0 0F B1 59 10");               /* lock cmpxchg [ecx+16],ebx */
    p = cs_emit(p, "5B");                           /* pop ebx (flags kept)    */
    p = cs_emit(p, "75 00"); j_waiter = p;          /* jne restore             */
    p = cs_emit(p, "C2 04 00");                     /* ret 4                   */
    restore = p;                                    /* a waiter queued: undo,  */
    p = cs_emit(p, "89 51 18");                     /* mov [ecx+0x18], edx     */
    p = cs_emit(p, "C7 41 14 01 00 00 00");         /* mov dword [ecx+0x14], 1 */
    p = cs_emit(p, "EB 00");                        /* jmp slow: the C wakes it */
    {
        uint8_t *jmp_restore_end = p;
        recur = p;
        p = cs_emit(p, "FF 49 14");                 /* dec dword [ecx+0x14]    */
        p = cs_emit(p, "F0 FF 49 10");              /* lock dec dword [ecx+16] */
        p = cs_emit(p, "C2 04 00");                 /* ret 4                   */
        slow = p;
        p = cs_jmp(p, stub_va);
        cs_rel8(jmp_restore_end, slow);
    }
    cs_rel8(j_marker, slow);
    cs_rel8(j_notours, slow);
    cs_rel8(j_recur, recur);
    cs_rel8(j_waiter, restore);
    return p;
}

/* Points the title's 277/294 thunks at the routines above. */
static void cs_fast_install(uint8_t *gate, uint32_t thunk_base, uint32_t count)
{
    uint8_t *p = gate + (NATIVE_CS_FAST_VA - NATIVE_GATE_VA);
    uint8_t *end = gate + (NATIVE_STUB_VA - NATIVE_GATE_VA);
    uint32_t i, n = 0;
    if (!xbox_cs_guest_mode())
        return;
    for (i = 0; thunk_base && i < count && i < XBOX_KERNEL_THUNK_TABLE_SIZE; i++) {
        unsigned ord = xbox_kernel_slot_ordinal((int)i);
        uint32_t stub = NATIVE_STUB_VA + i * NATIVE_STUB_STRIDE;
        uint32_t va = (uint32_t)(uintptr_t)p;
        if ((ord != 277 && ord != 294) || G32(thunk_base + i * 4) != stub)
            continue;
        if (end - p < 128)
            break;
        p = ord == 277 ? cs_emit_enter(p, stub) : cs_emit_leave(p, stub);
        G32(thunk_base + i * 4) = va;
        n++;
    }
    fprintf(stderr, "[native] critical sections: %u of Enter/Leave answered in guest code\n", n);
}

static void sample_prof_start(void);

int native_cpu_init(void)
{
    uint8_t *g;
    uint32_t base = 0, count = 0, i, patched = 0;

    if (!make_fs_selector())
        return 0;

    /* Inside the layout's own reservation of the guest window, so MAP_FIXED
     * replaces only what is ours. */
    g = (uint8_t *)mmap((void *)(uintptr_t)NATIVE_GATE_VA, NATIVE_GATE_SIZE,
                        PROT_READ | PROT_WRITE | PROT_EXEC,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (g != (uint8_t *)(uintptr_t)NATIVE_GATE_VA) {
        fprintf(stderr, "[native] gate page at 0x%08X failed: %s\n",
                NATIVE_GATE_VA, strerror(errno));
        return 0;
    }
    memset(g, 0xCC, NATIVE_GATE_SIZE);
    /* +0x00 / +0x20: 64-bit hops to the gates (a 32-bit far pointer cannot
     * name host code above 4 GB). +0x40 / +0x48: the far pointers. */
    put_far64_tramp(g + 0x00, native_kgate64);
    put_far64_tramp(g + 0x20, native_exit64);
    {
        uint32_t off = NATIVE_GATE_VA + 0x00; uint16_t cs = NATIVE_CS64;
        memcpy(g + 0x40, &off, 4); memcpy(g + 0x44, &cs, 2);
        off = NATIVE_GATE_VA + 0x20;
        memcpy(g + 0x48, &off, 4); memcpy(g + 0x4C, &cs, 2);
    }
    /* +0x60: where every guest routine the host called returns to. */
    {
        uint32_t fp = NATIVE_GATE_VA + 0x48;
        uint8_t *p = g + (NATIVE_RETURN_VA - NATIVE_GATE_VA);
        p[0] = 0xFF; p[1] = 0x1D; memcpy(p + 2, &fp, 4);   /* lcall [exit far] */
    }
    {
        uint8_t *p = g + (NATIVE_QPC_STUB - NATIVE_GATE_VA);
        uint32_t fp = NATIVE_GATE_VA + 0x40, slot = NATIVE_QPC_SLOT;
        p[0] = 0xB8; memcpy(p + 1, &slot, 4);
        p[5] = 0xFF; p[6] = 0x1D; memcpy(p + 7, &fp, 4);
    }
    /* Kernel stubs: mov eax, slot ; lcall [kgate far]. The bridge pops the
     * return address and the stdcall arguments, and the gate resumes the
     * caller directly, so nothing after the lcall ever runs. */
    for (i = 0; i < XBOX_KERNEL_THUNK_TABLE_SIZE; i++) {
        uint8_t *p = g + (NATIVE_STUB_VA - NATIVE_GATE_VA) + i * NATIVE_STUB_STRIDE;
        uint32_t fp = NATIVE_GATE_VA + 0x40;
        p[0] = 0xB8; memcpy(p + 1, &i, 4);
        p[5] = 0xFF; p[6] = 0x1D; memcpy(p + 7, &fp, 4);
    }

    /* Point the title's import thunks at the stubs. The bridge filled them
     * with its synthetic VAs (0xFE000000 + slot * 4); data exports it left
     * pointing at the data. */
    xbox_kernel_get_thunk_address(&base, &count);
    for (i = 0; base && i < count && i < XBOX_KERNEL_THUNK_TABLE_SIZE; i++) {
        uint32_t v = G32(base + i * 4);
        if (v == 0xFE000000u + i * 4) {
            G32(base + i * 4) = NATIVE_STUB_VA + i * NATIVE_STUB_STRIDE;
            patched++;
        } else if (!v) {
            break;                          /* end of the import list */
        }
    }
    fprintf(stderr, "[native] gate page at 0x%08X; %u kernel imports routed"
            " (thunk table 0x%08X)\n", NATIVE_GATE_VA, patched, base);
    cs_fast_install(g, base, count);
#if defined(NATIVE_PS4)
    qpc_scan_image();
#endif
    cpuid_scan_image();
    suspend_init();
    nt_self();
    sample_prof_start();
    return 1;
}


/* ── RECOMP_SAMPLE_PROF: where the CPU time goes ──────────────
 *
 * RECOMP_SAMPLE_PROF=1 (or a rate in Hz, default 1000) samples every thread
 * of the process with ITIMER_PROF, so only threads using CPU get sampled,
 * and every 10 s prints the hottest title addresses (guest EIP, and the
 * caller from [esp]) and the hottest loader addresses (as offsets from
 * native_cpu_init, which nm on the binary turns into names), plus the
 * threads and how many cores the process kept busy. Off by default: the
 * signal can cut a system call short. */
#define SP_SLOTS 8192u
typedef struct { volatile uint64_t key; volatile uint32_t n; } SpSlot;
static SpSlot s_sp_guest[SP_SLOTS], s_sp_caller[SP_SLOTS], s_sp_host[SP_SLOTS], s_sp_thr[64];
static volatile uint32_t s_sp_total, s_sp_in_guest, s_sp_dropped;
static int s_sp_hz;
static uint64_t s_sp_mod_lo;       /* this module's load base */

static uint32_t sp_add(SpSlot *t, uint32_t slots, uint64_t key)
{
    uint32_t h = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 40) & (slots - 1), i;
    for (i = 0; i < 32; i++, h = (h + 1) & (slots - 1)) {
        uint64_t k = t[h].key;
        if (k == key || (k == 0 && __sync_bool_compare_and_swap(&t[h].key, 0, key))
                || t[h].key == key) {
            __sync_fetch_and_add(&t[h].n, 1);
            return h;
        }
    }
    __sync_fetch_and_add(&s_sp_dropped, 1);
    return 63;
}

static SpSlot s_sp_kcall[1024];
static volatile uint32_t s_sp_kcalls;
unsigned xbox_kernel_slot_ordinal(int slot);

/* Kernel calls by (ordinal, caller): key = ordinal << 32 | return EIP.
 * The QPC stub's calls show as ordinal 0xFFFF. */
static void sp_count_kcall(uint32_t slot, uint32_t ret)
{
    uint32_t ord = slot == NATIVE_QPC_SLOT ? 0xFFFFu : xbox_kernel_slot_ordinal((int)slot);
    __sync_fetch_and_add(&s_sp_kcalls, 1);
    sp_add(s_sp_kcall, 1024, ((uint64_t)ord << 32) | ret);
}

static void sp_on_prof(int sig, siginfo_t *si, void *ucv)
{
    const ucontext_t *uc = (const ucontext_t *)ucv;
    const greg_t *g = (const greg_t *)uc->uc_mcontext.gregs;
    (void)sig; (void)si;
    __sync_fetch_and_add(&s_sp_total, 1);
    /* The thread's slot (0-63) tags its loader samples, so the report can
     * show each busy thread's own hotspots. Thread table keys stay put
     * between reports (counts reset, keys do not), so the tag is stable. */
    uint64_t tag = (uint64_t)sp_add(s_sp_thr, 64, (uint64_t)(uintptr_t)pthread_self()) << 56;
    if (native_ctx_is_guest(ucv)) {
        uint32_t eip = (uint32_t)g[REG_RIP], esp = (uint32_t)g[REG_RSP];
        __sync_fetch_and_add(&s_sp_in_guest, 1);
        sp_add(s_sp_guest, SP_SLOTS, (uint64_t)eip + 1);
        /* [esp] is the return address only at a function's first
         * instructions; elsewhere it is whatever the frame holds. The top
         * callers still show which routines a hot leaf serves. */
        if (esp >= 0x10000u && esp < 0x04000000u)
            sp_add(s_sp_caller, SP_SLOTS, (uint64_t)G32(esp) + 1);
    } else {
        uint64_t rip = (uint64_t)g[REG_RIP];
        sp_add(s_sp_host, SP_SLOTS, tag | (rip & 0x00FFFFFFFFFFFFFFull));
        /* Outside this module (a system library's syscall stub, a leaf):
         * [rsp] is the return address into ours, which says who called. */
        if (s_sp_mod_lo && (rip < s_sp_mod_lo || rip >= s_sp_mod_lo + 0x4000000u)) {
            uint64_t ra = *(const uint64_t *)(uintptr_t)g[REG_RSP];
            if (ra >= s_sp_mod_lo && ra < s_sp_mod_lo + 0x4000000u)
                sp_add(s_sp_host, SP_SLOTS, tag | (1ull << 55) | (ra & 0x007FFFFFFFFFFFFFull));
        }
    }
}

static int sp_cmp(const void *a, const void *b)
{
    const SpSlot *x = a, *y = b;
    return x->n < y->n ? 1 : x->n > y->n ? -1 : 0;
}

/* Copies a table out, clears it, sorts by count; returns the entries. */
static uint32_t sp_take(SpSlot *t, uint32_t slots, SpSlot *out)
{
    uint32_t i, n = 0;
    for (i = 0; i < slots; i++) {
        uint32_t c = __sync_lock_test_and_set(&t[i].n, 0);
        if (c) { out[n].key = t[i].key; out[n].n = c; n++; }
    }
    qsort(out, n, sizeof *out, sp_cmp);
    return n;
}

/* The GPU thread's state (g_nv2a_gpu_state), sampled every ms by wall
 * clock: ITIMER_PROF only sees threads on a CPU, and a GPU thread waiting
 * on the PS4's GPU or on the title is the case to see. */
static volatile uint32_t s_sp_gpu[32];
static volatile uint32_t s_sp_be[8];   /* PS4: the back end's state while busy */
static void *sp_gpu_sampler(void *arg)
{
    extern volatile int g_nv2a_gpu_state;
    (void)arg;
    for (;;) {
        struct timespec d = { 0, 1000000 };
        extern volatile int g_nv2a_pipe_busy;
        int g = g_nv2a_gpu_state;
        __sync_fetch_and_add(&s_sp_gpu[g < 0 ? 0 : g > 30 ? 30 : g], 1);
        if (g_nv2a_pipe_busy) {
            __sync_fetch_and_add(&s_sp_gpu[31], 1);     /* the back-end thread, counted apart */
#if defined(__ORBIS__)
            {
                extern volatile int g_nv2a_be_state;
                int b = g_nv2a_be_state;
                __sync_fetch_and_add(&s_sp_be[b < 0 || b > 7 ? 0 : b], 1);
            }
#endif
        }
        nanosleep(&d, NULL);
    }
    return NULL;
}

static void *sp_reporter(void *arg)
{
    static SpSlot tmp[SP_SLOTS];
    struct timespec t0, t1;
    (void)arg;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        uint32_t total, guest, n, i;
        double secs;
        sleep(10);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        t0 = t1;
        total = __sync_lock_test_and_set(&s_sp_total, 0);
        guest = __sync_lock_test_and_set(&s_sp_in_guest, 0);
        if (!total)
            continue;
        fprintf(stderr, "[SPROF] %.1f s: %u samples at %d Hz = %.2f cores busy;"
                " title code %.1f%%, loader %.1f%% (anchor native_cpu_init=%p, dropped %u)\n",
                secs, total, s_sp_hz, total / (double)s_sp_hz / secs,
                100.0 * guest / total, 100.0 * (total - guest) / total,
                (void *)native_cpu_init, __sync_lock_test_and_set(&s_sp_dropped, 0));
        {
            static SpSlot thr[64];
            uint32_t tn = 0, j;
            for (j = 0; j < 64; j++) {
                uint32_t c = __sync_lock_test_and_set(&s_sp_thr[j].n, 0);
                if (c) { thr[tn].key = j; thr[tn].n = c; tn++; }
            }
            qsort(thr, tn, sizeof *thr, sp_cmp);
            fprintf(stderr, "[SPROF]  threads (slot=share):");
            for (j = 0; j < tn && j < 10; j++)
                fprintf(stderr, " t%u=%.1f%%", (unsigned)thr[j].key, 100.0 * thr[j].n / total);
            fprintf(stderr, "\n");
        }
        {
            static const char *names[32] = {
                "idle", "walk", "flip held", "sync after walk", "pipe full", "sync at release",
                "sw method (ISR wait)", "pipe drain",
                [10] = "vk submit", "vk readback", "vk texhash", "vk decode",
                "vk refresh", "vk display", "vk flushsync" };
            uint32_t c[32], sum = 0, j;
            for (j = 0; j < 32; j++) { c[j] = __sync_lock_test_and_set(&s_sp_gpu[j], 0); sum += c[j]; }
            if (sum) {
                fprintf(stderr, "[SPROF]  GPU thread (wall):");
                sum -= c[31];
                for (j = 0; j < 31; j++)
                    if (c[j]) fprintf(stderr, " %s=%.1f%%", names[j] ? names[j] : "?", 100.0 * c[j] / sum);
                fprintf(stderr, "; back-end thread busy %.1f%%", 100.0 * c[31] / sum);
                fprintf(stderr, "\n");
#if defined(__ORBIS__)
                {
                    static const char *bn[8] = { "other", "gather", "textures", "descriptors",
                                                 "recording", "submit/sync", "setup", "7" };
                    uint32_t bc[8], bs = 0;
                    for (j = 0; j < 8; j++) { bc[j] = __sync_lock_test_and_set(&s_sp_be[j], 0); bs += bc[j]; }
                    if (bs) {
                        fprintf(stderr, "[SPROF]  back end (wall, while busy):");
                        for (j = 0; j < 8; j++)
                            if (bc[j]) fprintf(stderr, " %s=%.1f%%", bn[j], 100.0 * bc[j] / bs);
                        fprintf(stderr, "\n");
                    }
                }
#endif
            }
        }
        n = sp_take(s_sp_guest, SP_SLOTS, tmp);
        for (i = 0; i < n && i < 25; i++)
            fprintf(stderr, "[SPROF]  title %08X %5.2f%%\n",
                    (uint32_t)(tmp[i].key - 1), 100.0 * tmp[i].n / total);
        n = sp_take(s_sp_caller, SP_SLOTS, tmp);
        for (i = 0; i < n && i < 12; i++)
            fprintf(stderr, "[SPROF]  [esp] %08X %5.2f%%\n",
                    (uint32_t)(tmp[i].key - 1), 100.0 * tmp[i].n / total);
        {
            uint32_t kc = __sync_lock_test_and_set(&s_sp_kcalls, 0);
            fprintf(stderr, "[SPROF]  kernel calls: %u (%.0f/s)\n", kc, kc / secs);
            n = sp_take(s_sp_kcall, 1024, tmp);
            for (i = 0; i < n && i < 15; i++)
                fprintf(stderr, "[SPROF]  kcall ord %u from %08X: %u (%.0f/s)\n",
                        (uint32_t)(tmp[i].key >> 32), (uint32_t)tmp[i].key,
                        tmp[i].n, tmp[i].n / secs);
        }
        n = sp_take(s_sp_host, SP_SLOTS, tmp);
        for (i = 0; i < n && i < 70; i++)
            fprintf(stderr, "[SPROF]  loader t%u %s%+lld %5.2f%%\n", (unsigned)(tmp[i].key >> 56),
                    (tmp[i].key >> 55) & 1 ? "via " : "",
                    (long long)((tmp[i].key & 0x007FFFFFFFFFFFFFull)
                                - ((uint64_t)(uintptr_t)native_cpu_init & 0x007FFFFFFFFFFFFFull)),
                    100.0 * tmp[i].n / total);
        fflush(stderr);
    }
    return NULL;
}

static void sample_prof_start(void)
{
    const char *e = getenv("RECOMP_SAMPLE_PROF");
    struct sigaction sa;
    struct itimerval it;
    pthread_t th;
    if (!e || !*e || !strcmp(e, "0"))
        return;
    s_sp_hz = atoi(e) > 1 ? atoi(e) : 1000;
    {
        Dl_info di;
        if (dladdr((void *)native_cpu_init, &di) && di.dli_fbase)
            s_sp_mod_lo = (uint64_t)(uintptr_t)di.dli_fbase;
        else    /* PS4: no dladdr; native_cpu_init sits near the text start */
            s_sp_mod_lo = ((uint64_t)(uintptr_t)native_cpu_init - 0x100000u) & ~0xFFFFull;
    }
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = sp_on_prof;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGPROF, &sa, NULL) != 0) {
        fprintf(stderr, "[SPROF] sigaction failed: %s\n", strerror(errno));
        return;
    }
    s_sp_on = 1;
    if (pthread_create(&th, NULL, sp_reporter, NULL) == 0)
        pthread_detach(th);
    if (pthread_create(&th, NULL, sp_gpu_sampler, NULL) == 0)
        pthread_detach(th);
    memset(&it, 0, sizeof it);
    it.it_interval.tv_usec = it.it_value.tv_usec = 1000000 / s_sp_hz;
    if (setitimer(ITIMER_PROF, &it, NULL) != 0)
        fprintf(stderr, "[SPROF] setitimer failed: %s\n", strerror(errno));
    else
        fprintf(stderr, "[SPROF] sampling at %d Hz, report every 10 s\n", s_sp_hz);
}

void native_run_entry(uint32_t entry_va)
{
    recomp_func_t fn = tramp_for(entry_va);
    g_esp -= 4;
    G32(g_esp) = 0;                         /* the dummy return address */
    fn();
}

#if defined(NATIVE_PS4)
/* Weak hooks the runtime calls when present (the interpreter defines them).
 * A PS4 module cannot carry an unresolved weak symbol (create-fself wants a
 * library for every import), so the native loader defines them empty. */
void xbox_guest_counters(uint64_t out[4]);
void xbox_guest_counters(uint64_t out[4])
{
    out[0] = out[1] = out[2] = out[3] = 0;
}
void xbox_stall_report(double t0_s, double t1_s);
void xbox_stall_report(double t0_s, double t1_s)
{
    (void)t0_s; (void)t1_s;
}
#endif
