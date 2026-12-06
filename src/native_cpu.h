/*
 * native_cpu.h - run an XBE's own x86 code on the host CPU (Linux x86-64).
 *
 * The Xbox CPU is a Pentium III, so its code needs no translation on a PC:
 * the loader maps guest memory at its real addresses (see
 * xbox_MemoryLayoutSetNative), drops into 32-bit compatibility mode, and
 * lets the title run. Only the edges are ours:
 *
 *   kernel calls   the title's import thunks point at 16-byte stubs in a
 *                  gate page; each far-calls into 64-bit code, which hands the
 *                  call to the runtime's existing kernel bridge exactly as
 *                  recompiled code would (g_esp, g_kernel_dispatch_slot).
 *   guest calls    the bridge reaches guest code (thread entries, APCs, DPCs,
 *                  callbacks) through recomp_lookup(va); here that returns a
 *                  generated trampoline that enters 32-bit mode at va and
 *                  comes back through a return stub when the routine returns.
 *   signals        handlers registered with sigaction are wrapped, so they run
 *                  with the host's fs base (glibc TLS) even when the signal
 *                  interrupted guest code, which has the title's TIB there.
 *
 * One host thread per guest thread; each keeps a NativeThread reachable
 * through the GS base, which nothing else in a 64-bit Linux process uses.
 */
#pragma once
#include <stdint.h>

/* Where the gate page lives: free guest address space between the kernel's
 * synthetic thunk VAs (0xFE000000) and the MCPX aperture (0xFE800000). */
#define NATIVE_GATE_VA      0xFE400000u
#define NATIVE_GATE_SIZE    0x00004000u
#define NATIVE_STUB_VA      (NATIVE_GATE_VA + 0x1000u)  /* kernel stubs, 16 B each */
#define NATIVE_STUB_STRIDE  16u
#define NATIVE_RETURN_VA    (NATIVE_GATE_VA + 0x60u)    /* guest routine returns here */

#if defined(__ORBIS__)
/* PS4 (FreeBSD 9 GDT): GUCODE32 / GUCODE / GUDATA. The title's fs: is GDT
 * entry GUGS32 (0x1B), whose base the kernel loads from the low 32 bits of
 * the thread's GS base at every switch-in; host code's fs is GUFS32 (0x13)
 * with the full base put back by sysarch(AMD64_SET_FSBASE). No LDT, no
 * fsgsbase on the PS4. */
#define NATIVE_CS32  0x33
#define NATIVE_CS64  0x43
#define NATIVE_DS32  0x3B
#define NATIVE_FS32  0x1B
#define NATIVE_HOSTFS 0x13
#else
#define NATIVE_CS32  0x23   /* __USER32_CS */
#define NATIVE_CS64  0x33   /* __USER_CS */
#define NATIVE_DS32  0x2B   /* __USER_DS */
#endif

/* Set up the gate page, the LDT selector and the signal wrapper. Call after
 * xbox_MemoryLayoutInit and xbox_kernel_bridge_init. Returns 0 on failure. */
int native_cpu_init(void);

/* Run the XBE entry point on this thread (the bridge's register globals and
 * g_esp must already describe the guest stack). Returns when it returns. */
void native_run_entry(uint32_t entry_va);

/* Whether a signal context was taken in guest (32-bit) code. */
struct ucontext_t;
int native_ctx_is_guest(const void *ucontext);

/* Print the most recent kernel calls (crash report; desktop only). */
void native_kcall_ring_dump(void) __attribute__((weak));
