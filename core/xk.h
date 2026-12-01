/* The Xbox kernel, high level: the exports a title imports, implemented over
 * guest RAM for the interpreter. Single host thread; guest threads are
 * scheduled here (one X86 context each, strict priority as on the console).
 *
 * Portable C: the same kernel runs in the PC reference runner and on the 360. */
#ifndef XB360_XK_H
#define XB360_XK_H
#include <stdint.h>
#include "guest.h"
#include "nv2a_pgraph.h"
#include "xbe.h"

typedef struct XkHost {
    /* Monotonic host time in nanoseconds. */
    uint64_t (*now_ns)(void *user);
    /* Lets the host sleep while every guest thread waits (may be NULL). */
    void (*idle_ns)(void *user, uint64_t ns);
    /* One line of log text (no newline). */
    void (*log)(void *user, const char *line);
    void *user;
    /* Host folders. game_dir holds default.xbe (D:, \Device\CdRom0);
     * root is the virtual console ("OG XboX": C/ E/ F/ G/ System/). Both use
     * '/' and no trailing separator. */
    const char *game_dir;
    const char *root;
    /* The XBE's path as a console would report it (XeImageFileName). */
    const char *image_device_path;
} XkHost;

typedef enum XkResult {
    XK_RUNNING = 0,   /* budget used up; call xk_run again */
    XK_EXITED,        /* every thread ended, or the title asked to reboot */
    XK_FAILED,        /* a guest fault or an instruction the core lacks */
} XkResult;

typedef struct Xk Xk;

/* Sets up kernel memory, exports and the entry thread. NULL on failure. */
Xk *xk_create(Guest *g, Xbe *x, const XkHost *host);
void xk_destroy(Xk *k);

/* Runs guest threads for about max_insns instructions. */
XkResult xk_run(Xk *k, uint64_t max_insns);

/* Kernel calls and guest instructions executed so far, and a per-call trace
 * hook (for comparing against another implementation's log): called before
 * each call is handled. */
uint64_t xk_call_count(const Xk *k);
uint64_t xk_insn_count(const Xk *k);
void xk_set_trace(Xk *k, void (*fn)(void *user, uint64_t n, unsigned ordinal,
                                    const char *name, uint32_t esp, uint32_t ret),
                  void *user);
/* Summary of GPU pushbuffer & hardware activity observed through MMIO. */
typedef struct XkGpuStats {
    uint64_t mmio_reads;
    uint64_t mmio_writes;
    uint64_t kicks;
    uint64_t methods;
    uint64_t draws;
    uint64_t clears;
    uint64_t flips;
    uint64_t semaphores;
    uint64_t traps;
    uint64_t vblanks;
    uint32_t pcrtc_start;
} XkGpuStats;

void xk_gpu_stats(const Xk *k, XkGpuStats *out);

/* Registers GPU rendering callbacks (clear / draw / flip) on the NV2A PGRAPH. */
void xk_set_gpu(Xk *k, const Nv2aCallbacks *cb, void *user);

/* Why the last XK_FAILED happened, as text. */
const char *xk_failure(const Xk *k);
#endif
