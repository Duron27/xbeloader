/*
 * xbeloader - run an original Xbox XBE natively on Linux x86-64.
 *
 *   xbeloader <path/to/default.xbe> [--game-dir DIR] [--fence VA,PUT,GET]
 *
 * The title's own x86 code runs on the host CPU (native_cpu.c); the xboxrecomp
 * runtime supplies the Xbox kernel, the file system, the NV2A (pushbuffer
 * executor + Vulkan) and the MCPX audio and USB models underneath it. No
 * per-game build: the same binary loads any XBE.
 *
 * Environment (the runtime's switches, defaulted for native use):
 *   RECOMP_PB_EXEC=1 RECOMP_EXT_VMA=1 RECOMP_VULKAN=1 RECOMP_AC97_READY=1
 *   RECOMP_FB_WINDOW=1 RECOMP_WINDOW_SCALE=2 RECOMP_USB=1 RECOMP_KEYBOARD=1
 * are set unless already present; set one to 0 to turn it off.
 */
#define _GNU_SOURCE
#include "../../xboxrecomp/src/net/nvnet.h"
#ifdef _WIN32
#include "platform/win_shim/win_posix.h"   /* pthread, setenv, ... over Win32 */
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#else
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>
#include <unistd.h>
#endif

#include "kernel.h"
#include "xbox_va.h"
#include "xbox_memory_layout.h"
#include "native_cpu.h"
#include "xiso.h"
#include "platform/host_smb.h"
#ifdef XBOXRECOMP_HAS_XISO
#include <fcntl.h>
#include <strings.h>
#include <sys/stat.h>
#endif

extern RECOMP_TLS uint32_t g_eax, g_ecx, g_edx, g_esp;
extern RECOMP_TLS uint32_t g_ebx, g_esi, g_edi;
extern ptrdiff_t g_xbox_mem_offset;

extern void xbox_kernel_init(void);
extern void xbox_kernel_bridge_init(void);
extern void xbox_kernel_shutdown(void);
extern void xbox_path_init(const char *game_dir, const char *save_dir);
static const char *xbox_root_layout(void);
extern void xbox_OhciInit(void);
extern int xbox_PosixMmioFault(void *ucv, uintptr_t fault);
extern int xbox_HostWindowMain(int (*guest_main)(void));
extern void xbox_WatchdogStart(void);
typedef struct MCPXAPUState MCPXAPUState;
extern MCPXAPUState *mcpx_apu_init_standalone(uint8_t *ram_ptr);
extern MCPXAPUState *g_apu_state;
#ifdef XBOXRECOMP_HAS_VULKAN
extern int nv2a_vk_register(void);
extern void nv2a_vk_display_stop(void);
#endif

static const char *s_xbe_path;
static char s_game_dir[4096];
static uint32_t s_fence[3];
static int s_have_fence;

/* ── XBE header ──────────────────────────────────────────── */

#define XBE_ENTRY_RETAIL 0xA8FC57ABu
#define XBE_ENTRY_DEBUG  0x94859D4Bu

static int load_file(const char *path, void **data, size_t *size)
{
#ifdef XBOXRECOMP_HAS_XISO
    /* Through the disc-image layer: the XBE may be inside an .iso. */
    unsigned char *buf;
    if (xf_load(path, &buf, size) != 0)
        return 0;
    if (!*size) {
        free(buf);
        return 0;
    }
    *data = buf;
    return 1;
#else
    FILE *f = fopen(path, "rb");
    long n;
    if (!f)
        return 0;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    *data = n > 0 ? malloc((size_t)n) : NULL;
    if (!*data || fread(*data, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(*data);
        return 0;
    }
    fclose(f);
    *size = (size_t)n;
    return 1;
#endif
}

/* The entry point, decoded with whichever key lands it inside the image. */
static uint32_t xbe_entry(const uint8_t *x, size_t n)
{
    uint32_t base, isize, enc, e;
    if (n < 0x180 || memcmp(x, "XBEH", 4) != 0)
        return 0;
    base = xbox_le32(x + 0x104);
    isize = xbox_le32(x + 0x10C);
    enc = xbox_le32(x + 0x128);
    e = enc ^ XBE_ENTRY_RETAIL;
    if (e >= base && e < base + isize)
        return e;
    e = enc ^ XBE_ENTRY_DEBUG;
    if (e >= base && e < base + isize)
        return e;
    return 0;
}

/* ── Faults ──────────────────────────────────────────────── */

#if defined(__ORBIS__)
#define strsignal(s) xbl_signame(s)
static const char *xbl_signame(int s)
{
    static char b[16];
    snprintf(b, sizeof b, "signal %d", s);
    return b;
}
#endif

#if !defined(__XSDK__) && !defined(_WIN32) && (!defined(__ORBIS__) || !defined(XBOX_GUEST_TABLE))
static sigset_t g_term_set;

static void *term_waiter(void *arg)
{
    int sig = 0;
    (void)arg;
    sigwait(&g_term_set, &sig);
    _exit(128 + sig);
    return NULL;
}

/* Trapped MMIO first (APU, AC'97, OHCI); then a real crash, reported in the
 * guest's own registers when it happened in guest code. */
static void on_fault(int sig, siginfo_t *si, void *ucv)
{
    static volatile sig_atomic_t reported;
    ucontext_t *uc = (ucontext_t *)ucv;
    greg_t *g = uc->uc_mcontext.gregs;

    if (xbox_PosixMmioFault(ucv, (uintptr_t)si->si_addr))
        return;
    if (!reported) {
        reported = 1;
        if (native_ctx_is_guest(ucv)) {
            const uint8_t *ip = (const uint8_t *)(uintptr_t)(uint32_t)g[REG_RIP];
            uint32_t esp = (uint32_t)g[REG_RSP];
            int i;
            fprintf(stderr, "[CRASH] %s in guest code at eip=0x%08X, address 0x%08X\n",
                    strsignal(sig), (uint32_t)g[REG_RIP],
                    (uint32_t)(uintptr_t)si->si_addr);
#if defined(REG_TRAPNO) && defined(REG_ERR)
            fprintf(stderr, "  trap %u error %#llx cs %#llx\n",
                    (unsigned)(g[REG_TRAPNO] & 0xFFFFFFFF), (unsigned long long)g[REG_ERR],
                    (unsigned long long)g[REG_CSGSFS]);
#endif
            fprintf(stderr, "  eax=%08X ecx=%08X edx=%08X ebx=%08X\n"
                            "  esp=%08X ebp=%08X esi=%08X edi=%08X\n",
                    (uint32_t)g[REG_RAX], (uint32_t)g[REG_RCX], (uint32_t)g[REG_RDX],
                    (uint32_t)g[REG_RBX], esp, (uint32_t)g[REG_RBP],
                    (uint32_t)g[REG_RSI], (uint32_t)g[REG_RDI]);
            fprintf(stderr, "  code:");
            for (i = 0; i < 12; i++)
                fprintf(stderr, " %02X", ip[i]);
            fprintf(stderr, "\n  stack:");
            for (i = 0; i < 12; i++)
                fprintf(stderr, " %08X", *(const uint32_t *)(uintptr_t)(esp + i * 4));
            fprintf(stderr, "\n");
            {   /* Readable text on the stack: an assert's message, say. */
                const uint8_t *sp = (const uint8_t *)(uintptr_t)esp;
                int run = 0, start = 0;
                fprintf(stderr, "  stack text:");
                for (i = 0; i < 1024; i++) {
                    uint8_t c = sp[i];
                    int ok = (c >= 0x20 && c < 0x7F) || c == '\n' || c == '\t';
                    if (ok) { if (!run) start = i; run++; continue; }
                    if (run >= 6)
                        fprintf(stderr, " \"%.*s\"", run, (const char *)sp + start);
                    run = 0;
                }
                fprintf(stderr, "\n");
            }
            {   /* Return addresses on the stack: a word inside the XBE image
                 * just after a call instruction (E8 rel32, FF /2). The only
                 * caller chain a crash in a shared helper (an allocator, a
                 * memcpy) leaves; ebp chains are often FPO-broken. */
                uint32_t lo = 0x10000u + 0x1000u;
                uint32_t hi = 0x10000u + *(const uint32_t *)(uintptr_t)0x1010Cu;
                const uint32_t *sp = (const uint32_t *)(uintptr_t)esp;
                int n = 0;
                fprintf(stderr, "  callers:");
                for (i = 0; i < 1024 && n < 24; i++) {
                    uint32_t v = sp[i];
                    const uint8_t *c = (const uint8_t *)(uintptr_t)v;
                    if (v < lo + 8 || v >= hi)
                        continue;
                    if (c[-5] == 0xE8 || (c[-2] == 0xFF && (c[-1] & 0x38) == 0x10)
                        || (c[-3] == 0xFF && (c[-2] & 0x38) == 0x10)
                        || (c[-6] == 0xFF && (c[-5] & 0x38) == 0x10)) {
                        fprintf(stderr, " %08X@+%X", v, i * 4);
                        n++;
                    }
                }
                fprintf(stderr, "\n");
            }
            {   /* The ebp chain with each frame's first arguments: where the
                 * bad value a crashing helper was handed came from. Stops at
                 * the first frame pointer that leaves the stack. */
                uint32_t bp = (uint32_t)g[REG_RBP];
                int f;
                for (f = 0; f < 6 && bp > esp && bp - esp < 0x10000 && !(bp & 3); f++) {
                    const uint32_t *fr = (const uint32_t *)(uintptr_t)bp;
                    fprintf(stderr, "  frame %d: ebp=%08X ret=%08X args %08X %08X %08X %08X\n",
                            f, bp, fr[1], fr[2], fr[3], fr[4], fr[5]);
                    if (fr[0] <= bp)
                        break;
                    bp = fr[0];
                }
            }
            if (native_kcall_ring_dump)   /* native build only */
                native_kcall_ring_dump();
        } else {
            fprintf(stderr, "[CRASH] %s in host code at %p (rip %p); guest esp 0x%08X\n",
                    strsignal(sig), si->si_addr, (void *)g[REG_RIP], g_esp);
        }
        fflush(stderr);
    }
    signal(sig, SIG_DFL);
}

static void install_handlers(void)
{
    struct sigaction sa;
    pthread_t t;

#if !defined(__ORBIS__)
    sigemptyset(&g_term_set);
    sigaddset(&g_term_set, SIGTERM);
    sigaddset(&g_term_set, SIGINT);
    pthread_sigmask(SIG_BLOCK, &g_term_set, NULL);
    if (pthread_create(&t, NULL, term_waiter, NULL) == 0)
        pthread_detach(t);
#else
    (void)t; (void)term_waiter;
#endif

    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);   /* wrapped: see native_cpu.c */
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
    sigaction(SIGTRAP, &sa, NULL);
}
#elif defined(_WIN32)
/* Windows: the interpreter, with direct MMIO, so nothing traps. A crash is
 * reported by an unhandled-exception filter, then the process ends. */
static LONG WINAPI on_crash(EXCEPTION_POINTERS *ep)
{
    static volatile LONG reported;
    if (InterlockedExchange(&reported, 1) == 0) {
        fprintf(stderr, "[CRASH] exception 0x%08lX in host code at %p (address %p); guest esp 0x%08X\n",
                (unsigned long)ep->ExceptionRecord->ExceptionCode,
                ep->ExceptionRecord->ExceptionAddress,
                ep->ExceptionRecord->NumberParameters > 1
                    ? (void *)ep->ExceptionRecord->ExceptionInformation[1] : NULL,
                g_esp);
        fflush(stderr);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
static void install_handlers(void) { SetUnhandledExceptionFilter(on_crash); }
/* xbox_MemoryLayoutSetNative sets it; on POSIX hosts win32_compat.c owns it
 * (executable file views for native code), which Windows does not build. */
int g_w32_map_exec;
#else
/* Xbox 360 (xsdk): no POSIX signals. Guest code runs in the interpreter
 * with direct MMIO, so nothing traps; a crash is the console's. */
static void install_handlers(void) { }
#endif

static void default_env(const char *name, const char *value)
{
    const char *v = getenv(name);
    if (!v)
        setenv(name, value, 0);
    else if (strcmp(v, "0") == 0)
        unsetenv(name);
}

/* RECOMP_LOG=quiet: the runtime's diagnostic chatter off (recomp_log.h).
 * Read live here: the env files below may be what sets it. */
static int log_quiet(void)
{
    const char *e = getenv("RECOMP_LOG");
    return e && (!strcmp(e, "quiet") || !strcmp(e, "0"));
}

/* Per-game settings: xbeloader.env in the game directory (or the folder
 * above it, for extracts that keep a game/ subfolder), NAME=VALUE per line,
 * # comments. Read before the defaults below and never over a variable the
 * environment already sets, so the command line still wins. */
static int load_game_env_file(const char *dir, const char *pattern)
{
    char path[1100], line[512];
    FILE *f;
    snprintf(path, sizeof path, pattern, dir);
    if (!(f = fopen(path, "r")))
        return 0;
    {
        while (fgets(line, sizeof line, f)) {
            char *eq, *end, *name = line;
            while (*name == ' ' || *name == '\t') name++;
            if (*name == '#' || !(eq = strchr(name, '=')))
                continue;
            *eq = 0;
            for (end = eq; end > name && (end[-1] == ' ' || end[-1] == '\t'); ) *--end = 0;
            end = eq + 1 + strlen(eq + 1);
            while (end > eq + 1 && (end[-1] == '\n' || end[-1] == '\r' || end[-1] == ' ')) *--end = 0;
            if (*name && setenv(name, eq + 1, 0) == 0 && !log_quiet())
                fprintf(stderr, "[xbeloader] %s: %s=%s\n", path, name, getenv(name));
        }
        fclose(f);
        return 1;
    }
}

static void load_game_env(const char *game_dir)
{
#ifdef XBOXRECOMP_HAS_XISO
    /* A disc image: <dir>/<name>.xbeloader.env beside Name.iso, else the
     * xbeloader.env of the folder holding it (as ../ is for an extract's
     * game/ folder). */
    if (xiso_owns(game_dir)) {
        char stem[4096], *dot, *slash;
        snprintf(stem, sizeof stem, "%s", game_dir);
        dot = strrchr(stem, '.');
        slash = strrchr(stem, '/');
        if (dot && (!slash || dot > slash))
            *dot = 0;
        if (!load_game_env_file(stem, "%s.xbeloader.env") && slash) {
            snprintf(stem, sizeof stem, "%.*s", (int)(strrchr(game_dir, '/') - game_dir), game_dir);
            load_game_env_file(stem, "%s/xbeloader.env");
        }
        return;
    }
#endif
    if (!load_game_env_file(game_dir, "%s/xbeloader.env"))
        load_game_env_file(game_dir, "%s/../xbeloader.env");
}

/* Front-end settings: <RECOMP_XBOX_ROOT>/System/xbeloader.env, written by
 * Theseus's Xbox settings page. Same format; read after the game's own file,
 * so a per-game value beats it and the environment beats both. */
static void load_global_env(void)
{
    const char *root = getenv("RECOMP_XBOX_ROOT");
    char dir[1100];
    if (!root || !*root)
        return;
    snprintf(dir, sizeof dir, "%s/System/.", root);
    load_game_env_file(dir, "%s/xbeloader.env");
}

/* Whether the XBE carries a section with this name (XNET, say). Reads the
 * header straight from the file: base 0x104, section count 0x11C, headers
 * 0x120, 56 bytes each with the name's address at +20. */
static int xbe_has_section(const char *path, const char *want)
{
    uint8_t hdr[0x1000];
    size_t got;
    uint32_t base, n, at, i;
    int found = 0;
#ifdef XBOXRECOMP_HAS_XISO
    {
        int fd = xf_open(path, O_RDONLY);
        ssize_t r;
        if (fd < 0)
            return 0;
        r = xf_read(fd, hdr, sizeof hdr);
        xf_forget(fd);
        close(fd);
        got = r > 0 ? (size_t)r : 0;
    }
#else
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    got = fread(hdr, 1, sizeof hdr, f);
    fclose(f);
#endif
    if (got < 0x124 || memcmp(hdr, "XBEH", 4))
        return 0;
    base = xbox_le32(hdr + 0x104); n = xbox_le32(hdr + 0x11C); at = xbox_le32(hdr + 0x120);
    at -= base;
    for (i = 0; i < n && i < 64 && at + i * 56 + 24 <= got; i++) {
        uint32_t name;
        name = xbox_le32(hdr + at + i * 56 + 20);
        name -= base;
        if (name < got - 16 && strncmp((const char *)hdr + name, want, strlen(want) + 1) == 0)
            found = 1;
    }
    return found;
}

/* ── Boot ────────────────────────────────────────────────── */

/* The guest owns the low 4 GB at its real addresses, but the window and the
 * GL/Vulkan drivers start before the layout maps it, and some driver
 * allocations ask for 32-bit addresses (MAP_32BIT), which land right in the
 * range the layout then cannot reserve ("File exists"). Hold all of it as a
 * PROT_NONE placeholder from the start of main and let it go immediately
 * before the layout maps the guest. */
#if !defined(__XSDK__) && !defined(_WIN32) && !defined(__ORBIS__)
#include <sys/mman.h>
#define GUEST_HOLD_LO  0x00010000ull
#define GUEST_HOLD_HI  0x100000000ull
static void *s_guest_hold;

static void guest_hold(void)
{
    void *r = mmap((void *)(uintptr_t)GUEST_HOLD_LO, GUEST_HOLD_HI - GUEST_HOLD_LO,
                   PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
                   | MAP_FIXED_NOREPLACE, -1, 0);
    if (r == (void *)(uintptr_t)GUEST_HOLD_LO)
        s_guest_hold = r;
    else if (r != MAP_FAILED)
        munmap(r, GUEST_HOLD_HI - GUEST_HOLD_LO);
}

static void guest_release(void)
{
    if (s_guest_hold)
        munmap(s_guest_hold, GUEST_HOLD_HI - GUEST_HOLD_LO);
    s_guest_hold = NULL;
}
#elif defined(__ORBIS__) && !defined(XBOX_GUEST_TABLE)
#include <sys/mman.h>
/* PS4 native: the system loads every eboot at 0x400000, inside guest RAM.
 * Ours is the stub that loaded this module and called xbeloader_main; it
 * never runs again (the loader leaves with _exit), so its pages go. */
static void guest_hold(void) { }
static void guest_release(void)
{
    uintptr_t a, end = 0x400000;
    for (a = 0x400000; a < 0x2000000; a += 0x4000) {
        void *q = mmap((void *)a, 0x4000, PROT_READ, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (q == (void *)a) {
            munmap(q, 0x4000);
            end = a;
            break;
        }
        if (q != MAP_FAILED)
            munmap(q, 0x4000);
    }
    if (end > 0x400000) {
        int r = munmap((void *)0x400000, end - 0x400000);
        fprintf(stderr, "[xbeloader] stub eboot 0x400000..%#lx released (%d)\n",
                (unsigned long)end, r);
    }
}
#else
/* xsdk and Windows: no fixed-address mappings to hold; these builds use the
 * guest-address table (XBOX_GUEST_TABLE). */
static void guest_hold(void) { }
static void guest_release(void) { }
#endif

#if defined(XBELOADER_PRX)
int32_t sceKernelAvailableFlexibleMemorySize(size_t *size);
static void ps4_mem_log(const char *at)
{
    size_t fm = 0;
    sceKernelAvailableFlexibleMemorySize(&fm);
    fprintf(stderr, "[xbeloader] flexible memory free %zu MB (%s)\n", fm >> 20, at);
}
/* For the GPU executor's out-of-memory reports (nv2a_pb_exec.c, weak). */
size_t xbox_host_free_bytes(void);
size_t xbox_host_free_bytes(void)
{
    size_t fm = 0;
    sceKernelAvailableFlexibleMemorySize(&fm);
    return fm;
}
#else
#define ps4_mem_log(at) ((void)0)
#endif

static int loader_main(void)
{
    void *xbe = NULL;
    size_t xbe_size = 0;
    uint32_t entry;

    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    if (!load_file(s_xbe_path, &xbe, &xbe_size)) {
        fprintf(stderr, "xbeloader: cannot read %s\n", s_xbe_path);
        return 1;
    }
    entry = xbe_entry((const uint8_t *)xbe, xbe_size);
    if (!entry) {
        fprintf(stderr, "xbeloader: %s is not an XBE (or has an unknown entry key)\n",
                s_xbe_path);
        return 1;
    }
    fprintf(stderr, "[xbeloader] %s: %zu bytes, entry 0x%08X\n",
            s_xbe_path, xbe_size, entry);

    xbox_MemoryLayoutSetNative(1);
#ifndef XBOX_GUEST_TABLE
    guest_release();
#else
    /* Table model: guest memory lives in ordinary host blocks, and the low
     * 4 GB stays PROT_NONE, so any code that still takes a guest address for
     * a host one faults at once instead of reading the wrong bytes. */
    (void)guest_release;
#endif
    ps4_mem_log("before the layout");
    if (!xbox_MemoryLayoutInit(xbe, xbe_size)) {
        fprintf(stderr, "xbeloader: guest memory layout failed\n");
        return 1;
    }
    g_xbox_mem_offset = xbox_GetMemoryOffset();

    if (getenv("RECOMP_AC97_READY")) {
        g_apu_state = mcpx_apu_init_standalone((uint8_t *)xbox_GetMemoryBase());
        fprintf(stderr, "[xbeloader] emulated APU %s\n",
                g_apu_state ? "up" : "FAILED to initialise");
    }

    ps4_mem_log("after the layout");
    xbox_kernel_init();
#if defined(__linux__) && !defined(__ORBIS__) && !defined(__XSDK__)
    {   /* File I/O completion routines (ReadFileEx) run when the issuing
         * thread next waits alertably, as on the console, not inside the
         * read. Baldur's Gate: Dark Alliance reads with ReadFileEx and then
         * waits alertably on an event nothing sets: only the completion
         * ending that wait (STATUS_USER_APC) lets it go on, so run inline
         * it waited forever. RECOMP_IO_APC_INLINE=1 is the old behaviour. */
        extern void xbox_SetDeferredIoApc(int on);
        const char *inl = getenv("RECOMP_IO_APC_INLINE");
        xbox_SetDeferredIoApc(!(inl && inl[0] == '1'));
    }
#endif
    xbox_path_init(s_game_dir, xbox_root_layout());
    {   /* XeImageFileName: where on the console this XBE sits. */
        extern void xbox_SetImagePath(const char *host_xbe);
        xbox_SetImagePath(s_xbe_path);
    }
    xbox_OhciInit();
    xbox_NicInit();
#ifdef XBOXRECOMP_HAS_VULKAN
    {
        const char *vk = getenv("RECOMP_VULKAN");
        ps4_mem_log("before Vulkan");
        if (vk && vk[0] == '1')
            fprintf(stderr, "[xbeloader] Vulkan back end: %s\n",
                    nv2a_vk_register() ? "on" : "unavailable, CPU rasteriser");
    }
#endif
    xbox_kernel_bridge_init();
    if (!native_cpu_init())
        return 1;

    g_esp = XBOX_STACK_TOP;
    xbox_WatchdogStart();
    if (s_have_fence)
        xbox_Nv2aMirrorFence(s_fence[0], s_fence[1], s_fence[2]);

    fprintf(stderr, "[xbeloader] starting the title natively at 0x%08X\n", entry);
    native_run_entry(entry);
    fprintf(stderr, "[xbeloader] the title's entry returned\n");
    xbox_kernel_shutdown();
    return 0;
}

static void usage(void)
{
    fprintf(stderr, "usage: xbeloader <default.xbe | game folder | game.iso> [--game-dir DIR|ISO]"
                    " [--fence DEVICE_PTR_VA,PUT_OFF,GET_PTR_OFF]\n"
                    "  paths may also be smb://server/share/... or \\\\server\\share\\...\n");
}

#ifdef XBOXRECOMP_HAS_XISO
/* An argument that is a disc image, or a path inside one ("x.iso/a.xbe"):
 * the image is mounted under its real path and *out is the path with that
 * prefix. 1 when it was, 0 when no part of the path is an image, -1 when
 * mounting failed. */
static int mount_image_in(const char *path, char *out, size_t n)
{
    char buf[4096], real[4096];
    size_t len;
    snprintf(buf, sizeof buf, "%s", path);
    len = strlen(buf);
    while (len > 1 && buf[len - 1] == '/')
        buf[--len] = 0;
    for (;;) {
        char *cut;
        if (xiso_is_image(buf)) {
            const char *rest = path + strlen(buf);
            while (*rest == '/') rest++;
            if (hsmb_is_url(buf))
                snprintf(real, sizeof real, "%s", buf);   /* a share: no local path */
            else if (!realpath(buf, real))
                real[0] = 0;
            if (!real[0] || xiso_mount(real) != 0) {
                fprintf(stderr, "xbeloader: cannot mount the disc image %s\n", buf);
                return -1;
            }
            snprintf(out, n, *rest ? "%s/%s" : "%s", real, rest);
            n = strlen(out);
            while (n > 1 && out[n - 1] == '/')
                out[--n] = 0;
            return 1;
        }
        cut = strrchr(buf, '/');
        if (!cut || cut == buf)
            return 0;
        *cut = 0;
    }
}

/* Game arguments made host paths: shares resolved (xf_resolve_game_path),
 * images mounted, and a folder or image given for the XBE taken to mean its
 * default.xbe (any case). */
static int prepare_game_paths(void)
{
    static char xbe[4096];
    char tmp[4096];
    struct stat st;

    if (s_game_dir[0]) {
        if (xf_resolve_game_path(s_game_dir, tmp, sizeof tmp) != 0)
            return -1;
        if (mount_image_in(tmp, s_game_dir, sizeof s_game_dir) < 0)
            return -1;
        if (!xiso_owns(s_game_dir))
            snprintf(s_game_dir, sizeof s_game_dir, "%s", tmp);
    }
    if (xf_resolve_game_path(s_xbe_path, tmp, sizeof tmp) != 0)
        return -1;
    switch (mount_image_in(tmp, xbe, sizeof xbe)) {
    case -1: return -1;
    case 0:  snprintf(xbe, sizeof xbe, "%s", tmp); break;
    }
    if (xf_stat(xbe, &st) == 0 && S_ISDIR(st.st_mode)) {
        XfDir *d = xf_opendir(xbe);
        struct dirent *e;
        int found = 0;
        while (d && (e = xf_readdir(d)) != NULL)
            if (!strcasecmp(e->d_name, "default.xbe")) {
                size_t l = strlen(xbe);
                snprintf(xbe + l, sizeof xbe - l, "/%s", e->d_name);
                found = 1;
                break;
            }
        xf_closedir(d);
        if (!found) {
            fprintf(stderr, "xbeloader: no default.xbe in %s\n", tmp);
            return -1;
        }
    }
    s_xbe_path = xbe;
    return 0;
}
#endif

/* RECOMP_XBOX_ROOT: one folder holding the whole "console", relative to
 * nothing outside it, so the same tree works on a PC and from a 360's
 * Hdd1:\Games\OG XboX (Theseus sets it to its own folder):
 *
 *   <root>/Games        titles (the front end's games folder)
 *   <root>/C, E, F, G   the virtual hard disk, one folder per partition
 *   <root>/E/UDATA, TDATA  saves and title data, where a console keeps them
 *   <root>/System       loader state: cache partition images, shader cache
 *
 * Explicit RECOMP_HDD_DIR / RECOMP_SAVE_DIR still win. Returns the save dir
 * for xbox_path_init, or NULL (the per-user default) when unset. */
static void set_env_default(const char *name, const char *value)
{
    if (getenv(name)) return;
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

static const char *xbox_root_layout(void)
{
    static char sys[1024];
    char buf[1024];
    const char *root = getenv("RECOMP_XBOX_ROOT");
    if (!root || !*root)
        return NULL;
    set_env_default("RECOMP_HDD_DIR", root);
    snprintf(buf, sizeof buf, "%s/E", root);
    set_env_default("RECOMP_SAVE_DIR", buf);
    snprintf(sys, sizeof sys, "%s/System", root);
    fprintf(stderr, "[xbeloader] Xbox root %s (disk C/E/F/G, saves in E, state in System)\n", root);
    return sys;
}

#if defined(__XSDK__) || (defined(__ORBIS__) && !defined(XBELOADER_EMBEDDED))
/* The launch config: the image to run on its first line, KEY=VALUE lines
 * for the environment. The 360 reads game:\\xeloader.cfg, the PS4
 * PS4_LAUNCH_DIR/xbeloader.cfg: neither gets a command line from its shell. */
static char s_cfg_xbe[512];

static const char *read_launch_config(const char *path)
{
    FILE *f = fopen(path, "r");
    char line[600];

    if (!f) {
        fprintf(stderr, "[xbeloader] no %s: nothing to run\n", path);
        return NULL;
    }
    while (fgets(line, sizeof line, f)) {
        char *e = line + strlen(line);
        char *eq;
        while (e > line && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' '))
            *--e = 0;
        if (!line[0] || line[0] == '#')
            continue;
        /* KEY=VALUE when everything before the '=' is a name. */
        eq = line;
        while (*eq == '_' || (*eq >= 'A' && *eq <= 'Z') || (*eq >= 'a' && *eq <= 'z')
               || (eq > line && *eq >= '0' && *eq <= '9'))
            eq++;
        if (*eq == '=' && eq > line) {
            *eq = 0;
            setenv(line, eq + 1, 1);
        } else if (!s_cfg_xbe[0]) {
            snprintf(s_cfg_xbe, sizeof s_cfg_xbe, "%s", line);
        }
    }
    fclose(f);
    return s_cfg_xbe[0] ? s_cfg_xbe : NULL;
}

#endif

#if defined(__XSDK__)
/* Xbox 360: the console's command line holds only the XEX's name, so the
 * title to run comes from game:\xeloader.cfg beside it. The first line that
 * is not KEY=VALUE or a # comment is the XBE's path; KEY=VALUE lines set
 * RECOMP_* options as the environment does on the PC. */
/* A quick reboot from the previous image (kernel_bridge.c relaunch_xsdk):
 * XAM's launch data names the XBE to run and carries the launch data page's
 * non-zero spans. The page goes to a file for RECOMP_LAUNCH_PAGE, as on the
 * PC; the pad script follows RECOMP_PAD_SCRIPT_NEXT as the PC's exec does. */
size_t xsdk_launch_data(void *buffer, size_t size_bytes);
static char s_relaunch_xbe[620];

static const char *xsdk_take_relaunch(void)
{
    static uint8_t page[0x1000];
    uint8_t d[1020];
    size_t n = xsdk_launch_data(d, sizeof d), o, len;
    const char *file = "game:\\System\\launch_page.bin";
    FILE *f;

    if (n > sizeof d)
        n = sizeof d;
    if (n < 8 || memcmp(d, "XBLP", 4))
        return NULL;
    len = (size_t)d[4] << 8 | d[5];
    if (6 + len + 2 > n || len >= sizeof s_relaunch_xbe)
        return NULL;
    memcpy(s_relaunch_xbe, d + 6, len);
    s_relaunch_xbe[len] = 0;
    o = 6 + len;
    while (o + 2 <= n) {
        size_t at = (size_t)d[o] << 8 | d[o + 1], sl;
        if (at == 0xFFFF || o + 4 > n)
            break;
        sl = (size_t)d[o + 2] << 8 | d[o + 3];
        o += 4;
        if (at + sl > sizeof page || o + sl > n)
            break;
        memcpy(page + at, d + o, sl);
        o += sl;
    }
    f = fopen(file, "wb");
    if (f) {
        fwrite(page, 1, sizeof page, f);
        fclose(f);
        setenv("RECOMP_LAUNCH_PAGE", file, 1);
    } else {
        fprintf(stderr, "[xeloader] relaunch: can't write %s; launch page lost\n", file);
    }
    {
        const char *nx = getenv("RECOMP_PAD_SCRIPT_NEXT");
        if (nx) setenv("RECOMP_PAD_SCRIPT", nx, 1); else unsetenv("RECOMP_PAD_SCRIPT");
        unsetenv("RECOMP_PAD_SCRIPT_NEXT");
    }
    fprintf(stderr, "[xeloader] quick reboot: running %s\n", s_relaunch_xbe);
    return s_relaunch_xbe;
}

/* RECOMP_EXIT_AFTER=<seconds>: leave after that long, back to the launcher
 * (Aurora), whose FTP then fetches the log -- for unattended console runs. */
static void park_on_abort(int sig)
{
    (void)sig;
    for (;;)
        sleep(1000);
}

static void *exit_after_thread(void *arg)
{
    unsigned s = (unsigned)(uintptr_t)arg;
    sleep(s);
    fprintf(stderr, "[xeloader] RECOMP_EXIT_AFTER: %u s up, exiting\n", s);
    fflush(stderr);
    /* xsdk's _exit closes the presenter, display and GPU under the other
     * threads' feet: one of them then asserts, and its abort's second _exit
     * froze the console (2026-12-01). Park any thread that asserts from now
     * on, and let no frame be presented while this one tears down. */
    signal(SIGABRT, park_on_abort);
#ifdef XBOXRECOMP_HAS_VULKAN
    nv2a_vk_display_stop();
#endif
    _exit(0);
    return NULL;
}

static void xsdk_exit_timer(void)
{
    const char *e = getenv("RECOMP_EXIT_AFTER");
    pthread_t th;
    if (e && atoi(e) > 0)
        pthread_create(&th, NULL, exit_after_thread, (void *)(uintptr_t)atoi(e));
}
#endif

#if defined(__ORBIS__) && !defined(XBELOADER_EMBEDDED)
/* PlayStation 4, started from the home screen: no command line. The game
 * comes from PS4_LAUNCH_DIR/xbeloader.cfg; that folder is also the Xbox root
 * (C:, E:, saves) unless the cfg sets RECOMP_XBOX_ROOT. A quick reboot into
 * another image of the disc (XLaunchNewImage) restarts the app on it, named
 * in next.txt with its launch data page. */
#include <sys/stat.h>
#include <fcntl.h>
#include "platform/recomp_exit_hook.h"
int sceSystemServiceLoadExec(const char *path, char *const argv[]);
int sceKernelDebugOutText(int channel, const char *text, ...);

#define PS4_LAUNCH_DIR "/data/xbeloader"
static char s_ps4_next[1024];
static char s_ps4_hand[1024];
/* This program, for a quick reboot; and the front end to return to when the
 * game ends, empty when started on its own. Inside Theseus's package the
 * loader's stub is /app0/xbeloader.bin and Theseus is /app0/eboot.bin. */
static char s_ps4_self[256] = "/app0/eboot.bin";
static char s_ps4_return[256];
/* The hand-off's KEY=VALUE settings (RECOMP_XBOX_ROOT: saves and the share
 * login are under it), one a line, carried through a quick reboot. */
static char s_ps4_env[2048];

/* A quick reboot: the next image, its launch page, and (the hand-off being
 * gone by then) this program, the front end and the hand-off's settings, in
 * next.txt. Without the settings a game's second XBE (Morrowind's, on
 * loading into the world) ran on the loader's own folder, and its share
 * had no login. */
static void ps4_relaunch(const char *xbe, const char *page_file)
{
    FILE *f = fopen(PS4_LAUNCH_DIR "/next.txt", "w");
    if (f) {
        fprintf(f, "%s\n%s\n%s\n%s\n%s", xbe, page_file ? page_file : "",
                s_ps4_self, s_ps4_return, s_ps4_env);
        fclose(f);
    }
    fflush(NULL);
    sceSystemServiceLoadExec(s_ps4_self, NULL);
    _exit(1);
}

/* The game ended (its own quit, HalReturnToFirmware): back to the front end
 * that started it. */
static void ps4_return(int code)
{
    fprintf(stderr, "[xbeloader] game ended (%d): back to %s\n", code, s_ps4_return);
    remove(PS4_LAUNCH_DIR "/next.txt");
    fflush(NULL);
    sceSystemServiceLoadExec(s_ps4_return, NULL);
    _exit(1);
}

/* A front end's hand-off (Theseus, xbox_embed.cpp): PS4_LAUNCH_DIR/launch.cfg
 * in xbeloader.cfg's form -- the image on the first line, KEY=VALUE lines
 * after (RECOMP_XBOX_ROOT, and XBELOADER_SELF / XBELOADER_RETURN, the
 * programs to restart for a quick reboot and when the game ends). Read once:
 * a crash then starts xbeloader on its own cfg, not the same game again.
 * The 360 is to take the same lines as xsdk launch data. */
static const char *ps4_take_handoff(void)
{
    const char *p = PS4_LAUNCH_DIR "/launch.cfg";
    FILE *f = fopen(p, "r");
    char line[1024];

    if (!f)
        return NULL;
    while (fgets(line, sizeof line, f)) {
        char *eq;
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0] || line[0] == '#')
            continue;
        /* KEY=VALUE when everything before the '=' is a name. */
        eq = line;
        while (*eq == '_' || (*eq >= 'A' && *eq <= 'Z') || (*eq >= 'a' && *eq <= 'z')
               || (eq > line && *eq >= '0' && *eq <= '9'))
            eq++;
        if (*eq == '=' && eq > line) {
            *eq = 0;
            if (!strcmp(line, "XBELOADER_SELF"))
                snprintf(s_ps4_self, sizeof s_ps4_self, "%s", eq + 1);
            else if (!strcmp(line, "XBELOADER_RETURN"))
                snprintf(s_ps4_return, sizeof s_ps4_return, "%s", eq + 1);
            else {
                size_t used = strlen(s_ps4_env);
                setenv(line, eq + 1, 1);
                snprintf(s_ps4_env + used, sizeof s_ps4_env - used, "%s=%s\n", line, eq + 1);
            }
        } else if (!s_ps4_hand[0]) {
            snprintf(s_ps4_hand, sizeof s_ps4_hand, "%s", line);
        }
    }
    fclose(f);
    remove(p);
    /* A new launch from the front end: a quick reboot still pending from
     * an earlier game is not this one's. */
    remove(PS4_LAUNCH_DIR "/next.txt");
    fprintf(stderr, "[xbeloader] hand-off: %s (self %s, return %s)\n",
            s_ps4_hand[0] ? s_ps4_hand : "(none)", s_ps4_self,
            s_ps4_return[0] ? s_ps4_return : "(none)");
    return s_ps4_hand[0] ? s_ps4_hand : NULL;
}


static const char *ps4_standalone_start(void)
{
    const char *xbe;
    FILE *f;

    mkdir(PS4_LAUNCH_DIR, 0777);
    chmod(PS4_LAUNCH_DIR, 0777);
    {
        /* stdout/stderr to xbeloader.log. dup2 onto fds 1/2 is refused
         * here, and the stdout/stderr pointers are const (libc never
         * re-reads them), so the descriptor inside each FILE is replaced:
         * musl keeps it at offset 0x78 (read by __stdio_write). */
        int fd = open(PS4_LAUNCH_DIR "/xbeloader.log", O_WRONLY | O_CREAT | O_TRUNC, 0666);
        if (fd >= 0) {
            fflush(stdout);
            fflush(stderr);
            *(int *)((char *)stdout + 0x78) = fd;
            *(int *)((char *)stderr + 0x78) = fd;
            fprintf(stderr, "[xbeloader] log open\n");
        }
        sceKernelDebugOutText(0, fd >= 0 ? "[xbeloader] log: " PS4_LAUNCH_DIR "/xbeloader.log\n"
                                         : "[xbeloader] log: could not open it\n");
    }
    xbe = read_launch_config(PS4_LAUNCH_DIR "/xbeloader.cfg");
    {
        /* Theseus's game wins over the cfg's; the cfg's settings stay. */
        const char *h = ps4_take_handoff();
        if (h)
            xbe = h;
    }
    default_env("RECOMP_XBOX_ROOT", PS4_LAUNCH_DIR);
    /* Guest memory comes from the app's flexible memory, ~185 MB in all;
     * the PC's 190 MB extended-VMA window alone used it up, and then no
     * thread could get a stack. 64 MB, as on the 360. */
    default_env("RECOMP_EXT_VMA_MB", "64");
    recomp_host_relaunch = ps4_relaunch;

    /* A quick reboot left the next image: it wins over the cfg's, once. */
    f = fopen(PS4_LAUNCH_DIR "/next.txt", "r");
    if (f) {
        char page[1024] = "";
        if (fgets(s_ps4_next, sizeof s_ps4_next, f)) {
            s_ps4_next[strcspn(s_ps4_next, "\r\n")] = 0;
            if (fgets(page, sizeof page, f)) {
                char ln[256];
                page[strcspn(page, "\r\n")] = 0;
                if (page[0])
                    setenv("RECOMP_LAUNCH_PAGE", page, 1);
                if (fgets(ln, sizeof ln, f)) {
                    ln[strcspn(ln, "\r\n")] = 0;
                    if (ln[0])
                        snprintf(s_ps4_self, sizeof s_ps4_self, "%s", ln);
                    if (fgets(ln, sizeof ln, f)) {
                        char kv[1024];
                        ln[strcspn(ln, "\r\n")] = 0;
                        snprintf(s_ps4_return, sizeof s_ps4_return, "%s", ln);
                        /* The hand-off's settings, kept for the next one. */
                        while (fgets(kv, sizeof kv, f)) {
                            char *eq = strchr(kv, '=');
                            size_t used = strlen(s_ps4_env);
                            kv[strcspn(kv, "\r\n")] = 0;
                            if (!eq || eq == kv)
                                continue;
                            snprintf(s_ps4_env + used, sizeof s_ps4_env - used, "%s\n", kv);
                            *eq = 0;
                            setenv(kv, eq + 1, 1);
                        }
                    }
                }
            }
        }
        fclose(f);
        remove(PS4_LAUNCH_DIR "/next.txt");
        if (s_ps4_next[0])
            xbe = s_ps4_next;
    }
    if (s_ps4_return[0])
        recomp_host_return = ps4_return;
    {
        extern void xbox_InputInit(void);
        xbox_InputInit();
    }
    sceKernelDebugOutText(0, "[xbeloader] starting ");
    sceKernelDebugOutText(0, xbe ? xbe : "(nothing: write " PS4_LAUNCH_DIR "/xbeloader.cfg)");
    sceKernelDebugOutText(0, "\n");
    return xbe;
}
#endif

#if defined(XBELOADER_PRX)
/* The PS4 loader does not run a module's DT_INIT_ARRAY, and OpenOrbis's
 * crtlib module_start walks bounds of its own that are empty: C++ static
 * constructors never ran (glslang's keyword table among them, so every
 * shader failed with "Unable to parse built-ins"). Run them here, once.
 * The load base is _DYNAMIC's address less its link address, which the
 * linker leaves in GOT[0]. */
#include <elf.h>
extern const Elf64_Dyn _DYNAMIC[] __attribute__((visibility("hidden")));
extern const uint64_t _GLOBAL_OFFSET_TABLE_[] __attribute__((visibility("hidden")));
static volatile int s_prx_ctors_ran;
__attribute__((constructor)) static void prx_ctor_mark(void) { s_prx_ctors_ran = 1; }

static void prx_run_ctors(void)
{
    uintptr_t base = (uintptr_t)_DYNAMIC - (uintptr_t)_GLOBAL_OFFSET_TABLE_[0];
    uintptr_t arr = 0;
    size_t sz = 0, i;
    const Elf64_Dyn *d;

    if (s_prx_ctors_ran)
        return;
    for (d = _DYNAMIC; d->d_tag != DT_NULL; d++) {
        if (d->d_tag == DT_INIT_ARRAY)
            arr = base + d->d_un.d_ptr;
        else if (d->d_tag == DT_INIT_ARRAYSZ)
            sz = d->d_un.d_val;
    }
    for (i = 0; arr && i < sz / sizeof(void *); i++) {
        void (*fn)(void) = ((void (**)(void))arr)[i];
        if (fn && (uintptr_t)fn != (uintptr_t)-1)
            fn();
    }
}
#endif

int main(int argc, char **argv)
{
    int i;

#if defined(XBELOADER_PRX)
    prx_run_ctors();
#endif

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--game-dir") && i + 1 < argc) {
            snprintf(s_game_dir, sizeof s_game_dir, "%s", argv[++i]);
        } else if (!strcmp(argv[i], "--fence") && i + 1 < argc) {
            if (sscanf(argv[++i], "%i,%i,%i", (int *)&s_fence[0],
                       (int *)&s_fence[1], (int *)&s_fence[2]) == 3)
                s_have_fence = 1;
        } else if (argv[i][0] == '-') {
            usage();
            return 2;
        } else {
            s_xbe_path = argv[i];
        }
    }
#if defined(__XSDK__)
    /* Line-buffer stderr so newlib's fprintf emits one FATX/UDP write per line
     * instead of one unbuffered write per format specifier (~100 ms stalls). */
    setvbuf(stderr, NULL, _IOLBF, 2048);
    if (!s_xbe_path) {
        /* The cfg's options apply to every image; its XBE only to the first. */
        const char *cfg_xbe = read_launch_config("game:\\xeloader.cfg");
        const char *next = xsdk_take_relaunch();
        s_xbe_path = next ? next : cfg_xbe;
    }
    xsdk_exit_timer();
    /* The extended-VMA window takes host memory up front on the 360 (the
     * table model backs it with one block): 64 MB, not the PC's 190. */
    default_env("RECOMP_EXT_VMA_MB", "64");
    /* 360 performance defaults (all overridable in xeloader.cfg):
     * - RECOMP_CS_MODE=guest enables the in-loop critical-section fast path
     *   (avoids tens of millions of kernel bridge / JIT lock round-trips).
     * - RECOMP_LOG=quiet silences per-4096-call kernel summaries and [FILE]
     *   probes that otherwise flush to disk and UDP.
     * - RECOMP_XSDK_GUEST_HW=0,3 keeps the main guest thread alone on Core 0
     *   (hw 1 stays idle, eliminating Xenon dual-SMT pipeline contention) and
     *   places secondary guest threads on Core 1's sibling (hw 3).
     * - RECOMP_VK_SCALE=1 keeps native resolution instead of PC's 4x SSAA. */
    default_env("RECOMP_CS_MODE", "guest");
    default_env("RECOMP_LOG", "quiet");
    default_env("RECOMP_XSDK_GUEST_HW", "0,3");
    default_env("RECOMP_VK_SCALE", "1");
#endif
#if defined(__ORBIS__) && !defined(XBELOADER_EMBEDDED)
    if (!s_xbe_path)
        s_xbe_path = ps4_standalone_start();
#endif
    if (!s_xbe_path) {
        usage();
        return 2;
    }
#ifdef XBOXRECOMP_HAS_XISO
    {
        /* Logins for smb:// games, where the loader reads shares itself
         * (host_smb.c; the PS4): RECOMP_SMB_CREDENTIALS, else
         * <Xbox root>/System/smb.cfg. */
        const char *cf = getenv("RECOMP_SMB_CREDENTIALS"), *root = getenv("RECOMP_XBOX_ROOT");
        char path[1024];
        if (!cf && root) {
            snprintf(path, sizeof path, "%s/System/smb.cfg", root);
            cf = path;
        }
        if (cf)
            hsmb_set_credentials_file(cf);
    }
    if (prepare_game_paths() != 0)
        return 2;
#endif
    /* The game directory defaults to the XBE's own (the disc root). */
    if (!s_game_dir[0]) {
        const char *slash = strrchr(s_xbe_path, '/');
        const char *bslash = strrchr(s_xbe_path, '\\');   /* 360 paths: hdd:\... */
        if (bslash && (!slash || bslash > slash))
            slash = bslash;
        if (slash)
            snprintf(s_game_dir, sizeof s_game_dir, "%.*s",
                     (int)(slash - s_xbe_path), s_xbe_path);
        else
            snprintf(s_game_dir, sizeof s_game_dir, ".");
    }

    load_game_env(s_game_dir);
    load_global_env();
    /* XNet runs its receive path in a DPC and guards its socket queues with
     * a raise to DISPATCH, which only excludes that DPC on one CPU. Without
     * the one-CPU gate a recv walks a queue the DPC is changing beside it,
     * and faults. So a title linking XNet gets the gate by default
     * (RECOMP_DISPATCH_GATE=0 still turns it off). */
    if (xbe_has_section(s_xbe_path, "XNET"))
        default_env("RECOMP_DISPATCH_GATE", "1");
    default_env("RECOMP_PB_EXEC", "1");
    /* Draw everything at 4x the title's resolution and filter down
     * (supersampling); RECOMP_VK_SCALE=1 for native. */
    default_env("RECOMP_VK_SCALE", "4");
    /* A 16:9 TV: titles that support it draw widescreen (EEPROM XC_VIDEO
     * flag); the rest are stretched, as on a widescreen set.
     * RECOMP_VIDEO_WIDESCREEN=0 for 4:3. */
    default_env("RECOMP_VIDEO_WIDESCREEN", "1");
    default_env("RECOMP_EXT_VMA", "1");
    default_env("RECOMP_VULKAN", "1");
    default_env("RECOMP_AC97_READY", "1");
    /* Playable by default: a window, the controller on USB, and the
     * keyboard as pad 0 (RECOMP_HEADLESS=1 for test runs). */
    default_env("RECOMP_FB_WINDOW", "1");
    default_env("RECOMP_WINDOW_SCALE", "2");
    default_env("RECOMP_USB", "1");
    default_env("RECOMP_KEYBOARD", "1");
    /* Waits on KEVENTs a title builds in its own memory (the XAPI USB
     * driver's synchronous requests use stack events): off, every such wait
     * fails at once, the request is abandoned with its URB on a dead frame,
     * and the late completion calls through garbage. */
    default_env("RECOMP_TITLE_KEVENTS", "1");
    /* Vblanks on the 60 Hz schedule, enable registers honoured, acks
     * watched. The XDK vblank DPC acks PCRTC and spins on PMC_INTR before
     * it sets the miniport's vblank event; on the old tick the ack was lost
     * after the first one, and a title waiting on that event (Morrowind's
     * frame loop) stopped there. */
    default_env("RECOMP_VBLANK", "paced");
    /* Hold each flip for the vblank the title asked for, as the console's
     * FLIP_STALL does. Unpaced, a loading screen redrawn on its own thread
     * ran at 1000 fps and kept the GPU side busy, and the loader's
     * per-record kickoffs queued behind it. */
    default_env("RECOMP_FLIP_PACING", "1");
    /* Overlapped reads answer STATUS_PENDING, as the DVD always does. A
     * read that "completes at once" takes a branch XDK code never sees on
     * hardware: Morrowind's menu marks its texture pack in flight only on
     * ERROR_IO_PENDING, so it never unpacked it and drew from a NULL slot
     * the moment the intro was skipped. */
    default_env("RECOMP_ASYNC_IO", "1");
    /* Follow XLaunchNewImage onto another XBE on the disc (the value is the
     * game directory): Morrowind's Default.xbe is only the front end, and
     * New Game boots morrowind.xbe. */
    default_env("RECOMP_RELAUNCH", s_game_dir);
    /* The console kernel keeps the image's physical pages out of the pool;
     * without that a large image (Morrowind's is 4 MB) shares physical numbers
     * with the USB stack's HCCA and the pad goes dead after a relaunch. */
    default_env("RECOMP_CONTIG_AVOID_IMAGE", "1");
    /* The console has one CPU, and titles' threads lean on it: Crash Nitro
     * Kart's CRI movie threads (an idle counter and a polling server, each
     * spinning without a kernel call) ran at 1.5 fps against its main
     * thread on separate host cores, ~11 fps sharing one. Only the title's
     * own threads are pinned; GPU, audio and device threads keep theirs.
     * RECOMP_GUEST_CPUS=all puts them back on every core. */
    default_env("RECOMP_GUEST_CPUS", "one");
    /* Software-method traps reach D3D's interrupt handler now
     * (xbox_Nv2aGrTrap), which is what the faithful DMA walk needs: told
     * exactly where GET is, D3D patches a wake-up method ahead of it and
     * sleeps. The segment scan could pass the patch before it was written. */
    default_env("RECOMP_PB_WALK", "dma");
    install_handlers();
    guest_hold();
#if defined(XBELOADER_PRX)
    /* The stub eboot that called us is gone (guest_release). */
    fflush(NULL);
    _exit(xbox_HostWindowMain(loader_main));
#else
    return xbox_HostWindowMain(loader_main);
#endif
}
