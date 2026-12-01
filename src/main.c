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
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>
#include <unistd.h>

#include "kernel.h"
#include "xbox_va.h"
#include "xbox_memory_layout.h"
#include "native_cpu.h"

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

#if !defined(__XSDK__)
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

    sigemptyset(&g_term_set);
    sigaddset(&g_term_set, SIGTERM);
    sigaddset(&g_term_set, SIGINT);
    pthread_sigmask(SIG_BLOCK, &g_term_set, NULL);
    if (pthread_create(&t, NULL, term_waiter, NULL) == 0)
        pthread_detach(t);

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
            if (*name && setenv(name, eq + 1, 0) == 0)
                fprintf(stderr, "[xbeloader] %s: %s=%s\n", path, name, getenv(name));
        }
        fclose(f);
        return 1;
    }
}

static void load_game_env(const char *game_dir)
{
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
    FILE *f = fopen(path, "rb");
    uint8_t hdr[0x1000];
    size_t got;
    uint32_t base, n, at, i;
    int found = 0;
    if (!f)
        return 0;
    got = fread(hdr, 1, sizeof hdr, f);
    fclose(f);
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
#if !defined(__XSDK__)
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
#else
/* xsdk: no fixed-address mappings to hold; the 360 build uses the
 * guest-address table (XBOX_GUEST_TABLE). */
static void guest_hold(void) { }
static void guest_release(void) { }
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

    xbox_kernel_init();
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
    fprintf(stderr, "usage: xbeloader <default.xbe> [--game-dir DIR]"
                    " [--fence DEVICE_PTR_VA,PUT_OFF,GET_PTR_OFF]\n");
}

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

#if defined(__XSDK__)
/* Xbox 360: the console's command line holds only the XEX's name, so the
 * title to run comes from game:\xeloader.cfg beside it. The first line that
 * is not KEY=VALUE or a # comment is the XBE's path; KEY=VALUE lines set
 * RECOMP_* options as the environment does on the PC. */
static char s_cfg_xbe[512];

static const char *xsdk_read_config(void)
{
    FILE *f = fopen("game:\\xeloader.cfg", "r");
    char line[600];

    if (!f) {
        fprintf(stderr, "[xeloader] no game:\\xeloader.cfg: nothing to run\n");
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

/* RECOMP_EXIT_AFTER=<seconds>: leave after that long, back to the launcher
 * (Aurora), whose FTP then fetches the log -- for unattended console runs. */
static void *exit_after_thread(void *arg)
{
    unsigned s = (unsigned)(uintptr_t)arg;
    sleep(s);
    fprintf(stderr, "[xeloader] RECOMP_EXIT_AFTER: %u s up, exiting\n", s);
    fflush(stderr);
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

int main(int argc, char **argv)
{
    int i;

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
    if (!s_xbe_path)
        s_xbe_path = xsdk_read_config();
    xsdk_exit_timer();
    /* The extended-VMA window takes host memory up front on the 360 (the
     * table model backs it with one block): 64 MB, not the PC's 190. */
    default_env("RECOMP_EXT_VMA_MB", "64");
#endif
    if (!s_xbe_path) {
        usage();
        return 2;
    }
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
    return xbox_HostWindowMain(loader_main);
}
