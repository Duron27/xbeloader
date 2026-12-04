/* xbox360: find OG Xbox games, load one's XBE into 64 MB of guest RAM, show
 * what was loaded and run its entry point in the x86 interpreter up to the
 * first kernel call.
 *
 * Games are folders holding default.xbe under game:\games, hdd:\XboxGames or
 * usb:\XboxGames. D-pad picks, A loads, B goes back, Back quits. */
#include <ctype.h>
#include <dirent.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "xsdk/gpu.h"
#include "xsdk/kernel.h"
#include "xsdk/log.h"
#include "xsdk/present.h"
#include "xsdk/text.h"

#include "guest.h"
#include "xbe.h"
#include "xbe_report.h"
#include "x86.h"
#include "x86_vec.h"
#include "xk.h"
#ifdef XB360_V4X
#include "vulkan4xenon.h"
#include "vk_nv2a.h"
#endif

enum {
    BUFFERS = 2,
    SWAP_INTERVAL = 1,
    BEGIN_TIMEOUT_MS = 5000,
    MAX_GAMES = 128,
    LIST_ROWS = 24,
    CLEAR_ARGB = 0xFF101820,
    TEXT_ARGB = 0xFFE0E0E0,
    DIM_ARGB = 0xFF8090A0,
    PICK_ARGB = 0xFF70E070,
    ERR_ARGB = 0xFFFF7060,
};

static const char *const k_roots[] = { "game:/games", "hdd:/Games", "hdd:/XboxGames", "usb:/XboxGames" };

typedef struct Game {
    char path[256];   /* the XBE */
    char label[96];
} Game;

static Game s_games[MAX_GAMES];
static unsigned s_num_games;
static Guest s_guest;
static Xbe s_xbe;
static char s_report[8192];
static char s_status[256];
static bool s_status_err;
#ifdef XB360_V4X
static VkNv2a *s_vk;
#endif

static uint64_t s_timed_ns = 3000000000ull;

static void run_kernel(const Game *game, bool timed);

/* Replays game:/x86vec.bin (host/x86_test --vec) through the interpreter:
 * the PowerPC build checked against results from a real x86. */
static void replay_vectors(void)
{
    FILE *f = fopen("game:/x86vec.bin", "rb");
    static uint8_t rec[X86VEC_SIZE];
    X86Vec v;
    char why[160];
    unsigned n = 0, bad = 0;
    if (!f)
        return;
    while (fread(rec, 1, sizeof rec, f) == sizeof rec) {
        x86vec_parse(rec, &v);
        if (x86vec_run(&s_guest, &v, why, sizeof why) && ++bad <= 30) {
            char hex[3 * 64 + 1];
            unsigned i;
            for (i = 0; i < v.len && i < 64; i++)
                snprintf(hex + 3 * i, sizeof hex - 3 * i, " %02X", v.code[i]);
            hex[3 * i] = 0;
            xsdk_log_write("x86vec %u: %s;%s", n, why, hex);
        }
        n++;
    }
    fclose(f);
    xsdk_log_write("xbox360: x86vec: %u vectors, %u failures", n, bad);
}

/* Finds default.xbe in dir regardless of case (FATX keeps case, matches without). */
static bool find_xbe(const char *dir, char *out, size_t out_size)
{
    DIR *d = opendir(dir);
    if (!d)
        return false;
    bool found = false;
    struct dirent *e;
    while (!found && (e = readdir(d)) != NULL) {
        if (strcasecmp(e->d_name, "default.xbe") == 0) {
            snprintf(out, out_size, "%s/%s", dir, e->d_name);
            found = true;
        }
    }
    closedir(d);
    return found;
}

static void scan_games(void)
{
    s_num_games = 0;
    char p[256];
    if (find_xbe("game:", p, sizeof p)) {
        snprintf(s_games[0].path, sizeof s_games[0].path, "%s", p);
        snprintf(s_games[0].label, sizeof s_games[0].label, "game:\\default.xbe");
        s_num_games = 1;
    }
    for (size_t r = 0; r < sizeof k_roots / sizeof k_roots[0]; r++) {
        DIR *d = opendir(k_roots[r]);
        if (!d)
            continue;
        struct dirent *e;
        while (s_num_games < MAX_GAMES && (e = readdir(d)) != NULL) {
            if (e->d_name[0] == '.')
                continue;
            char dir[256];
            snprintf(dir, sizeof dir, "%s/%s", k_roots[r], e->d_name);
            Game *g = &s_games[s_num_games];
            /* The XBE at the folder's root, or one level down (ISO extracts often keep a game\ folder). */
            if (!find_xbe(dir, g->path, sizeof g->path)) {
                char sub[256];
                snprintf(sub, sizeof sub, "%s/game", dir);
                if (!find_xbe(sub, g->path, sizeof g->path))
                    continue;
            }
            snprintf(g->label, sizeof g->label, "%s  (%s)", e->d_name, k_roots[r]);
            s_num_games++;
        }
        closedir(d);
    }
    xsdk_log_write("xbox360: %u game(s) found", s_num_games);
}

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = n > 0 ? malloc((size_t)n) : NULL;
    if (p && fread(p, 1, (size_t)n, f) != (size_t)n) {
        free(p);
        p = NULL;
    }
    fclose(f);
    *size = p ? (size_t)n : 0;
    return p;
}

static bool load_game(const Game *game, bool timed)
{
    size_t size;
    char err[160];
    s_report[0] = 0;
    uint8_t *file = read_file(game->path, &size);
    if (!file) {
        snprintf(s_status, sizeof s_status, "cannot read %s", game->path);
        s_status_err = true;
        return false;
    }
    memset(s_guest.ram, 0, GUEST_RAM_SIZE);
    s_guest.krnl_pe = NULL;
    bool ok = xbe_parse(file, size, &s_xbe, err, sizeof err) == 0 &&
              xbe_load(&s_xbe, file, size, &s_guest, err, sizeof err) == 0;
    free(file);
    if (!ok) {
        snprintf(s_status, sizeof s_status, "%s: %s", game->path, err);
        s_status_err = true;
        xsdk_log_write("xbox360: %s", s_status);
        return false;
    }
    xbe_report(&s_xbe, &s_guest, s_report, sizeof s_report);
    run_kernel(game, timed);
    snprintf(s_status, sizeof s_status, "loaded %s (%u bytes)", game->path, (unsigned)size);
    s_status_err = false;
    xsdk_log_write("xbox360: %s", s_status);
    {
        char *line = s_report, *nl;
        while (*line) {
            nl = strchr(line, '\n');
            if (nl) *nl = 0;
            xsdk_log_write("  %s", line);
            if (!nl) break;
            *nl = '\n';
            line = nl + 1;
        }
    }
    return true;
}

static uint64_t s_tb_freq;

static uint64_t xenon_now_ns(void *user)
{
    uint32_t hi, lo, hi2;
    uint64_t tb;
    (void)user;
    do {
        __asm__ volatile("mftbu %0" : "=r"(hi));
        __asm__ volatile("mftb %0" : "=r"(lo));
        __asm__ volatile("mftbu %0" : "=r"(hi2));
    } while (hi != hi2);
    tb = ((uint64_t)hi << 32) | lo;
    if (!s_tb_freq) {
        s_tb_freq = KeQueryPerformanceFrequency();
        if (!s_tb_freq)
            s_tb_freq = 49875000ull;
    }
    return (tb / s_tb_freq) * 1000000000ull
         + ((tb % s_tb_freq) * 1000000000ull) / s_tb_freq;
}

static void xenon_idle_ns(void *user, uint64_t ns)
{
    int64_t interval = -(int64_t)(ns / 100ull);
    (void)user;
    if (interval == 0)
        interval = -1;
    KeDelayExecutionThread(0, 0, &interval);
}

static void xenon_log(void *user, const char *line)
{
    (void)user;
    xsdk_log_write("  [XK] %s", line);
}

typedef struct XenonTrace {
    unsigned first_ord[16];
    uint32_t first_ret[16];
    unsigned first_n;
    unsigned last_ord;
    uint32_t last_ret;
    const char *last_name;
} XenonTrace;

static void xenon_trace(void *user, uint64_t n, unsigned ordinal,
                        const char *name, uint32_t esp, uint32_t ret)
{
    XenonTrace *tr = user;
    (void)n; (void)esp;
    if (tr->first_n < 16) {
        tr->first_ord[tr->first_n] = ordinal;
        tr->first_ret[tr->first_n] = ret;
        tr->first_n++;
    }
    tr->last_ord = ordinal;
    tr->last_ret = ret;
    tr->last_name = name ? name : "?";
}

static bool s_stop_game;

#ifdef XB360_V4X
static void vk_log_cb(void *user, const char *line)
{
    (void)user;
    xsdk_log_write("  [VK] %s", line);
}

static void vk_frame_cb(void *user, uint64_t frame_num)
{
    (void)user; (void)frame_num;
    INPUT_STATE input = { 0 };
    if (XamInputGetState(0, 0, &input) == ERROR_SUCCESS
            && (input.gamepad.buttons & INPUT_GAMEPAD_BACK))
        s_stop_game = true;
}

static VkNv2a *open_vk_nv2a(void)
{
    mkdir("game:/shadercache", 0755);
    VkNv2aConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.guest = &s_guest;
    cfg.width = 1280;
    cfg.height = 720;
    cfg.shader_cache_dir = "game:/shadercache";
    cfg.log = vk_log_cb;
    cfg.on_frame = vk_frame_cb;
    return vk_nv2a_create(&cfg);
}
#endif

static void run_kernel(const Game *game, bool timed)
{
    char game_dir[256], image_dev[256];
    const char *slash = strrchr(game->path, '/');
    const char *base = slash ? slash + 1 : game->path;
    XkHost host;
    XenonTrace tr;
    Xk *k;
    uint64_t t0, elapsed_ns, insns, calls;
    uint64_t vk_frames_before = 0, vk_frames_after = 0;
    XkResult res = XK_RUNNING;
    uint32_t n = (uint32_t)strlen(s_report);

    if (slash && slash > game->path) {
        size_t len = (size_t)(slash - game->path);
        if (len >= sizeof game_dir) len = sizeof game_dir - 1;
        memcpy(game_dir, game->path, len);
        game_dir[len] = 0;
    } else {
        snprintf(game_dir, sizeof game_dir, "game:");
    }
    snprintf(image_dev, sizeof image_dev, "\\Device\\CdRom0\\%s", base);

    mkdir("game:/E", 0755);
    mkdir("game:/C", 0755);
    mkdir("game:/System", 0755);
    mkdir("game:/System/Cache", 0755);

    memset(&host, 0, sizeof host);
    host.now_ns = xenon_now_ns;
    host.idle_ns = xenon_idle_ns;
    host.log = xenon_log;
    host.game_dir = game_dir;
    host.root = "game:";
    host.image_device_path = image_dev;

    memset(&tr, 0, sizeof tr);
    k = xk_create(&s_guest, &s_xbe, &host);
    if (!k) {
        snprintf(s_report + n, sizeof s_report - n, "\nxk: xk_create failed\n");
        xsdk_log_write("xbox360: xk_create failed");
        return;
    }
    xk_set_trace(k, xenon_trace, &tr);
#ifdef XB360_V4X
    if (s_vk) {
        Nv2aCallbacks gcb;
        vk_nv2a_callbacks(&gcb);
        xk_set_gpu(k, &gcb, s_vk);
        vk_frames_before = vk_nv2a_frames_presented(s_vk);
    }
#endif

    s_stop_game = false;
    t0 = xenon_now_ns(NULL);
    for (;;) {
        res = xk_run(k, 200000ull);
        if (res != XK_RUNNING || s_stop_game)
            break;
        if (timed) {
            if ((xenon_now_ns(NULL) - t0) >= s_timed_ns)
                break;
        } else {
            INPUT_STATE input = { 0 };
            if (XamInputGetState(0, 0, &input) == ERROR_SUCCESS
                    && (input.gamepad.buttons & INPUT_GAMEPAD_BACK))
                break;
        }
    }
    elapsed_ns = xenon_now_ns(NULL) - t0;
    insns = xk_insn_count(k);
    calls = xk_call_count(k);
#ifdef XB360_V4X
    if (s_vk)
        vk_frames_after = vk_nv2a_frames_presented(s_vk);
#endif
    double ms = (double)elapsed_ns / 1000000.0;
    double mips = elapsed_ns ? ((double)insns * 1000.0 / (double)elapsed_ns) : 0.0;

    if (res == XK_FAILED) {
        snprintf(s_report + n, sizeof s_report - n,
                 "\nxk: %llu calls, %llu insns in %.1f ms (%.2f MIPS)\n"
                 "    last call: #%llu ord %u (%s) @%08X\n"
                 "    stop: %s\n",
                 (unsigned long long)calls, (unsigned long long)insns, ms, mips,
                 (unsigned long long)calls, tr.last_ord,
                 tr.last_name ? tr.last_name : "?", (unsigned)tr.last_ret,
                 xk_failure(k));
    } else if (res == XK_EXITED) {
        snprintf(s_report + n, sizeof s_report - n,
                 "\nxk: EXITED after %llu calls, %llu insns in %.1f ms (%.2f MIPS)\n",
                 (unsigned long long)calls, (unsigned long long)insns, ms, mips);
    } else {
        snprintf(s_report + n, sizeof s_report - n,
                 "\nxk: RUNNING %llu calls, %llu insns in %.1f ms (%.2f MIPS) vk_frames=%llu\n"
                 "    last call: ord %u (%s) @%08X\n",
                 (unsigned long long)calls, (unsigned long long)insns, ms, mips,
                 (unsigned long long)(vk_frames_after - vk_frames_before),
                 tr.last_ord, tr.last_name ? tr.last_name : "?", (unsigned)tr.last_ret);
    }
    /* Log the first 12 ordinals + GPU stats so we can verify exact parity with PC. */
    {
        XkGpuStats gs;
        char seq[256];
        size_t pos = 0;
        xk_gpu_stats(k, &gs);
        uint32_t mlen = (uint32_t)strlen(s_report);
        snprintf(s_report + mlen, sizeof s_report - mlen,
                 "    gpu: mmio=%llu/%llu kicks=%llu methods=%llu draws=%llu clears=%llu "
                 "flips=%llu sem=%llu traps=%llu fb=%08X\n",
                 (unsigned long long)gs.mmio_reads, (unsigned long long)gs.mmio_writes,
                 (unsigned long long)gs.kicks, (unsigned long long)gs.methods,
                 (unsigned long long)gs.draws, (unsigned long long)gs.clears,
                 (unsigned long long)gs.flips, (unsigned long long)gs.semaphores,
                 (unsigned long long)gs.traps, (unsigned)gs.pcrtc_start);
        for (unsigned i = 0; i < tr.first_n && i < 12; i++)
            pos += (size_t)snprintf(seq + pos, sizeof seq - pos, "%s%u", i ? " " : "", tr.first_ord[i]);
        xsdk_log_write("xbox360: xk first12=[%s]", seq);
    }
    xk_destroy(k);
}

static void draw_list(unsigned pick)
{
    xsdk_text_draw(64, 40, 2, TEXT_ARGB, "OG Xbox loader - kernel");
    char line[128];
    snprintf(line, sizeof line, "%u game(s) in game:\\games, hdd:\\XboxGames, usb:\\XboxGames", s_num_games);
    xsdk_text_draw(64, 90, 1, DIM_ARGB, line);
    if (s_num_games == 0)
        xsdk_text_draw(64, 140, 1, TEXT_ARGB, "No games: put folders with default.xbe in one of those.");
    unsigned first = pick >= LIST_ROWS ? pick - LIST_ROWS + 1 : 0;
    for (unsigned i = first; i < s_num_games && i < first + LIST_ROWS; i++) {
        snprintf(line, sizeof line, "%s %s", i == pick ? ">" : " ", s_games[i].label);
        xsdk_text_draw(64, 130 + (int32_t)(i - first) * 22, 1, i == pick ? PICK_ARGB : TEXT_ARGB, line);
    }
    xsdk_text_draw(64, 680, 1, DIM_ARGB, "A load   Back quit");
}

static void draw_report(void)
{
    xsdk_text_draw(64, 40, 1, s_status_err ? ERR_ARGB : DIM_ARGB, s_status);
    if (s_report[0])
        xsdk_text_draw(64, 80, 1, TEXT_ARGB, s_report);
    xsdk_text_draw(64, 680, 1, DIM_ARGB, "B back   Back quit");
}

static bool open_menu_gfx(uint32_t *width, uint32_t *height)
{
    NTSTATUS status = xsdk_gpu_open();
    if (!NT_SUCCESS(status)) {
        xsdk_log_write("xbox360: xsdk_gpu_open failed: 0x%08X", (unsigned)status);
        return false;
    }
    status = xsdk_present_open(XSDK_DISPLAY_720P, BUFFERS, SWAP_INTERVAL, width, height);
    if (!NT_SUCCESS(status)) {
        xsdk_log_write("xbox360: xsdk_present_open failed: 0x%08X", (unsigned)status);
        xsdk_gpu_close();
        return false;
    }
    status = xsdk_text_open();
    if (!NT_SUCCESS(status)) {
        xsdk_log_write("xbox360: xsdk_text_open failed: 0x%08X", (unsigned)status);
        xsdk_present_close();
        xsdk_gpu_close();
        return false;
    }
    return true;
}

static void close_menu_gfx(void)
{
    xsdk_text_close();
    xsdk_present_close();
    xsdk_gpu_close();
}

static void run(uint32_t width, uint32_t height)
{
    unsigned pick = 0;
    bool in_report = false;
    uint16_t last = 0;
    for (;;) {
        INPUT_STATE input = { 0 };
        if (XamInputGetState(0, 0, &input) != ERROR_SUCCESS)
            input = (INPUT_STATE){ 0 };
        const uint16_t buttons = input.gamepad.buttons;
        const uint16_t pressed = buttons & ~last;
        last = buttons;
        if (pressed & INPUT_GAMEPAD_BACK)
            return;
        if (in_report) {
            if (pressed & INPUT_GAMEPAD_B)
                in_report = false;
        } else {
            if (pressed & INPUT_GAMEPAD_DPAD_DOWN && pick + 1 < s_num_games)
                pick++;
            if (pressed & INPUT_GAMEPAD_DPAD_UP && pick > 0)
                pick--;
            if (pressed & INPUT_GAMEPAD_A && pick < s_num_games) {
#ifdef XB360_V4X
                close_menu_gfx();
                s_vk = open_vk_nv2a();
                load_game(&s_games[pick], false);
                vk_nv2a_destroy(s_vk);
                s_vk = NULL;
                if (!open_menu_gfx(&width, &height))
                    return;
                last = INPUT_GAMEPAD_BACK; /* debounce Back that exited game */
#else
                load_game(&s_games[pick], true);
#endif
                in_report = true;
            }
        }

        uint32_t address;
        const NTSTATUS status = xsdk_present_begin(&address, BEGIN_TIMEOUT_MS);
        if (!NT_SUCCESS(status)) {
            xsdk_log_write("xbox360: xsdk_present_begin failed: 0x%08X", (unsigned)status);
            return;
        }
        xsdk_gpu_set_target(width, height);
        if (in_report)
            draw_report();
        else
            draw_list(pick);
        xsdk_gpu_resolve(address, width, height, CLEAR_ARGB);
        xsdk_present_end();
    }
}

int main(void)
{
    if (guest_open(&s_guest)) {
        xsdk_log_write("xbox360: cannot allocate 64 MB of guest RAM");
        return 1;
    }
    xsdk_log_write("xbox360: guest RAM at %p", (void *)s_guest.ram);
    scan_games();

    /* Unattended (autorun.txt beside the .xex): load every game (or the single
     * game name written in autorun.txt), render live frames through vulkan4xenon,
     * log each report, and return to Aurora. */
    {
        FILE *f = fopen("game:/autorun.txt", "rb");
        if (f) {
            char filter[256] = {0};
            size_t flen = fread(filter, 1, sizeof filter - 1, f);
            fclose(f);
            while (flen > 0 && (filter[flen - 1] == '\n' || filter[flen - 1] == '\r' || filter[flen - 1] == ' '))
                filter[--flen] = '\0';
            /* Optional "path|seconds" syntax for longer timed runs. */
            char *bar = strchr(filter, '|');
            if (bar) {
                *bar++ = '\0';
                unsigned secs = (unsigned)atoi(bar);
                if (secs > 0 && secs <= 60)
                    s_timed_ns = (uint64_t)secs * 1000000000ull;
            }
            if (!filter[0])
                replay_vectors();
            xsdk_log_write("xbox360: autorun: %u game(s) filter='%s' secs=%u",
                           s_num_games, filter, (unsigned)(s_timed_ns / 1000000000ull));
#ifdef XB360_V4X
            s_vk = open_vk_nv2a();
            xsdk_log_write("xbox360: vulkan4xenon %s", s_vk ? "ready" : "FAILED");
#endif
            if (strncmp(filter, "hdd:/", 5) == 0 || strncmp(filter, "game:/", 6) == 0) {
                Game direct;
                memset(&direct, 0, sizeof direct);
                snprintf(direct.path, sizeof direct.path, "%s", filter);
                snprintf(direct.label, sizeof direct.label, "%s", filter);
                load_game(&direct, true);
            } else {
                for (unsigned i = 0; i < s_num_games; i++) {
                    if (filter[0] && !strstr(s_games[i].path, filter))
                        continue;
                    load_game(&s_games[i], true);
                }
            }
#ifdef XB360_V4X
            if (s_vk) {
                V4xShaderCounts sc = v4x_shader_counts();
                xsdk_log_write("xbox360: v4x shaders compiled=%u cached=%u total_frames=%llu",
                               (unsigned)sc.compiled, (unsigned)sc.read,
                               (unsigned long long)vk_nv2a_frames_presented(s_vk));
                vk_nv2a_destroy(s_vk);
                s_vk = NULL;
            }
#endif
            xsdk_log_write("xbox360: autorun done");
            guest_close(&s_guest);
            return 0;
        }
    }

    uint32_t width = 0, height = 0;
    if (!open_menu_gfx(&width, &height))
        return 1;
    run(width, height);
    close_menu_gfx();
    guest_close(&s_guest);
    xsdk_log_write("xbox360: done");
    return 0;
}
