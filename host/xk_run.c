/* Runs an XBE under the portable Xbox kernel (core/xk*.c) on the PC host,
 * printing a kernel-call trace comparable to xbeloader's [KERNEL] log.
 *
 *   xk_run <default.xbe> [--root <dir>] [--max-calls N] [--max-insns N]
 *          [--max-ms N] [--quiet] */
#define _DEFAULT_SOURCE
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "guest.h"
#include "xbe.h"
#include "xk.h"

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    long n;
    uint8_t *p;
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    p = n > 0 ? malloc((size_t)n) : NULL;
    if (p && fread(p, 1, (size_t)n, f) != (size_t)n) {
        free(p);
        p = NULL;
    }
    fclose(f);
    *size = p ? (size_t)n : 0;
    return p;
}

static uint64_t host_now_ns(void *user)
{
    struct timespec ts;
    (void)user;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void host_idle_ns(void *user, uint64_t ns)
{
    struct timespec req;
    (void)user;
    req.tv_sec = (time_t)(ns / 1000000000ull);
    req.tv_nsec = (long)(ns % 1000000000ull);
    nanosleep(&req, NULL);
}

static void host_log(void *user, const char *line)
{
    (void)user;
    printf("  [XK] %s\n", line);
    fflush(stdout);
}

typedef struct TraceState {
    uint64_t max_calls;
    int quiet;
    int limit_hit;
} TraceState;

static int s_gpu_log_draws;
static void log_draw_cb(void *user, const Nv2aDrawBatch *b)
{
    const Guest *g = user;
    if (s_gpu_log_draws < 20) {
        printf("  [DRAW #%d] verts=%u surf=%ux%u blend=%d(%X,%X) depth=%d atest=%d(%X,%u) "
               "tex=%d(fmt=0x%02X %ux%u swiz=%d off=0x%08X) v0=(%.2f,%.2f,%.2f) uv0=(%.3f,%.3f) col=(%.2f,%.2f,%.2f,%.2f)\n",
               s_gpu_log_draws, b->count, b->surface_w, b->surface_h,
               b->blend_enable, b->blend_src, b->blend_dst, b->depth_test,
               b->alpha_test, b->alpha_func, b->alpha_ref,
               b->tex0.enabled, b->tex0.fmt, b->tex0.width, b->tex0.height,
               b->tex0.swizzled, b->tex0.offset,
               b->verts[0].x, b->verts[0].y, b->verts[0].z,
               b->verts[0].u, b->verts[0].v,
               b->verts[0].r, b->verts[0].g, b->verts[0].b, b->verts[0].a);
    }
    if (s_gpu_log_draws == 0 && g && b->tex0.enabled && getenv("XB360_DBG_DRAW")) {
        uint8_t *rgba = malloc((size_t)b->tex0.width * b->tex0.height * 4);
        if (rgba && nv2a_decode_texture_rgba8(g, &b->tex0, rgba)) {
            uint32_t x0 = (uint32_t)(b->verts[0].u * b->tex0.width);
            uint32_t y0 = (uint32_t)(b->verts[0].v * b->tex0.height);
            uint32_t x1 = (uint32_t)(b->verts[2].u * b->tex0.width);
            uint32_t y1 = (uint32_t)(b->verts[2].v * b->tex0.height);
            if (x1 > b->tex0.width) x1 = b->tex0.width;
            if (y1 > b->tex0.height) y1 = b->tex0.height;
            printf("  [TEX0 preview (%u,%u)..(%u,%u) alpha+rgb]:\n", x0, y0, x1, y1);
            for (uint32_t y = y0; y < y1 && y < y0 + 24; y++) {
                printf("    |");
                for (uint32_t x = x0; x < x1 && x < x0 + 32; x++) {
                    const uint8_t *p = rgba + (y * b->tex0.width + x) * 4;
                    int lum = (p[0] + p[1] + p[2]) / 3;
                    int v = (lum * p[3]) / 255;
                    putchar(v > 180 ? '#' : v > 90 ? '+' : v > 20 ? '.' : ' ');
                }
                printf("|\n");
            }
        }
        free(rgba);
    }
    s_gpu_log_draws++;
}

static void log_flip_cb(void *user, uint32_t fb, uint32_t w, uint32_t h, uint32_t pitch)
{
    (void)user; (void)fb; (void)w; (void)h; (void)pitch;
    if (getenv("XB360_VSYNC_SIM"))
        host_idle_ns(NULL, 16666667ull);
}

static void trace_cb(void *user, uint64_t n, unsigned ordinal,
                     const char *name, uint32_t esp, uint32_t ret)
{
    TraceState *ts = user;
    if (!ts->quiet)
        printf("  [KERNEL] #%llu: ordinal %u (%s) esp=0x%08X ret=0x%08X\n",
               (unsigned long long)n, ordinal, name ? name : "?", esp, ret);
    if (ts->max_calls && n >= ts->max_calls)
        ts->limit_hit = 1;
}

static void derive_paths(const char *xbe_path, char *game_dir, size_t game_sz,
                         char *default_root, size_t root_sz,
                         char *image_dev, size_t dev_sz)
{
    char resolved[PATH_MAX];
    const char *src = realpath(xbe_path, resolved) ? resolved : xbe_path;
    const char *slash = strrchr(src, '/');
    const char *base = slash ? slash + 1 : src;

    if (slash && slash > src) {
        size_t len = (size_t)(slash - src);
        if (len >= game_sz)
            len = game_sz - 1;
        memcpy(game_dir, src, len);
        game_dir[len] = '\0';
    } else {
        snprintf(game_dir, game_sz, "%s", slash ? "/" : ".");
    }

    snprintf(image_dev, dev_sz, "\\Device\\CdRom0\\%.200s", base);

    /* If game_dir sits under <root>/Games/..., infer <root>. */
    default_root[0] = '\0';
    const char *games = strstr(game_dir, "/Games/");
    if (games && games > game_dir) {
        size_t rlen = (size_t)(games - game_dir);
        if (rlen >= root_sz)
            rlen = root_sz - 1;
        memcpy(default_root, game_dir, rlen);
        default_root[rlen] = '\0';
    }
    if (!default_root[0])
        snprintf(default_root, root_sz, "%s", game_dir);
}

int main(int argc, char **argv)
{
    static Xbe x;
    Guest g;
    XkHost host;
    Xk *k;
    TraceState ts = {0};
    const char *xbe_path = NULL;
    const char *root_opt = NULL;
    int gpu_trace = 0;
    uint64_t max_insns = 500000000ull;
    uint64_t max_ms = 5000ull;
    char game_dir[PATH_MAX];
    char default_root[PATH_MAX];
    char image_dev[256];
    char err[160];
    size_t size;
    uint8_t *file;
    uint64_t start_ns, ran_insns = 0;
    XkResult res = XK_RUNNING;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--root") && i + 1 < argc) {
            root_opt = argv[++i];
        } else if (!strcmp(argv[i], "--max-calls") && i + 1 < argc) {
            ts.max_calls = strtoull(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--max-insns") && i + 1 < argc) {
            max_insns = strtoull(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--max-ms") && i + 1 < argc) {
            max_ms = strtoull(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--quiet") || !strcmp(argv[i], "-q")) {
            ts.quiet = 1;
        } else if (!strcmp(argv[i], "--gpu-trace")) {
            gpu_trace = 1;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 2;
        } else if (!xbe_path) {
            xbe_path = argv[i];
        } else {
            fprintf(stderr, "unexpected argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (!xbe_path) {
        fprintf(stderr,
                "usage: xk_run <default.xbe> [--root <dir>] [--max-calls N] "
                "[--max-insns N] [--max-ms N] [--quiet]\n");
        return 2;
    }

    file = read_file(xbe_path, &size);
    if (!file || xbe_parse(file, size, &x, err, sizeof err) || guest_open(&g)
            || xbe_load(&x, file, size, &g, err, sizeof err)) {
        fprintf(stderr, "%s: %s\n", xbe_path, file ? err : "cannot read");
        free(file);
        return 1;
    }
    free(file);

    derive_paths(xbe_path, game_dir, sizeof game_dir,
                 default_root, sizeof default_root,
                 image_dev, sizeof image_dev);
    if (!root_opt)
        root_opt = getenv("RECOMP_XBOX_ROOT");
    if (!root_opt || !root_opt[0])
        root_opt = default_root;

    memset(&host, 0, sizeof host);
    host.now_ns = host_now_ns;
    host.idle_ns = host_idle_ns;
    host.log = host_log;
    host.game_dir = game_dir;
    host.root = root_opt;
    host.image_device_path = image_dev;

    printf("%s: entry 0x%08X, %u imports\n", x.title, x.entry, x.num_imports);
    printf("  game_dir=%s\n  root=%s\n  image=%s\n", game_dir, root_opt, image_dev);
    fflush(stdout);

    k = xk_create(&g, &x, &host);
    if (!k) {
        fprintf(stderr, "xk_create failed\n");
        guest_close(&g);
        return 1;
    }
    xk_set_trace(k, trace_cb, &ts);
    if (gpu_trace) {
        Nv2aCallbacks gcb = {0};
        gcb.on_draw = log_draw_cb;
        gcb.on_flip = log_flip_cb;
        xk_set_gpu(k, &gcb, &g);
    }

    start_ns = host_now_ns(NULL);
    while (ran_insns < max_insns && !ts.limit_hit) {
        uint64_t chunk = ts.max_calls ? 20000ull : 200000ull;
        if (chunk > max_insns - ran_insns)
            chunk = max_insns - ran_insns;
        res = xk_run(k, chunk);
        ran_insns += chunk;
        if (res != XK_RUNNING)
            break;
        if (max_ms && (host_now_ns(NULL) - start_ns) / 1000000ull >= max_ms) {
            printf("stopped: wall-clock limit (%llu ms) after %llu calls\n",
                   (unsigned long long)max_ms, (unsigned long long)xk_call_count(k));
            break;
        }
    }

    if (ts.limit_hit) {
        printf("stopped: reached %llu kernel calls\n",
               (unsigned long long)xk_call_count(k));
    } else if (res == XK_EXITED) {
        printf("stopped: EXITED after %llu kernel calls\n",
               (unsigned long long)xk_call_count(k));
    } else if (res == XK_FAILED) {
        printf("stopped: FAILED after %llu kernel calls: %s\n",
               (unsigned long long)xk_call_count(k), xk_failure(k));
    } else if (ran_insns >= max_insns) {
        printf("stopped: instruction budget (%llu) after %llu kernel calls\n",
               (unsigned long long)max_insns, (unsigned long long)xk_call_count(k));
    }
    {
        XkGpuStats gs;
        xk_gpu_stats(k, &gs);
        printf("  gpu: mmio=%llu/%llu kicks=%llu methods=%llu draws=%llu clears=%llu "
               "flips=%llu sem=%llu traps=%llu vbl=%llu fb=0x%08X\n",
               (unsigned long long)gs.mmio_reads, (unsigned long long)gs.mmio_writes,
               (unsigned long long)gs.kicks, (unsigned long long)gs.methods,
               (unsigned long long)gs.draws, (unsigned long long)gs.clears,
               (unsigned long long)gs.flips, (unsigned long long)gs.semaphores,
               (unsigned long long)gs.traps, (unsigned long long)gs.vblanks,
               gs.pcrtc_start);
    }

    xk_destroy(k);
    guest_close(&g);
    return res == XK_FAILED ? 1 : 0;
}
