/* Files and symbolic links: Xbox object paths onto host folders.
 *
 *   \Device\CdRom0                     game_dir (D: by default)
 *   \Device\Harddisk0\Partition1..7    root/E, C, System/Cache x3, F, G
 *   \??\X:                             symbolic links (IoCreateSymbolicLink)
 *
 * Xbox paths are case-insensitive; each component is matched against the
 * host folder ignoring case. A partition named without a trailing separator
 * is the raw volume (reads give zeros), with one it is the root folder.
 * I/O is synchronous: an event passed in is signaled before the call returns. */
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "xk_int.h"

enum {
    FILE_SUPERSEDE, FILE_OPEN, FILE_CREATE, FILE_OPEN_IF, FILE_OVERWRITE, FILE_OVERWRITE_IF,
};
enum { FILE_DIRECTORY_FILE = 0x1, FILE_NON_DIRECTORY_FILE = 0x40 };
enum { ATTR_READONLY = 0x1, ATTR_DIRECTORY = 0x10, ATTR_NORMAL = 0x80 };
enum { INFO_OPENED = 1, INFO_CREATED = 2, INFO_OVERWRITTEN = 3, INFO_EXISTS = 4, INFO_NOT_EXIST = 5 };

/* ── paths ────────────────────────────────────────────────── */

static void lower(char *s) { for (; *s; s++) *s = (char)tolower((unsigned char)*s); }

/* The guest ANSI string at str (Length, MaximumLength, Buffer). */
static void read_ansi(Xk *k, uint32_t str, char *out, size_t n)
{
    uint32_t len = str ? xk_rd16(k, str) : 0, buf = str ? xk_rd32(k, str + 4) : 0, i;
    if (len >= n) len = (uint32_t)n - 1;
    for (i = 0; i < len; i++) out[i] = (char)xk_rd8(k, buf + i);
    out[i] = 0;
}

static XkLink *link_find(Xk *k, const char *name)
{
    char l[64];
    snprintf(l, sizeof l, "%s", name);
    lower(l);
    for (int i = 0; i < XK_MAX_LINKS; i++)
        if (k->links[i].name[0] && !strcmp(k->links[i].name, l))
            return &k->links[i];
    return NULL;
}

static XkLink *link_set(Xk *k, const char *name, const char *target)
{
    XkLink *l = link_find(k, name);
    for (int i = 0; !l && i < XK_MAX_LINKS; i++)
        if (!k->links[i].name[0]) l = &k->links[i];
    if (!l) return NULL;
    snprintf(l->name, sizeof l->name, "%s", name);
    lower(l->name);
    snprintf(l->target, sizeof l->target, "%s", target);
    return l;
}

/* Expands a leading "\??\X:" or "X:" through the link table. */
static void expand_links(Xk *k, const char *in, char *out, size_t n)
{
    char drive[8];
    const char *rest = NULL;
    if (!strncmp(in, "\\??\\", 4) && in[4] && in[5] == ':') {
        snprintf(drive, sizeof drive, "\\??\\%c:", in[4]);
        rest = in + 6;
    } else if (isalpha((unsigned char)in[0]) && in[1] == ':') {
        snprintf(drive, sizeof drive, "\\??\\%c:", in[0]);
        rest = in + 2;
    }
    if (rest) {
        XkLink *l = link_find(k, drive);
        if (l) { snprintf(out, n, "%s%s", l->target, rest); return; }
    }
    snprintf(out, n, "%s", in);
}

/* Finds name in folder dir ignoring case; writes the host spelling (or name
 * itself when nothing matches) to out. 1 if it exists. */
static int match_ci(const char *dir, const char *name, char *out, size_t n)
{
    char p[1024];
    struct stat st;
    DIR *d;
    struct dirent *e;
    snprintf(p, sizeof p, "%s/%s", dir, name);
    if (stat(p, &st) == 0) { snprintf(out, n, "%s", name); return 1; }
    d = opendir(dir);
    while (d && (e = readdir(d)) != NULL)
        if (!strcasecmp(e->d_name, name)) {
            snprintf(out, n, "%s", e->d_name);
            closedir(d);
            return 1;
        }
    if (d) closedir(d);
    snprintf(out, n, "%s", name);
    return 0;
}

typedef struct Resolved {
    char host[512];
    int volume;        /* a raw partition, no folder */
    int is_cache;      /* Partition3..5 (X/Y/Z cache) */
    int is_dvd;        /* \Device\CdRom0 */
} Resolved;

/* Xbox object path -> host path. 0 on success, else an NTSTATUS. */
static uint32_t resolve(Xk *k, const char *xpath, Resolved *r)
{
    static const struct { const char *dev; const char *sub; int cache; } devs[] = {
        { "\\device\\cdrom0", NULL, 0 },
        { "\\device\\harddisk0\\partition1", "E", 0 },
        { "\\device\\harddisk0\\partition2", "C", 0 },
        { "\\device\\harddisk0\\partition3", "System/Cache", 1 },
        { "\\device\\harddisk0\\partition4", "System/Cache", 1 },
        { "\\device\\harddisk0\\partition5", "System/Cache", 1 },
        { "\\device\\harddisk0\\partition6", "F", 0 },
        { "\\device\\harddisk0\\partition7", "G", 0 },
        { "\\device\\harddisk0\\partition0", "", 0 },
    };
    char path[512], low[512], base[512], comp[256], found[256];
    const char *rest = NULL;
    size_t i;

    expand_links(k, xpath, path, sizeof path);
    snprintf(low, sizeof low, "%s", path);
    lower(low);
    memset(r, 0, sizeof *r);
    for (i = 0; i < sizeof devs / sizeof devs[0]; i++) {
        size_t n = strlen(devs[i].dev);
        if (!strncmp(low, devs[i].dev, n) && (low[n] == 0 || low[n] == '\\')) {
            r->is_cache = devs[i].cache;
            r->is_dvd = (devs[i].sub == NULL);
            if (devs[i].sub && !devs[i].sub[0]) { r->volume = 1; return 0; }
            if (devs[i].sub)
                snprintf(base, sizeof base, "%s/%s", k->host.root, devs[i].sub);
            else
                snprintf(base, sizeof base, "%s", k->host.game_dir);
            if (low[n] == 0 && devs[i].sub) { r->volume = 1; snprintf(r->host, sizeof r->host, "%s", base); return 0; }
            rest = path + n;
            break;
        }
    }
    if (!rest)
        return ST_OBJECT_PATH_NOT_FOUND;
    /* walk the components, matching case as the host has it */
    while (*rest) {
        size_t c = 0;
        while (*rest == '\\') rest++;
        while (*rest && *rest != '\\' && c + 1 < sizeof comp) comp[c++] = *rest++;
        comp[c] = 0;
        if (!c) break;
        if (!strcmp(comp, ".")) continue;
        if (!strcmp(comp, "..")) {
            char *s = strrchr(base, '/');
            if (s) *s = 0;
            continue;
        }
        match_ci(base, comp, found, sizeof found);
        if (strlen(base) + strlen(found) + 2 >= sizeof base)
            return ST_OBJECT_NAME_INVALID;
        strcat(base, "/");
        strcat(base, found);
    }
    snprintf(r->host, sizeof r->host, "%s", base);
    return 0;
}

static void mkdirs(const char *path)
{
    char p[512];
    snprintf(p, sizeof p, "%s", path);
    for (char *s = p + 1; *s; s++)
        if (*s == '/') { *s = 0; mkdir(p, 0755); *s = '/'; }
    mkdir(p, 0755);
}

/* The object path an OBJECT_ATTRIBUTES names (RootDirectory 0, ObjectName 4). */
static uint32_t attr_path(Xk *k, uint32_t oa, char *out, size_t n, char *root_host, size_t rn)
{
    uint32_t root = xk_rd32(k, oa), name = xk_rd32(k, oa + 4);
    root_host[0] = 0;
    read_ansi(k, name, out, n);
    if (root) {
        XkHandle *h = xk_handle(k, root);
        if (!h || h->kind != HK_FILE) return ST_INVALID_HANDLE;
        snprintf(root_host, rn, "%s", h->file->host);
    }
    return 0;
}

static uint32_t resolve_attr(Xk *k, uint32_t oa, Resolved *r)
{
    char name[512], root[512];
    uint32_t st = attr_path(k, oa, name, sizeof name, root, sizeof root);
    if (st) return st;
    if (root[0]) {
        /* relative to an open folder */
        char found[256], comp[256];
        const char *rest = name;
        memset(r, 0, sizeof *r);
        snprintf(r->host, sizeof r->host, "%s", root);
        while (*rest) {
            size_t c = 0;
            while (*rest == '\\') rest++;
            while (*rest && *rest != '\\' && c + 1 < sizeof comp) comp[c++] = *rest++;
            comp[c] = 0;
            if (!c) break;
            match_ci(r->host, comp, found, sizeof found);
            if (strlen(r->host) + strlen(found) + 2 >= sizeof r->host) return ST_OBJECT_NAME_INVALID;
            strcat(r->host, "/");
            strcat(r->host, found);
        }
        return 0;
    }
    return resolve(k, name, r);
}

/* ── open / create ────────────────────────────────────────── */

static void io_status(Xk *k, uint32_t iosb, uint32_t status, uint32_t info)
{
    if (!iosb) return;
    xk_wr32(k, iosb, status);
    xk_wr32(k, iosb + 4, info);
}

void xk_files_close(Xk *k, XkHandle *h)
{
    (void)k;
    if (!h->file) return;
    if (h->file->fp) fclose(h->file->fp);
    if (h->file->dir) closedir((DIR *)h->file->dir);
    free(h->file);
    h->file = NULL;
}

static uint32_t open_common(Xk *k, uint32_t phandle, uint32_t oa, uint32_t iosb,
                            uint32_t disposition, uint32_t options, uint32_t *info_out)
{
    Resolved r;
    struct stat st;
    int exists, is_dir, idx;
    uint32_t status = resolve_attr(k, oa, &r), info = INFO_OPENED;
    XkFile *f;

    if (status) return status;
    if (r.volume) {
        idx = xk_handle_new(k, HK_FILE);
        f = calloc(1, sizeof *f);
        if (!idx || !f) { free(f); return ST_NO_MEMORY; }
        f->is_volume = 1;
        f->is_cache = r.is_cache;
        f->is_dvd = r.is_dvd;
        f->is_dir = r.host[0] != 0;
        snprintf(f->host, sizeof f->host, "%s", r.host);
        if (r.host[0]) mkdirs(r.host);
        k->handles[idx].file = f;
        xk_wr32(k, phandle, xk_handle_value(idx));
        *info_out = INFO_OPENED;
        return ST_SUCCESS;
    }
    exists = stat(r.host, &st) == 0;
    is_dir = exists && S_ISDIR(st.st_mode);
    if (!exists) {
        char parent[512], *s;
        snprintf(parent, sizeof parent, "%s", r.host);
        s = strrchr(parent, '/');
        if (s) *s = 0;
        if (stat(parent, &st) != 0 || !S_ISDIR(st.st_mode))
            return ST_OBJECT_PATH_NOT_FOUND;
        if (disposition == FILE_OPEN || disposition == FILE_OVERWRITE)
            return ST_OBJECT_NAME_NOT_FOUND;
        if (r.is_dvd)
            return ST_ACCESS_DENIED;
        if (options & FILE_DIRECTORY_FILE) {
            if (mkdir(r.host, 0755) != 0) return ST_ACCESS_DENIED;
            is_dir = 1;
        } else {
            FILE *c = fopen(r.host, "wb");
            if (!c) return ST_ACCESS_DENIED;
            fclose(c);
        }
        info = INFO_CREATED;
    } else {
        if (disposition == FILE_CREATE) return ST_OBJECT_NAME_COLLISION;
        if ((options & FILE_DIRECTORY_FILE) && !is_dir) return ST_NOT_A_DIRECTORY;
        if ((options & FILE_NON_DIRECTORY_FILE) && is_dir) return ST_FILE_IS_A_DIRECTORY;
        if (!is_dir && (disposition == FILE_OVERWRITE || disposition == FILE_OVERWRITE_IF
                        || disposition == FILE_SUPERSEDE)) {
            if (r.is_dvd) return ST_ACCESS_DENIED;
            FILE *c = fopen(r.host, "wb");
            if (c) fclose(c);
            info = INFO_OVERWRITTEN;
        }
    }
    idx = xk_handle_new(k, HK_FILE);
    f = calloc(1, sizeof *f);
    if (!idx || !f) { free(f); if (idx) k->handles[idx].kind = HK_FREE; return ST_NO_MEMORY; }
    snprintf(f->host, sizeof f->host, "%s", r.host);
    f->is_dir = is_dir;
    f->is_cache = r.is_cache;
    f->is_dvd = r.is_dvd;
    if (!is_dir) {
        f->fp = r.is_dvd ? fopen(r.host, "rb") : fopen(r.host, "r+b");
        if (!f->fp) f->fp = fopen(r.host, "rb");
        if (!f->fp) { free(f); k->handles[idx].kind = HK_FREE; return ST_ACCESS_DENIED; }
    }
    k->handles[idx].file = f;
    xk_wr32(k, phandle, xk_handle_value(idx));
    (void)iosb;
    *info_out = info;
    return ST_SUCCESS;
}

/* NtCreateFile(PHANDLE, ACCESS_MASK, POBJECT_ATTRIBUTES, PIO_STATUS_BLOCK,
 *   PLARGE_INTEGER AllocationSize, FileAttributes, ShareAccess,
 *   CreateDisposition, CreateOptions) */
static void NtCreateFile(Xk *k, XkThread *t)
{
    uint32_t info = 0, st = open_common(k, xk_arg(t, 0), xk_arg(t, 2), xk_arg(t, 3),
                                        xk_arg(t, 7), xk_arg(t, 8), &info);
    io_status(k, xk_arg(t, 3), st, st ? INFO_NOT_EXIST : info);
    xk_ret(t, st);
}

/* NtOpenFile(PHANDLE, ACCESS_MASK, POBJECT_ATTRIBUTES, PIO_STATUS_BLOCK, ShareAccess, OpenOptions) */
static void NtOpenFile(Xk *k, XkThread *t)
{
    uint32_t info = 0, st = open_common(k, xk_arg(t, 0), xk_arg(t, 2), xk_arg(t, 3),
                                        FILE_OPEN, xk_arg(t, 5), &info);
    io_status(k, xk_arg(t, 3), st, st ? 0 : info);
    xk_ret(t, st);
}

static XkFile *file_of(Xk *k, uint32_t h)
{
    XkHandle *hd = xk_handle(k, h);
    return hd && hd->kind == HK_FILE ? hd->file : NULL;
}

static void signal_event(Xk *k, uint32_t event_handle)
{
    XkHandle *h = xk_handle(k, event_handle);
    if (h && h->kind == HK_OBJECT)
        xk_wr32(k, h->object + 4, 1);
}

/* NtReadFile(HANDLE, HANDLE Event, ApcRoutine, ApcContext, PIO_STATUS_BLOCK,
 *            PVOID Buffer, ULONG Length, PLARGE_INTEGER ByteOffset) */
static void NtReadFile(Xk *k, XkThread *t)
{
    XkFile *f = file_of(k, xk_arg(t, 0));
    uint32_t buf = xk_arg(t, 5), len = xk_arg(t, 6), off = xk_arg(t, 7), got = 0, st;
    uint8_t *p = guest_ptr(k->g, buf, len);
    if (!f) { xk_ret(t, ST_INVALID_HANDLE); return; }
    if (off && !(xk_rd32(k, off) == 0xFFFFFFFEu && xk_rd32(k, off + 4) == 0xFFFFFFFFu))
        f->pos = (uint64_t)xk_rd32(k, off) | (uint64_t)xk_rd32(k, off + 4) << 32;
    if (f->is_volume) {
        if (p) memset(p, 0, len);
        got = len;
    } else if (f->fp && p) {
        fseeko(f->fp, (off_t)f->pos, SEEK_SET);
        got = (uint32_t)fread(p, 1, len, f->fp);
    }
    f->pos += got;
    st = (got == 0 && len) ? ST_END_OF_FILE : ST_SUCCESS;
    io_status(k, xk_arg(t, 4), st, got);
    signal_event(k, xk_arg(t, 1));
    xk_ret(t, st);
}

static void NtWriteFile(Xk *k, XkThread *t)
{
    XkFile *f = file_of(k, xk_arg(t, 0));
    uint32_t buf = xk_arg(t, 5), len = xk_arg(t, 6), off = xk_arg(t, 7), put = 0;
    uint8_t *p = guest_ptr(k->g, buf, len);
    if (!f) { xk_ret(t, ST_INVALID_HANDLE); return; }
    if (f->is_dvd) { xk_ret(t, ST_ACCESS_DENIED); return; }
    if (off && !(xk_rd32(k, off) == 0xFFFFFFFEu && xk_rd32(k, off + 4) == 0xFFFFFFFFu)) {
        if (xk_rd32(k, off) == 0xFFFFFFFFu && xk_rd32(k, off + 4) == 0xFFFFFFFFu) {
            if (f->fp) { fseeko(f->fp, 0, SEEK_END); f->pos = (uint64_t)ftello(f->fp); }
        } else {
            f->pos = (uint64_t)xk_rd32(k, off) | (uint64_t)xk_rd32(k, off + 4) << 32;
        }
    }
    if (f->is_volume) {
        put = len;
    } else if (f->fp && p) {
        fseeko(f->fp, (off_t)f->pos, SEEK_SET);
        put = (uint32_t)fwrite(p, 1, len, f->fp);
        fflush(f->fp);
    }
    f->pos += put;
    io_status(k, xk_arg(t, 4), put == len ? ST_SUCCESS : ST_DISK_FULL, put);
    signal_event(k, xk_arg(t, 1));
    xk_ret(t, put == len ? ST_SUCCESS : ST_DISK_FULL);
}

/* ── information ──────────────────────────────────────────── */

static uint64_t to_filetime(time_t s) { return ((uint64_t)s + 11644473600ull) * 10000000ull; }

static void put_times(Xk *k, uint32_t at, const struct stat *st)
{
    uint64_t mt = to_filetime(st->st_mtime);
    for (int i = 0; i < 4; i++) {
        xk_wr32(k, at + 8 * (uint32_t)i, (uint32_t)mt);
        xk_wr32(k, at + 8 * (uint32_t)i + 4, (uint32_t)(mt >> 32));
    }
}

static void put64(Xk *k, uint32_t at, uint64_t v)
{
    xk_wr32(k, at, (uint32_t)v);
    xk_wr32(k, at + 4, (uint32_t)(v >> 32));
}

static uint32_t attrs_of(const struct stat *st)
{
    return S_ISDIR(st->st_mode) ? ATTR_DIRECTORY : ATTR_NORMAL;
}

/* FILE_NETWORK_OPEN_INFORMATION: times, AllocationSize, EndOfFile, Attributes */
static void put_network_open(Xk *k, uint32_t at, const struct stat *st)
{
    uint64_t size = S_ISDIR(st->st_mode) ? 0 : (uint64_t)st->st_size;
    put_times(k, at, st);
    put64(k, at + 32, (size + 0x3FFF) & ~0x3FFFull);
    put64(k, at + 40, size);
    xk_wr32(k, at + 48, attrs_of(st));
    xk_wr32(k, at + 52, 0);
}

/* NtQueryInformationFile(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG Length, Class) */
static void NtQueryInformationFile(Xk *k, XkThread *t)
{
    XkFile *f = file_of(k, xk_arg(t, 0));
    uint32_t out = xk_arg(t, 2), len = xk_arg(t, 3), cls = xk_arg(t, 4), n = 0;
    struct stat st;
    if (!f) { xk_ret(t, ST_INVALID_HANDLE); return; }
    memset(&st, 0, sizeof st);
    if (f->host[0]) stat(f->host, &st);
    if (f->is_volume && !f->is_dir) st.st_mode = 0;
    xk_zero(k, out, len);
    switch (cls) {
    case 4:   /* FileBasicInformation */
        put_times(k, out, &st);
        xk_wr32(k, out + 32, attrs_of(&st));
        n = 40;
        break;
    case 5: { /* FileStandardInformation */
        uint64_t size = S_ISDIR(st.st_mode) ? 0 : (uint64_t)st.st_size;
        put64(k, out, (size + 0x3FFF) & ~0x3FFFull);
        put64(k, out + 8, size);
        xk_wr32(k, out + 16, 1);
        xk_wr8(k, out + 21, S_ISDIR(st.st_mode) ? 1 : 0);
        n = 24;
        break;
    }
    case 6:   /* FileInternalInformation */
        put64(k, out, (uint64_t)st.st_ino);
        n = 8;
        break;
    case 7: case 16: case 17:   /* Ea, Mode, Alignment */
        n = 4;
        break;
    case 14:  /* FilePositionInformation */
        put64(k, out, f->pos);
        n = 8;
        break;
    case 34:  /* FileNetworkOpenInformation */
        put_network_open(k, out, &st);
        n = 56;
        break;
    default:
        xk_log(k, "xk: NtQueryInformationFile class %u not handled", cls);
        xk_ret(t, ST_INVALID_PARAMETER);
        return;
    }
    io_status(k, xk_arg(t, 1), ST_SUCCESS, n);
    xk_ret(t, ST_SUCCESS);
}

static int pending_delete(XkFile *f) { return f->pattern[0] == '\x01'; }

/* NtSetInformationFile(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG Length, Class) */
static void NtSetInformationFile(Xk *k, XkThread *t)
{
    XkFile *f = file_of(k, xk_arg(t, 0));
    uint32_t in = xk_arg(t, 2), cls = xk_arg(t, 4);
    if (!f) { xk_ret(t, ST_INVALID_HANDLE); return; }
    switch (cls) {
    case 14:  /* FilePositionInformation */
        f->pos = (uint64_t)xk_rd32(k, in) | (uint64_t)xk_rd32(k, in + 4) << 32;
        break;
    case 19: case 20: {   /* Allocation / EndOfFile */
        uint64_t size = (uint64_t)xk_rd32(k, in) | (uint64_t)xk_rd32(k, in + 4) << 32;
        if (f->is_dvd) { xk_ret(t, ST_ACCESS_DENIED); return; }
        if (cls == 20 && f->fp) {
            fflush(f->fp);
            if (ftruncate(fileno(f->fp), (off_t)size) != 0) { xk_ret(t, ST_DISK_FULL); return; }
        }
        break;
    }
    case 13:  /* FileDispositionInformation: delete on close */
        if (f->is_dvd) { xk_ret(t, ST_ACCESS_DENIED); return; }
        if (xk_rd8(k, in)) {
            if (f->is_dir) rmdir(f->host);
            else remove(f->host);
            (void)pending_delete;
        }
        break;
    case 10: {  /* FileRenameInformation: ReplaceIfExists, RootDirectory, FileName */
        Resolved r;
        char name[512];
        uint32_t st;
        if (f->is_dvd) { xk_ret(t, ST_ACCESS_DENIED); return; }
        read_ansi(k, in + 8, name, sizeof name);
        st = resolve(k, name, &r);
        if (st) { xk_ret(t, st); return; }
        if (r.is_dvd) { xk_ret(t, ST_ACCESS_DENIED); return; }
        if (!xk_rd8(k, in) && access(r.host, F_OK) == 0) { xk_ret(t, ST_OBJECT_NAME_COLLISION); return; }
        if (rename(f->host, r.host) != 0) { xk_ret(t, ST_ACCESS_DENIED); return; }
        snprintf(f->host, sizeof f->host, "%s", r.host);
        break;
    }
    default:
        break;    /* times and attributes are not kept */
    }
    io_status(k, xk_arg(t, 1), ST_SUCCESS, 0);
    xk_ret(t, ST_SUCCESS);
}

/* NtQueryVolumeInformationFile(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG Length, Class) */
static void NtQueryVolumeInformationFile(Xk *k, XkThread *t)
{
    XkFile *f = file_of(k, xk_arg(t, 0));
    uint32_t out = xk_arg(t, 2), len = xk_arg(t, 3), cls = xk_arg(t, 4), n = 0;
    const uint64_t total = 0x100000ull, avail = 0x80000ull;
    uint32_t spc = 32;  /* 16 KB default */
    if (!f) { xk_ret(t, ST_INVALID_HANDLE); return; }
    if (f->is_cache) {
        /* XBE init_flags bits 31..30 scale the utility drive cluster size: 0/1/2 -> 16/32/64 KB. */
        uint32_t shift = xk_rd32(k, k->x->base + 0x124) >> 30;
        if (shift > 2) shift = 2;
        spc = 32u << shift;
    }
    xk_zero(k, out, len);
    switch (cls) {
    case 1:   /* FileFsVolumeInformation */
        xk_wr32(k, out + 8, 0x58424F58u);
        n = 18;
        break;
    case 3:   /* FileFsSizeInformation */
        put64(k, out, total);
        put64(k, out + 8, avail);
        xk_wr32(k, out + 16, spc);
        xk_wr32(k, out + 20, 512);
        n = 24;
        break;
    case 4:   /* FileFsDeviceInformation */
        xk_wr32(k, out, f->is_dvd ? 2 : 7);    /* FILE_DEVICE_CD_ROM / FILE_DEVICE_DISK */
        n = 8;
        break;
    case 5:   /* FileFsAttributeInformation */
        xk_wr32(k, out + 4, 42);
        xk_wr32(k, out + 8, 4);
        xk_wr8(k, out + 12, 'F'); xk_wr8(k, out + 13, 'A');
        xk_wr8(k, out + 14, 'T'); xk_wr8(k, out + 15, 'X');
        n = 16;
        break;
    case 7:   /* FileFsFullSizeInformation */
        put64(k, out, total);
        put64(k, out + 8, avail);
        put64(k, out + 16, avail);
        xk_wr32(k, out + 24, spc);
        xk_wr32(k, out + 28, 512);
        n = 32;
        break;
    default:
        xk_ret(t, ST_INVALID_PARAMETER);
        return;
    }
    io_status(k, xk_arg(t, 1), ST_SUCCESS, n);
    xk_ret(t, ST_SUCCESS);
}

/* NtQueryFullAttributesFile(POBJECT_ATTRIBUTES, PFILE_NETWORK_OPEN_INFORMATION) */
static void NtQueryFullAttributesFile(Xk *k, XkThread *t)
{
    Resolved r;
    struct stat st;
    uint32_t s = resolve_attr(k, xk_arg(t, 0), &r);
    if (s) { xk_ret(t, s); return; }
    if (r.volume || stat(r.host, &st) != 0) { xk_ret(t, ST_OBJECT_NAME_NOT_FOUND); return; }
    put_network_open(k, xk_arg(t, 1), &st);
    xk_ret(t, ST_SUCCESS);
}

static int wild_match(const char *p, const char *s)
{
    if (!*p) return !*s;
    if (*p == '*') return wild_match(p + 1, s) || (*s && wild_match(p, s + 1));
    if (!*s) return 0;
    if (*p == '?' || tolower((unsigned char)*p) == tolower((unsigned char)*s))
        return wild_match(p + 1, s + 1);
    return 0;
}

/* NtQueryDirectoryFile(HANDLE, Event, ApcRoutine, ApcContext, PIO_STATUS_BLOCK,
 *   PVOID FileInformation, ULONG Length, Class, POBJECT_STRING FileMask,
 *   BOOLEAN RestartScan): one FILE_DIRECTORY_INFORMATION per call, ANSI name. */
static void NtQueryDirectoryFile(Xk *k, XkThread *t)
{
    XkFile *f = file_of(k, xk_arg(t, 0));
    uint32_t out = xk_arg(t, 5), len = xk_arg(t, 6), mask = xk_arg(t, 8);
    struct dirent *e;
    if (!f || !f->is_dir) { xk_ret(t, ST_INVALID_HANDLE); return; }
    if (mask || !f->dir || (xk_arg(t, 9) & 0xFF)) {
        if (mask) read_ansi(k, mask, f->pattern, sizeof f->pattern);
        if (!f->pattern[0]) snprintf(f->pattern, sizeof f->pattern, "*");
        if (f->dir) closedir((DIR *)f->dir);
        f->dir = opendir(f->host);
    }
    while (f->dir && (e = readdir((DIR *)f->dir)) != NULL) {
        char p[1024];
        struct stat st;
        uint32_t n = (uint32_t)strlen(e->d_name);
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        if (!wild_match(f->pattern, e->d_name)) continue;
        snprintf(p, sizeof p, "%s/%s", f->host, e->d_name);
        if (stat(p, &st) != 0) continue;
        if (0x40 + n > len) { xk_ret(t, ST_BUFFER_OVERFLOW); return; }
        xk_zero(k, out, 0x40);
        put_times(k, out + 8, &st);
        put64(k, out + 40, S_ISDIR(st.st_mode) ? 0 : (uint64_t)st.st_size);
        put64(k, out + 48, S_ISDIR(st.st_mode) ? 0 : ((uint64_t)st.st_size + 0x3FFF) & ~0x3FFFull);
        xk_wr32(k, out + 56, attrs_of(&st));
        xk_wr32(k, out + 60, n);
        for (uint32_t i = 0; i < n; i++) xk_wr8(k, out + 0x40 + i, (uint8_t)e->d_name[i]);
        io_status(k, xk_arg(t, 4), ST_SUCCESS, 0x40 + n);
        signal_event(k, xk_arg(t, 1));
        xk_ret(t, ST_SUCCESS);
        return;
    }
    io_status(k, xk_arg(t, 4), ST_NO_MORE_FILES, 0);
    xk_ret(t, ST_NO_MORE_FILES);
}

/* NtDeleteFile(POBJECT_ATTRIBUTES) */
static void NtDeleteFile(Xk *k, XkThread *t)
{
    Resolved r;
    uint32_t s = resolve_attr(k, xk_arg(t, 0), &r);
    if (s) { xk_ret(t, s); return; }
    if (remove(r.host) != 0 && rmdir(r.host) != 0) { xk_ret(t, ST_OBJECT_NAME_NOT_FOUND); return; }
    xk_ret(t, ST_SUCCESS);
}

static void NtFlushBuffersFile(Xk *k, XkThread *t)
{
    XkFile *f = file_of(k, xk_arg(t, 0));
    if (f && f->fp) fflush(f->fp);
    io_status(k, xk_arg(t, 1), ST_SUCCESS, 0);
    xk_ret(t, ST_SUCCESS);
}

/* NtDeviceIoControlFile / NtFsControlFile(HANDLE, Event, ApcRoutine, ApcContext,
 *   PIO_STATUS_BLOCK, IoControlCode, InputBuffer, InputLength, OutputBuffer, OutputLength) */
static void NtDeviceIoControlFile(Xk *k, XkThread *t)
{
    XkFile *f = file_of(k, xk_arg(t, 0));
    uint32_t code = xk_arg(t, 5), in = xk_arg(t, 6), ilen = xk_arg(t, 7);
    uint32_t out = xk_arg(t, 8), olen = xk_arg(t, 9), n = 0;
    if (out && olen) xk_zero(k, out, olen);
    if (f && f->is_dvd && code == 0x0004D014u && in && ilen >= 44) {
        /* IOCTL_SCSI_PASS_THROUGH_DIRECT on the DVD drive. */
        uint32_t data_va = xk_rd32(k, in + 20);
        uint32_t data_len = xk_rd32(k, in + 12);
        uint8_t cdb0 = xk_rd8(k, in + 28);
        if (data_va && data_len) {
            xk_zero(k, data_va, data_len);
            if (cdb0 == 0x5Au) { /* MODE SENSE(10): Xbox DVD authentication page 0x3E */
                if (data_len >= 2) xk_wr8(k, data_va + 1, 26);
                if (data_len >= 10) { xk_wr8(k, data_va + 8, 0x3E); xk_wr8(k, data_va + 9, 18); }
                if (data_len >= 13) {
                    xk_wr8(k, data_va + 10, 1);
                    xk_wr8(k, data_va + 11, 1);
                    xk_wr8(k, data_va + 12, 1);
                }
            }
        }
        xk_wr8(k, in + 2, 0); /* ScsiStatus = GOOD */
        io_status(k, xk_arg(t, 4), ST_SUCCESS, ilen);
        signal_event(k, xk_arg(t, 1));
        xk_ret(t, ST_SUCCESS);
        return;
    }
    switch (code) {
    case 0x00070000u:   /* IOCTL_DISK_GET_DRIVE_GEOMETRY */
        if (olen >= 24) {
            put64(k, out, 1216);
            xk_wr32(k, out + 8, 0x0B);         /* FixedMedia */
            xk_wr32(k, out + 12, 255);
            xk_wr32(k, out + 16, 63);
            xk_wr32(k, out + 20, 512);
            n = 24;
        }
        break;
    case 0x00074004u:   /* IOCTL_DISK_GET_PARTITION_INFO */
        if (olen >= 32) {
            /* Retail Xbox cache partitions (Partition3..5) are 750 MB (0x2EE00000). */
            uint64_t plen = (f && f->is_cache) ? 0x2EE00000ull : 0x131F00000ull;
            put64(k, out + 8, plen);
            xk_wr32(k, out + 20, 1);
            xk_wr32(k, out + 24, 0x00010106u);
            n = 32;
        }
        break;
    default:
        break;
    }
    io_status(k, xk_arg(t, 4), ST_SUCCESS, n);
    signal_event(k, xk_arg(t, 1));
    xk_ret(t, ST_SUCCESS);
}

/* ── symbolic links ───────────────────────────────────────── */

/* IoCreateSymbolicLink(POBJECT_STRING SymbolicLinkName, POBJECT_STRING DeviceName) */
static void IoCreateSymbolicLink(Xk *k, XkThread *t)
{
    char name[64], target[256];
    read_ansi(k, xk_arg(t, 0), name, sizeof name);
    read_ansi(k, xk_arg(t, 1), target, sizeof target);
    if (link_find(k, name)) { xk_ret(t, ST_OBJECT_NAME_COLLISION); return; }
    xk_ret(t, link_set(k, name, target) ? ST_SUCCESS : ST_NO_MEMORY);
}

static void IoDeleteSymbolicLink(Xk *k, XkThread *t)
{
    char name[64];
    XkLink *l;
    read_ansi(k, xk_arg(t, 0), name, sizeof name);
    l = link_find(k, name);
    if (!l) { xk_ret(t, ST_OBJECT_NAME_NOT_FOUND); return; }
    l->name[0] = 0;
    xk_ret(t, ST_SUCCESS);
}

/* NtOpenSymbolicLinkObject(PHANDLE, POBJECT_ATTRIBUTES) */
static void NtOpenSymbolicLinkObject(Xk *k, XkThread *t)
{
    char name[256];
    XkLink *l;
    int idx;
    read_ansi(k, xk_rd32(k, xk_arg(t, 1) + 4), name, sizeof name);
    l = link_find(k, name);
    if (!l) { xk_ret(t, ST_OBJECT_NAME_NOT_FOUND); return; }
    idx = xk_handle_new(k, HK_SYMLINK);
    if (!idx) { xk_ret(t, ST_NO_MEMORY); return; }
    k->handles[idx].link = (int)(l - k->links);
    xk_wr32(k, xk_arg(t, 0), xk_handle_value(idx));
    xk_ret(t, ST_SUCCESS);
}

/* NtQuerySymbolicLinkObject(HANDLE, POBJECT_STRING LinkTarget, PULONG ReturnedLength) */
static void NtQuerySymbolicLinkObject(Xk *k, XkThread *t)
{
    XkHandle *h = xk_handle(k, xk_arg(t, 0));
    uint32_t str = xk_arg(t, 1), n, max, buf;
    const char *target;
    if (!h || h->kind != HK_SYMLINK) { xk_ret(t, ST_INVALID_HANDLE); return; }
    target = k->links[h->link].target;
    n = (uint32_t)strlen(target);
    max = xk_rd16(k, str + 2);
    buf = xk_rd32(k, str + 4);
    if (xk_arg(t, 2)) xk_wr32(k, xk_arg(t, 2), n);
    if (n > max) { xk_ret(t, ST_BUFFER_TOO_SMALL); return; }
    for (uint32_t i = 0; i < n; i++) xk_wr8(k, buf + i, (uint8_t)target[i]);
    xk_wr16(k, str, (uint16_t)n);
    xk_ret(t, ST_SUCCESS);
}

void xk_register_files(Xk *k)
{
    link_set(k, "\\??\\D:", "\\Device\\CdRom0");
    xk_register("NtCreateFile", NtCreateFile);
    xk_register("NtOpenFile", NtOpenFile);
    xk_register("NtReadFile", NtReadFile);
    xk_register("NtWriteFile", NtWriteFile);
    xk_register("NtQueryInformationFile", NtQueryInformationFile);
    xk_register("NtSetInformationFile", NtSetInformationFile);
    xk_register("NtQueryVolumeInformationFile", NtQueryVolumeInformationFile);
    xk_register("NtQueryFullAttributesFile", NtQueryFullAttributesFile);
    xk_register("NtQueryDirectoryFile", NtQueryDirectoryFile);
    xk_register("NtDeleteFile", NtDeleteFile);
    xk_register("NtFlushBuffersFile", NtFlushBuffersFile);
    xk_register("NtDeviceIoControlFile", NtDeviceIoControlFile);
    xk_register("NtFsControlFile", NtDeviceIoControlFile);
    xk_register("IoCreateSymbolicLink", IoCreateSymbolicLink);
    xk_register("IoDeleteSymbolicLink", IoDeleteSymbolicLink);
    xk_register("NtOpenSymbolicLinkObject", NtOpenSymbolicLinkObject);
    xk_register("NtQuerySymbolicLinkObject", NtQuerySymbolicLinkObject);
}
