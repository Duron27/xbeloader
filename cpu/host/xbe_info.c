/* PC reference for the 360 loader: same core, prints the same report.
 *   xbe_info <default.xbe> */
#include <stdio.h>
#include <stdlib.h>

#include "guest.h"
#include "xbe.h"
#include "xbe_report.h"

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

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: xbe_info <default.xbe>\n");
        return 2;
    }
    size_t size;
    uint8_t *file = read_file(argv[1], &size);
    if (!file) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    static Xbe x;
    Guest g;
    char err[160];
    if (xbe_parse(file, size, &x, err, sizeof err) || guest_open(&g) || xbe_load(&x, file, size, &g, err, sizeof err)) {
        fprintf(stderr, "%s: %s\n", argv[1], err);
        return 1;
    }
    static char report[8192];
    xbe_report(&x, &g, report, sizeof report);
    fputs(report, stdout);
    guest_close(&g);
    free(file);
    return 0;
}
