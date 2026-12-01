/* Replays recorded vectors (x86_test --vec) through the interpreter.
 *   x86_replay <vectors.bin> */
#include <stdio.h>
#include <stdlib.h>

#include "guest.h"
#include "x86_vec.h"

int main(int argc, char **argv)
{
    FILE *f = argc > 1 ? fopen(argv[1], "rb") : NULL;
    uint8_t rec[X86VEC_SIZE];
    Guest g;
    X86Vec v;
    char why[160];
    unsigned n = 0, bad = 0;
    if (!f || guest_open(&g)) { fprintf(stderr, "usage: x86_replay <vectors.bin>\n"); return 2; }
    while (fread(rec, 1, sizeof rec, f) == sizeof rec) {
        x86vec_parse(rec, &v);
        if (x86vec_run(&g, &v, why, sizeof why)) {
            if (++bad <= 20) {
                unsigned i;
                printf("vector %u: %s; code", n, why);
                for (i = 0; i < v.len; i++) printf(" %02X", v.code[i]);
                printf("\n");
            }
        }
        n++;
    }
    printf("x86_replay: %u vectors, %u failures\n", n, bad);
    return bad != 0;
}
