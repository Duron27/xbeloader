#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) { void *p = malloc(1 << 20); printf("hello from ppc32, argc=%d %p %08x\n", argc, p, __builtin_bswap32(0x11223344)); return 0; }
