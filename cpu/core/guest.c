#include "guest.h"

#include <string.h>
#include <sys/mman.h>

int guest_open(Guest *g)
{
    /* Anonymous mmap is zeroed and page-granular on both Linux and xsdk. */
    memset(g, 0, sizeof *g);
    void *p = mmap(NULL, GUEST_RAM_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        return -1;
    g->ram = (uint8_t *)p;
    return 0;
}

void guest_close(Guest *g)
{
    if (g->ram)
        munmap(g->ram, GUEST_RAM_SIZE);
    memset(g, 0, sizeof *g);
}
