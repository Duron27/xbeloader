/* Lock-prefix atomicity across host threads: N threads run the same guest loop
 * on one shared guest RAM block; the counters must come out exact.
 *   loop: lock inc dword [0x1000]
 *         lock xadd [0x1004], ebx        (ebx = 1)
 *         spin: mov eax,[0x1008] ; lea edx,[eax+1] ; lock cmpxchg [0x1008],edx ; jne spin
 *         lock add word [0x100C], 1
 *         dec ecx ; jnz loop ; hlt */
#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include "guest.h"
#include "x86.h"

#ifndef THREADS
#define THREADS 4
#endif
enum { ITERS = 200000 };
static Guest g;

static void *worker(void *arg)
{
    X86 c;
    (void)arg;
    x86_init(&c, &g);
    c.eip = 0x100;
    c.r[X86_ECX] = ITERS;
    c.r[X86_EBX] = 1;
    c.r[X86_ESP] = 0x8000;
    while (x86_run(&c, 1u << 20) == X86_STOP_BUDGET) ;
    if (c.stop != X86_STOP_HLT)
        fprintf(stderr, "stopped: %s at %08X\n", x86_stop_name(c.stop), c.stop_eip);
    return NULL;
}

int main(void)
{
    static const uint8_t code[] = {
        0xF0, 0xFF, 0x05, 0x00, 0x10, 0x00, 0x00,       /* lock inc dword [0x1000] */
        0xF0, 0x0F, 0xC1, 0x1D, 0x04, 0x10, 0x00, 0x00, /* lock xadd [0x1004], ebx */
        0xBB, 0x01, 0x00, 0x00, 0x00,                   /* mov ebx, 1 */
        0xA1, 0x08, 0x10, 0x00, 0x00,                   /* spin: mov eax, [0x1008] */
        0x8D, 0x50, 0x01,                               /* lea edx, [eax+1] */
        0xF0, 0x0F, 0xB1, 0x15, 0x08, 0x10, 0x00, 0x00, /* lock cmpxchg [0x1008], edx */
        0x75, 0xEE,                                     /* jne spin */
        0x66, 0xF0, 0x83, 0x05, 0x0C, 0x10, 0x00, 0x00, 0x01, /* lock add word [0x100C], 1 */
        0x49,                                           /* dec ecx */
        0x75, 0xCE,                                     /* jnz loop */
        0xF4,                                           /* hlt */
    };
    pthread_t t[THREADS];
    int i;
    uint32_t want = THREADS * ITERS;
    if (guest_open(&g)) return 1;
    memcpy(g.ram + 0x100, code, sizeof code);
    for (i = 0; i < THREADS; i++) pthread_create(&t[i], NULL, worker, NULL);
    for (i = 0; i < THREADS; i++) pthread_join(t[i], NULL);
    {
        uint32_t a = guest_rd32(&g, 0x1000), b = guest_rd32(&g, 0x1004), c = guest_rd32(&g, 0x1008);
        uint32_t d = guest_rd32(&g, 0x100C) & 0xFFFF;
        int ok = a == want && b == want && c == want && d == (want & 0xFFFF);
        printf("x86_lock_test: inc %u xadd %u cmpxchg %u add16 %u (want %u) %s\n",
               a, b, c, d, want, ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
    }
}
