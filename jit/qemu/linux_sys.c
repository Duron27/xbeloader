/* Minimal Linux/PowerPC (32-bit) system calls for newlib, so code built with
 * the xsdk compiler runs under qemu-ppc on the PC: the JIT's test harness.
 * Not part of any console build. */
#include <errno.h>
#include <stddef.h>
#include <sys/stat.h>
#include <sys/types.h>

static long sc3(long n, long a, long b, long c)
{
    register long r0 __asm__("r0") = n;
    register long r3 __asm__("r3") = a;
    register long r4 __asm__("r4") = b;
    register long r5 __asm__("r5") = c;
    __asm__ volatile("sc\n\tbns+ 1f\n\tneg %1,%1\n1:"
                     : "+r"(r0), "+r"(r3) : "r"(r4), "r"(r5)
                     : "memory", "cr0", "r6", "r7", "r8", "r9", "r10", "r11", "r12");
    return r3;
}
static long sc6(long n, long a, long b, long c, long d, long e, long f)
{
    register long r0 __asm__("r0") = n;
    register long r3 __asm__("r3") = a;
    register long r4 __asm__("r4") = b;
    register long r5 __asm__("r5") = c;
    register long r6 __asm__("r6") = d;
    register long r7 __asm__("r7") = e;
    register long r8 __asm__("r8") = f;
    __asm__ volatile("sc\n\tbns+ 1f\n\tneg %1,%1\n1:"
                     : "+r"(r0), "+r"(r3) : "r"(r4), "r"(r5), "r"(r6), "r"(r7), "r"(r8)
                     : "memory", "cr0", "r9", "r10", "r11", "r12");
    return r3;
}
void *mmap(void *addr, size_t len, int prot, int flags, int fd, long off)
{
    long r = sc6(90, (long)addr, (long)len, prot, flags, fd, off);
    return (r < 0 && r > -4096) ? (void *)-1 : (void *)r;
}
int munmap(void *addr, size_t len) { return (int)sc3(91, (long)addr, (long)len, 0); }
int mprotect(void *addr, size_t len, int prot) { return (int)sc3(125, (long)addr, (long)len, prot); }

enum { NR_exit = 1, NR_read = 3, NR_write = 4, NR_open = 5, NR_close = 6, NR_brk = 45, NR_exit_group = 234 };

void _exit(int code) { for (;;) sc3(NR_exit_group, code, 0, 0); }
int write(int fd, const void *p, size_t n) { long r = sc3(NR_write, fd, (long)p, (long)n); if (r < 0) { errno = (int)-r; return -1; } return (int)r; }
int read(int fd, void *p, size_t n) { long r = sc3(NR_read, fd, (long)p, (long)n); if (r < 0) { errno = (int)-r; return -1; } return (int)r; }
int open(const char *path, int flags, int mode)
{
    /* newlib's O_ flags to Linux's */
    int lf = flags & 3;
    long r;
    if (flags & 0x0008) lf |= 02000;    /* O_APPEND */
    if (flags & 0x0200) lf |= 0100;     /* O_CREAT */
    if (flags & 0x0400) lf |= 01000;    /* O_TRUNC */
    if (flags & 0x0800) lf |= 0200;     /* O_EXCL */
    r = sc3(NR_open, (long)path, lf, mode); if (r < 0) { errno = (int)-r; return -1; } return (int)r; }
int close(int fd) { return (int)sc3(NR_close, fd, 0, 0); }
int fstat(int fd, struct stat *st) { (void)fd; st->st_mode = S_IFCHR; return 0; }
int isatty(int fd) { return fd < 3; }
off_t lseek(int fd, off_t o, int w) { (void)fd; (void)o; (void)w; return 0; }
int kill(int p, int s) { (void)p; (void)s; return -1; }
int getpid(void) { return 1; }
void *sbrk(ptrdiff_t inc)
{
    static long cur;
    long old, want;
    if (!cur) cur = sc3(NR_brk, 0, 0, 0);
    old = cur;
    want = sc3(NR_brk, cur + inc, 0, 0);
    if (want < cur + inc) { errno = ENOMEM; return (void *)-1; }
    cur = want;
    return (void *)old;
}

void *__xsdk_heap_map(size_t n) { (void)n; return 0; }   /* malloc falls back to sbrk */
int __xsdk_heap_unmap(void *p) { (void)p; return 0; }
int pthread_setcancelstate(int s, int *old) { (void)s; if (old) *old = 0; return 0; }
void _init(void) {}

extern int main(int, char **);

/* qemu-ppc enters at _start with r1 = stack (argc, argv...). */
__asm__(".globl _start\n_start:\n\tmr 3,1\n\tclrrwi 1,1,4\n\tstwu 1,-32(1)\n\tbl start_c\n");
void start_c(long *sp)
{
    int argc = (int)sp[0];
    char **argv = (char **)(sp + 1);
    extern char **environ;
    environ = argv + argc + 1;          /* the strings after argv's NULL: getenv works */
    /* no constructors in the test programs */
    _exit(main(argc, argv));
}

/* 64-bit atomics (cmpxchg8b): the harness is single-threaded, and a 32-bit
 * PowerPC has no 64-bit reservation. */
#include <stdint.h>
_Bool __atomic_compare_exchange_8(volatile void *p, void *expected, uint64_t desired,
                                  _Bool weak, int s, int f)
{
    volatile uint64_t *q = (volatile uint64_t *)p;
    uint64_t *e = (uint64_t *)expected;
    (void)weak; (void)s; (void)f;
    if (*q == *e) { *q = desired; return 1; }
    *e = *q;
    return 0;
}

/* clock_gettime: Linux/PowerPC 32-bit system call 246, struct timespec of two longs */
#include <time.h>
int clock_gettime(clockid_t id, struct timespec *ts)
{
    long k[2];
    long r = sc3(246, (long)id, (long)k, 0);
    if (r < 0) return -1;
    ts->tv_sec = k[0];
    ts->tv_nsec = k[1];
    return 0;
}
