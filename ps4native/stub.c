/* xbeloader's PS4 eboot when titles run natively: load the loader module and
 * run it. Kept tiny -- the PS4 maps every eboot at 0x400000, inside the Xbox
 * RAM window, and the memory layout leaves out only what this takes. */
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

int sceKernelLoadStartModule(const char *path, size_t argc, const void *argv,
                             uint32_t flags, void *opt, int *res);
int sceKernelDlsym(int handle, const char *sym, void **addr);

/* Reserve static TLS in the main executable for libxbeloader.prx.
 * OpenOrbis PRXs link with -pie (local-exec TLS at negative offsets below
 * %fs:0), while the PS4 kernel sizes every thread's static TLS block from
 * eboot.bin's PT_TLS. Without this reservation, the PRX's ~14 KB of TLS
 * lands past the end of the thread's TCB in unowned memory. */
__attribute__((used)) static __thread volatile uint8_t g_prx_tls_reserve[65536];

int main(int argc, char **argv)
{
    int (*entry)(int, char **) = NULL;
    g_prx_tls_reserve[0] = 0;
    int h = sceKernelLoadStartModule("/app0/sce_module/libxbeloader.prx", 0, NULL, 0, NULL, NULL);
    int r = h >= 0 ? sceKernelDlsym(h, "xbeloader_main", (void **)&entry) : -1;

    if (h < 0 || r != 0 || !entry) {
        FILE *f = fopen("/data/xbeloader/xbeloader.log", "w");
        if (f) {
            fprintf(f, "xbeloader stub: libxbeloader.prx load %#x, xbeloader_main %#x\n", h, r);
            fclose(f);
        }
        for (;;)
            sleep(1);
    }
    return entry(argc, argv);
}
