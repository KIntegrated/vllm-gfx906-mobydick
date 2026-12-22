/* Does a large PINNED host allocation succeed on this box? The ATT trace buffers are pinned via
 * hsa_amd_memory_lock, and pinned pages fail differently from heap: the allocation can succeed while the
 * lock fails, or the lock can succeed and starve the system. A plan that spends 4 GiB of them across 8
 * ranks needs this measured before a boot, not during one.
 *
 * Locking host memory does not launch anything, so this is safe beside the serving model: no kernels,
 * no queue, no device work -- allocate, lock, report, unlock, free. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
static hsa_agent_t g_pick; static int g_ngpu = 0;
static const char* st(hsa_status_t s){const char*p=NULL;hsa_status_string(s,&p);return p?p:"?";}
static hsa_status_t seen(hsa_agent_t a, void* u){
    hsa_device_type_t t; if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t)) return HSA_STATUS_SUCCESS;
    if (t != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
    g_ngpu++; g_pick = a;            /* keep the LAST gpu agent: card 7, furthest from the boot GPU */
    return HSA_STATUS_SUCCESS;
}
static int try_size(size_t bytes){
    char* p = (char*)malloc(bytes);
    if (!p){ printf("  malloc %zu MiB -> FAILED (heap)\n", bytes>>20); return 2; }
    memset(p, 0x5a, bytes);          /* touch every page: an untouched malloc is not an allocation */
    void* dev = NULL;
    hsa_status_t s = hsa_amd_memory_lock(p, bytes, &g_pick, 1, &dev);
    printf("  %4zu MiB: malloc ok, touched, hsa_amd_memory_lock -> %s%s%s\n", bytes>>20, st(s),
           dev ? " (device ptr " : "", dev ? "" : "");
    if (s == HSA_STATUS_SUCCESS && dev) hsa_amd_memory_unlock(p);
    free(p);
    return s == HSA_STATUS_SUCCESS ? 0 : 1;
}
int main(void){
    setvbuf(stdout, NULL, _IONBF, 0);
    if (hsa_init() != HSA_STATUS_SUCCESS){ printf("hsa_init failed\n"); return 1; }
    hsa_iterate_agents(seen, NULL);
    printf("[pin_probe] gpu agents seen=%d (locking against the last one)\n", g_ngpu);
    if (!g_ngpu){ printf("no GPU agent -> probe meaningless\n"); return 1; }
    int bad = 0;
    size_t sizes[] = {128UL<<20, 256UL<<20, 512UL<<20, 1024UL<<20};
    for (unsigned i = 0; i < sizeof(sizes)/sizeof(sizes[0]); i++){
        printf("[pin_probe] --- %zu MiB (the sizes the census arms want) ---\n", sizes[i]>>20);
        if (try_size(sizes[i])) bad = (int)i + 1;
    }
    printf("[pin_probe] VERDICT: %s\n", bad ? "a size FAILED above -- size the arms below it, do not "
                                              "discover this inside a boot"
                                            : "all sizes up to 1 GiB pin successfully; 4 arms x ranks "
                                              "is affordable, but free them (pinned pages are not swappable)");
    hsa_shut_down();
    return 0;
}
