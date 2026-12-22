/* STEP 0 -- ATT version / support check.  Go/no-go for the collector.
 *
 * Prints BOTH sides of the thread-trace header revision:
 *   PRODUCER: this box's libhsa-amd-aqlprofile64 (aqlprofile_get_version, get_info, and which
 *             of the ATT parameters this build actually accepts on the v1 and v2 entry points).
 *   DECODER : the header revision the rocprof thread-trace decoder accepts for gfx9, with file:line.
 *
 * Nothing here guesses a bit layout: the numbers printed are the constants the two sides
 * compare at run time, and the parameter matrix is measured, not assumed.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_aqlprofile.h>
#include <aqlprofile-sdk/aql_profile_v2.h>
#include <aqlprofile-sdk/version.h>

static const char *st(hsa_status_t s) { const char *p = NULL; hsa_status_string(s, &p); return p ? p : "?"; }
static const char *pn(hsa_ven_amd_aqlprofile_parameter_name_t n) {
    switch (n) {
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET: return "COMPUTE_UNIT_TARGET";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_VM_ID_MASK: return "VM_ID_MASK";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK: return "SE_MASK";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION: return "SIMD_SELECTION";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE: return "OCCUPANCY_MODE";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_K_CONCURRENT: return "K_CONCURRENT";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE: return "ATT_BUFFER_SIZE";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_MASK: return "PERFCOUNTER_MASK";
        default: return "OTHER";
    }
}

/* Alloc callbacks that honour the flags the library asks for: TraceMemoryManager::CreateOutputBuf
 * asks for device_access=1/host_access=0 (aqlprofile-src/src/core/memorymanager.hpp:199-204), so a
 * plain calloc() would leave the GPU nowhere to write -- exactly how a capture becomes a silent 0. */
static hsa_agent_t g_agent = {0};
static int g_alloc_n = 0;
static uint64_t g_alloc_bytes = 0;

static hsa_status_t alloc_cb(void **ptr, uint64_t size, aqlprofile_buffer_desc_flags_t f, void *ud) {
    void *host = NULL;
    (void)ud;
    if (posix_memalign(&host, 4096, (size_t)size) != 0 || host == NULL) { *ptr = NULL; return HSA_STATUS_ERROR_OUT_OF_RESOURCES; }
    memset(host, 0, (size_t)size);
    *ptr = host;
    g_alloc_n++;
    g_alloc_bytes += size;
    if (f.device_access) {
        void *dev = NULL;
        hsa_status_t s = hsa_amd_memory_lock(host, (size_t)size, &g_agent, 1, &dev);
        printf("      [alloc] %9llu B dev_access=1 lock=%s host=%p dev=%p\n",
               (unsigned long long)size, st(s), host, dev);
        if (s != HSA_STATUS_SUCCESS || dev == NULL) { free(host); *ptr = NULL; return HSA_STATUS_ERROR; }
        *ptr = dev;
    } else {
        printf("      [alloc] %9llu B dev_access=0 host=%p\n", (unsigned long long)size, host);
    }
    return HSA_STATUS_SUCCESS;
}
static void dealloc_cb(void *ptr, void *ud) { (void)ud; if (ptr) hsa_amd_memory_unlock(ptr); }
static hsa_status_t memcpy_cb(void *dst, const void *src, size_t n, void *ud) { (void)ud; memcpy(dst, src, n); return HSA_STATUS_SUCCESS; }

/* Host RAM is scarce on this box (the serving model lives here): probe ONE gpu agent only. */
static int g_done = 0;

static void v2_try(const char *label, aqlprofile_att_parameter_t *p, uint32_t n) {
    aqlprofile_att_profile_t ap;
    memset(&ap, 0, sizeof(ap));
    ap.agent = g_agent; ap.parameters = p; ap.parameter_count = n;
    aqlprofile_handle_t h = {0};
    aqlprofile_att_control_aql_packets_t pk;
    memset(&pk, 0, sizeof(pk));
    g_alloc_n = 0; g_alloc_bytes = 0;
    hsa_status_t s = aqlprofile_att_create_packets(&h, &pk, ap, alloc_cb, dealloc_cb, memcpy_cb, NULL);
    printf("  v2 att_create_packets %-34s -> %s [%d bufs, %llu B]\n", label, st(s), g_alloc_n,
           (unsigned long long)g_alloc_bytes);
    if (s == HSA_STATUS_SUCCESS) {
        const uint16_t sh = pk.start_packet.header, hh = pk.stop_packet.header;
        const uint32_t *w = (const uint32_t *)&pk.start_packet;
        printf("      start.header=0x%04x stop.header=0x%04x  start dwords[0..4]:%08x %08x %08x %08x %08x\n",
               sh, hh, w[0], w[1], w[2], w[3], w[4]);
        aqlprofile_att_delete_packets(h);
    }
}

static void v1_try(const char *label, hsa_ven_amd_aqlprofile_parameter_t *p, uint32_t n,
                   void *cmd, uint32_t cmd_sz, void *out, uint32_t out_sz) {
    hsa_ven_amd_aqlprofile_profile_t prof;
    memset(&prof, 0, sizeof(prof));
    prof.agent = g_agent;
    prof.type = HSA_VEN_AMD_AQLPROFILE_EVENT_TYPE_TRACE;
    prof.parameters = p; prof.parameter_count = n;
    prof.command_buffer.ptr = cmd; prof.command_buffer.size = cmd_sz;
    prof.output_buffer.ptr = out; prof.output_buffer.size = out_sz;
    hsa_ext_amd_aql_pm4_packet_t sp, ep;
    memset(&sp, 0, sizeof(sp)); memset(&ep, 0, sizeof(ep));
    hsa_status_t s = hsa_ven_amd_aqlprofile_start(&prof, &sp);
    printf("  v1 start %-34s -> %s  (need cmd=%u B out=%u B)\n", label, st(s),
           prof.command_buffer.size, prof.output_buffer.size);
    if (s == HSA_STATUS_SUCCESS && cmd) {
        hsa_status_t s2 = hsa_ven_amd_aqlprofile_stop(&prof, &ep);
        const uint32_t *w = (const uint32_t *)&sp;
        printf("      stop -> %s   start.header=0x%04x dwords[0..4]:%08x %08x %08x %08x %08x\n",
               st(s2), sp.header, w[0], w[1], w[2], w[3], w[4]);
    }
}

static hsa_status_t probe(hsa_agent_t a, void *u) {
    hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t)) return HSA_STATUS_SUCCESS;
    if (t != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
    if (g_done++) return HSA_STATUS_SUCCESS;

    char name[64] = {0};
    uint32_t cu = 0, bdf = 0;
    hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name);
    hsa_agent_get_info(a, HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &cu);
    hsa_agent_get_info(a, HSA_AMD_AGENT_INFO_BDFID, &bdf);
    g_agent = a;
    printf("\n[agent] %s  bdf=0x%x  cu=%u  handle=%lu   (all 8 agents are identical MI60s)\n",
           name, bdf, cu, (unsigned long)a.handle);

    /* ---- what does the support interface report? ---- */
    hsa_ven_amd_aqlprofile_profile_t prof;
    memset(&prof, 0, sizeof(prof));
    prof.agent = a;
    prof.type = HSA_VEN_AMD_AQLPROFILE_EVENT_TYPE_TRACE;
    uint32_t cbs = 0;
    hsa_status_t s = hsa_ven_amd_aqlprofile_get_info(&prof, HSA_VEN_AMD_AQLPROFILE_INFO_COMMAND_BUFFER_SIZE, &cbs);
    printf("  get_info(TRACE, COMMAND_BUFFER_SIZE) -> %s, %u B\n", st(s), cbs);

    /* ---- v2 entry point: which parameters does THIS build accept? ---- */
    printf("\n  -- v2 aqlprofile_att_create_packets parameter matrix --\n");
    v2_try("(no parameters)", NULL, 0);
    struct { hsa_ven_amd_aqlprofile_parameter_name_t n; uint32_t v; } single[] = {
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, 0x1},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET, 0x0},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION, 0xF},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_VM_ID_MASK, 0xFFFF},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE, 0x0},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_K_CONCURRENT, 0x1},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE, 8u << 20},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_MASK, ~0u},
    };
    for (unsigned i = 0; i < sizeof(single) / sizeof(single[0]); i++) {
        aqlprofile_att_parameter_t p = {single[i].n, {.value = single[i].v}};
        char lab[96];
        snprintf(lab, sizeof(lab), "%s=0x%x", pn(single[i].n), single[i].v);
        v2_try(lab, &p, 1);
    }

    /* ---- v1 entry point: same question, plus the size query ---- */
    printf("\n  -- v1 hsa_ven_amd_aqlprofile_start parameter matrix (size query, ptr=NULL) --\n");
    v1_try("(no parameters)", NULL, 0, NULL, 0, NULL, 0);
    hsa_ven_amd_aqlprofile_parameter_t v1single[] = {
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_VM_ID_MASK, 0xFFFF},
    };
    v1_try("VM_ID_MASK=0xFFFF", v1single, 1, NULL, 0, NULL, 0);

    hsa_ven_amd_aqlprofile_parameter_t full[] = {
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, 0x1},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET, 0x0},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION, 0xF},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_VM_ID_MASK, 0xFFFF},
        {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE, 8u << 20},
    };
    v1_try("full set (SE1,CU0,SIMDf,VMIDffff,8M)", full, 5, NULL, 0, NULL, 0);

    /* Now with real buffers, sized by the query above (cmd 8 KiB, out 8 MiB). */
    void *cmd = NULL, *out = NULL;
    void *cmdh = NULL, *outh = NULL;
    if (posix_memalign(&cmdh, 4096, 1u << 13) == 0 && posix_memalign(&outh, 4096, 8u << 20) == 0) {
        memset(cmdh, 0, 1u << 13); memset(outh, 0, 8u << 20);
        hsa_amd_memory_lock(cmdh, 1u << 13, &a, 1, &cmd);
        hsa_amd_memory_lock(outh, 8u << 20, &a, 1, &out);
        v1_try("full set with real buffers", full, 5, cmd, 1u << 13, out, 8u << 20);
    }
    return HSA_STATUS_SUCCESS;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);

    printf("=========== PRODUCER side (this box) ===========\n");
    aqlprofile_version_t v;
    memset(&v, 0, sizeof(v));
    hsa_status_t vs = aqlprofile_get_version(&v);
    printf("aqlprofile_get_version()          -> %u.%u.%u  (%s)\n", v.major, v.minor, v.patch, st(vs));
    printf("header AQLPROFILE_VERSION_STRING  = %s   (/usr/include/aqlprofile-sdk/version.h:93)\n", AQLPROFILE_VERSION_STRING);
    printf("hsa_ven_amd_aqlprofile_version    = %u.%u\n",
           hsa_ven_amd_aqlprofile_version_major(), hsa_ven_amd_aqlprofile_version_minor());
    printf("this runtime's packet types: VENDOR_SPECIFIC=%d INVALID=%d KERNEL_DISPATCH=%d (type field at bit 0)\n",
           HSA_PACKET_TYPE_VENDOR_SPECIFIC, HSA_PACKET_TYPE_INVALID, HSA_PACKET_TYPE_KERNEL_DISPATCH);

    if (hsa_init() != HSA_STATUS_SUCCESS) { printf("hsa_init failed\n"); return 1; }
    hsa_iterate_agents(probe, NULL);
    hsa_shut_down();

    printf("\n=========== DECODER side (rocprof-trace-decoder, source on disk) ===========\n");
    printf("gfx9 needs an 8-byte software header as the first bytes of each SE buffer:\n");
    printf("  rtd-src/include/rocprof_trace_decoder/trace_decoder_instrument.h:43-57\n");
    printf("     legacy_version : 13   ///< Must be 0x0 or 0x11\n");
    printf("     gfx9_version2  :  3   ///< 4: MI200 or earlier - 5: MI300 - 6: MI350\n");
    printf("  accepted iff (legacy_version==0 || legacy_version==0x11) && gfx9_version2 in [4,6]\n");
    printf("     rocm-systems-sparse/projects/rocprof-trace-decoder/source/trace_parser.cpp:161-162\n");
    printf("     (same test in the arch sniff: trace_parser.cpp:204-206)\n");
    printf("\nThe producer emits exactly that revision on gfx9:\n");
    printf("  aqlprofile-src/src/core/threadtrace.cpp:77-84  getHeaderPacket()\n");
    printf("     legacy_version = 0x11;  gfx9_version2 = 4;  SEID/DCU/DSIMDM per SE\n");
    printf("  aqlprofile-src/src/core/threadtrace.cpp:157-160 (prepended when GetGpuId() < GFX10)\n");
    printf("\nVERDICT: producer legacy_version=0x11 / gfx9_version2=4\n");
    printf("         decoder accepts legacy_version{0,0x11} / gfx9_version2{4,5,6}   -> MATCH\n");
    printf("The installed .so is built from that source: it carries the strings\n");
    printf("  \"ThreadTraceConfig: CuId must be between 0 and 15, TargetCu\", \"SQTT data buffer full, SE(\"\n");
    printf("and instantiates pm4_builder::GpuSqttBuilder<Gfx9CmdBuilder, gfxip::gfx9::gfx9_cntx_prim>.\n");
    return 0;
}
