/* att_collector.cpp -- in-process AQL Thread Trace (ATT) collector for gfx906.
 *
 * LD_PRELOADed into a single-GPU workload.  C API (ctypes-visible via CDLL(None)):
 *     att_init(se_mask, target_cu, simd_mask, buffer_mb)
 *     att_queue_count()
 *     att_begin(int qidx)      -- arm thread trace, submit START on a queue HIP owns
 *     att_end(const char* tag) -- submit STOP, pull the SE buffers, decode, PRINT records
 *
 * Why the v1 aqlprofile entry points and not v2 (measured today, see step0_out.txt):
 *   v2 aqlprofile_att_create_packets() returns HSA_STATUS_ERROR_INVALID_ARGUMENT for VM_ID_MASK
 *   and hard-codes trace_config.vmIdMask = 0 (aqlprofile-src/src/core/threadtrace.cpp:186,
 *   src/pm4/trace_config.h:33).  gfx9 SQ_THREAD_TRACE_MASK.VM_ID_MASK selects which VMIDs are
 *   traced (gfxip/gfx9/gfx9_primitives.h:553-562), so a zero mask = "trace nothing" = the silent
 *   zero this box keeps producing.  v1 hsa_ven_amd_aqlprofile_start() accepts VM_ID_MASK
 *   (src/core/aql_profile.cpp:276-277).
 *
 * v1 iterate_data() hands back the raw per-SE buffer WITHOUT the 8-byte gfx9 software header the
 * decoder dispatches on; v2 prepends it on gfx9 (threadtrace.cpp:157-160 via getHeaderPacket()
 * at :77-84).  We prepend the identical header from the same field definitions
 * (trace_decoder_instrument.h:43-57).
 *
 * Zero is never reported as a clean result: every empty path prints which part of the capture is
 * wrong.
 */
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cxxabi.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_aqlprofile.h>

#include <rocprof_trace_decoder/rocprof_trace_decoder.h>
#include <rocprof_trace_decoder/trace_decoder_instrument.h>
#include <rocprof_trace_decoder/trace_decoder_types.h>

/* pid on EVERY line. In a TP8 window all eight ranks write one log, and a record stream without
 * process attribution cannot be split per device -- the same defect that made an earlier census
 * unattributable (a "GUARD NEVER REACHED" line from a worker that never all-reduces sitting next to
 * counts from workers that do). Cheap here, unrecoverable after the fact. */
#define LOGP(...)                      \
    do {                               \
        printf("[att pid=%d] ", (int)getpid()); \
        printf(__VA_ARGS__);           \
        fflush(stdout);                \
    } while (0)

/* Per-kernel aggregation. Two rules baked in here, both learned the hard way:
 *
 *  * Aggregate EVERY wave. The print cap is a readability device; in window 20261126-2308 it left a
 *    report with 340 of 32,399 records printing "96.6% share" as though it held the census.
 *  * Report PER-LAUNCH spans, not summed wave durations. Waves of one launch overlap, so summing them
 *    overstates a multi-wave kernel by its concurrency -- the last window's 343 printed wave rows lived
 *    inside a 0.2 ms window. Launches are recovered by clustering each kernel's wave intervals: waves
 *    that start within GAP of the current launch's end belong to it. The gap is printed on every report
 *    because it is an assumption, not a fact from the hardware.
 */
#include <set>
#include <vector>
struct AggKernel
{
    std::string name;
    std::vector<std::pair<int64_t, int64_t>> iv;
    uint64_t waves = 0;
    uint64_t launches = 0;
    int64_t span_ticks = 0;
};
static std::map<uint64_t, AggKernel> g_agg;
static std::set<unsigned> g_se_with_records;
static int64_t g_wrapped = 0;

static const char *st(hsa_status_t s) {
    const char *p = nullptr;
    hsa_status_string(s, &p);
    return p ? p : "?";
}

/* ============================ queue capture ============================ */

typedef hsa_status_t (*create_t)(hsa_agent_t, uint32_t, hsa_queue_type32_t,
                                 void (*)(hsa_status_t, hsa_queue_t *, void *), void *, uint32_t,
                                 uint32_t, hsa_queue_t **);

struct QueueInfo {
    hsa_queue_t *q;
    hsa_agent_t agent;
    uint32_t size, type, grp;
};

#define MAX_QUEUES 32
static QueueInfo g_q[MAX_QUEUES];
static int g_nq = 0;

extern "C" hsa_status_t hsa_queue_create(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                                         void (*c)(hsa_status_t, hsa_queue_t *, void *), void *ud,
                                         uint32_t priv, uint32_t grp, hsa_queue_t **q) {
    static create_t real = (create_t)dlsym(RTLD_NEXT, "hsa_queue_create");
    hsa_status_t s = real(agent, size, type, c, ud, priv, grp, q);
    if (s == HSA_STATUS_SUCCESS && q && *q && g_nq < MAX_QUEUES) {
        g_q[g_nq] = {*q, agent, size, (uint32_t)type, grp};
        LOGP("queue[%d]=%p size=%u type=%u grp=%u agent=%lu\n", g_nq, (void *)*q, size,
             (unsigned)type, grp, (unsigned long)agent.handle);
        g_nq++;
    }
    return s;
}

/* ===================== kernel symbol inventory ======================== */

struct Sym {
    uint64_t addr, size;
    std::string name;
};
static std::vector<Sym> g_syms;

/* ---- host-observable address ranges, so a pointer read cannot crash the workload ---- */
struct MapRange {
    uint64_t lo, hi;
};
static std::vector<MapRange> g_maps;
static void load_maps() {
    g_maps.clear();
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f)
        return;
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        unsigned long lo = 0, hi = 0;
        char perm[8] = {0};
        if (sscanf(line, "%lx-%lx %4s", &lo, &hi, perm) == 3 && lo < hi)
            g_maps.push_back({lo, hi});
    }
    fclose(f);
    std::sort(g_maps.begin(), g_maps.end(),
              [](const MapRange &a, const MapRange &b) { return a.lo < b.lo; });
}
static bool host_readable(uint64_t a) {
    MapRange k{a, a + 1};
    auto it = std::upper_bound(g_maps.begin(), g_maps.end(), k,
                               [](const MapRange &x, const MapRange &y) { return x.lo < y.lo; });
    if (it == g_maps.begin())
        return false;
    --it;
    return a >= it->lo && a < it->hi;
}

static hsa_status_t sym_cb(hsa_executable_t, hsa_agent_t, hsa_executable_symbol_t sym, void *) {
    hsa_symbol_kind_t kind{};
    if (hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &kind))
        return HSA_STATUS_SUCCESS;
    if (kind != HSA_SYMBOL_KIND_KERNEL)
        return HSA_STATUS_SUCCESS;
    uint64_t addr = 0, size = 0;
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &addr);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_SIZE, &size);
    uint32_t nlen = 0;
    if (hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &nlen) || !nlen)
        return HSA_STATUS_SUCCESS;
    std::vector<char> nm(nlen + 1, 0);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME, nm.data());
    if (addr)
        g_syms.push_back({addr, size, nm.data()});
    return HSA_STATUS_SUCCESS;
}

/* This runtime's signature: hsa.h:5137 (exec, agent, callback(exec, agent, symbol, data), data). */
static void collect_syms(hsa_executable_t exe, hsa_agent_t agent) {
    size_t before = g_syms.size();
    hsa_executable_iterate_agent_symbols(exe, agent, sym_cb, nullptr);
    if (g_syms.size() != before)
        LOGP("kernel inventory +%zu (total %zu)\n", g_syms.size() - before, g_syms.size());
}

/* Signatures are THIS runtime's (hsa.h:4420 and hsa.h:4456) -- not the newer upstream ones. */
typedef hsa_status_t (*freeze_t)(hsa_executable_t, const char *);
typedef hsa_status_t (*loadac_t)(hsa_executable_t, hsa_agent_t, hsa_code_object_reader_t, const char *,
                                hsa_loaded_code_object_t *);

/* (executable, agent) pairs seen at load time, so freeze() can enumerate them. */
static std::vector<std::pair<uint64_t, hsa_agent_t>> g_exe_agent;

extern "C" hsa_status_t hsa_executable_freeze(hsa_executable_t e, const char *options) {
    static freeze_t real = (freeze_t)dlsym(RTLD_NEXT, "hsa_executable_freeze");
    hsa_status_t s = real(e, options);
    if (s == HSA_STATUS_SUCCESS) {
        bool any = false;
        for (auto &pr : g_exe_agent)
            if (pr.first == e.handle) {
                collect_syms(e, pr.second);
                any = true;
            }
        if (!any)
            LOGP("freeze on executable %#lx with no recorded agent: symbols not enumerated for it\n",
                 (unsigned long)e.handle);
    }
    return s;
}

extern "C" hsa_status_t hsa_executable_load_agent_code_object(hsa_executable_t e, hsa_agent_t a,
                                                              hsa_code_object_reader_t r,
                                                              const char *o,
                                                              hsa_loaded_code_object_t *l) {
    static loadac_t real =
        (loadac_t)dlsym(RTLD_NEXT, "hsa_executable_load_agent_code_object");
    hsa_status_t s = real(e, a, r, o, l);
    if (s == HSA_STATUS_SUCCESS) {
        g_exe_agent.push_back({e.handle, a});
        collect_syms(e, a); /* eager loads are already resolvable here */
    }
    return s;
}

/* HSA_KERNEL_OBJECT is a *descriptor* address on this runtime, and HIP keeps descriptor memory in
 * host-visible allocations, so the descriptor can be dereferenced in-process.  Descriptor+0 is the
 * kernel entry VA on gfx9 -- which is what an ATT wave-start token reports.  Building the
 * entry-VA -> name map this way turns name attribution from a guess into a lookup. */
static std::map<uint64_t, std::pair<std::string, uint64_t>> g_entry_named; /* entry VA -> name, desc */
static uint64_t g_desc_readable = 0, g_desc_total = 0;

/* KERNEL_OBJECT is the address of the kernel *descriptor*, which lives in device-visible memory: a
 * host dereference reads nothing (0 of 400 were host-readable), but the descriptors are in this
 * process's own GPU VM so the runtime's own copy call can fetch them.  Rather than assume a
 * descriptor layout, fetch a block around each descriptor and look for any word that equals a PC
 * the trace actually reported; that word is the kernel entry VA of that named kernel. */
static hsa_agent_t g_copy_agent{};
static uint64_t g_desc_blocks = 0, g_desc_block_fails = 0;

static std::string demangle(const std::string &n);
static std::string hex(uint64_t v);

static void build_entry_map(const std::vector<uint64_t> &pcs_in) {
    load_maps();
    g_entry_named.clear();
    g_desc_readable = g_desc_total = g_desc_blocks = g_desc_block_fails = 0;
    std::vector<uint64_t> pcs = pcs_in;
    std::sort(pcs.begin(), pcs.end());
    pcs.erase(std::unique(pcs.begin(), pcs.end()), pcs.end());
    if (pcs.empty() || !g_copy_agent.handle) {
        LOGP("name map skipped: %zu traced PC(s), agent handle %#lx\n", pcs.size(),
             (unsigned long)g_copy_agent.handle);
        return;
    }
    /* unique descriptors, sorted, so nearby ones are covered by one copy */
    std::vector<std::pair<uint64_t, const std::string *>> desc;
    for (const auto &s : g_syms)
        desc.push_back({s.addr, &s.name});
    std::sort(desc.begin(), desc.end(),
              [](const std::pair<uint64_t, const std::string *> &a,
                 const std::pair<uint64_t, const std::string *> &b) { return a.first < b.first; });
    desc.erase(std::unique(desc.begin(), desc.end(),
                           [](const std::pair<uint64_t, const std::string *> &a,
                              const std::pair<uint64_t, const std::string *> &b) {
                               return a.first == b.first;
                           }),
               desc.end());
    g_desc_total = desc.size();

    const uint64_t SCAN_BYTES = 128;              /* descriptor is 64 B; scan some margin */
    const uint64_t MAX_RUN = 1u << 20;            /* per-copy cap */
    std::vector<uint8_t> buf;
    struct BaseHit {
        uint64_t pc, desc;
        std::string name;
    };
    std::map<uint64_t, std::vector<BaseHit>> base_hits;
    /* Reading kernel descriptors means dereferencing device VAs that came from symbol iteration, and
     * some of them belong to code objects that are no longer mapped: the copy then faults the GPU VM
     * and takes the process with it (observed as exit 139 part-way through this loop, with the
     * records already decoded and lost).  A name is not worth a non-deterministic gate, so the read
     * is opt-in with ATT_DESC_READ=1 and off by default. */
    if (!getenv("ATT_DESC_READ")) {
        LOGP("name map: descriptor reads off (ATT_DESC_READ=1 to try them; they can fault on stale "
             "code-object VAs).  Records are identified by entry VA instead.\n");
        return;
    }
    size_t i = 0;
    while (i < desc.size()) {
        uint64_t lo = desc[i].first;
        size_t j = i;
        while (j + 1 < desc.size() && desc[j + 1].first - lo + SCAN_BYTES <= MAX_RUN)
            j++;
        uint64_t span = desc[j].first + SCAN_BYTES - lo;
        buf.clear();
        buf.resize(span);
        hsa_status_t st = hsa_memory_copy(buf.data(), (const void *)lo, span);
        if (st != HSA_STATUS_SUCCESS) {
            g_desc_block_fails++;
            i = j + 1;
            continue;
        }
        g_desc_blocks++;
        if (g_desc_blocks <= 2) {
            size_t nonzero = 0;
            for (uint64_t off = 0; off + 8 <= span; off += 8) {
                uint64_t w;
                memcpy(&w, buf.data() + off, 8);
                nonzero += w != 0;
            }
            LOGP("  block %s span=%llu B: %zu nonzero words; first words %llx %llx %llx %llx\n",
                 hex(lo).c_str(), (unsigned long long)span, nonzero,
                 *(uint64_t *)buf.data(), *(uint64_t *)(buf.data() + 8),
                 *(uint64_t *)(buf.data() + 16), *(uint64_t *)(buf.data() + 24));
        }
        /* Hypothesis worth testing rather than assuming: descriptor word 0 holds the kernel's
         * address *inside its own code object* (sample words look like 0x44e40, 0x47380), while the
         * ATT token reports the runtime VA.  If so, runtime_pc - word0 is the load base of that code
         * object, and the correct base is the one that explains several traced PCs at once. */
        for (size_t k = i; k <= j; k++) {
            uint64_t off = desc[k].first - lo;
            if (off + 8 > span)
                continue;
            uint64_t w;
            memcpy(&w, buf.data() + off, 8);
            if (!w || w > (16ull << 20))
                continue;
            for (uint64_t p : pcs) {
                if (p < w)
                    continue;
                base_hits[p - w].push_back({p, desc[k].first, *desc[k].second});
            }
        }
        /* Search the whole fetched block, not just 128 B per descriptor: if the runtime keeps the
         * kernel entry VA anywhere near the descriptor, this finds it and reports the offset, which
         * is what tells us the layout instead of assuming one. */
        for (uint64_t off = 0; off + 8 <= span; off += 8) {
            uint64_t word;
            memcpy(&word, buf.data() + off, 8);
            if (!word || !binary_search(pcs.begin(), pcs.end(), word))
                continue;
            size_t k = i;
            while (k + 1 <= j && desc[k + 1].first <= lo + off)
                k++;
            uint64_t owner = desc[k].first;
            g_desc_readable++;
            if (g_entry_named.size() < 4096)   /* was 64: the cap, not the symbol table, limited naming */
                LOGP("  traced PC %s found at %s+%#llx (descriptor %s %s, offset from it %#llx)\n",
                     hex(word).c_str(), hex(lo).c_str(), (unsigned long long)off, hex(owner).c_str(),
                     demangle(*desc[k].second).substr(0, 48).c_str(),
                     (unsigned long long)(lo + off - owner));
            if (!g_entry_named.count(word))
                g_entry_named[word] = {*desc[k].second, owner};
        }
        i = j + 1;
    }
    /* Rank the candidate load bases by how many distinct traced PCs one base explains. */
    std::vector<std::pair<size_t, uint64_t>> rank;
    for (auto &kv : base_hits) {
        std::vector<uint64_t> u;
        for (auto &h : kv.second)
            if (std::find(u.begin(), u.end(), h.pc) == u.end())
                u.push_back(h.pc);
        rank.push_back({u.size(), kv.first});
    }
    std::sort(rank.rbegin(), rank.rend());
    for (size_t r = 0; r < rank.size() && r < 3; r++)
        LOGP("  candidate code-object base %s explains %zu of %zu traced PC(s)\n", hex(rank[r].second).c_str(),
             rank[r].first, pcs.size());
    if (!rank.empty() && rank[0].first >= 2)
        for (auto &h : base_hits[rank[0].second])
            if (!g_entry_named.count(h.pc))
                g_entry_named[h.pc] = {h.name, h.desc};

    LOGP("name map: %llu/%llu descriptors fetched in %llu block copy(ies) (%llu block(s) refused), "
         "%llu of %zu traced PC(s) named\n",
         (unsigned long long)g_desc_readable, (unsigned long long)g_desc_total,
         (unsigned long long)g_desc_blocks, (unsigned long long)g_desc_block_fails,
         (unsigned long long)g_entry_named.size(), pcs.size());
}

static std::string demangle(const std::string &n) {
    int s = 0;
    char *d = abi::__cxa_demangle(n.c_str(), nullptr, nullptr, &s);
    std::string out = d ? d : n;
    free(d);
    size_t paren = out.find('(');
    return paren == std::string::npos ? out : out.substr(0, paren);
}

static std::string hex(uint64_t v) {
    char b[24];
    snprintf(b, sizeof b, "%#lx", (unsigned long)v);
    return b;
}

/* How the identity of each wave was established -- exact hits are trustworthy, range hits are not
 * necessarily the right kernel and must be reported as such. */
static uint64_t g_hit_exact = 0, g_hit_range = 0, g_hit_none = 0;
static uint64_t g_probe_pc = 0; /* a VA that did not resolve exactly, for the dump below */

/* Diagnostic for range/none hits: show what the inventory actually holds around that VA. */
static void dump_neighbours(uint64_t pc) {
    std::vector<const Sym *> below, above;
    for (const auto &s : g_syms) {
        if (s.addr <= pc && pc - s.addr < 0x400000)
            below.push_back(&s);
        if (s.addr > pc && s.addr - pc < 0x400000)
            above.push_back(&s);
    }
    auto by_addr = [](const Sym *a, const Sym *b) { return a->addr < b->addr; };
    std::sort(below.begin(), below.end(), by_addr);
    std::sort(above.begin(), above.end(), by_addr);
    LOGP("  inventory around %s (%zu kernel symbols total):\n", hex(pc).c_str(), g_syms.size());
    size_t nb = below.size() > 3 ? below.size() - 3 : 0;
    for (size_t i = nb; i < below.size(); i++)
        LOGP("    below %s size=%#llx %s\n", hex(below[i]->addr).c_str(),
             (unsigned long long)below[i]->size,
             demangle(below[i]->name).substr(0, 60).c_str());
    for (size_t i = 0; i < above.size() && i < 3; i++)
        LOGP("    above %s size=%#llx %s\n", hex(above[i]->addr).c_str(),
             (unsigned long long)above[i]->size,
             demangle(above[i]->name).substr(0, 60).c_str());
}

/* Kernel identity for a device VA: exact symbol, else enclosing symbol, else raw address. */
static std::string kernel_for_pc(uint64_t pc) {
    if (!pc)
        return "<unknown> " + hex(0);
    auto en = g_entry_named.find(pc);
    if (en != g_entry_named.end()) {
        g_hit_exact++;
        return demangle(en->second.first) + " @entry=" + hex(pc) + " desc=" + hex(en->second.second) + " [descriptor+base fit]";
    }
    for (const auto &s : g_syms)
        if (pc == s.addr) {
            g_hit_exact++;
            return demangle(s.name) + " @" + hex(s.addr);
        }
    const Sym *best = nullptr;
    for (const auto &s : g_syms)
        if (s.addr && s.size && pc >= s.addr && pc < s.addr + s.size &&
            (!best || s.addr > best->addr))
            best = &s;
    /* A range hit is only evidence when the symbol actually carries a size; without one the test
     * degenerates into "any symbol below pc", which named unrelated kernels earlier. */
    if (best && best->size)
        return demangle(best->name) + "~range+" + hex(pc - best->addr) + " @" + hex(best->addr);
    g_hit_none++;
    return "codeobj_addr=" + hex(pc) + " (" + std::to_string(g_syms.size()) + " kernel syms loaded)";
}

/* ============== dispatch inventory: what the queue actually ran ======== */

struct DispatchRec {
    uint64_t kernel_object;
    uint32_t grid_x, workgroup_x;
};
static std::vector<DispatchRec> g_disp;

static void scan_ring(hsa_queue_t *q) {
    /* Header decode follows the verified layout of this runtime: packet type at shift 0
     * (hsa.h:2880 HSA_PACKET_HEADER_TYPE = 0, width 8). */
    g_disp.clear();
    char *base = (char *)q->base_address;
    for (uint32_t i = 0; i < q->size && g_disp.size() < 4096; i++) {
        hsa_kernel_dispatch_packet_t *p = (hsa_kernel_dispatch_packet_t *)(base + (size_t)i * 64);
        if ((p->header & 0xff) != HSA_PACKET_TYPE_KERNEL_DISPATCH)
            continue;
        g_disp.push_back({(uint64_t)p->kernel_object, p->grid_size_x, p->workgroup_size_x});
    }
    LOGP("queue ring scan: %zu kernel-dispatch packet(s) visible\n", g_disp.size());
    for (size_t i = 0; i < g_disp.size() && i < 12; i++)
        LOGP("  dispatch[%zu] kernel_object=%s grid=%u wg=%u  -> %s\n", i,
             hex(g_disp[i].kernel_object).c_str(), g_disp[i].grid_x, g_disp[i].workgroup_x,
             kernel_for_pc(g_disp[i].kernel_object).c_str());
}

/* ======================== GPU-visible buffers ========================= */

static void *alloc_locked(size_t bytes, hsa_agent_t agent, void **host_out) {
    /* mmap, not malloc: hsa_amd_memory_lock refuses regions that share a page with unrelated
     * allocations, which arbitrary-size mallocs routinely do. */
    void *h = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (h == MAP_FAILED)
        return nullptr;
    memset(h, 0, bytes);
    void *d = nullptr;
    hsa_status_t s = hsa_amd_memory_lock(h, bytes, &agent, 1, &d);
    if (s != HSA_STATUS_SUCCESS || !d) {
        LOGP("hsa_amd_memory_lock(%zu) -> %s  [GPU would have nowhere to write]\n", bytes, st(s));
        munmap(h, bytes);
        return nullptr;
    }
    *host_out = h;
    return d;
}

/* ===================== queue insertion (HIP-owned) ==================== */

static uint16_t aql_header() {
    /* populate_aql.cpp:37 -- "Header and completion sinal are not set" by the library.
     * This runtime: VENDOR_SPECIFIC==0, BARRIER bit 8, sc_acquire bits 9-10, sc_release 11-12. */
    /* Exactly what the producer library's own test app puts in the header
     * (aqlprofile-src/test/integration/counter.cpp:114). */
    return (uint16_t)(HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE);
}

/* Submission follows the producer library's own working recipe
 * (aqlprofile-src/test/integration/agent.cpp:192-212 Queue::Submit):
 * claim the slot with hsa_queue_add_write_index_relaxed, copy everything but the first dword,
 * release-store the first dword (it carries the packet type, so it is the validity marker), then
 * ring the doorbell with hsa_signal_store_screlease(queue->doorbell_signal, ...).
 * hsa_queue_store_write_index_release() alone did NOT get this runtime's CP to consume the
 * packet (first attempt: read index stayed put for 5 s). */
static hsa_status_t enqueue_pkt(hsa_queue_t *q, const void *pkt64, const char *what, uint64_t *idx) {
    uint64_t r_before = hsa_queue_load_read_index_relaxed(q);
    uint64_t w = hsa_queue_add_write_index_relaxed(q, 1); /* claim slot w, the runtime's own RMW */
    if (w - r_before >= q->size - 1) {
        LOGP("NAMED FINDING: queue %p is full (w=%lu r=%lu size=%u); not writing a slot HIP may "
             "still own, rather than corrupt a queue HIP owns\n",
             (void *)q, (unsigned long)w, (unsigned long)r_before, q->size);
        return HSA_STATUS_ERROR;
    }
    uint32_t *slot = (uint32_t *)((char *)q->base_address + (w % q->size) * 64);
    const uint32_t *src = (const uint32_t *)pkt64;
    memcpy(&slot[1], &src[1], 64 - sizeof(uint32_t));
    /* release-store the header last: the CP treats a nonzero/valid type dword as "packet ready" */
    __atomic_store_n(&slot[0], src[0], __ATOMIC_RELEASE);

    hsa_signal_store_screlease(q->doorbell_signal, (hsa_signal_value_t)(w + 1));
    LOGP("%s packet -> slot %lu (w=%lu r=%lu), doorbell signal %lu rung with %lu\n", what,
         (unsigned long)(w % q->size), (unsigned long)w, (unsigned long)r_before,
         (unsigned long)q->doorbell_signal.handle, (unsigned long)(w + 1));
    if (idx)
        *idx = w;
    return HSA_STATUS_SUCCESS;
}

/* Did the CP consume everything up to and including index `upto`? */
static bool consumed_through(hsa_queue_t *q, uint64_t upto, int ms, uint64_t *last_r) {
    for (int i = 0; i < ms * 10; i++) {
        uint64_t r = hsa_queue_load_read_index_relaxed(q);
        if (last_r)
            *last_r = r;
        if (r > upto)
            return true;
        usleep(100);
    }
    return false;
}

/* Is the queue still alive, and (in-order) did our preceding packet finish?
 * A barrier-and packet with a completion signal is an ordinary AQL packet: the runtime gives it
 * EOP semantics, so its signal firing proves the command processor walked past the vendor PM4 IB
 * we inserted before it.  The queue's in-memory read_index is NOT a reliable progress marker for
 * vendor packets (they carry no EOP of their own). */
static bool probe_alive(hsa_queue_t *q, int ms) {
    hsa_signal_t sig{};
    if (hsa_signal_create(1, 0, nullptr, &sig) != HSA_STATUS_SUCCESS)
        return false;
    hsa_barrier_and_packet_t b{};
    b.header = (uint16_t)((HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
                          (1u << HSA_PACKET_HEADER_BARRIER) |
                          (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                          (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
    b.completion_signal = sig;
    uint64_t idx = 0;
    bool ok = enqueue_pkt(q, &b, "ALIVE-PROBE", &idx) == HSA_STATUS_SUCCESS;
    if (ok) {
        hsa_signal_value_t v = hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_LT, 1,
                                                         (uint64_t)ms * 1000000000ull,
                                                         HSA_WAIT_STATE_BLOCKED);
        ok = v < 1;
        if (!ok)
            LOGP("ALIVE-PROBE signal value=%lld after %d ms -> queue is NOT draining\n",
                 (long long)v, ms);
    }
    hsa_signal_destroy(sig);
    return ok;
}

static bool drain_queue(hsa_queue_t *q, int ms) {
    for (int i = 0; i < ms * 10; i++) {
        if (hsa_queue_load_read_index_relaxed(q) == hsa_queue_load_write_index_relaxed(q))
            return true;
        usleep(100);
    }
    return false;
}

/* =========================== session state =========================== */

struct Session {
    bool armed = false;
    bool armed_confirmed = false;
    hsa_agent_t agent{};
    hsa_queue_t *queue = nullptr;
    hsa_ven_amd_aqlprofile_profile_t prof{};
    hsa_ven_amd_aqlprofile_parameter_t params[4]{};
    void *cmd = nullptr, *cmd_host = nullptr;
    size_t cmd_bytes = 0;
    void *out = nullptr, *out_host = nullptr;
    size_t out_bytes = 8u << 20;
    hsa_signal_t s_start{}, s_stop{};
    uint32_t target_cu = 0, simd_mask = 0xF, se_mask = 0x1;
    uint64_t max_records = 400; /* printed records per SE; all are still counted */
    std::vector<std::vector<uint8_t>> se_data; /* raw tokens, header added at decode time */
    std::vector<uint32_t> se_ids;
    int se_zero_size = 0;
};
static Session G;

/* ========================== decode + print =========================== */

struct DecodeCtx {
    int se_index = 0;
    uint64_t n_wave = 0, n_occ = 0, n_info = 0, n_other = 0, n_zero_dur = 0;
    int64_t rt_freq = 0;
    uint64_t max_dur = 0;
    int64_t n_wrapped = 0;   /* records with end < begin: a decoder/clock artifact, not a kernel */
    std::map<uint64_t, uint64_t> start_pc; /* cu<<16|simd<<8|wave -> kernel entry VA */
    /* The decoder flushes occupancy records in batches, which can land AFTER the wave record of
     * the same wave, so the kernel entry VA cannot be resolved inside the callback.  Waves are
     * buffered and printed once the whole stream has been seen. */
    struct WaveRow {
        uint8_t cu, simd, wave;
        int64_t begin, end;
        uint64_t insts, pc_hint;
    };
    std::vector<WaveRow> rows;
    /* Occupancy arrives as a start/end stream per (cu,simd,wave-slot).  A plain map keyed on the
     * slot is wrong: slot 0 of each SIMD runs dozens of kernels in a row and the last start wins,
     * which is what made every record print the same kernel.  Keep the ordered event list and pair
     * start->end into intervals after the stream is done. */
    struct OccRow {
        int64_t time;
        uint64_t pc;
        uint64_t key;
        bool start;
    };
    std::vector<OccRow> occ_rows;
    std::map<uint64_t, std::vector<std::tuple<int64_t, int64_t, uint64_t>>> intervals;
    /* Let the data say which CU/SIMD the tokens actually claim, instead of assuming the
     * CU we programmed shows up in them. */
    std::map<uint64_t, uint64_t> cu_hist, simd_hist, rectype_hist;
    uint64_t occ_start = 0, occ_end = 0, printed_occ = 0;
};

static uint64_t wkey(uint8_t cu, uint8_t simd, uint8_t wave) {
    return ((uint64_t)cu << 16) | ((uint64_t)simd << 8) | wave;
}

/* rocprof_trace_decoder_parse_data() hands the SAME userdata to the SE-data callback and to the
 * trace callback (source/rocprof_trace_decoder.cpp:114-151 passes cbdata to both), so one struct
 * must serve both.  Passing the iterator alone made the record callback read a SeIter as a
 * DecodeCtx -- that is the segfault this replaces. */
struct ParseCtx {
    std::vector<std::vector<uint8_t>> *bufs;
    size_t i;
    DecodeCtx *dc;
};

static rocprofiler_thread_trace_decoder_status_t trace_cb(
    rocprofiler_thread_trace_decoder_record_type_t id, void *ev, uint64_t n, void *ud) {
    DecodeCtx &c = *(((ParseCtx *)ud)->dc);
    switch (id) {
        case ROCPROFILER_THREAD_TRACE_DECODER_RECORD_GFXIP:
            LOGP("  [se%d] decoded as gfxip=%llu\n", c.se_index, (unsigned long long)(uintptr_t)ev);
            break;
        case ROCPROFILER_THREAD_TRACE_DECODER_RECORD_RT_FREQUENCY:
            c.rt_freq = *(const int64_t *)ev;
            break;
        case ROCPROFILER_THREAD_TRACE_DECODER_RECORD_INFO: {
            auto *in = (const rocprofiler_thread_trace_decoder_info_t *)ev;
            for (uint64_t i = 0; i < n; i++)
                LOGP("  [se%d] INFO %s\n", c.se_index, rocprof_trace_decoder_get_info_string(in[i]));
            c.n_info += n;
            break;
        }
        case ROCPROFILER_THREAD_TRACE_DECODER_RECORD_OCCUPANCY: {
            auto *o = (const rocprofiler_thread_trace_decoder_occupancy_t *)ev;
            for (uint64_t i = 0; i < n; i++) {
                c.n_occ++;
                c.cu_hist[o[i].cu]++;
                c.simd_hist[o[i].simd]++;
                c.occ_rows.push_back({(int64_t)o[i].time, o[i].pc.address,
                                      wkey(o[i].cu, o[i].simd, o[i].wave_id), o[i].start != 0});
                if (o[i].start)
                    c.occ_start++;
                else
                    c.occ_end++;
                if (c.printed_occ < 6) {
                    c.printed_occ++;
                    LOGP("OCC se=%d %s cu=%u simd=%u wave=%u tg=%u me=%u pipe=%u time=%llu "
                           "entry=%s\n",
                           c.se_index, o[i].start ? "START" : "END  ", o[i].cu, o[i].simd,
                           o[i].wave_id, o[i].workgroup_id, o[i].me_id, o[i].pipe_id,
                           (unsigned long long)o[i].time, hex(o[i].pc.address).c_str());
                    fflush(stdout);
                }
            }
            break;
        }
        case ROCPROFILER_THREAD_TRACE_DECODER_RECORD_WAVE: {
            auto *w = (const rocprofiler_thread_trace_decoder_wave_t *)ev;
            for (uint64_t i = 0; i < n; i++) {
                c.n_wave++;
                int64_t dur = w[i].end_time - w[i].begin_time;
                /* Wrapped durations are real here: some records report end < begin, and casting a
                 * negative dur to uint64_t produced max_dur = 1.8e19 in window 20261126-2308 -- a
                 * "longest kernel" of ~380 years. Count them separately and never let them into a
                 * maximum or an aggregate; silently summing them would corrupt every total. */
                if (dur < 0)
                    c.n_wrapped++;
                else if (dur == 0)
                    c.n_zero_dur++;
                if (dur > 0 && (uint64_t)dur > c.max_dur)
                    c.max_dur = (uint64_t)dur;
                DecodeCtx::WaveRow r{};
                r.cu = w[i].cu;
                r.simd = w[i].simd;
                r.wave = w[i].wave_id;
                r.begin = w[i].begin_time;
                r.end = w[i].end_time;
                r.insts = w[i].instructions_size;
                r.pc_hint = w[i].instructions_size ? w[i].instructions_array[0].pc.address : 0;
                c.rows.push_back(r);
            }
            break;
        }
        default:
            c.n_other++;
            c.rectype_hist[(uint64_t)id]++;
            break;
    }
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
}

static rocprofiler_thread_trace_decoder_status_t isa_cb(char *instr, uint64_t *memsize,
                                                        uint64_t *size,
                                                        rocprofiler_thread_trace_decoder_pc_t,
                                                        void *) {
    /* Built with DISABLE_COMGR=ON, so there is no disassembly backend here.  Returning an error
     * is NOT neutral: CodeService::GetInstruction throws on a failed callback
     * (source/rocprof_trace_decoder.cpp:86-87), which aborts the PC walk and leaves every wave
     * with zero instructions.  Serve a placeholder line with the gfx9 instruction width instead;
     * timing records are unaffected, only the text is synthetic. */
    static const char *placeholder = "nop";
    if (instr && size && *size >= 4) {
        memcpy(instr, placeholder, 4);
        if (memsize)
            *memsize = 4;
        *size = 3;
        return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS;
    }
    if (memsize)
        *memsize = 4;
    return ROCPROFILER_THREAD_TRACE_DECODER_STATUS_ERROR_INVALID_ARGUMENT;
}

static uint64_t se_cb(uint8_t **buffer, uint64_t *buffer_size, void *ud) {
    ParseCtx &it = *(ParseCtx *)ud;
    if (it.i >= it.bufs->size()) {
        *buffer = nullptr;
        *buffer_size = 0;
        return 0;
    }
    auto &b = (*it.bufs)[it.i++];
    *buffer = b.data();
    *buffer_size = b.size();
    return *buffer_size;
}

/* The gfx9 software header the decoder dispatches on -- same values the producer library writes
 * for itself: aqlprofile-src/src/core/threadtrace.cpp:77-84. */
static uint64_t make_gfx9_header(uint32_t se, uint32_t cu, uint32_t simd_mask) {
    rocprof_trace_decoder_gfx9_header_t h{};
    h.legacy_version = 0x11;
    h.gfx9_version2 = 4; /* "MI200 or earlier" */
    h.DSIMDM = simd_mask & 0xF;
    h.DCU = cu & 0x1F;
    h.DSA = 0;
    h.SEID = se & 0x3F;
    h.double_buffer = 0;
    return h.raw;
}

static hsa_status_t trace_data_cb(hsa_ven_amd_aqlprofile_info_type_t type,
                                  hsa_ven_amd_aqlprofile_info_data_t *info, void *ud) {
    Session &s = *(Session *)ud;
    if (type != HSA_VEN_AMD_AQLPROFILE_INFO_TRACE_DATA || !info)
        return HSA_STATUS_SUCCESS;
    if (info->trace_data.size == 0) {
        s.se_zero_size++;
        LOGP("  SE sample_id=%u: 0 bytes of tokens\n", info->sample_id);
        return HSA_STATUS_SUCCESS;
    }
    std::vector<uint8_t> buf((const uint8_t *)info->trace_data.ptr,
                             (const uint8_t *)info->trace_data.ptr + info->trace_data.size);
    LOGP("  SE sample_id=%u: %llu B tokens\n", info->sample_id,
         (unsigned long long)info->trace_data.size);
    s.se_data.push_back(std::move(buf));
    s.se_ids.push_back(info->sample_id);
    return HSA_STATUS_SUCCESS;
}

static void hexdump(const char *tag, const uint8_t *p, size_t n) {
    size_t nz = 0;
    for (size_t i = 0; i < n; i++)
        nz += p[i] != 0;
    LOGP("%s: %zu bytes, %zu nonzero\n", tag, n, nz);
    for (size_t i = 0; i < n && i < 64; i += 8) {
        LOGP("  +0x%04zx:", i);
        for (size_t j = i; j < i + 8 && j < n; j++)
            printf(" %02x", p[j]);
        printf("\n");
    }
    fflush(stdout);
}

/* ============================= public API ============================ */

extern "C" void att_init(int se_mask, int target_cu, int simd_mask, unsigned buffer_mb) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (se_mask >= 0) G.se_mask = (uint32_t)se_mask;
    if (target_cu >= 0) G.target_cu = (uint32_t)target_cu;
    if (simd_mask >= 0) G.simd_mask = (uint32_t)simd_mask;
    if (buffer_mb) G.out_bytes = (size_t)buffer_mb << 20;
    if (const char *e = getenv("ATT_MAX_RECORDS"))
        G.max_records = strtoull(e, nullptr, 0);
    LOGP("att_init se_mask=%#x target_cu=%u simd=%#x trace_buffer=%zu MiB (single device, freed at att_end)\n",
         G.se_mask, G.target_cu, G.simd_mask, G.out_bytes >> 20);
}

extern "C" int att_queue_count(void) { return g_nq; }

/* Called from att_begin: everything HIP intends to launch is loaded and relocated by then. */
extern "C" void att_inventory(void) { build_entry_map({}); }

extern "C" int att_begin(int qidx) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (G.armed) {
        LOGP("FAIL(rearm): att_begin called while already armed\n");
        return -1;
    }
    if (g_nq == 0) {
        LOGP("FAIL(no-queue): no HSA queue existed when att_begin ran.  The workload must create "
             "GPU context first (torch.randn(device='cuda')).  We do not create our own queue: a raw "
             "HSA queue outside a HIP context asserts in ROCr (ReleaseQueueMainScratch).\n");
        return -2;
    }
    if (qidx < 0 || qidx >= g_nq)
        qidx = 0;
    G.queue = g_q[qidx].q;
    G.agent = g_q[qidx].agent;
    g_copy_agent = g_q[qidx].agent; /* descriptor fetches for name resolution run on this agent */
    LOGP("queue[%d]=%p (created by HIP) size=%u agent=%lu  kernels=%zu\n", qidx, (void *)G.queue,
         g_q[qidx].size, (unsigned long)G.agent.handle, g_syms.size());

    uint64_t w0 = hsa_queue_load_write_index_relaxed(G.queue);
    uint64_t r0 = hsa_queue_load_read_index_acquire(G.queue);
    LOGP("queue producer check: write=%lu read=%lu %s\n", (unsigned long)w0, (unsigned long)r0,
         w0 == r0 ? "(idle: our insert cannot race HIP's producer index)"
                  : "(NOT idle: HIP still has packets outstanding)");

    hsa_ven_amd_aqlprofile_profile_t probe{};
    probe.agent = G.agent;
    probe.type = HSA_VEN_AMD_AQLPROFILE_EVENT_TYPE_TRACE;
    hsa_ext_amd_aql_pm4_packet_t dummy{};
    hsa_status_t s = hsa_ven_amd_aqlprofile_start(&probe, &dummy);
    G.cmd_bytes = (probe.command_buffer.size + 4095) & ~4095u;
    LOGP("command buffer size query -> %s, %u B (rounded %zu)\n", st(s), probe.command_buffer.size,
         G.cmd_bytes);
    if (s != HSA_STATUS_SUCCESS || G.cmd_bytes == 0) {
        LOGP("FAIL(size-query): aqlprofile could not size the ATT command buffer for this agent\n");
        return -3;
    }

    G.cmd = alloc_locked(G.cmd_bytes, G.agent, &G.cmd_host);
    G.out = alloc_locked(G.out_bytes, G.agent, &G.out_host);
    if (!G.cmd || !G.out) {
        LOGP("FAIL(buffer-alloc): could not get GPU-visible memory for the trace (%zu + %zu B)\n",
             G.cmd_bytes, G.out_bytes);
        return -4;
    }
    LOGP("buffers: cmd=%zu B@%p  trace=%zu MiB@%p (host-locked, single device)\n", G.cmd_bytes,
         G.cmd, G.out_bytes >> 20, G.out);

    G.params[0] = {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, G.se_mask};
    G.params[1] = {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET, G.target_cu};
    G.params[2] = {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION, G.simd_mask};
    G.params[3] = {HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_VM_ID_MASK, 0xFFFF};

    G.prof = {};
    G.prof.agent = G.agent;
    G.prof.type = HSA_VEN_AMD_AQLPROFILE_EVENT_TYPE_TRACE;
    G.prof.parameters = G.params;
    G.prof.parameter_count = 4;
    G.prof.command_buffer.ptr = G.cmd;
    G.prof.command_buffer.size = (uint32_t)G.cmd_bytes;
    G.prof.output_buffer.ptr = G.out;
    G.prof.output_buffer.size = (uint32_t)G.out_bytes;

    hsa_ext_amd_aql_pm4_packet_t sp{}, ep{};
    s = hsa_ven_amd_aqlprofile_start(&G.prof, &sp);
    if (s != HSA_STATUS_SUCCESS) {
        LOGP("FAIL(start-packet): hsa_ven_amd_aqlprofile_start -> %s\n", st(s));
        return -5;
    }
    s = hsa_ven_amd_aqlprofile_stop(&G.prof, &ep);
    if (s != HSA_STATUS_SUCCESS) {
        LOGP("FAIL(stop-packet): hsa_ven_amd_aqlprofile_stop -> %s\n", st(s));
        return -5;
    }
    sp.header = aql_header();
    ep.header = aql_header();
    if (hsa_signal_create(1, 0, nullptr, &G.s_start) != HSA_STATUS_SUCCESS ||
        hsa_signal_create(1, 0, nullptr, &G.s_stop) != HSA_STATUS_SUCCESS) {
        LOGP("FAIL(signal-create): no completion signals available\n");
        return -6;
    }
    sp.completion_signal = G.s_start;
    ep.completion_signal = G.s_stop;
    LOGP("start/stop packets built: header=%#06x  start dw[1..3]=%08x %08x %08x\n", sp.header,
         ((uint32_t *)&sp)[1], ((uint32_t *)&sp)[2], ((uint32_t *)&sp)[3]);

    uint64_t slot_idx = 0;
    s = enqueue_pkt(G.queue, &sp, "START", &slot_idx);
    if (s != HSA_STATUS_SUCCESS)
        return -7;
    hsa_signal_value_t v = hsa_signal_wait_scacquire(G.s_start, HSA_SIGNAL_CONDITION_LT, 1,
                                                     2ull * 1000000000ull, HSA_WAIT_STATE_BLOCKED);
    uint64_t lastr = 0;
    consumed_through(G.queue, slot_idx, 200, &lastr);
    bool alive = v < 1 || probe_alive(G.queue, 5000);
    LOGP("START packet: completion signal=%lld read_index=%llu (write would be %lu) queue-alive=%d\n",
         (long long)v, (unsigned long long)lastr, (unsigned long)(slot_idx + 1), (int)alive);
    if (!alive) {
        LOGP("NAMED FINDING: the START packet was written into a HIP-owned queue and the doorbell "
             "rung, but the queue stopped draining behind it -- the command processor will not "
             "execute a vendor PM4 IB packet submitted this way.  Thread trace is NOT confirmed "
             "armed; the workload runs anyway so the buffer state is still readable at att_end.\n");
        G.armed = true; /* dump path still worth running: did the GPU write anything at all? */
        G.armed_confirmed = false;
        return -8;
    }
    G.armed_confirmed = true;
    G.armed = true;
    G.se_data.clear();
    G.se_ids.clear();
    G.se_zero_size = 0;
    LOGP("ARMED: cu=%u simd=%#x se_mask=%#x vmid=0xffff buffer=%zu MiB -- launch kernels now\n",
         G.target_cu, G.simd_mask, G.se_mask, G.out_bytes >> 20);
    return 0;
}

extern "C" int att_end(const char *tag) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("\n================================================================\n");
    LOGP("=== ATT session '%s': stop, flush, decode ===\n", tag ? tag : "(untagged)");
    printf("================================================================\n");
    /* Every code object the traced phase ran is loaded by now (torch loads lazily on first use), so
     * the descriptor -> entry-VA name map can be built from here on. */
    if (!G.armed) {
        LOGP("FAIL(not-armed): att_end ran without a successful att_begin.  Zero records here is an "
             "instrument failure, NOT a workload result.\n");
        return -1;
    }
    if (!G.armed_confirmed)
        LOGP("WARN: att_begin could not confirm the START packet executed; results below describe "
             "whatever the GPU happened to write.\n");
    scan_ring(G.queue);

    hsa_ext_amd_aql_pm4_packet_t ep{};
    hsa_status_t s = hsa_ven_amd_aqlprofile_stop(&G.prof, &ep);
    if (s != HSA_STATUS_SUCCESS) {
        LOGP("FAIL(stop-regen): hsa_ven_amd_aqlprofile_stop -> %s\n", st(s));
        return -2;
    }
    ep.header = aql_header();
    ep.completion_signal = G.s_stop;
    uint64_t slot_idx = 0;
    s = enqueue_pkt(G.queue, &ep, "STOP", &slot_idx);
    if (s != HSA_STATUS_SUCCESS)
        return -3;
    hsa_signal_value_t v = hsa_signal_wait_scacquire(G.s_stop, HSA_SIGNAL_CONDITION_LT, 1,
                                                     2ull * 1000000000ull, HSA_WAIT_STATE_BLOCKED);
    uint64_t lastr = 0;
    bool drained = v < 1 || probe_alive(G.queue, 10000);
    LOGP("STOP packet: completion signal=%lld read_index=%llu (needed > %lu)\n", (long long)v,
         (unsigned long long)lastr, (unsigned long)slot_idx);
    LOGP("stop packet: signal=%lld queue-drained-behind-it=%d %s\n", (long long)v, (int)drained,
         drained ? "(trace flushed)" : "(STOP packet may not have run - buffer may be empty for a "
                                    "reason other than 'no kernels')");
    G.armed = false;

    s = hsa_ven_amd_aqlprofile_iterate_data(&G.prof, trace_data_cb, &G);
    LOGP("iterate_data -> %s; %zu SE buffer(s), %d reported 0 bytes\n", st(s), G.se_data.size(),
         G.se_zero_size);
    if (G.se_data.empty()) {
        LOGP("CAPTURE OR SCAN IS WRONG: iterate_data returned NO SE buffers.  This is not 'the "
             "workload ran no kernels'.  Current settings: se_mask=%#x (MI60 has 4 SEs), "
             "target_cu=%u, simd=%#x, buffer=%zu B, queue=%p.\n",
             G.se_mask, G.target_cu, G.simd_mask, G.out_bytes, (void *)G.queue);
        hexdump("  raw trace buffer head", (const uint8_t *)G.out_host, 64);
    }

    uint64_t total_waves = 0, total_nz_dur = 0, max_dur = 0;
    for (size_t i = 0; i < G.se_data.size(); i++) {
        /* Pass 1 exists because the decoder only builds a wave record when the CU field written
         * into the token by the hardware equals the header's DCU.  Measured on this box: with
         * COMPUTE_UNIT_TARGET=0 the tokens carry CU 1..15 (all 15 CUs of the traced SE), so a
         * header DCU of 0 stitches zero waves.  Rather than hard-code an offset, pass 1 reads the
         * CU values out of the data and pass 2 re-decodes with DCU set to the busiest one. */
        std::vector<std::vector<uint8_t>> probe_buf;
        {
            std::vector<uint8_t> with_hdr(sizeof(uint64_t) + G.se_data[i].size());
            uint64_t hdr = make_gfx9_header(G.se_ids[i], 31, G.simd_mask); /* 31: matches no token */
            memcpy(with_hdr.data(), &hdr, sizeof hdr);
            memcpy(with_hdr.data() + sizeof hdr, G.se_data[i].data(), G.se_data[i].size());
            probe_buf.push_back(std::move(with_hdr));
        }
        DecodeCtx pc1;
        pc1.se_index = (int)G.se_ids[i];
        ParseCtx pctx{&probe_buf, 0, &pc1};
        rocprof_trace_decoder_parse_data(se_cb, trace_cb, isa_cb, &pctx);
        int best_cu = -1;
        uint64_t best_n = 0;
        for (auto &kv : pc1.cu_hist)
            if (kv.second > best_n) {
                best_n = kv.second;
                best_cu = (int)kv.first;
            }
        LOGP("SE %u pass 1: %llu occupancy events over %zu CU(s); busiest CU %d with %llu events\n",
             G.se_ids[i], (unsigned long long)pc1.n_occ, pc1.cu_hist.size(), best_cu,
             (unsigned long long)best_n);
        if (best_cu < 0) {
            LOGP("CAPTURE OR SCAN IS WRONG for SE %u: no occupancy events at all.\n", G.se_ids[i]);
            continue;
        }
        std::vector<std::vector<uint8_t>> one_buf;
        {
            std::vector<uint8_t> with_hdr(sizeof(uint64_t) + G.se_data[i].size());
            uint64_t hdr = make_gfx9_header(G.se_ids[i], (uint32_t)best_cu, G.simd_mask);
            memcpy(with_hdr.data(), &hdr, sizeof hdr);
            memcpy(with_hdr.data() + sizeof hdr, G.se_data[i].data(), G.se_data[i].size());
            LOGP("SE %u pass 2: header=%s legacy_version=%llu gfx9_version2=%llu DSIMDM=%#llx "
                 "DCU=%llu SEID=%llu\n",
                 G.se_ids[i], hex(hdr).c_str(), (unsigned long long)(hdr & 0x1FFF),
                 (unsigned long long)((hdr >> 13) & 0x7), (unsigned long long)((hdr >> 16) & 0xF),
                 (unsigned long long)((hdr >> 20) & 0x1F), (unsigned long long)((hdr >> 25) & 0x3F));
            one_buf.push_back(std::move(with_hdr));
        }
        size_t nz = 0;
        for (size_t j = 8; j < one_buf[0].size(); j++)
            nz += one_buf[0][j] != 0;
        LOGP("--- SE %u: %zu B total, %zu nonzero token bytes ---", G.se_ids[i],
             one_buf[0].size(), nz);
        printf("\n");
        if (nz == 0) {
            LOGP("CAPTURE OR SCAN IS WRONG for SE %u: the hardware wrote ZERO tokens although the "
                 "START packet completed.  Most likely the traced work ran on another CU "
                 "(target_cu=%u) or another shader-engine array (se_mask=%#x).\n",
                 G.se_ids[i], G.target_cu, G.se_mask);
            continue;
        }
        DecodeCtx dc;
        dc.se_index = (int)G.se_ids[i];
        dc.printed_occ = 1e9; /* occupancy already shown by pass 1 */
        ParseCtx pc{&one_buf, 0, &dc};
        rocprofiler_thread_trace_decoder_status_t ds =
            rocprof_trace_decoder_parse_data(se_cb, trace_cb, isa_cb, &pc);
        LOGP("SE %u: decoder status=%d(%s) waves=%llu occupancy=%llu info=%llu other-records=%llu "
             "zero-duration=%llu max_dur=%llu rt_freq=%lld\n",
             G.se_ids[i], (int)ds,
             ds == ROCPROFILER_THREAD_TRACE_DECODER_STATUS_SUCCESS ? "SUCCESS" : "ERROR",
             (unsigned long long)dc.n_wave, (unsigned long long)dc.n_occ,
             (unsigned long long)dc.n_info, (unsigned long long)dc.n_other,
             (unsigned long long)dc.n_zero_dur, (unsigned long long)dc.max_dur,
             (long long)dc.rt_freq);
        {
            std::string cus, sims, rts;
            for (auto &kv : dc.cu_hist)
                cus += " cu" + std::to_string(kv.first) + ":" + std::to_string(kv.second);
            for (auto &kv : dc.simd_hist)
                sims += " simd" + std::to_string(kv.first) + ":" + std::to_string(kv.second);
            for (auto &kv : dc.rectype_hist)
                rts += " type" + std::to_string(kv.first) + ":" + std::to_string(kv.second);
            LOGP("SE %u occupancy start=%llu end=%llu; CU histogram:%s; SIMD:%s\n", G.se_ids[i],
                 (unsigned long long)dc.occ_start, (unsigned long long)dc.occ_end, cus.c_str(),
                 sims.c_str());
            LOGP("SE %u unhandled record types:%s\n", G.se_ids[i], rts.c_str());
            if (dc.n_wave == 0 && dc.occ_start > 0)
                LOGP("SE %u: %llu wave-START occupancy events but 0 wave records -> the decoder "
                     "created no wave slots for them.  It only builds a wave when the token's CU "
                     "field equals the header's DCU (%u) and shader array 0; the CU field in this "
                     "box's tokens is what the CU histogram above says.\n",
                     G.se_ids[i], (unsigned long long)dc.occ_start, G.target_cu);
        }
        /* Pair the occupancy stream into [start,end,entry-VA] intervals per wave slot, then match
         * each decoded wave to the interval that contains it. */
        {
            std::map<uint64_t, std::vector<std::pair<int64_t, uint64_t>>> open;
            for (auto &o : dc.occ_rows) {
                if (o.start) {
                    open[o.key].push_back({o.time, o.pc});
                } else if (!open[o.key].empty()) {
                    auto b = open[o.key].front();
                    open[o.key].erase(open[o.key].begin());
                    dc.intervals[o.key].emplace_back(b.first, o.time, b.second);
                }
            }
        }
        /* Resolve the entry VA of every wave first; the name map is then built for exactly those
         * VAs, which keeps the descriptor scan bounded by the trace instead of by the inventory. */
        std::vector<uint64_t> row_pc(dc.rows.size(), 0);
        std::vector<uint64_t> pcs;
        for (size_t ri = 0; ri < dc.rows.size(); ri++) {
            auto &r = dc.rows[ri];
            auto iv = dc.intervals.find(wkey(r.cu, r.simd, r.wave));
            uint64_t pc = 0;
            if (iv != dc.intervals.end()) {
                for (auto &t : iv->second)
                    if (r.begin >= std::get<0>(t) && r.begin <= std::get<1>(t)) {
                        pc = std::get<2>(t);
                        break;
                    }
                if (!pc && !iv->second.empty())
                    pc = std::get<2>(iv->second.back());
            }
            if (!pc)
                pc = r.pc_hint;
            row_pc[ri] = pc;
            if (pc)
                pcs.push_back(pc);
        }
        build_entry_map(pcs);
        uint64_t printed = 0;
        const uint64_t max_print = G.max_records;
        for (size_t ri = 0; ri < dc.rows.size(); ri++) {
            auto &r = dc.rows[ri];
            int64_t dur = r.end - r.begin;
            uint64_t pc = row_pc[ri];
            size_t he = g_hit_exact, hr = g_hit_range, hn = g_hit_none;
            std::string kn = kernel_for_pc(pc);
            if ((g_hit_range != hr || g_hit_none != hn) && !g_probe_pc)
                g_probe_pc = pc;
            /* Aggregate EVERY wave, not just the printed ones. In window 20261126-2308 the log counted
             * 32,399 wave records but printed ~340 per rank, and a report parsing the printed rows
             * reported shares of 96% as if it had seen the census. Aggregating here makes the print cap
             * a readability device instead of a measurement limit. */
            if (pc)
            {
                auto &ag = g_agg[pc];
                if (ag.name.empty())
                    ag.name = kn;
                ag.iv.push_back({r.begin, r.end});
                if (r.end > r.begin)
                    ag.waves++;
            }
            if (printed++ < max_print)
                LOGP("RECORD se=%u cu=%u simd=%u wave=%u begin=%lld end=%lld dur=%lld "
                       "insts=%llu entry=%s kernel=%s\n",
                       G.se_ids[i], r.cu, r.simd, r.wave, (long long)r.begin, (long long)r.end,
                       (long long)dur, (unsigned long long)r.insts, hex(pc).c_str(), kn.c_str());
            else if ((printed - max_print) % 200 == 0)
                LOGP("... %llu more records not printed (ATT_MAX_RECORDS)\n",
                       (unsigned long long)(printed - max_print));
        }
        fflush(stdout);
        if (dc.n_wave)
            g_se_with_records.insert(G.se_ids[i]);
        g_wrapped += dc.n_wrapped;
        total_waves += dc.n_wave;
        total_nz_dur += dc.n_wave - dc.n_zero_dur;
        max_dur = std::max(max_dur, dc.max_dur);
        if (dc.n_wave == 0) {
            LOGP("SE %u decoded to ZERO wave records despite %zu nonzero token bytes: the decoder "
                 "did not recognise this token stream (do not read this as 'no kernels').\n",
                 G.se_ids[i], nz);
            hexdump("  raw head", one_buf[0].data(), 64);
        }
    }
    LOGP("kernel-identity resolution: %llu exact symbol hit(s), %llu enclosing-range hit(s), "
         "%llu unresolved\n",
         (unsigned long long)g_hit_exact, (unsigned long long)g_hit_range,
         (unsigned long long)g_hit_none);
    if (g_hit_range || g_hit_none)
        dump_neighbours(g_probe_pc ? g_probe_pc : 0);
    /* ---- per-kernel device time, aggregated over every wave (see AggKernel notes) ---- */
    if (!g_agg.empty())
    {
        const double ghz = getenv("ATT_GHZ") ? atof(getenv("ATT_GHZ")) : 1.725;
        const double t_per_us = ghz * 1000.0;   /* gfx clock ticks per microsecond, at the STATED clock */
        const double gap_us = getenv("ATT_AGG_GAP_US") ? atof(getenv("ATT_AGG_GAP_US")) : 3.0;
        const int64_t gap = (int64_t)(gap_us * t_per_us);
        int64_t total_span = 0;
        for (auto &kv : g_agg)
        {
            auto &a = kv.second;
            std::sort(a.iv.begin(), a.iv.end());
            a.launches = 0;
            a.span_ticks = 0;
            /* Cluster on WAVE-START proximity, not interval overlap. Overlap merging joins distinct
             * launches: on a 40-replay toy graph it reported launches=6, silently folding 34 launches of
             * the same kernel into a single long span. Waves belonging to one launch begin within a few
             * microseconds of each other, so `begin <= this_launch_begin + gap` is the join test and the
             * span is min(begin)..max(end) over that group. */
            bool open = false;
            int64_t lo = 0, hi = 0;
            for (const auto &p : a.iv)
            {
                if (!open)
                {
                    lo = p.first; hi = p.second; open = true;
                }
                else if (p.first <= lo + gap)
                {
                    if (p.second > hi)
                        hi = p.second;
                }
                else
                {
                    if (hi > lo) { a.launches++; a.span_ticks += (hi - lo); }
                    lo = p.first; hi = p.second;
                }
            }
            if (open && hi > lo) { a.launches++; a.span_ticks += (hi - lo); }
            total_span += a.span_ticks;
        }
        LOGP("AGG per-kernel device time: launches clustered on wave-start proximity (gap=%.0f us), "
             "per-launch spans not summed waves, clock=%.3f GHz (STATED: ticks are meaningless "
             "without it)\n", gap_us, ghz);
        std::vector<std::pair<int64_t, const AggKernel *>> rank;
        for (const auto &kv : g_agg)
            if (kv.second.span_ticks > 0)
                rank.push_back({kv.second.span_ticks, &kv.second});
        std::sort(rank.begin(), rank.end(),
                  [](const std::pair<int64_t, const AggKernel *> &x,
                     const std::pair<int64_t, const AggKernel *> &y) { return x.first > y.first; });
        size_t shown = 0;
        for (const auto &e : rank)
        {
            if (shown >= 25)
            {
                LOGP("AGG ... %zu further kernels below the top-25 cut\n", rank.size() - shown);
                break;
            }
            LOGP("AGG %s launches=%llu waves=%llu span_us=%.1f share=%.1f%%\n", e.second->name.c_str(),
                 (unsigned long long)e.second->launches, (unsigned long long)e.second->waves,
                 (double)e.first / t_per_us, total_span ? 100.0 * e.first / total_span : 0.0);
            shown++;
        }
        /* Coverage FIRST: a census that traced one SE of sixteen or truncated at 99% must not read as a
         * complete accounting, and "10x off the floor" is exactly the kind of number that makes a partial
         * capture look like a discovery. */
        LOGP("AGG COVERAGE kernels=%zu distinct_SEs=%zu waves_aggregated=%llu wrapped_durations=%lld "
             "span_total_us=%.1f (divide by traced step count for per-step cost)\n",
             g_agg.size(), g_se_with_records.size(),
             (unsigned long long)[&] { uint64_t s = 0; for (auto &kv : g_agg) s += kv.second.waves; return s; }(),
             (long long)g_wrapped, (double)total_span / t_per_us);
        g_agg.clear();
        g_se_with_records.clear();
        g_wrapped = 0;
    }

    /* Fill, not just capacity. A span whose trace data reached the end of the buffer yields FEWER
     * records than the traced steps imply, and without this line that reads as "the step got cheaper"
     * rather than "the capture was truncated" -- the same silent-zero class of defect that has distorted
     * every other instrument on this box. Scan for the highest written byte instead of trusting a
     * producer index we do not own; 32 MB of reads is milliseconds next to a window. */
    if (G.out_host && G.out_bytes >= 8)
    {
        const uint64_t *w = (const uint64_t *)G.out_host;
        size_t nw = G.out_bytes / 8, hi = 0;
        for (size_t i = nw; i-- > 0;)
            if (w[i]) { hi = (i + 1) * 8; break; }
        unsigned pct = (unsigned)(hi * 100 / G.out_bytes);
        LOGP("BUFFER FILL: %llu B written of %zu MiB = %u%%\n",
             (unsigned long long)hi, G.out_bytes >> 20, pct);
        if (pct >= 92)
            LOGP("TRUNCATION RISK: trace data reached %u%% of the buffer. Records past this point are "
                 "MISSING, so per-kernel totals from this span are LOWER BOUNDS, not measurements. "
                 "Raise ATT_BUFFER_MB or shorten the span before quoting a number.\n", pct);
    }

    LOGP("TOTALS: %llu wave record(s), %llu with nonzero duration, longest=%llu gfx-clock units\n",
         (unsigned long long)total_waves, (unsigned long long)total_nz_dur,
         (unsigned long long)max_dur);
    if (total_nz_dur == 0)
        LOGP("GATE CONTENT: none.  See the named reasons above.\n");

    if (G.s_start.handle) { hsa_signal_destroy(G.s_start); G.s_start = {}; }
    if (G.s_stop.handle) { hsa_signal_destroy(G.s_stop); G.s_stop = {}; }
    if (G.cmd) {
        hsa_amd_memory_unlock(G.cmd_host);
        munmap(G.cmd_host, G.cmd_bytes);
        G.cmd = G.cmd_host = nullptr;
    }
    if (G.out) {
        hsa_amd_memory_unlock(G.out_host);
        munmap(G.out_host, G.out_bytes);
        G.out = G.out_host = nullptr;
    }
    G.se_data.clear();
    G.se_ids.clear();
    LOGP("trace buffers freed (%zu MiB returned to the process)\n", G.out_bytes >> 20);
    return 0;
}
