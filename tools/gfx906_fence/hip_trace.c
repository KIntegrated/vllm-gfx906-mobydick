
// gfx906-hip-trace: where does HOST time go in a HIP process?
//
// Why this exists: on this box kernel-level GPU tracing is unavailable through
// rocprofiler-sdk (it collects zero records here, see
// docs/gfx906/glm53-flash.md), and the step timer can only say
// "the step took N ms of host time" -- which is exactly the number that misled us
// (150 ms read as GPU time, then 34 ms read as a 4.4x win while throughput moved 18%).
// This shim needs no profiler, no rocprofiler and no privilege: it interposes the HIP
// entry points that cost host time and reports counts, means and maxima. It answers,
// directly, "a graph replay is ONE launch, so what is the host spending 150 ms on?"
//
// Usage:
//   LD_PRELOAD=/path/to/libgfx906_hip_trace.so \
//   GFX906_HIP_TRACE_EVERY=2000 GFX906_HIP_TRACE_FILE=/tmp/hiptrace.txt <cmd>
// Stats print every N launches and once at exit. Never wrap a measurement you care
// about without checking the counts: an interposed-symbol miss shows as n=0.
#define _GNU_SOURCE
#include <stdio.h>
#include <fcntl.h>
#include <errno.h>
#include <unistd.h>
#include <sys/types.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>
#include <time.h>
#include <stdatomic.h>
#include <pthread.h>
#include <unistd.h>
#include <hip/hip_runtime_api.h>

enum { CAT_LAUNCH, CAT_GRAPH_LAUNCH, CAT_SYNC, CAT_MEMCPY, CAT_MEMSET, CAT_EVENT, CAT_N };
static const char *CATNAMES[CAT_N] =
    {"launch", "graph_launch", "sync", "memcpy", "memset", "event"};

/* Kernel-name census. WHY: the 20261123-0239 window measured 555,724 eager launches per
 * rank (~1,111 per decode step) inside a step that cudagraph stats insist is FULL-graphed.
 * Counts without names cannot answer "which 1,111 kernels", so the shim learns the name of
 * each distinct function pointer exactly once (dladdr) and then only hits a table.
 * Off by default: dladdr under LD_PRELOAD costs more than the ~1 us launch it measures, so
 * a census run and a timing run are DIFFERENT runs. Never quote launch timings from a census
 * pass -- that is the same self-inflicted confound as the 16 KB profiler stub.
 */
static _Atomic unsigned long long cnt[CAT_N];
static _Atomic unsigned long long tot[CAT_N];
static _Atomic unsigned long long mx[CAT_N];

/* Per-call samples, so the report can state percentiles rather than only means.
 * WHY THIS EXISTS AND NOT JUST TOTALS: a total needs a denominator (how many steps?)
 * and every denominator on this box has been a trap -- ms/step must never be divided by
 * acceptance length to invent a throughput, and the shim cannot know the step count.
 * A percentile per call category needs no denominator: "the median hipGraphLaunch
 * blocked 140 ms" is a complete statement about host behaviour on its own.
 * Capped: past CAP the counts stay exact and only sampling stops, and the dump says so.
 */
#define GFX906_HIP_TRACE_CAP 100000
static double *samples[CAT_N];
static _Atomic unsigned long long nsamp[CAT_N];
static pthread_mutex_t samp_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic unsigned long long since;
static long long report_every = 0;
static FILE *out = NULL;
static int inited = 0;

#define CEN_MAX 512
typedef struct { const void *p; const char *name; unsigned long long n; } cen_t;
static cen_t cen[CEN_MAX];
static _Atomic unsigned cen_count;
static _Atomic unsigned long long cen_overflow;
static int census_on = 0;
static pthread_mutex_t cen_lock = PTHREAD_MUTEX_INITIALIZER;

static void census(const void *p) {
    if (!census_on || !p) return;
    pthread_mutex_lock(&cen_lock);
    unsigned n = atomic_load(&cen_count);
    for (unsigned i = 0; i < n; ++i) {
        if (cen[i].p == p) { cen[i].n++; pthread_mutex_unlock(&cen_lock); return; }
    }
    if (n < CEN_MAX) {
        Dl_info di; const char *nm = NULL;
        if (dladdr(p, &di) && di.dli_sname) nm = di.dli_sname;
        cen[n].p = p;
        cen[n].name = nm ? nm : "(unresolved)";
        cen[n].n = 1;
        atomic_store(&cen_count, n + 1);
    } else {
        atomic_fetch_add(&cen_overflow, 1ULL);
    }
    pthread_mutex_unlock(&cen_lock);
}

static void dump_census(void) {
    unsigned n = atomic_load(&cen_count);
    if (!n) return;
    unsigned order[CEN_MAX];
    for (unsigned i = 0; i < n; ++i) order[i] = i;
    for (unsigned i = 0; i < n; ++i)          /* n<=512, insertion-ish sort is fine here */
        for (unsigned j = i + 1; j < n; ++j)
            if (cen[order[j]].n > cen[order[i]].n) { unsigned t = order[i]; order[i] = order[j]; order[j] = t; }
    fprintf(out, "  census (%u distinct functions%s):\n", n,
            atomic_load(&cen_overflow) ? ", overflowed -- tail not counted" : "");
    for (unsigned i = 0; i < n && i < 12; ++i)
        fprintf(out, "    %-9llu  %.90s\n", cen[order[i]].n, cen[order[i]].name);
}


static int graphs_on = -1;
static char out_path[4096];

/* Segment timer lives further down; declared here because init() reads its env and the
 * instantiate wrappers call into it. */
static int seg_on;
static int seg_every;
static int seg_min_nodes;
static double seg_tol;
static hipGraphExec_t seg_instrument(hipGraph_t g, size_t n_kern);
static void seg_maybe_start_sampler(void);   /* set in init(); declared here because init() is above */

static long long now_ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}
static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double pct(int c, double q) {
    unsigned long long n = atomic_load(&nsamp[c]);
    if (!n || !samples[c]) return 0.0;
    if (n > GFX906_HIP_TRACE_CAP) n = GFX906_HIP_TRACE_CAP;
    double *tmp = malloc(sizeof(double) * (size_t)n);
    if (!tmp) return 0.0;
    memcpy(tmp, samples[c], sizeof(double) * (size_t)n);
    qsort(tmp, (size_t)n, sizeof(double), cmpd);
    double v = tmp[(size_t)(q * (double)(n - 1))];
    free(tmp);
    return v;
}

static void note(int c, long long dt) {
    atomic_fetch_add(&cnt[c], 1ULL);
    atomic_fetch_add(&tot[c], (unsigned long long)dt);
    if (!samples[c]) {
        pthread_mutex_lock(&samp_lock);
        if (!samples[c]) samples[c] = malloc(sizeof(double) * GFX906_HIP_TRACE_CAP);
        pthread_mutex_unlock(&samp_lock);
    }
    if (samples[c]) {
        unsigned long long i = atomic_fetch_add(&nsamp[c], 1ULL);
        if (i < GFX906_HIP_TRACE_CAP) samples[c][i] = (double)dt;
    }
    unsigned long long p = atomic_load(&mx[c]);
    while ((unsigned long long)dt > p &&
           !atomic_compare_exchange_weak(&mx[c], &p, (unsigned long long)dt)) {}
}
static pthread_mutex_t dump_lock = PTHREAD_MUTEX_INITIALIZER;
static long report_every_sec = 0;
static void dump(const char *why);

/* vLLM teardown does not guarantee a clean exit, and a tracer whose numbers only appear
 * in an atexit handler loses the whole run exactly when the run went wrong. So the shim
 * also dumps on a timer from its own thread. */
static void *ticker(void *arg) {
    (void)arg;
    long sec = report_every_sec > 0 ? report_every_sec : 30;
    for (;;) {
        sleep((unsigned)sec);
        dump("tick");
    }
    return NULL;
}

static void dump(const char *why) {
    pthread_mutex_lock(&dump_lock);
    if (!out) { pthread_mutex_unlock(&dump_lock); return; }
    {
        char ts[40]; struct timespec t; clock_gettime(CLOCK_REALTIME, &t);
        struct tm tmv; localtime_r(&t.tv_sec, &tmv);
        strftime(ts, sizeof(ts), "%H:%M:%S", &tmv);
        fprintf(out, "[hip-trace] %s at %s\n", why, ts);
    }
    for (int i = 0; i < CAT_N; ++i) {
        unsigned long long c = atomic_load(&cnt[i]);
        if (!c) continue;
        unsigned long long t = atomic_load(&tot[i]);
        unsigned long long s = atomic_load(&nsamp[i]);
        fprintf(out,
                "  %-13s n=%-9llu total=%9.1f ms mean=%8.2f us "
                "p50=%8.2f us p90=%9.2f us p99=%9.2f us max=%9.2f us%s\n",
                CATNAMES[i], c, t / 1e6, (double)t / (double)c / 1e3,
                pct(i, 0.50) / 1e3, pct(i, 0.90) / 1e3, pct(i, 0.99) / 1e3,
                atomic_load(&mx[i]) / 1e3,
                s > GFX906_HIP_TRACE_CAP ? " (percentiles from first 100k calls)" : "");
    }
    if (census_on) dump_census();
    fflush(out);
    pthread_mutex_unlock(&dump_lock);
}
static void init(void);
__attribute__((destructor)) static void fini(void) { dump("final"); }
/* Open the file when the library loads, not on first HIP call: if a rank dies before any
 * HIP call, its trace file still exists and says so, instead of being silently absent --
 * and it makes %p substitution testable without a GPU. */
__attribute__((constructor)) static void boot(void) { init(); }
static void init(void) {
    if (inited) return;
    inited = 1;
    const char *e = getenv("GFX906_HIP_TRACE_EVERY");
    report_every = e ? atoll(e) : 0;
    const char *p = getenv("GFX906_HIP_TRACE_FILE");
    if (p && *p) {
        /* %p -> pid. A TP8 boot has eight worker ranks all inheriting the same env, and a
         * single path would have them truncating each other's traces (mode is "w"). */
        char path[4096];
        const char *at = strstr(p, "%p");
        if (at) {
            size_t pre = (size_t)(at - p);
            if (pre > sizeof(path) - 32) pre = sizeof(path) - 32;
            memcpy(path, p, pre);
            snprintf(path + pre, sizeof(path) - pre, "%d%s", (int)getpid(), at + 2);
        } else {
            snprintf(path, sizeof(path), "%s", p);
        }
        snprintf(out_path, sizeof(out_path), "%s", path);
        /* APPEND, not "w". A torch process forks children (resource tracker, work
         * subprocesses) that load this shim too, and each one running init() with mode "w"
         * TRUNCATED whatever the parent had already written -- which is what looked like a
         * stats writer clobbering the graph-inventory header record, and is also how a trace
         * can lose its first records while still ending with a clean "final" dump. A header
         * is written only when the file is newly created. */
        out = fopen(path, "a");
        if (out) {
            /* Unbuffered: two writers on one trace file (the periodic stats dump and the graph
             * inventory), plus forked children that inherit the stdio buffer, mean a buffered
             * stream can flush at a stale offset onto someone else's record. */
            setvbuf(out, NULL, _IONBF, 0);
            /* Every process writes its own header. Not "only when the file is new": a
             * reused path then carries no header at all, and the report parser (and the gate
             * that checks it) keys off that line to know which run it is looking at. With
             * append semantics, N processes means N headers -- which is the truth. */
            fprintf(out, "# hip-trace pid=%d path=%s\n", (int)getpid(), path);
            fflush(out);
        }
    }
    const char *cz = getenv("GFX906_HIP_TRACE_CENSUS");
    census_on = cz && cz[0] == '1';
    const char *gi = getenv("GFX906_HIP_TRACE_GRAPHS");
    graphs_on = (gi && gi[0] == '1') ? 1 : 0;
    const char *sg = getenv("GFX906_HIP_TRACE_SEG");
    seg_on = (sg && sg[0] == '1') ? 1 : 0;
    const char *se = getenv("GFX906_HIP_TRACE_SEG_EVERY");
    if (se) { int v = atoi(se); if (v > 0) seg_every = v; }
    const char *sm = getenv("GFX906_HIP_TRACE_SEG_MIN");
    if (sm) { int v = atoi(sm); if (v > 0) seg_min_nodes = v; }
    const char *st = getenv("GFX906_HIP_TRACE_SEG_TOL");
    if (st) { double v = atof(st); if (v > 0 && v < 1) seg_tol = v; }
    const char *es = getenv("GFX906_HIP_TRACE_EVERYSEC");
    report_every_sec = es ? atol(es) : 30;
    if (report_every_sec > 0 && out) {
        pthread_t th;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        pthread_create(&th, &at, ticker, NULL);
        pthread_attr_destroy(&at);
    }
}
static void after_launch(void) {
    if (report_every &&
        atomic_fetch_add(&since, 1ULL) % (unsigned long long)report_every
        == (unsigned long long)report_every - 1) dump("periodic");
}

/* Resolve on first use; a miss returns the real symbol's absence, not a crash.
 *
 * ROCm 7.14 + PyTorch: libtorch_hip.so dlopens libamdhip64.so with RTLD_LOCAL,
 * so dlsym(RTLD_NEXT, ...) cannot see its symbols (verified: returns NULL).
 * Fix: dlopen the HIP runtime explicitly (RTLD_NOLOAD so we attach to the
 * already-loaded copy) and dlsym on that handle. Try RTLD_NEXT first for
 * statically-linked cases, then the explicit handle. */
static void *hip_handle(void) {
    static void *h = NULL;
    static int tried = 0;
    if (tried) return h;
    tried = 1;
    const char *paths[] = {
        "libamdhip64.so.7",
        "/opt/rocm/lib/libamdhip64.so.7",
        "/opt/rocm/core-7.14/lib/libamdhip64.so.7",
        "/usr/lib/x86_64-linux-gnu/libamdhip64.so.7",
        NULL,
    };
    for (int i = 0; paths[i]; i++) {
        h = dlopen(paths[i], RTLD_NOW | RTLD_NOLOAD | RTLD_LOCAL);
        if (h) break;
    }
    if (!h) {
        /* Last resort: load it ourselves (RTLD_LOCAL keeps our interposition
         * intact for subsequently-loaded libraries). */
        for (int i = 0; paths[i]; i++) {
            h = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
            if (h) break;
        }
    }
    return h;
}

#define WRAP(ret, sym, params, call)                                                 \
    typedef ret (*fn_t_##sym) params;                                                \
    static fn_t_##sym real_##sym = NULL;                                             \
    ret sym params {                                                                 \
        if (!real_##sym) {                                                           \
            real_##sym = (fn_t_##sym)dlsym(RTLD_NEXT, #sym);                         \
            if (!real_##sym) {                                                       \
                void *hh = hip_handle();                                             \
                if (hh) real_##sym = (fn_t_##sym)dlsym(hh, #sym);                    \
            }                                                                        \
            if (!real_##sym) return (call);                                          \
        }                                                                            \
        init();

WRAP(hipError_t, hipGraphLaunch, (hipGraphExec_t g, hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    /* Which exec handle is actually being replayed? This is what proved the segmenter's clone was
     * NOT the graph torch replays: the sampler reported hipErrorInvalidHandle on every event
     * ("never recorded"), which is only explainable by our instrumented copy sitting unused. A
     * timing instrument that instruments a graph nobody runs produces silence, and silence reads
     * as "no data available" rather than "wrong handle". */
    static void *seen[8]; static int n_seen = 0;
    if (getenv("GFX906_HIP_TRACE_GRAPHS_DEBUG")) {
        int fresh = 1;
        for (int i = 0; i < n_seen; i++) if (seen[i] == (void *)g) { fresh = 0; break; }
        if (fresh && n_seen < 8) { seen[n_seen++] = (void *)g;
            fprintf(stderr, "[hip-trace] graph launch handle=%p\n", (void *)g); }
    }
    long long t0 = now_ns();
    hipError_t rc = real_hipGraphLaunch(g, st);
    note(CAT_GRAPH_LAUNCH, now_ns() - t0); return rc;
}
/* ---- captured-graph kernel inventory ---------------------------------------
 *
 * Kernel-level GPU tracing is unavailable on this box (rocprofiler-sdk collects zero records;
 * docs/gfx906/glm53-flash.md), so the question "what is a decode step actually
 * made of" has been answered by ablation, and ablation has saturated. But a captured graph
 * carries its ENTIRE kernel inventory on the host side, and reading it needs no profiler, no
 * privilege, no device work and no boot: `hipGraphGetNodes` + `hipGraphKernelNodeGetParams` +
 * `dladdr` yields every kernel the graph will run, with counts.
 *
 * The count is the point. A per-step span (62 ms) that exceeds the sum of everything I have
 * priced (~20 ms) has exactly two explanations: the priced kernels are slower in situ, or there
 * are kernels that were never in any price list. This instrument distinguishes them at the
 * cheapest possible level -- it says HOW MANY launches a step is, and WHICH symbols, so a
 * surprise (casts, copies, per-layer scalar ops, the drafter's own layer) becomes visible
 * without a single millisecond being measured.
 *
 * Enumerated at INSTANTIATE time, once per graph, never on the launch path.
 */
typedef hipError_t (*fn_get_nodes_t)(hipGraph_t, hipGraphNode_t *, size_t *);
typedef hipError_t (*fn_node_type_t)(hipGraphNode_t, hipGraphNodeType *);
typedef hipError_t (*fn_knp_t)(hipGraphNode_t, hipKernelNodeParams *);
typedef char *(*fn_demangle_t)(const char *, char *, size_t *, int *);
static fn_get_nodes_t r_get_nodes;
static fn_node_type_t r_node_type;
static fn_knp_t r_knp;
static fn_demangle_t r_demangle;

#define MAX_NODES 200000
static hipGraphNode_t *g_nodes;

/* Module-function names, learned by interposing hipModuleGetFunction.
 *
 * dladdr cannot name a kernel that was loaded as a *module* function -- which is every Triton
 * kernel and every aiter/composable-kernel .hsaco -- so on the engine's own sparse-decode call
 * path 6 of 9 graph nodes came back as bare addresses. But anything that launches a module
 * kernel must first obtain its handle, and it obtains it by calling
 *     hipModuleGetFunction(&fn, mod, "kernel_name")
 * with the name as a plain C string. That is an authoritative address->name map for the exact
 * set of kernels the process can launch, and it needs no cooperation from Python.
 *
 * Table is linear and tiny (tens to a few hundred entries); writes happen at load time only,
 * never on a launch path. */
#define MODSYM_MAX 4096
static void *mod_sym_fn[MODSYM_MAX];
static char mod_sym_nm[MODSYM_MAX][160];
static int mod_sym_n = 0;
static int mod_sym_overflow = 0;
static long mod_sym_calls = 0;      /* hipModuleGetFunction calls actually intercepted */
static long mod_sym_unresolved = 0;   /* inventory nodes that fell back to a bare address */

/* Which file a `lib:<name>+0x<offset>` actually came from. The offset is only meaningful with
 * the path, and the path is only stable if we record it once per process rather than making the
 * report guess between site-packages, /usr/lib and a private prefix. */
static char lib_map[64][2][256];
static int lib_map_n = 0;

static void lib_map_record(const char *base, const char *path) {
    if (!base || !path) return;
    for (int i = 0; i < lib_map_n; i++) if (!strcmp(lib_map[i][0], base)) return;
    if (lib_map_n >= 64) return;
    snprintf(lib_map[lib_map_n][0], 256, "%s", base);
    snprintf(lib_map[lib_map_n][1], 256, "%s", path);
    lib_map_n++;
    if (!out_path[0]) return;
    char rec[600];
    int n = snprintf(rec, sizeof(rec), "# libmap %s %s\n", base, path);
    if (n <= 0) return;
    int fd = open(out_path, O_WRONLY | O_APPEND);
    if (fd >= 0) { ssize_t w = write(fd, rec, (size_t)n); (void)w; close(fd); }
}

static const char *mod_sym_lookup(void *fn) {
    for (int i = 0; i < mod_sym_n; i++) if (mod_sym_fn[i] == fn) return mod_sym_nm[i];
    return NULL;
}

static void mod_sym_record(void *fn, const char *name) {
    if (!fn || !name) return;
    for (int i = 0; i < mod_sym_n; i++) if (mod_sym_fn[i] == fn) return;   /* first name wins */
    if (mod_sym_n >= MODSYM_MAX) { mod_sym_overflow = 1; return; }
    mod_sym_fn[mod_sym_n] = fn;
    snprintf(mod_sym_nm[mod_sym_n], sizeof(mod_sym_nm[0]), "%s", name);
    mod_sym_n++;
}

/* Append the learned map so a report can join offline too, in the same `# sym` format the
 * Python symbol writer uses -- one format, two producers, one joiner. */
static void mod_sym_dump(void) {
    if (!out_path[0]) return;
    size_t need = 128 + (size_t)mod_sym_n * 224;
    char *buf = (char *)malloc(need);
    if (!buf) return;
    /* The header is written even when the table is empty, and carries the intercept count.
     * "No symbol map" and "the wrapper never bound" produced identical output the first time
     * this was wired up, and the difference decides whether the tool or the workload is wrong. */
    size_t used = (size_t)snprintf(buf, need,
                                   "# symmap pid=%d n=%d origin=hipModuleGetFunction "
                                   "getfunction_calls=%ld addr_only_nodes=%ld%s\n",
                                   (int)getpid(), mod_sym_n, mod_sym_calls, mod_sym_unresolved,
                                   mod_sym_overflow ? " (TRUNCATED)" : "");
    for (int i = 0; i < mod_sym_n && used + 224 < need; i++)
        used += (size_t)snprintf(buf + used, need - used, "# sym func=0x%lx mod=0x0 name=%s\n",
                                 (unsigned long)(uintptr_t)mod_sym_fn[i], mod_sym_nm[i]);
    int fd = open(out_path, O_WRONLY | O_APPEND);
    if (fd >= 0) { ssize_t w = write(fd, buf, used); (void)w; close(fd); }
    free(buf);
}

typedef hipError_t (*fn_module_get_function_t)(hipFunction_t *fun, hipModule_t mod,
                                               const char *name);
static fn_module_get_function_t r_module_get_function;

WRAP(hipError_t, hipModuleGetFunction,
     (hipFunction_t * fun, hipModule_t mod, const char *name), HIP_ERROR_NOT_INITIALIZED)
    hipError_t rc = real_hipModuleGetFunction(fun, mod, name);
    /* Record the name the caller asked for, keyed by the handle it was handed. This is the only
     * source that covers NON-Triton module kernels (aiter .hsaco, hiprtc, cutlass packaged in a
     * module), which Triton's load hook cannot see: on the in-situ sparse path 3 of 9 nodes were
     * exactly those, and they stayed anonymous until this wrapper existed. */
    mod_sym_calls++;
    if (rc == hipSuccess && fun && name) mod_sym_record((void *)*fun, name);
    return rc;
}

/* ---------------------------------------------------------------------------
 * Segmented in-graph timing: per-segment DEVICE durations for a captured graph.
 *
 * Why this exists. Every timing this box has produced sits at one of two extremes:
 * whole-step elapsed (the step timer's span=, which knows nothing about kernels) or isolated
 * offline kernel microbenchmarks (which know nothing about the real step). There has never been
 * a measurement in between, which is the actual reason ~42 ms of a 62.2 ms span is unattributed:
 * not hidden work, but a two-point ruler. rocprofv3 writes zero files here
 * (docs/gfx906/glm53-flash.md), so the profiler route that would supply this is closed.
 *
 * The trick needs no edge surgery. hipGraphAddEventRecordNode(E, g, &node, 1, ev) ADDS a leaf
 * that depends on `node`; the event is recorded once `node` completes. (hipGraphRemoveEdges and
 * hipGraphAddEdges are NOT exported by this ROCm -- nm counts 3 of 5 -- so inserting *into* the
 * spine is impossible anyway; as a leaf we also leave the spine's scheduling untouched, which is
 * better for measurement than being clever.) A root event node with 0 dependencies records at
 * graph start, and one depending on the last spine node records at graph end, so
 *
 *     segment k  = elapsed(ev[k], ev[k+1])      total = elapsed(ev[0], ev_end)
 *
 * We clone the graph, instrument the clone, instantiate the clone, and hand THAT exec handle
 * back to torch. Python never learns; the engine replays an instrumented copy of its own step.
 *
 * Trust is enforced, not assumed: sum(segments) must reproduce total within --seg-tol or the
 * sampler writes a REFUSED line instead of numbers. An event chain that silently lost a branch
 * would otherwise produce a confident attribution summing to the wrong total, and that is the
 * exact failure this file has been rewritten three times to avoid.
 * ------------------------------------------------------------------------- */
#define SEG_MAX 96              /* event pairs per instrumented graph */
#define SEG_GRAPH_MAX 12        /* instrumented graphs per process */
#define SEG_NODES_MAX 8192

typedef struct {
    hipGraphExec_t exec;
    hipEvent_t ev[SEG_MAX];
    int ev_nodes[SEG_MAX];      /* spine index where each event hangs */
    int n_ev;
    int spine_nodes;
    int kernel_nodes;
    long samples;
    int gid;
} seg_graph_t;

static seg_graph_t seg_graphs[SEG_GRAPH_MAX];
static int seg_n_graphs = 0;
static int seg_on = -1;
static int seg_every = 16;
static int seg_min_nodes = 32;
static double seg_tol = 0.10;
static long seg_skipped_nonlinear = 0;
static long seg_skipped_small = 0;
static long seg_failed = 0;

typedef hipError_t (*fn_graph_clone_t)(hipGraph_t * out, hipGraph_t in);
typedef hipError_t (*fn_graph_get_edges_t)(hipGraph_t g, hipGraphNode_t * from,
                                           hipGraphNode_t * to, size_t * num);
typedef hipError_t (*fn_add_event_rec_t)(hipGraphNode_t * node, hipGraph_t g,
                                         const hipGraphNode_t * deps, size_t ndeps,
                                         hipEvent_t ev);
typedef hipError_t (*fn_graph_instantiate_t)(hipGraphExec_t * pe, hipGraph_t g,
                                             unsigned long long flags);
typedef hipError_t (*fn_event_create_t)(hipEvent_t * ev, unsigned int flags);
typedef hipError_t (*fn_event_elapsed_t)(float * ms, hipEvent_t start, hipEvent_t stop);
typedef hipError_t (*fn_graph_destroy_t)(hipGraph_t g);

static fn_graph_clone_t r_clone;
static fn_graph_get_edges_t r_get_edges;
static fn_add_event_rec_t r_add_ev;
static fn_graph_instantiate_t r_inst;
static fn_event_create_t r_ev_create;
static fn_event_elapsed_t r_ev_elapsed;
static fn_graph_destroy_t r_graph_destroy;

static void seg_resolve(void) {
    if (!r_clone) r_clone = (fn_graph_clone_t)dlsym(RTLD_DEFAULT, "hipGraphClone");
    if (!r_get_edges)
        r_get_edges = (fn_graph_get_edges_t)dlsym(RTLD_DEFAULT, "hipGraphGetEdges");
    if (!r_add_ev)
        r_add_ev = (fn_add_event_rec_t)dlsym(RTLD_DEFAULT, "hipGraphAddEventRecordNode");
    if (!r_inst)
        r_inst = (fn_graph_instantiate_t)dlsym(RTLD_DEFAULT, "hipGraphInstantiateWithFlags");
    if (!r_ev_create)
        r_ev_create = (fn_event_create_t)dlsym(RTLD_DEFAULT, "hipEventCreateWithFlags");
    if (!r_ev_elapsed) r_ev_elapsed = (fn_event_elapsed_t)dlsym(RTLD_DEFAULT, "hipEventElapsedTime");
    if (!r_graph_destroy)
        r_graph_destroy = (fn_graph_destroy_t)dlsym(RTLD_DEFAULT, "hipGraphDestroy");
}

/* Order the spine, and PROVE it is a spine. Returns the node count, or 0 to refuse.
 *
 * The property that matters is a UNIQUE topological order: if at every step of a Kahn traversal
 * exactly one node is ready, then every node is comparable with every other, and an event pair
 * straddling a cut has an unambiguous meaning. If two nodes are ever ready, the graph has real
 * concurrency and a "segment" between two incomparable nodes would be timed against whatever the
 * runtime happened to schedule -- so we refuse and say so rather than produce a number.
 *
 * Uniqueness is deliberately NOT tested as `edges == nodes - 1`. A chain captured by PyTorch
 * carries transitive edges on top of the immediate ones (a 40-kernel chain reports more than 39
 * edges), and demanding n-1 rejected exactly the linear graphs this instrument exists to measure.
 * A chain plus shortcuts still has one legal order; Kahn finds it.
 */
#define SEG_EDGES_MAX 65536
static hipGraphNode_t seg_from[SEG_EDGES_MAX], seg_to[SEG_EDGES_MAX];
static int seg_head[SEG_NODES_MAX], seg_next[SEG_EDGES_MAX], seg_eidx[SEG_EDGES_MAX];
static int seg_indeg[SEG_NODES_MAX];
static hipGraphNode_t seg_sortbuf[SEG_NODES_MAX];

static int seg_find(hipGraphNode_t * sorted, size_t n, hipGraphNode_t x) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (sorted[mid] < x) lo = mid + 1; else if (sorted[mid] > x) hi = mid; else return (int)mid;
    }
    return -1;
}

static size_t seg_order(hipGraph_t g, hipGraphNode_t * nodes, size_t n,
                        hipGraphNode_t * order) {
    if (!r_get_edges || n > SEG_NODES_MAX) return 0;
    size_t m = 0;
    if (r_get_edges(g, NULL, NULL, &m) != hipSuccess || m == 0) return 0;
    if (m > SEG_EDGES_MAX) return 0;
    size_t m2 = m;
    if (r_get_edges(g, seg_from, seg_to, &m2) != hipSuccess || m2 != m) return 0;

    /* pointer-sorted index so edge endpoints map to nodes in O(log n) instead of O(n) */
    memcpy(seg_sortbuf, nodes, n * sizeof(hipGraphNode_t));
    for (size_t i = 1; i < n; i++) {                    /* insertion sort is fine at these n, */
        hipGraphNode_t k = seg_sortbuf[i];               /* but a qsort comparator on pointers */
        size_t j = i;                                    /* would be the cleaner choice if n */
        while (j > 0 && seg_sortbuf[j - 1] > k) {        /* ever got large enough to matter */
            seg_sortbuf[j] = seg_sortbuf[j - 1];
            j--;
        }
        seg_sortbuf[j] = k;
    }
    for (size_t i = 0; i < n; i++) seg_head[i] = -1;
    for (size_t i = 0; i < n; i++) seg_indeg[i] = 0;
    for (size_t e = 0; e < m2; e++) {
        int a = seg_find(seg_sortbuf, n, seg_from[e]);
        int b = seg_find(seg_sortbuf, n, seg_to[e]);
        if (a < 0 || b < 0) return 0;                    /* edge to a node we never enumerated */
        seg_eidx[e] = b;
        seg_next[e] = seg_head[a];
        seg_head[a] = (int)e;
        seg_indeg[b]++;
    }
    /* Kahn, with uniqueness enforced at every step */
    size_t k = 0;
    int ready = -1, nready = 0;
    for (size_t i = 0; i < n; i++) if (seg_indeg[i] == 0) { ready = (int)i; nready++; }
    if (nready != 1) return 0;
    static char done[SEG_NODES_MAX];
    for (size_t i = 0; i < n; i++) done[i] = 0;
    while (k < n) {
        if (nready != 1) return 0;                       /* concurrency: refuse */
        int cur = ready;
        order[k++] = nodes[cur];
        done[cur] = 1;
        ready = -1; nready = 0;
        for (int e = seg_head[cur]; e >= 0; e = seg_next[e]) {
            int b = seg_eidx[e];
            if (--seg_indeg[b] == 0) { ready = b; nready++; }
        }
    }
    return (k == n) ? k : 0;
}

/* Returns an instrumented exec handle, or NULL to leave the original in place. */
static hipGraphExec_t seg_instrument(hipGraph_t g, size_t n_kern) {
    int dbg = getenv("GFX906_HIP_TRACE_GRAPHS_DEBUG") != NULL;
    seg_resolve();
    if (dbg)
        fprintf(stderr, "[hip-trace] seg: entry on=%d clone=%p addev=%p inst=%p evcreate=%p "
                "n_kern=%zu min=%d\n", seg_on, (void *)r_clone, (void *)r_add_ev,
                (void *)r_inst, (void *)r_ev_create, n_kern, seg_min_nodes);
    if (seg_on != 1 || !r_clone || !r_add_ev || !r_inst || !r_ev_create) return NULL;
    if (seg_n_graphs >= SEG_GRAPH_MAX) return NULL;
    if (n_kern < (size_t)seg_min_nodes) { seg_skipped_small++; return NULL; }
    hipGraph_t cl = NULL;
    if (r_clone(&cl, g) != hipSuccess || !cl) { seg_failed++; return NULL; }
    size_t n = 0;
    if (!r_get_nodes || r_get_nodes(cl, NULL, &n) != hipSuccess || n == 0 ||
        n > SEG_NODES_MAX) { if (r_graph_destroy) r_graph_destroy(cl); return NULL; }
    static hipGraphNode_t nodes[SEG_NODES_MAX], order[SEG_NODES_MAX];
    size_t got = n;
    if (r_get_nodes(cl, nodes, &got) != hipSuccess || got != n) {
        if (r_graph_destroy) r_graph_destroy(cl); return NULL;
    }
    size_t spine = seg_order(cl, nodes, n, order);
    if (dbg) fprintf(stderr, "[hip-trace] seg: nodes=%zu spine=%zu\n", n, spine);
    if (spine == 0) { seg_skipped_nonlinear++;
        if (dbg) fprintf(stderr, "[hip-trace] seg: REFUSED non-linear spine (edges != n-1,"
                       " or multiple roots/leaves)\n");
        if (r_graph_destroy) r_graph_destroy(cl); return NULL; }

    seg_graph_t * sg = &seg_graphs[seg_n_graphs];
    memset(sg, 0, sizeof(*sg));
    sg->gid = seg_n_graphs;
    sg->spine_nodes = (int)spine;
    sg->kernel_nodes = (int)n_kern;
    /* ev[0] hangs on nothing: it records as the graph starts. */
    int e = 0;
    hipGraphNode_t root_after = NULL;      /* node the previous event hung on */
    for (size_t i = 0; i < spine && e < SEG_MAX - 1; i++) {
        int is_cut = (i == 0) || ((i % (size_t)seg_every) == 0);
        if (!is_cut) continue;
        if (r_ev_create(&sg->ev[e], 0) != hipSuccess) { seg_failed++; goto fail; }
        hipGraphNode_t en = NULL;
        const hipGraphNode_t * deps = (i == 0) ? NULL : &order[i - 1];
        size_t nd = (i == 0) ? 0 : 1;
        if (r_add_ev(&en, cl, deps, nd, sg->ev[e]) != hipSuccess || !en) {
            seg_failed++; goto fail;
        }
        sg->ev_nodes[e] = (int)i;
        root_after = order[i - 1 > 0 ? i - 1 : 0];
        e++;
    }
    /* final event hangs on the last spine node so elapsed(ev[0], ev_last] is the whole graph */
    if (e < SEG_MAX) {
        if (r_ev_create(&sg->ev[e], 0) != hipSuccess) { seg_failed++; goto fail; }
        hipGraphNode_t en = NULL;
        if (r_add_ev(&en, cl, &order[spine - 1], 1, sg->ev[e]) != hipSuccess) {
            seg_failed++; goto fail;
        }
        sg->ev_nodes[e] = (int)spine;
        e++;
    }
    sg->n_ev = e;
    (void)root_after;
    hipError_t irc = r_inst(&sg->exec, cl, 0);
    if (dbg) fprintf(stderr, "[hip-trace] seg: n_ev=%d instantiate rc=%d\n", e, (int)irc);
    if (irc != hipSuccess || !sg->exec) { seg_failed++; goto fail; }
    if (r_graph_destroy) r_graph_destroy(cl);
    seg_n_graphs++;
    if (dbg) fprintf(stderr, "[hip-trace] seg: instrumented exec=%p (replaces %p)\n",
                     (void *)sg->exec, (void *)g);
    return sg->exec;
fail:
    if (r_graph_destroy) r_graph_destroy(cl);
    return NULL;
}

/* Sampler: read the last completed replay's segment times. Events hold the time of their most
 * recent record, so a slow poll gives a sample distribution over real replays rather than one
 * lucky measurement. Runs every few seconds, never on the launch path. */
static void *seg_sampler(void *arg) {
    (void)arg;
    int dbg = getenv("GFX906_HIP_TRACE_GRAPHS_DEBUG") != NULL;
    if (dbg)
        fprintf(stderr, "[hip-trace] seg: sampler start out_path=%s elapsed=%p\n",
                out_path[0] ? out_path : "<unset>", (void *)r_ev_elapsed);
    if (!out_path[0] || !r_ev_elapsed) return NULL;
    for (;;) {
        usleep(2000000);
        if (dbg) fprintf(stderr, "[hip-trace] seg: tick graphs=%d\n", seg_n_graphs);
        if (seg_n_graphs == 0) continue;
        static char buf[1 << 16];
        size_t used = 0;
        for (int gi = 0; gi < seg_n_graphs; gi++) {
            seg_graph_t * sg = &seg_graphs[gi];
            if (sg->n_ev < 2) continue;
            float tot = -1.f;
            hipError_t trc = r_ev_elapsed(&tot, sg->ev[0], sg->ev[sg->n_ev - 1]);
            if (dbg)
                fprintf(stderr, "[hip-trace] seg: gid=%d total rc=%d tot=%.4f ms n_ev=%d\n",
                        gi, (int)trc, tot, sg->n_ev);
            if (trc != hipSuccess || tot <= 0) continue;   /* never replayed yet */
            double sum = 0.0;
            float seg_ms[SEG_MAX];
            int ns = sg->n_ev - 1;
            int ok = 1;
            for (int i = 0; i < ns; i++) {
                float ms = -1.f;
                if (r_ev_elapsed(&ms, sg->ev[i], sg->ev[i + 1]) != hipSuccess || ms < 0) {
                    ok = 0; break;
                }
                seg_ms[i] = ms;
                sum += ms;
            }
            if (!ok) continue;
            double ratio = (sum / (double)tot);
            sg->samples++;
            used += (size_t)snprintf(buf + used, sizeof(buf) - used,
                                     "# seggraph gid=%d samples=%ld spine=%d kernel_nodes=%d "
                                     "segments=%d total_us=%.1f sum_us=%.1f ratio=%.3f%s\n",
                                     sg->gid, sg->samples, sg->spine_nodes, sg->kernel_nodes,
                                     ns, tot * 1000.0, sum * 1000.0, ratio,
                                     (ratio < 1.0 - seg_tol || ratio > 1.0 + seg_tol)
                                         ? " REFUSED(out-of-tolerance)" : "");
            if (ratio >= 1.0 - seg_tol && ratio <= 1.0 + seg_tol) {
                for (int i = 0; i < ns && used < sizeof(buf) - 200; i++)
                    used += (size_t)snprintf(buf + used, sizeof(buf) - used,
                                             "# seg gid=%d idx=%d after_node=%d us=%.1f\n",
                                             sg->gid, i, sg->ev_nodes[i + 1],
                                             seg_ms[i] * 1000.0);
            }
        }
        if (used) {
            int fd = open(out_path, O_WRONLY | O_APPEND);
            if (fd >= 0) { ssize_t w = write(fd, buf, used); (void)w; close(fd); }
        }
    }
    return NULL;
}

static void seg_maybe_start_sampler(void) {
    static int started = 0;
    if (started || seg_on != 1) return;
    started = 1;
    pthread_t th;
    if (pthread_create(&th, NULL, seg_sampler, NULL) == 0) pthread_detach(th);
}

static int g_last_kernel_nodes = 0;   /* set by graph_inventory; consumed by seg_instrument */

static void graph_inventory(hipGraph_t graph, const char *via) {
    if (getenv("GFX906_HIP_TRACE_GRAPHS_DEBUG"))
        fprintf(stderr, "[hip-trace] inventory: entry graphs_on=%d graph=%p via=%s\n",
                graphs_on, (void *)graph, via);
    if (graphs_on != 1) return;
    if (!r_get_nodes) r_get_nodes = (fn_get_nodes_t)dlsym(RTLD_DEFAULT, "hipGraphGetNodes");
    if (!r_node_type)
        r_node_type = (fn_node_type_t)dlsym(RTLD_DEFAULT, "hipGraphNodeGetType");
    if (!r_knp) r_knp = (fn_knp_t)dlsym(RTLD_DEFAULT, "hipGraphKernelNodeGetParams");
    if (!r_demangle) r_demangle = (fn_demangle_t)dlsym(RTLD_DEFAULT, "__cxa_demangle");
    if (!r_get_nodes || !r_node_type || !out) return;
    if (!g_nodes) g_nodes = (hipGraphNode_t *)malloc(sizeof(hipGraphNode_t) * MAX_NODES);
    size_t n = 0;
    hipError_t grc = r_get_nodes(graph, NULL, &n);
    if (getenv("GFX906_HIP_TRACE_GRAPHS_DEBUG"))
        fprintf(stderr, "[hip-trace] inventory: get_nodes rc=%d n=%zu\n", (int)grc, n);
    if (grc != hipSuccess || n == 0) return;
    size_t cap = n < (size_t)MAX_NODES ? n : (size_t)MAX_NODES;
    size_t got = cap;
    if (r_get_nodes(graph, g_nodes, &got) != hipSuccess || got == 0) return;

    /* Names come from dladdr on the node's host stub. Triton kernels are loaded through
     * hipModuleLoad*, so dladdr may resolve to nothing; those are counted under an address
     * bucket rather than dropped -- a kernel I cannot name is still a kernel that runs, and
     * silently dropping unnamed nodes is precisely the blind spot this exists to remove. */
    static char names[512][192];
    static long counts[512];
    int nd = 0, kern = 0;
    for (size_t i = 0; i < got; i++) {
        hipGraphNodeType t = hipGraphNodeTypeKernel;
        if (r_node_type(g_nodes[i], &t) != hipSuccess) continue;
        if (t != hipGraphNodeTypeKernel) continue;
        kern++;
        /* NULL means "still unnamed" so the three sources chain: module-handle table (learned
         * from hipModuleGetFunction), then dladdr host stub, then the address itself. The first
         * version initialised this to "?", which made every fallback dead code -- a sentinel
         * that is never false cannot gate anything. */
        const char *nm = NULL;
        char buf[192]; buf[0] = 0;
        if (r_knp) {
            hipKernelNodeParams kp;
            memset(&kp, 0, sizeof(kp));
            if (r_knp(g_nodes[i], &kp) == hipSuccess && kp.func) {
                const char *ms = mod_sym_lookup((void *)kp.func);
                if (ms) {
                    snprintf(buf, sizeof(buf), "%s", ms);
                    nm = buf;
                } else {
                    Dl_info di;
                    int dl_ok = dladdr(kp.func, &di);
                    if (dl_ok && di.dli_sname) {
                        nm = di.dli_sname;      /* mangled still beats anonymous */
                        if (r_demangle && di.dli_sname[0] == '_' && di.dli_sname[1] == 'Z') {
                            char *d = r_demangle(di.dli_sname, NULL, NULL, NULL);
                            if (d) { snprintf(buf, sizeof(buf), "%s", d); free(d); nm = buf; }
                        }
                    } else {
                        /* Address as identity: counted, never dropped.
                         *
                         * If dladdr knew the FILE but not the symbol, this is a hidden/local
                         * kernel inside a shared library -- not a module function at all, which
                         * is why interposing hipModuleGetFunction returned nothing for it
                         * (getfunction_calls=0 proved that, and disproved my first guess). Emit
                         * `lib:<basename>+0x<offset>` so the offset can be resolved OFFLINE
                         * against `nm -C --defined-only`, which sees local symbols that dladdr
                         * refuses to return. A bare load address is unresolvable across runs;
                         * a file plus offset is stable and reviewable. */
                        mod_sym_unresolved++;
                        if (dl_ok && di.dli_fname && di.dli_fbase) {
                            unsigned long off = (unsigned long)((char *)kp.func -
                                                                (char *)di.dli_fbase);
                            const char *base = strrchr(di.dli_fname, '/');
                            base = base ? base + 1 : di.dli_fname;
                            lib_map_record(base, di.dli_fname);
                            snprintf(buf, sizeof(buf), "lib:%s+0x%lx", base, off);
                        } else {
                            snprintf(buf, sizeof(buf), "module:0x%lx",
                                     (unsigned long)(uintptr_t)kp.func);
                        }
                        nm = buf;
                    }
                }
            }
        }
        if (!nm) nm = "?";   /* node had no usable func: still a kernel node, still counted */
        snprintf(buf, 0, "");   /* no-op; keeps buf live for the compare below */
        char key[192];
        snprintf(key, sizeof(key), "%s", nm);
        int hit = -1;
        for (int j = 0; j < nd; j++) if (!strcmp(names[j], key)) { hit = j; break; }
        if (hit >= 0) { counts[hit]++; continue; }
        if (nd < 512) { snprintf(names[nd], sizeof(names[nd]), "%s", key); counts[nd] = 1; nd++; }
    }
    /* ONE write, under the FILE lock. The first version emitted one fprintf per record, and
     * the exit-time statistics writer -- same FILE*, different notion of where the cursor is,
     * because a forked child inherits the buffer and the offset -- overwrote the middle of the
     * header record: the trace contained `lags nodes=8/8 kernel_nodes=8 ...` with the leading
     * `# graph via=...` eaten. A record that can be overwritten by another writer is worse
     * than no record, because the grep that looks for it fails for the wrong reason. */
    size_t need = 256 + (size_t)nd * 224;
    char *buf = (char *)malloc(need);
    if (!buf) return;
    size_t used = (size_t)snprintf(buf, need, "# graph via=%s nodes=%zu/%zu kernel_nodes=%d "
                                   "distinct_kernels=%d%s\n",
                                   via, got, n, kern, nd, (n > cap) ? " (TRUNCATED)" : "");
    for (int j = 0; j < nd; j++) {
        int best = j;
        for (int k = j + 1; k < nd; k++) if (counts[k] > counts[best]) best = k;
        long tc = counts[j]; counts[j] = counts[best]; counts[best] = tc;
        char tn[192]; snprintf(tn, sizeof(tn), "%s", names[j]);
        snprintf(names[j], sizeof(names[j]), "%s", names[best]);
        snprintf(names[best], sizeof(names[best]), "%s", tn);
    }
    for (int j = 0; j < nd && used + 224 < need; j++)
        used += (size_t)snprintf(buf + used, need - used, "# kernel %ld %s\n",
                                 counts[j], names[j]);
    g_last_kernel_nodes = kern;   /* the segmenter needs the size to decide if it is worth it */
    if (out_path[0]) {
        /* O_APPEND write to the fd, not fprintf to the FILE*: the append flag makes the
         * kernel pick the end-of-file offset atomically, which is the only guarantee that
         * holds when another writer (stats dump, or a forked child that inherited the buffer)
         * is also producing records. The first version lost the header record this way. */
        int fd = out_path[0] ? open(out_path, O_WRONLY | O_APPEND) : -1;
        if (fd >= 0) {
            ssize_t w = write(fd, buf, used);
            (void)w;
            close(fd);
        } else if (graphs_on == 1) {
            /* Say so. A tracer that drops a record silently is the failure mode this file has
             * already been burned by twice (an undercount read as a cheap workload, and a
             * header record overwritten by the stats writer). */
            fprintf(stderr, "[hip-trace] graph inventory: could not append to %s (errno=%d)%s",
                    out_path[0] ? out_path : "<unset>", errno, "\n");
        }
    }
    free(buf);
}

WRAP(hipError_t, hipGraphInstantiate,
     (hipGraphExec_t * pe, hipGraph_t g, hipGraphNode_t * errnode, char * logbuf,
      size_t buflen), HIP_ERROR_NOT_INITIALIZED)
    hipError_t rc = real_hipGraphInstantiate(pe, g, errnode, logbuf, buflen);
    if (rc == hipSuccess) { graph_inventory(g, "instantiate"); mod_sym_dump();
      /* Instrument AFTER the inventory so g_last_kernel_nodes describes this graph.
       * On success we hand the caller the instrumented clone instead of what the real
       * instantiate built: torch then replays our copy and never knows. If any step of
       * the surgery fails we leave the original handle in place -- a run without segment
       * timings is a run that still works. */
      hipGraphExec_t seg_exec = seg_instrument(g, (size_t)g_last_kernel_nodes);
      if (seg_exec && pe) { *pe = seg_exec; seg_maybe_start_sampler(); } }
    return rc;
}
WRAP(hipError_t, hipGraphInstantiateWithParams,
     (hipGraphExec_t * pe, hipGraph_t g, hipGraphInstantiateParams * params),
     HIP_ERROR_NOT_INITIALIZED)
    hipError_t rc = real_hipGraphInstantiateWithParams(pe, g, params);
    if (rc == hipSuccess) { graph_inventory(g, "instantiate_with_params"); mod_sym_dump();
      /* Instrument AFTER the inventory so g_last_kernel_nodes describes this graph.
       * On success we hand the caller the instrumented clone instead of what the real
       * instantiate built: torch then replays our copy and never knows. If any step of
       * the surgery fails we leave the original handle in place -- a run without segment
       * timings is a run that still works. */
      hipGraphExec_t seg_exec = seg_instrument(g, (size_t)g_last_kernel_nodes);
      if (seg_exec && pe) { *pe = seg_exec; seg_maybe_start_sampler(); } }
    return rc;
}
WRAP(hipError_t, hipGraphInstantiateWithFlags,
     (hipGraphExec_t * pe, hipGraph_t g, unsigned long long flags),
     HIP_ERROR_NOT_INITIALIZED)
    hipError_t rc = real_hipGraphInstantiateWithFlags(pe, g, flags);
    if (rc == hipSuccess) { graph_inventory(g, "instantiate_with_flags"); mod_sym_dump();
      /* Instrument AFTER the inventory so g_last_kernel_nodes describes this graph.
       * On success we hand the caller the instrumented clone instead of what the real
       * instantiate built: torch then replays our copy and never knows. If any step of
       * the surgery fails we leave the original handle in place -- a run without segment
       * timings is a run that still works. */
      hipGraphExec_t seg_exec = seg_instrument(g, (size_t)g_last_kernel_nodes);
      if (seg_exec && pe) { *pe = seg_exec; seg_maybe_start_sampler(); } }
    return rc;
}
WRAP(hipError_t, hipStreamSynchronize, (hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipStreamSynchronize(st);
    note(CAT_SYNC, now_ns() - t0); return rc;
}
WRAP(hipError_t, hipDeviceSynchronize, (void), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipDeviceSynchronize();
    note(CAT_SYNC, now_ns() - t0); return rc;
}
WRAP(hipError_t, hipMemcpyAsync,
     (void *d, const void *s, size_t n, hipMemcpyKind k, hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipMemcpyAsync(d, s, n, k, st);
    note(CAT_MEMCPY, now_ns() - t0); return rc;
}
WRAP(hipError_t, hipMemsetAsync, (void *d, int v, size_t n, hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipMemsetAsync(d, v, n, st);
    note(CAT_MEMSET, now_ns() - t0); return rc;
}
WRAP(hipError_t, hipEventRecord, (hipEvent_t e, hipStream_t st), HIP_ERROR_NOT_INITIALIZED)
    long long t0 = now_ns();
    hipError_t rc = real_hipEventRecord(e, st);
    note(CAT_EVENT, now_ns() - t0); return rc;
}

/* ---- launches -------------------------------------------------------------
 * Written out explicitly rather than through WRAP/END: an earlier edit of this
 * file silently deleted the macro-generated launch wrappers, and a tracer that
 * quietly stops counting launches is worse than no tracer. Counting is verified
 * against a known workload by tools/gfx906_fence/test_hip_trace.py.
 */
typedef hipError_t (*fn_launch_t)(const void *, dim3, dim3, void **, size_t, hipStream_t);
static fn_launch_t real_launch = NULL;
hipError_t hipLaunchKernel(const void *f, dim3 g, dim3 b, void **a, size_t s, hipStream_t st) {
    if (!real_launch) {
        real_launch = (fn_launch_t)dlsym(RTLD_NEXT, "hipLaunchKernel");
        if (!real_launch) { void *hh = hip_handle(); if (hh) real_launch = (fn_launch_t)dlsym(hh, "hipLaunchKernel"); }
        if (!real_launch) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    census(f);
    hipError_t rc = real_launch(f, g, b, a, s, st);
    note(CAT_LAUNCH, now_ns() - t0);
    after_launch();
    return rc;
}

typedef hipError_t (*fn_extlaunch_t)(const void *, dim3, dim3, void **, size_t, hipStream_t,
                                     hipEvent_t, hipEvent_t, int);
static fn_extlaunch_t real_extlaunch = NULL;
hipError_t hipExtLaunchKernel(const void *f, dim3 g, dim3 b, void **a, size_t s, hipStream_t st,
                              hipEvent_t e1, hipEvent_t e2, int fl) {
    if (!real_extlaunch) {
        real_extlaunch = (fn_extlaunch_t)dlsym(RTLD_NEXT, "hipExtLaunchKernel");
        if (!real_extlaunch) { void *hh = hip_handle(); if (hh) real_extlaunch = (fn_extlaunch_t)dlsym(hh, "hipExtLaunchKernel"); }
        if (!real_extlaunch) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    census(f);
    hipError_t rc = real_extlaunch(f, g, b, a, s, st, e1, e2, fl);
    note(CAT_LAUNCH, now_ns() - t0);
    after_launch();
    return rc;
}

/* Triton loads compiled cubins and launches through the module API, so a tracer
 * that only wraps hipLaunchKernel would report zero launches for a Triton kernel. */
typedef hipError_t (*fn_modlaunch_t)(hipFunction_t, unsigned, unsigned, unsigned, unsigned,
                                     unsigned, unsigned, unsigned, hipStream_t, void **,
                                     void **);
static fn_modlaunch_t real_modlaunch = NULL;
hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shmem,
                                 hipStream_t st, void **params, void **extra) {
    if (!real_modlaunch) {
        real_modlaunch = (fn_modlaunch_t)dlsym(RTLD_NEXT, "hipModuleLaunchKernel");
        if (!real_modlaunch) { void *hh = hip_handle(); if (hh) real_modlaunch = (fn_modlaunch_t)dlsym(hh, "hipModuleLaunchKernel"); }
        if (!real_modlaunch) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    hipError_t rc = real_modlaunch(f, gx, gy, gz, bx, by, bz, shmem, st, params, extra);
    note(CAT_LAUNCH, now_ns() - t0);
    after_launch();
    return rc;
}

typedef hipError_t (*fn_memcpy_t)(void *, const void *, size_t, hipMemcpyKind);
static fn_memcpy_t real_memcpy = NULL;
hipError_t hipMemcpy(void *d, const void *s, size_t n, hipMemcpyKind k) {
    if (!real_memcpy) {
        real_memcpy = (fn_memcpy_t)dlsym(RTLD_NEXT, "hipMemcpy");
        if (!real_memcpy) { void *hh = hip_handle(); if (hh) real_memcpy = (fn_memcpy_t)dlsym(hh, "hipMemcpy"); }
        if (!real_memcpy) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    hipError_t rc = real_memcpy(d, s, n, k);
    note(CAT_MEMCPY, now_ns() - t0);
    return rc;
}

/* The modern launch entry point. torch/rocBLAS launch through this on current HIP,
 * so a tracer wrapping only hipLaunchKernel reports a fraction of the launches --
 * which is exactly the "3 of 40" result that this comment exists to prevent. */
typedef hipError_t (*fn_exlaunchc_t)(const hipLaunchConfig_t *, const void *, void **);
static fn_exlaunchc_t real_exlaunchc = NULL;
hipError_t hipLaunchKernelExC(const hipLaunchConfig_t *cfg, const void *f, void **args) {
    if (!real_exlaunchc) {
        real_exlaunchc = (fn_exlaunchc_t)dlsym(RTLD_NEXT, "hipLaunchKernelExC");
        if (!real_exlaunchc) { void *hh = hip_handle(); if (hh) real_exlaunchc = (fn_exlaunchc_t)dlsym(hh, "hipLaunchKernelExC"); }
        if (!real_exlaunchc) return hipErrorNotInitialized;
    }
    init();
    long long t0 = now_ns();
    census(f);
    hipError_t rc = real_exlaunchc(cfg, f, args);
    note(CAT_LAUNCH, now_ns() - t0);
    after_launch();
    return rc;
}
