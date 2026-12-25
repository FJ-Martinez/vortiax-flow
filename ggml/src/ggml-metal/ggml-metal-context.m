#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>
#import <pthread.h>

static void ggml_metal_gpu_time_hook(id<MTLCommandBuffer> cb);

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy;  // for async copies
    ggml_metal_event_t ev_sync; // destination completion signal

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;

    struct ggml_metal_fusion_info * finfo;

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers

    uint64_t host_base;  // first host-op event value of the graph being encoded
    void *   host_event; // per-context MTLSharedEvent (VX_PREENCODE_MULTI; NULL = device default)
    // first node of each extra command buffer, then the end of the graph
    int cb_start[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // GGML_METAL_PREENCODE: the next graph encoded ahead, while the GPU runs the current one, into
    //   command buffers that are not committed (see ggml_metal_graph_preencode)
    uint64_t graph_gen;          // bumped whenever the backend scheduler hands over a newly built graph
    bool     enc_hold;           // encode_async: encode into pre_bufs and do not commit
    bool     pre_running;        // the background encode has not been waited for yet
    bool     pre_pending;        // pre_bufs hold an encoded, uncommitted graph
    dispatch_semaphore_t pre_sem;
    dispatch_queue_t     pre_queue;
    struct ggml_cgraph * pre_gf;
    uint64_t pre_gen;
    uint64_t pre_sig;
    int      pre_n_nodes;
    int      pre_n_cb;
    uint64_t pre_host_base;
    id<MTLCommandBuffer> pre_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];
    struct ggml_cgraph * last_gf; // graph of the previous graph_compute, to encode ahead only repeated graphs
    uint64_t last_gen;
    int      last_n_nodes;

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // buffers to release after async Metal operations complete
    // if Metal released them, it would do so on a Metal-internal thread without an autorelease pool, which could cause leaks
    NSMutableArray * buf_refs;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;
};

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

    ggml_metal_kernel_choice_refresh();

    @autoreleasepool {
#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
        // Show all the Metal device instances in the system
        NSArray * devices = MTLCopyAllDevices();
        for (id<MTLDevice> device in devices) {
            GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
        }
        [devices release]; // since it was created by a *Copy* C method
#endif

        // init context
        ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

        id<MTLDevice> device = ggml_metal_device_get_obj(dev);

        GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

        // TODO: would it be better to have one queue for the backend and one queue for the device?
        //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
        //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
        if (queue == nil) {
            GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
            free(res);
            return NULL;
        }

        res->dev = dev;
        res->lib = ggml_metal_device_get_library(dev);
        if (res->lib == NULL) {
            GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
            GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

            res->lib = ggml_metal_library_init(dev);
            if (res->lib == NULL) {
                GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

                free(res);

                return NULL;
            }
        }

        res->ev_cpy  = ggml_metal_device_event_init(dev);
        res->ev_sync = ggml_metal_device_event_init(dev);

        const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

        snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

        res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

        res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

        {
            const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
            res->debug_graph = val ? atoi(val) : 0;
        }

        res->use_graph_optimize = true;

        if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
            res->use_graph_optimize = false;
        }

        res->finfo = ggml_metal_device_get_fusion_info(dev);
        if (ggml_metal_fusion_info_stats(res->finfo)) {
            ggml_metal_fusion_info_labels_init(res->finfo);
            res->n_cb = 0;
        }

        GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, ggml_metal_fusion_info_enabled(res->finfo) ? "true" : "false");
        GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
        GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

        res->capture_compute = 0;
        res->capture_started = false;
        res->capture_scope = nil;

        {
            const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
            if (val) {
                res->capture_compute = atoi(val);
            }
        }

        res->has_error = false;

        res->gf = nil;
        res->encode_async = nil;
        for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
            res->cmd_bufs[i].obj = nil;
        }

        res->cmd_bufs_ext = [[NSMutableArray alloc] init];
        res->buf_refs     = [[NSMutableArray alloc] init];

        res->cmd_buf_last = nil;

        res->pre_sem   = dispatch_semaphore_create(0);
        res->pre_queue = dispatch_queue_create("ggml-metal-preencode", DISPATCH_QUEUE_SERIAL);
        // VX_PREENCODE_MULTI=1 (opt-in, 2026-12-03): own host-op event per context, so that a graph pre-encoded in one context
        //   (staged calls) does not hold the host worker while another context runs - only needed for the pre-encode with MTP,
        //   which gave nothing on the iPhone 18 (batches of 1-3 tokens: 34 of 78 graphs dropped). Off: the device event, as before
        const char * pm = getenv("VX_PREENCODE_MULTI");
        res->host_event = (pm != NULL && atoi(pm) != 0) ? ggml_metal_device_host_event_new(dev) : NULL;

        res->pipelines_ext = ggml_metal_pipelines_init();

        return res;
    }
}

static void ggml_metal_preencode_drop(ggml_metal_t ctx);
static void ggml_metal_preencode_unreg(ggml_metal_t ctx);
static int64_t g_pre_kicks, g_pre_hits, g_pre_drops;

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    ggml_metal_preencode_unreg(ctx);
    ggml_metal_preencode_drop(ctx);
    if (getenv("GGML_METAL_PREENCODE")) {
        fprintf(stderr, "ggml_metal_preencode: %lld started, %lld committed, %lld dropped\n",
                (long long) g_pre_kicks, (long long) g_pre_hits, (long long) g_pre_drops);
    }

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
        [ctx->buf_refs release];
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);

        const int n_fusions = ggml_metal_fusion_info_n_fusions(ctx->finfo);
        for (int i = 0; i < n_fusions; i++) {
            const uint64_t count = ggml_metal_fusion_info_count(ctx->finfo, i);
            if (count == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_metal_fusion_info_label(ctx->finfo, i), count);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);
    ggml_metal_device_event_free(ctx->dev, ctx->ev_sync);
    ggml_metal_device_host_event_free(ctx->host_event);
    ctx->host_event = NULL;

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // the graph encoded ahead reads the graph's nodes: llama may rebuild the graph in the same memory once
    //   synchronized, so the background encode must be over by then
    if (ctx->pre_running) {
        dispatch_semaphore_wait(ctx->pre_sem, DISPATCH_TIME_FOREVER);
        ctx->pre_running = false;
    }

    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_src];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_dst];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandQueue> dst_queue = ggml_metal_device_get_queue(ctx_dst->dev);
        id<MTLCommandBuffer> sync_cmd_buf = [dst_queue commandBuffer];

        ggml_metal_event_encode_signal(ctx_dst->ev_sync, sync_cmd_buf);

        [sync_cmd_buf commit];

        [ctx_dst->cmd_bufs_ext addObject:sync_cmd_buf];
        ctx_dst->cmd_buf_last = sync_cmd_buf;

        [sync_cmd_buf retain];

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        ggml_metal_event_encode_wait(ctx_dst->ev_sync, cmd_buf);
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

// how the graph is cut into command buffers (the usual path and the graph encoded ahead cut it the same way):
//   the main thread encodes [0, cb_start[0]) and the extra command buffer i encodes [cb_start[i], cb_start[i + 1])
static void ggml_metal_graph_plan(ggml_metal_t ctx, struct ggml_cgraph * gf, int n_main) {
    const int n_cb = ctx->n_cb;

    // with host ops (expert streaming) the first split goes right after the first one at or past n_main: a host op
    //   never fuses with its neighbours. Graphs without host ops keep the usual split
    int n_first = MIN(n_main, gf->n_nodes);
    if (n_cb > 0) {
        for (int b = n_first; b < gf->n_nodes; ++b) {
            const enum ggml_op op = gf->nodes[b - 1]->op;
            if (op == GGML_OP_CUSTOM || op == GGML_OP_MAP_CUSTOM1 || op == GGML_OP_MAP_CUSTOM2 || op == GGML_OP_MAP_CUSTOM3) {
                n_first = b;
                break;
            }
        }
    }

    // a fusion cannot span two command buffers, so each boundary moves to the end of the fusable group it falls
    // into and the encoders fuse the same nodes as with a single command buffer
    const int n_rest   = gf->n_nodes - n_first;
    const int n_per_cb = n_cb > 0 ? (n_rest + n_cb - 1) / n_cb : 0;

    int i = 0;
    for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
        const int target = MIN(n_first + cb_idx*n_per_cb, gf->n_nodes);
        while (i < target) {
            i += ggml_metal_fusion_max(gf, i);
        }
        ctx->cb_start[cb_idx] = MIN(i, gf->n_nodes);
    }
    ctx->cb_start[n_cb] = gf->n_nodes;
}

// encoding the next graph ahead (GGML_METAL_PREENCODE=1). During generation every token runs the same
//   graph (llama.cpp reuses it): only the inputs change (token, position, mask, KV slot), and those are data the kernels
//   read when they run, not part of the commands. So once a graph is committed, the same graph is encoded again on a
//   background queue while the GPU runs it, into command buffers that are not committed. When llama.cpp computes the
//   next token (inputs already written) and it is the same graph, they are committed as they are and the GPU starts
//   without waiting for the CPU to encode: same kernels, same order, same arguments. If the graph was rebuilt
//   (graph_gen, bumped by graph_optimize) or anything else is computed, they are dropped without ever running - nothing
//   reaches the GPU, which matters for in-place recurrent state - and their host calls are withdrawn from the worker.
//   GGML_METAL_PREENCODE=2 also checks a hash of every node before committing (testing). Needs GGML_METAL_HOST_OPS_POLL
//   (the listener's host calls cannot be withdrawn)
static int64_t     g_pre_kicks = 0, g_pre_hits = 0, g_pre_drops = 0;
static pthread_mutex_t g_pre_mtx = PTHREAD_MUTEX_INITIALIZER;
static ggml_metal_t    g_pre_ctxs[64];
static int             g_pre_n_ctxs = 0;

static void ggml_metal_preencode_reg(ggml_metal_t ctx) {
    pthread_mutex_lock(&g_pre_mtx);
    for (int i = 0; i < g_pre_n_ctxs; ++i) {
        if (g_pre_ctxs[i] == ctx) {
            pthread_mutex_unlock(&g_pre_mtx);
            return;
        }
    }
    if (g_pre_n_ctxs < 64) {
        g_pre_ctxs[g_pre_n_ctxs++] = ctx;
    } else {
        GGML_LOG_WARN("%s: more than 64 contexts pre-encode: this one is left out of ggml_backend_metal_preencode_drop_all\n", __func__);
    }
    pthread_mutex_unlock(&g_pre_mtx);
}

static void ggml_metal_preencode_unreg(ggml_metal_t ctx) {
    pthread_mutex_lock(&g_pre_mtx);
    for (int i = 0; i < g_pre_n_ctxs; ++i) {
        if (g_pre_ctxs[i] == ctx) {
            g_pre_ctxs[i] = g_pre_ctxs[--g_pre_n_ctxs];
            break;
        }
    }
    pthread_mutex_unlock(&g_pre_mtx);
}

static uint64_t ggml_metal_graph_sig(const struct ggml_cgraph * gf) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t) gf->n_nodes;
#define ZMIX(x) h = (h ^ (uint64_t) (x)) * 1099511628211ull
    for (int i = 0; i < gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        ZMIX((uintptr_t) t); ZMIX(t->op); ZMIX((uintptr_t) t->data);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) { ZMIX(t->ne[d]); ZMIX(t->nb[d]); }
        for (int k = 0; k < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++k) { ZMIX((uint32_t) t->op_params[k]); }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const struct ggml_tensor * src = t->src[k];
            ZMIX((uintptr_t) src);
            if (src) { ZMIX((uintptr_t) src->data); for (int d = 0; d < GGML_MAX_DIMS; ++d) { ZMIX(src->ne[d]); ZMIX(src->nb[d]); } }
        }
    }
#undef ZMIX
    return h;
}

static void ggml_metal_preencode_drop(ggml_metal_t ctx) {
    if (ctx->pre_running) {
        dispatch_semaphore_wait(ctx->pre_sem, DISPATCH_TIME_FOREVER);
        ctx->pre_running = false;
    }
    if (!ctx->pre_pending) {
        return;
    }
    ctx->pre_pending = false;
    ggml_metal_device_host_calls_discard_ev(ctx->dev, ctx->host_event, ctx->pre_host_base,
            ctx->pre_host_base + 2*(uint64_t) ctx->pre_n_nodes + 2, ggml_metal_host_call_free);
    for (int i = 0; i <= ctx->pre_n_cb; ++i) {
        if (ctx->pre_bufs[i]) {
            [ctx->pre_bufs[i] release];
            ctx->pre_bufs[i] = nil;
        }
    }
    g_pre_drops++;
}

// after committing gf: encode it again ahead if it is a repeated graph (the second token of a generation on)
static void ggml_metal_preencode_maybe(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    const bool repeated = gf == ctx->last_gf && ctx->graph_gen == ctx->last_gen && gf->n_nodes == ctx->last_n_nodes;
    ctx->last_gf      = gf;
    ctx->last_gen     = ctx->graph_gen;
    ctx->last_n_nodes = gf->n_nodes;

    const char * pe   = getenv("GGML_METAL_PREENCODE");
    const char * poll = getenv("GGML_METAL_HOST_OPS_POLL");
    if (!pe || atoi(pe) == 0 || !repeated || ctx->capture_compute >= 0 || ctx->n_cb > 2 ||
        (ggml_metal_device_get_props(ctx->dev)->use_host_ops && !(poll && atoi(poll) != 0))) {
        return;
    }
    const bool verify = atoi(pe) >= 2;
    const int  n_cb   = ctx->n_cb;

    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        for (int i = 0; i <= n_cb; ++i) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];
            ctx->pre_bufs[i] = cmd_buf;
        }
    }
    const int n_main = MAX(64, 0.1*gf->n_nodes);
    ctx->pre_gf      = gf;
    ctx->pre_gen     = ctx->graph_gen;
    ctx->pre_n_nodes = gf->n_nodes;
    ctx->pre_n_cb    = n_cb;
    ctx->pre_running = true;
    ctx->pre_pending = true;
    ggml_metal_preencode_reg(ctx);
    g_pre_kicks++;

    dispatch_async(ctx->pre_queue, ^{
        @autoreleasepool {
            ctx->gf            = gf;
            ctx->host_base     = ggml_metal_device_host_values_reserve(ctx->dev, 2*(uint64_t) gf->n_nodes + 2);
            ctx->pre_host_base = ctx->host_base;
            ggml_metal_graph_plan(ctx, gf, n_main);
            ctx->enc_hold = true;
            ctx->encode_async(n_cb);
            if (n_cb > 0) {
                dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);
            }
            ctx->enc_hold = false;
            if (verify) {
                ctx->pre_sig = ggml_metal_graph_sig(gf);
            }
        }
        dispatch_semaphore_signal(ctx->pre_sem);
    });
}

// the graph about to be computed: commit the copy encoded ahead if it is the same graph (true), drop it otherwise
static bool ggml_metal_preencode_take(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->pre_running) {
        dispatch_semaphore_wait(ctx->pre_sem, DISPATCH_TIME_FOREVER);
        ctx->pre_running = false;
    }
    if (!ctx->pre_pending) {
        return false;
    }
    bool ok = gf == ctx->pre_gf && ctx->graph_gen == ctx->pre_gen && gf->n_nodes == ctx->pre_n_nodes &&
              ctx->n_cb == ctx->pre_n_cb && ctx->capture_compute < 0;
    const char * pe = getenv("GGML_METAL_PREENCODE");
    if (ok && pe && atoi(pe) >= 2 && ggml_metal_graph_sig(gf) != ctx->pre_sig) {
        GGML_LOG_WARN("%s: graph encoded ahead does not match the graph to compute: dropped\n", __func__);
        ok = false;
    }
    if (!ok) {
        ggml_metal_preencode_drop(ctx);
        return false;
    }
    ctx->pre_pending = false;
    ggml_metal_device_rsets_keep_alive(ctx->dev);
    // release staged host calls of this pre-encoded graph into the worker right before committing
    if (ctx->host_event != NULL) {
        ggml_metal_device_host_calls_activate(ctx->dev, ctx->host_event, ctx->pre_host_base,
                ctx->pre_host_base + 2*(uint64_t) ctx->pre_n_nodes + 2);
    }
    // same order as the usual path: the main thread's buffer first
    @autoreleasepool {
        const int n_cb = ctx->n_cb;
        for (int k = 0; k <= n_cb; ++k) {
            const int i = k == 0 ? n_cb : k - 1;
            if (ctx->cmd_bufs[i].obj) {
                [ctx->cmd_bufs[i].obj release];
            }
            ctx->cmd_bufs[i].obj = ctx->pre_bufs[i];
            ctx->pre_bufs[i] = nil;
            ggml_metal_gpu_time_hook(ctx->cmd_bufs[i].obj);
            [ctx->cmd_bufs[i].obj commit];
            ctx->cmd_buf_last = ctx->cmd_bufs[i].obj;
        }
    }
    g_pre_hits++;
    return true;
}

void ggml_backend_metal_preencode_report(int64_t out[3], bool reset) {
    out[0] = g_pre_kicks; out[1] = g_pre_hits; out[2] = g_pre_drops;
    if (reset) {
        g_pre_kicks = g_pre_hits = g_pre_drops = 0;
    }
}

void ggml_backend_metal_preencode_drop_all(void) {
    // under the registry lock: ggml_metal_free unregisters its context (same lock) before freeing it, so a context cannot
    //   be freed while it is being dropped here
    pthread_mutex_lock(&g_pre_mtx);
    for (int i = 0; i < g_pre_n_ctxs; ++i) {
        ggml_metal_preencode_drop(g_pre_ctxs[i]);
    }
    pthread_mutex_unlock(&g_pre_mtx);
}

// GGML_METAL_GPU_TIME=N: every N graphs, the mean GPU time of their command buffers (GPUEndTime - GPUStartTime, summed)
//   and the mean wall time between graph starts, to tell GPU work from encoding and waits
static int ggml_metal_gpu_time_every(void) {
    static int n = -1;
    if (n < 0) { const char * v = getenv("GGML_METAL_GPU_TIME"); n = v ? atoi(v) : 0; }
    return n;
}
static _Atomic(int64_t) g_gpu_time_ns = 0;
static void ggml_metal_gpu_time_hook(id<MTLCommandBuffer> cb) {
    if (ggml_metal_gpu_time_every() <= 0) { return; }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
        const double dt = b.GPUEndTime - b.GPUStartTime;
        if (dt > 0) { g_gpu_time_ns += (int64_t) (dt*1e9); }
    }];
}
static void ggml_metal_gpu_time_graph(void) {
    const int every = ggml_metal_gpu_time_every();
    if (every <= 0) { return; }
    static int n = 0;
    static int64_t t0 = 0;
    const int64_t now = ggml_time_us();
    if (n == 0) { t0 = now; g_gpu_time_ns = 0; }
    if (++n > every) {
        GGML_LOG_INFO("%s: %d graphs: GPU %.3f ms/graph, wall %.3f ms/graph\n", __func__, every,
                (double) g_gpu_time_ns/1e6/every, (double) (now - t0)/1e3/every);
        n = 1; t0 = now; g_gpu_time_ns = 0;
    }
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    ggml_metal_gpu_time_graph();
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    // the graph encoded ahead, if it is this one
    if (ggml_metal_preencode_take(ctx, gf)) {
        ggml_metal_preencode_maybe(ctx, gf);
        return GGML_STATUS_SUCCESS;
    }

    // number of nodes encoded by the main thread (empirically determined)
    const int n_main = MAX(64, 0.1*gf->n_nodes);

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_main nodes are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        // two host-op event values per node (only host ops use theirs)
        ctx->host_base = ggml_metal_device_host_values_reserve(ctx->dev, 2*(uint64_t) gf->n_nodes + 2);

        ggml_metal_graph_plan(ctx, gf, n_main);

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                const bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error];

                [descriptor release];

                if (!ok) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", __func__, [[error localizedDescription] UTF8String]);
                    [ctx->capture_scope release];
                    ctx->capture_scope = nil;
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // with one command buffer thread (the default), encode the graph in chunks and commit each chunk as soon as it
        // is encoded, so the GPU runs a chunk while the next one is encoded. the path below lets the GPU wait while the
        // last 90% of the nodes are encoded. the abort callback and the capture keep the path below
        // Vortiax: off by default (GGML_METAL_CHUNK_COMMIT=1 to try): this path skips the MoE streaming host ops and the
        //   pre-encoded graphs of the path below (the host ops read stale expert ids with it)
        static int chunk_commit = -1;
        if (chunk_commit < 0) { const char * v = getenv("GGML_METAL_CHUNK_COMMIT"); chunk_commit = v != NULL && atoi(v) != 0; }
        if (chunk_commit && n_cb == 1 && ctx->abort_callback == NULL && !use_capture) {
            const int n_nodes_chunk = 256;

            for (int i0 = 0; i0 < gf->n_nodes; ) {
                // a fusion cannot span two command buffers, so a chunk ends at the end of a fusable group
                int i1 = i0;
                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {
                    i1 += ggml_metal_fusion_max(gf, i1);
                }
                i1 = MIN(i1, gf->n_nodes);

                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];

                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,
                        ctx->use_concurrency, false, ctx->debug_graph);
                ggml_metal_op_set_host_state(ctx_op, ctx->host_base, ctx->host_event, false);

                for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                    const int res = ggml_metal_op_encode(ctx_op, idx);
                    if (res == 0) {
                        break;
                    }

                    idx += res - 1;
                }

                ggml_metal_op_free(ctx_op);

                [cmd_buf commit];

                // checked and released by ggml_metal_synchronize
                [ctx->cmd_bufs_ext addObject:cmd_buf];

                ctx->cmd_buf_last = cmd_buf;

                i0 = i1;
            }

            return GGML_STATUS_SUCCESS;
        }

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            enum ggml_status res = GGML_STATUS_SUCCESS;

            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    res = GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb && res == GGML_STATUS_SUCCESS; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }
                    res = GGML_STATUS_FAILED;
                    break;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    res = GGML_STATUS_ABORTED;
                    break;
                }

                ggml_metal_gpu_time_hook(next_buffer);
                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            [ctx->capture_scope release];
            ctx->capture_scope = nil;

            ctx->capture_started = false;

            if (res != GGML_STATUS_SUCCESS) {
                return res;
            }
        }
    }

    ggml_metal_preencode_maybe(ctx, gf);

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    //const int64_t t_start = ggml_time_us();

    // called by the scheduler for every newly built split graph: a graph encoded ahead is stale from now on
    ctx->graph_gen++;

    if (ctx->use_graph_optimize) {
        ggml_graph_optimize(gf);
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml_metal_fusion_info_stats(ctx->finfo)) {
        n_cb = 0;
    }

    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        int idx_start = 0;
        int idx_end   = ctx->cb_start[0];

        if (cb_idx < n_cb_l) {
            idx_start = ctx->cb_start[cb_idx];
            idx_end   = ctx->cb_start[cb_idx + 1];
        }

        id<MTLCommandBuffer> cmd_buf = ctx->enc_hold ? ctx->pre_bufs[cb_idx] : ctx->cmd_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            ctx->finfo,
            idx_start,
            idx_end,
            ctx->use_concurrency,
            ctx->capture_compute == 0,
            ctx->debug_graph);

        ggml_metal_op_set_host_state(ctx_op, ctx->host_base, ctx->host_event, ctx->enc_hold && ctx->host_event != NULL);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        if (!ctx->enc_hold && (cb_idx < 2 || ctx->abort_callback == NULL)) {
            ggml_metal_gpu_time_hook(cmd_buf);
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
