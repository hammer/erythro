/* In-process XLA FFI C-ABI trampoline for Blood-generated PTX kernels.
 *
 * XLA invokes registered FFI handlers from its internal C++ worker threads, so
 * dispatch, context-keyed CUmodule caching, and argument marshaling stay inside
 * pure C11 + pthread primitives without touching the Blood runtime.
 *
 * Loads libcuda.so.1 lazily via dlopen so CPU-only builds need no CUDA toolkit,
 * no nvcc, no C++ compiler, and no xla/ffi/api/ffi.h headers.
 */
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- XLA FFI C ABI (verified against xla/ffi/api/c_api.h) ---------------- */

typedef struct HemaxXlaFfiApi HemaxXlaFfiApi;
typedef struct HemaxXlaFfiError HemaxXlaFfiError;
typedef struct HemaxXlaFfiInvokeContext HemaxXlaFfiInvokeContext;

typedef struct HemaxXlaFfiInternalExtension {
  size_t struct_size;
  int32_t type; /* 1 == XLA_FFI_Extension_Metadata */
  struct HemaxXlaFfiInternalExtension* next;
} HemaxXlaFfiInternalExtension;

typedef struct {
  size_t struct_size;
  HemaxXlaFfiInternalExtension* extension_start;
  int32_t major_version;
  int32_t minor_version;
} HemaxXlaFfiApiVersion;

typedef struct {
  size_t struct_size;
  HemaxXlaFfiApiVersion api_version;
  uint32_t traits;
  int64_t state_type_id;
} HemaxXlaFfiMetadata;

typedef struct {
  HemaxXlaFfiInternalExtension extension_base;
  HemaxXlaFfiMetadata* metadata;
} HemaxXlaFfiMetadataExtension;

typedef struct {
  size_t struct_size;
  HemaxXlaFfiInternalExtension* extension_start;
  const char* message;
  int32_t errc;
} HemaxXlaFfiErrorCreateArgs;

typedef struct {
  size_t struct_size;
  HemaxXlaFfiInternalExtension* extension_start;
  int32_t dtype;
  void* data;
  int64_t rank;
  int64_t* dims;
} HemaxXlaFfiBuffer;

typedef struct {
  size_t struct_size;
  HemaxXlaFfiInternalExtension* extension_start;
  int64_t size;
  int32_t* types;
  void** args;
} HemaxXlaFfiArgs;

typedef struct {
  size_t struct_size;
  HemaxXlaFfiInternalExtension* extension_start;
  int64_t size;
  int32_t* types;
  void** rets;
} HemaxXlaFfiRets;

typedef struct {
  const char* ptr;
  size_t len;
} HemaxXlaFfiByteSpan;

typedef struct {
  int32_t dtype;
  void* value;
} HemaxXlaFfiScalar;

typedef struct {
  size_t struct_size;
  HemaxXlaFfiInternalExtension* extension_start;
  int64_t size;
  int32_t* types;
  HemaxXlaFfiByteSpan** names;
  void** attrs;
} HemaxXlaFfiAttrs;

typedef struct {
  size_t struct_size;
  HemaxXlaFfiInternalExtension* extension_start;
  const HemaxXlaFfiApi* api;
  HemaxXlaFfiInvokeContext* ctx;
  int32_t stage; /* 3 == XLA_FFI_ExecutionStage_EXECUTE */
  HemaxXlaFfiArgs args;
  HemaxXlaFfiRets rets;
  HemaxXlaFfiAttrs attrs;
  void* future;
} HemaxXlaFfiCallFrame;

typedef struct {
  size_t struct_size;
  HemaxXlaFfiInternalExtension* extension_start;
  HemaxXlaFfiInvokeContext* ctx;
  void* stream;
} HemaxXlaFfiStreamGetArgs;

typedef HemaxXlaFfiError* (*HemaxXlaFfiErrorCreateFn)(HemaxXlaFfiErrorCreateArgs*);
typedef HemaxXlaFfiError* (*HemaxXlaFfiStreamGetFn)(HemaxXlaFfiStreamGetArgs*);

struct HemaxXlaFfiApi {
  size_t struct_size;
  HemaxXlaFfiInternalExtension* extension_start;
  HemaxXlaFfiApiVersion api_version;
  const void* internal_api;
  HemaxXlaFfiErrorCreateFn error_create;   /* offset 48 */
  void* error_get_details;                 /* offset 56 */
  void* error_destroy;                     /* offset 64 */
  void* handler_register;                  /* offset 72 */
  HemaxXlaFfiStreamGetFn stream_get;       /* offset 80 */
};

_Static_assert(sizeof(HemaxXlaFfiInternalExtension) == 24, "InternalExtension size");
_Static_assert(sizeof(HemaxXlaFfiApiVersion) == 24, "ApiVersion size");
_Static_assert(sizeof(HemaxXlaFfiMetadata) == 48, "Metadata size");
_Static_assert(offsetof(HemaxXlaFfiMetadata, traits) == 32, "Metadata.traits offset");
_Static_assert(sizeof(HemaxXlaFfiMetadataExtension) == 32, "MetadataExtension size");
_Static_assert(sizeof(HemaxXlaFfiBuffer) == 48, "Buffer size");
_Static_assert(offsetof(HemaxXlaFfiBuffer, data) == 24, "Buffer.data offset");
_Static_assert(offsetof(HemaxXlaFfiBuffer, dims) == 40, "Buffer.dims offset");
_Static_assert(sizeof(HemaxXlaFfiArgs) == 40, "Args size");
_Static_assert(sizeof(HemaxXlaFfiRets) == 40, "Rets size");
_Static_assert(sizeof(HemaxXlaFfiAttrs) == 48, "Attrs size");
_Static_assert(sizeof(HemaxXlaFfiCallFrame) == 176, "CallFrame size");
_Static_assert(offsetof(HemaxXlaFfiCallFrame, args) == 40, "CallFrame.args offset");
_Static_assert(offsetof(HemaxXlaFfiCallFrame, rets) == 80, "CallFrame.rets offset");
_Static_assert(offsetof(HemaxXlaFfiCallFrame, attrs) == 120, "CallFrame.attrs offset");
_Static_assert(offsetof(HemaxXlaFfiErrorCreateArgs, errc) == 24, "ErrorCreateArgs.errc");
_Static_assert(sizeof(HemaxXlaFfiStreamGetArgs) == 32, "StreamGetArgs size");
_Static_assert(offsetof(HemaxXlaFfiApi, error_create) == 48, "Api.error_create offset");
_Static_assert(offsetof(HemaxXlaFfiApi, stream_get) == 80, "Api.stream_get offset");

enum {
  HEMAX_FFI_ERR_INVALID_ARGUMENT = 3,
  HEMAX_FFI_ERR_INTERNAL = 13,
  HEMAX_FFI_EXT_METADATA = 1,
  HEMAX_FFI_STAGE_EXECUTE = 3,
  HEMAX_FFI_ARG_BUFFER = 1,
  HEMAX_FFI_RET_BUFFER = 1,
  HEMAX_FFI_ATTR_SCALAR = 3,
  HEMAX_FFI_DTYPE_S32 = 4,
  HEMAX_FFI_DTYPE_S64 = 5,
  HEMAX_FFI_DTYPE_F32 = 11,
  HEMAX_FFI_DTYPE_BF16 = 16,
  HEMAX_FFI_ERROR_CREATE_STRUCT_SIZE = 28,
  HEMAX_FFI_METADATA_STRUCT_SIZE = 36,
};

/* ---------------- Declarative PTX Launch Spec Constants ---------------- */

enum {
  HEMAX_PTX_MAX_SLOTS = 128,
  HEMAX_PTX_MAX_EXPECT = 16,
  HEMAX_PTX_MAX_PARAMS = 32,
  HEMAX_PTX_MAX_CONTEXTS = 16,
  HEMAX_PTX_ATTR_NAME_MAX = 64,
};

enum {
  PTX_GRID_FIXED = 0,
  PTX_GRID_COVER_ARG_ELEMS = 1,
  PTX_GRID_COVER_RET_ELEMS = 2,
  PTX_GRID_COVER_ARG_DIM = 3,
  PTX_GRID_COVER_RET_DIM = 4,
  PTX_GRID_ARG_DIM = 5,
  PTX_GRID_RET_DIM = 6,
};

enum {
  PTX_PARAM_ARG_PTR = 1,
  PTX_PARAM_RET_PTR = 2,
  PTX_PARAM_ARG_DIM_I64 = 3,
  PTX_PARAM_ARG_DIM_U32 = 4,
  PTX_PARAM_ARG_ELEMS_I64 = 5,
  PTX_PARAM_ARG_ELEMS_U32 = 6,
  PTX_PARAM_RET_DIM_I64 = 7,
  PTX_PARAM_RET_DIM_U32 = 8,
  PTX_PARAM_RET_ELEMS_I64 = 9,
  PTX_PARAM_RET_ELEMS_U32 = 10,
  PTX_PARAM_ATTR_F32 = 11,
  PTX_PARAM_ATTR_I64 = 12,
  PTX_PARAM_CONST_U64 = 13,
  PTX_PARAM_CONST_U32 = 14,
  PTX_PARAM_CONST_F32 = 15,
};

/* ---------------- Lazy CUDA Driver API ---------------- */

typedef int (*CuCtxGetCurrentFn)(uint64_t* ctx);
typedef int (*CuCtxGetDeviceFn)(int* dev);
typedef int (*CuDeviceGetAttrFn)(int* pi, int attrib, int dev);
typedef int (*CuModuleLoadDataExFn)(uint64_t* mod, const void* image, unsigned int num_opts,
                                    uint32_t* opts, void** opt_vals);
typedef int (*CuModuleGetFunctionFn)(uint64_t* fn, uint64_t mod, const char* name);
typedef int (*CuFuncGetParamInfoFn)(uint64_t fn, size_t idx, size_t* offset, size_t* size);
typedef int (*CuLaunchKernelFn)(uint64_t fn, uint32_t gx, uint32_t gy, uint32_t gz,
                                uint32_t bx, uint32_t by, uint32_t bz, uint32_t smem,
                                void* stream, void** kernel_params, void** extra);
typedef int (*CuGetErrorNameFn)(int err, const char** name);

typedef struct {
  int loaded;
  void* lib;
  CuCtxGetCurrentFn ctx_get_current;
  CuCtxGetDeviceFn ctx_get_device;
  CuDeviceGetAttrFn device_get_attr;
  CuModuleLoadDataExFn module_load_ex;
  CuModuleGetFunctionFn module_get_fn;
  CuFuncGetParamInfoFn func_param_info;
  CuLaunchKernelFn launch_kernel;
  CuGetErrorNameFn get_error_name;
} CudaDriver;

static pthread_mutex_t g_ptx_mu = PTHREAD_MUTEX_INITIALIZER;
static CudaDriver g_cuda = {0};

static int ensure_cuda_loaded_locked(char* err_buf, size_t err_cap) {
  if (g_cuda.loaded) return 0;
  void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!lib) {
    snprintf(err_buf, err_cap, "hemax PTX FFI: failed to dlopen libcuda.so.1: %s",
             dlerror() ? dlerror() : "unknown error");
    return -1;
  }
#define LOAD_CU(field, sym)                                                    \
  do {                                                                         \
    g_cuda.field = dlsym(lib, sym);                                            \
    if (!g_cuda.field) {                                                       \
      snprintf(err_buf, err_cap, "hemax PTX FFI: missing CUDA symbol %s", sym); \
      dlclose(lib);                                                            \
      memset(&g_cuda, 0, sizeof(g_cuda));                                      \
      return -1;                                                               \
    }                                                                          \
  } while (0)
  LOAD_CU(ctx_get_current, "cuCtxGetCurrent");
  LOAD_CU(ctx_get_device, "cuCtxGetDevice");
  LOAD_CU(device_get_attr, "cuDeviceGetAttribute");
  LOAD_CU(module_load_ex, "cuModuleLoadDataEx");
  LOAD_CU(module_get_fn, "cuModuleGetFunction");
  LOAD_CU(func_param_info, "cuFuncGetParamInfo");
  LOAD_CU(launch_kernel, "cuLaunchKernel");
  g_cuda.get_error_name = (CuGetErrorNameFn)dlsym(lib, "cuGetErrorName");
#undef LOAD_CU
  g_cuda.lib = lib;
  g_cuda.loaded = 1;
  return 0;
}

static const char* cuda_err_name(int rc) {
  if (g_cuda.get_error_name) {
    const char* s = NULL;
    if (g_cuda.get_error_name(rc, &s) == 0 && s) return s;
  }
  return "CUresult";
}

/* ---------------- Slot Table & Context-Keyed Module Cache ---------------- */

typedef struct {
  int32_t dtype;     /* -1 = any */
  int32_t rank;      /* -1 = any */
  int32_t alias_arg; /* -1 = no alias requirement (rets only) */
} BufferExpect;

typedef struct {
  int32_t kind;
  uint32_t index;
  uint32_t axis;
  char attr_name[HEMAX_PTX_ATTR_NAME_MAX];
  uint64_t u64_val;
  float f32_val;
} ParamBind;

typedef struct {
  size_t offset;
  size_t size;
} CuParamLayout;

typedef struct {
  uint64_t cu_ctx;
  uint64_t cu_mod;
  uint64_t cu_fn;
  uint32_t num_params;
  size_t param_bytes;
  CuParamLayout layout[HEMAX_PTX_MAX_PARAMS];
} CachedKernel;

typedef struct {
  int in_use;
  int sealed;
  char* target_name;
  char* entry_name;
  char* ptx_source;
  uint32_t bx, by, bz;
  uint32_t shared_bytes;
  int32_t grid_kind;
  uint32_t grid_buf;
  uint32_t grid_axis;
  uint32_t grid_div;
  int32_t expected_args; /* -1 if unchecked */
  int32_t expected_rets; /* -1 if unchecked */
  BufferExpect arg_expect[HEMAX_PTX_MAX_EXPECT];
  BufferExpect ret_expect[HEMAX_PTX_MAX_EXPECT];
  uint32_t num_params;
  ParamBind params[HEMAX_PTX_MAX_PARAMS];
  uint32_t num_cached;
  CachedKernel cached[HEMAX_PTX_MAX_CONTEXTS];
} PtxSlot;

static PtxSlot g_slots[HEMAX_PTX_MAX_SLOTS];

/* Optional CPU dry-run hook used solely by hemax_ptx_selftest(). */
typedef struct {
  int active;
  uint32_t grid_x;
  uint32_t block_x;
  uint32_t num_params;
  uint64_t values[HEMAX_PTX_MAX_PARAMS];
  uint32_t widths[HEMAX_PTX_MAX_PARAMS];
  void* stream;
} DryRunCapture;

static DryRunCapture g_dry_run = {0};

static HemaxXlaFfiError* ffi_make_error(const HemaxXlaFfiApi* api, int32_t code,
                                        const char* msg) {
  if (!api || !api->error_create) return NULL;
  HemaxXlaFfiErrorCreateArgs args;
  memset(&args, 0, sizeof(args));
  args.struct_size = HEMAX_FFI_ERROR_CREATE_STRUCT_SIZE;
  args.message = msg;
  args.errc = code;
  return api->error_create(&args);
}

static int64_t buffer_elems(const HemaxXlaFfiBuffer* buf, int* ok) {
  int64_t n = 1;
  for (int64_t i = 0; i < buf->rank; ++i) {
    int64_t d = buf->dims[i];
    if (d < 0) {
      *ok = 0;
      return 0;
    }
    if (d == 0) return 0;
    if (n > INT64_MAX / d) {
      *ok = 0;
      return 0;
    }
    n *= d;
  }
  return n;
}

static int lookup_attr_scalar(const HemaxXlaFfiAttrs* attrs, const char* name,
                              int32_t expected_dtype, void** out_val) {
  size_t name_len = strlen(name);
  for (int64_t i = 0; i < attrs->size; ++i) {
    if (attrs->types[i] != HEMAX_FFI_ATTR_SCALAR) continue;
    const HemaxXlaFfiByteSpan* span = attrs->names[i];
    if (!span || span->len != name_len) continue;
    if (memcmp(span->ptr, name, name_len) != 0) continue;
    const HemaxXlaFfiScalar* sc = (const HemaxXlaFfiScalar*)attrs->attrs[i];
    if (!sc || sc->dtype != expected_dtype || !sc->value) return -1;
    *out_val = sc->value;
    return 0;
  }
  return -1;
}

static int get_or_load_kernel(PtxSlot* slot, CachedKernel* out_kernel,
                              char* err_buf, size_t err_cap) {
  pthread_mutex_lock(&g_ptx_mu);
  if (ensure_cuda_loaded_locked(err_buf, err_cap) != 0) {
    pthread_mutex_unlock(&g_ptx_mu);
    return -1;
  }
  uint64_t cu_ctx = 0;
  int rc = g_cuda.ctx_get_current(&cu_ctx);
  if (rc != 0 || cu_ctx == 0) {
    snprintf(err_buf, err_cap, "hemax PTX FFI: no active CUDA context (%s=%d)",
             cuda_err_name(rc), rc);
    pthread_mutex_unlock(&g_ptx_mu);
    return -1;
  }
  for (uint32_t i = 0; i < slot->num_cached; ++i) {
    if (slot->cached[i].cu_ctx == cu_ctx) {
      *out_kernel = slot->cached[i];
      pthread_mutex_unlock(&g_ptx_mu);
      return 0;
    }
  }
  if (slot->num_cached >= HEMAX_PTX_MAX_CONTEXTS) {
    snprintf(err_buf, err_cap, "hemax PTX FFI: exceeded %d CUDA contexts for %s",
             HEMAX_PTX_MAX_CONTEXTS, slot->entry_name);
    pthread_mutex_unlock(&g_ptx_mu);
    return -1;
  }

  /* JIT-compile PTX on XLA's active CUDA context with error log capture. */
  char jit_log[4096];
  memset(jit_log, 0, sizeof(jit_log));
  uint32_t opts[2] = {5u /* CU_JIT_ERROR_LOG_BUFFER */,
                      6u /* CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES */};
  void* vals[2] = {jit_log, (void*)(uintptr_t)sizeof(jit_log)};
  uint64_t cu_mod = 0;
  rc = g_cuda.module_load_ex(&cu_mod, slot->ptx_source, 2u, opts, vals);
  if (rc != 0) {
    snprintf(err_buf, err_cap, "hemax PTX FFI: cuModuleLoadDataEx failed for %s (%s=%d): %.512s",
             slot->entry_name, cuda_err_name(rc), rc, jit_log);
    pthread_mutex_unlock(&g_ptx_mu);
    return -1;
  }

  uint64_t cu_fn = 0;
  rc = g_cuda.module_get_fn(&cu_fn, cu_mod, slot->entry_name);
  if (rc != 0) {
    snprintf(err_buf, err_cap, "hemax PTX FFI: cuModuleGetFunction(%s) failed (%s=%d)",
             slot->entry_name, cuda_err_name(rc), rc);
    pthread_mutex_unlock(&g_ptx_mu);
    return -1;
  }

  CachedKernel ck;
  memset(&ck, 0, sizeof(ck));
  ck.cu_ctx = cu_ctx;
  ck.cu_mod = cu_mod;
  ck.cu_fn = cu_fn;
  ck.num_params = slot->num_params;
  for (uint32_t i = 0; i < slot->num_params; ++i) {
    size_t off = 0, sz = 0;
    rc = g_cuda.func_param_info(cu_fn, (size_t)i, &off, &sz);
    if (rc != 0 || (sz != 4 && sz != 8)) {
      snprintf(err_buf, err_cap,
               "hemax PTX FFI: cuFuncGetParamInfo(%s, %u) failed (rc=%d, size=%zu)",
               slot->entry_name, i, rc, sz);
      pthread_mutex_unlock(&g_ptx_mu);
      return -1;
    }
    ck.layout[i].offset = off;
    ck.layout[i].size = sz;
    if (off + sz > ck.param_bytes) ck.param_bytes = off + sz;
  }
  slot->cached[slot->num_cached++] = ck;
  *out_kernel = ck;
  pthread_mutex_unlock(&g_ptx_mu);
  return 0;
}

static HemaxXlaFfiError* dispatch_slot(int slot_id, HemaxXlaFfiCallFrame* cf) {
  if (!cf) return NULL;
  /* Handle XLA FFI metadata query during handler registration / compilation. */
  if (cf->extension_start != NULL &&
      cf->extension_start->type == HEMAX_FFI_EXT_METADATA) {
    HemaxXlaFfiMetadataExtension* ext =
        (HemaxXlaFfiMetadataExtension*)cf->extension_start;
    if (ext->metadata) {
      ext->metadata->api_version.struct_size = sizeof(HemaxXlaFfiApiVersion);
      ext->metadata->api_version.extension_start = NULL;
      ext->metadata->api_version.major_version = 0;
      ext->metadata->api_version.minor_version = 4;
      ext->metadata->traits = 0;
      if (ext->metadata->struct_size >= sizeof(HemaxXlaFfiMetadata)) {
        ext->metadata->state_type_id = 0;
      }
    }
    return NULL;
  }

  char err_buf[768];
  if (cf->stage != HEMAX_FFI_STAGE_EXECUTE) {
    snprintf(err_buf, sizeof(err_buf),
             "hemax PTX FFI: expected EXECUTE stage (3), got %d", cf->stage);
    return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
  }
  if (slot_id < 0 || slot_id >= HEMAX_PTX_MAX_SLOTS || !g_slots[slot_id].sealed) {
    return ffi_make_error(cf->api, HEMAX_FFI_ERR_INTERNAL,
                          "hemax PTX FFI: uninitialized handler slot");
  }
  PtxSlot* slot = &g_slots[slot_id];

  /* Validate buffer counts, types, dtypes, ranks, and aliasing. */
  if (slot->expected_args >= 0 && cf->args.size != slot->expected_args) {
    snprintf(err_buf, sizeof(err_buf),
             "hemax PTX FFI (%s): expected %d inputs, got %lld",
             slot->entry_name, slot->expected_args, (long long)cf->args.size);
    return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
  }
  if (slot->expected_rets >= 0 && cf->rets.size != slot->expected_rets) {
    snprintf(err_buf, sizeof(err_buf),
             "hemax PTX FFI (%s): expected %d outputs, got %lld",
             slot->entry_name, slot->expected_rets, (long long)cf->rets.size);
    return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
  }

  for (int64_t i = 0; i < cf->args.size; ++i) {
    if (cf->args.types[i] != HEMAX_FFI_ARG_BUFFER || !cf->args.args[i]) {
      return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                            "hemax PTX FFI: non-buffer input argument");
    }
    if (i < HEMAX_PTX_MAX_EXPECT && slot->expected_args > i) {
      const HemaxXlaFfiBuffer* b = (const HemaxXlaFfiBuffer*)cf->args.args[i];
      if (slot->arg_expect[i].dtype >= 0 && b->dtype != slot->arg_expect[i].dtype) {
        snprintf(err_buf, sizeof(err_buf),
                 "hemax PTX FFI (%s): input %lld dtype mismatch (expected %d, got %d)",
                 slot->entry_name, (long long)i, slot->arg_expect[i].dtype, b->dtype);
        return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
      }
      if (slot->arg_expect[i].rank >= 0 && b->rank != slot->arg_expect[i].rank) {
        snprintf(err_buf, sizeof(err_buf),
                 "hemax PTX FFI (%s): input %lld rank mismatch (expected %d, got %lld)",
                 slot->entry_name, (long long)i, slot->arg_expect[i].rank, (long long)b->rank);
        return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
      }
    }
  }
  for (int64_t i = 0; i < cf->rets.size; ++i) {
    if (cf->rets.types[i] != HEMAX_FFI_RET_BUFFER || !cf->rets.rets[i]) {
      return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                            "hemax PTX FFI: non-buffer output argument");
    }
    if (i < HEMAX_PTX_MAX_EXPECT && slot->expected_rets > i) {
      const HemaxXlaFfiBuffer* b = (const HemaxXlaFfiBuffer*)cf->rets.rets[i];
      if (slot->ret_expect[i].dtype >= 0 && b->dtype != slot->ret_expect[i].dtype) {
        snprintf(err_buf, sizeof(err_buf),
                 "hemax PTX FFI (%s): output %lld dtype mismatch (expected %d, got %d)",
                 slot->entry_name, (long long)i, slot->ret_expect[i].dtype, b->dtype);
        return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
      }
      if (slot->ret_expect[i].rank >= 0 && b->rank != slot->ret_expect[i].rank) {
        snprintf(err_buf, sizeof(err_buf),
                 "hemax PTX FFI (%s): output %lld rank mismatch (expected %d, got %lld)",
                 slot->entry_name, (long long)i, slot->ret_expect[i].rank, (long long)b->rank);
        return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
      }
      int32_t alias = slot->ret_expect[i].alias_arg;
      if (alias >= 0) {
        if (alias >= cf->args.size) {
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                                "hemax PTX FFI: invalid alias input index");
        }
        const HemaxXlaFfiBuffer* src = (const HemaxXlaFfiBuffer*)cf->args.args[alias];
        if (src->data != b->data) {
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                                "hemax PTX FFI: expected aliased input/output buffer");
        }
      }
    }
  }

  /* Compute 1D grid dimension from declarative grid spec. */
  int64_t grid_x64 = 0;
  int ok = 1;
  switch (slot->grid_kind) {
    case PTX_GRID_FIXED:
      grid_x64 = (int64_t)slot->grid_div;
      break;
    case PTX_GRID_COVER_ARG_ELEMS:
    case PTX_GRID_COVER_RET_ELEMS: {
      int is_ret = (slot->grid_kind == PTX_GRID_COVER_RET_ELEMS);
      int64_t count = is_ret ? cf->rets.size : cf->args.size;
      if ((int64_t)slot->grid_buf >= count || slot->grid_div == 0) {
        return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                              "hemax PTX FFI: invalid grid buffer/divisor");
      }
      const HemaxXlaFfiBuffer* b = (const HemaxXlaFfiBuffer*)(is_ret ? cf->rets.rets[slot->grid_buf]
                                                                     : cf->args.args[slot->grid_buf]);
      int64_t elems = buffer_elems(b, &ok);
      if (!ok) {
        return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                              "hemax PTX FFI: invalid buffer dimensions");
      }
      grid_x64 = elems == 0 ? 0 : (elems - 1) / (int64_t)slot->grid_div + 1;
      break;
    }
    case PTX_GRID_COVER_ARG_DIM:
    case PTX_GRID_COVER_RET_DIM:
    case PTX_GRID_ARG_DIM:
    case PTX_GRID_RET_DIM: {
      int is_ret = (slot->grid_kind == PTX_GRID_COVER_RET_DIM ||
                    slot->grid_kind == PTX_GRID_RET_DIM);
      int cover = (slot->grid_kind == PTX_GRID_COVER_ARG_DIM ||
                   slot->grid_kind == PTX_GRID_COVER_RET_DIM);
      int64_t count = is_ret ? cf->rets.size : cf->args.size;
      if ((int64_t)slot->grid_buf >= count || (cover && slot->grid_div == 0)) {
        return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                              "hemax PTX FFI: invalid grid buffer/axis");
      }
      const HemaxXlaFfiBuffer* b = (const HemaxXlaFfiBuffer*)(is_ret ? cf->rets.rets[slot->grid_buf]
                                                                     : cf->args.args[slot->grid_buf]);
      if ((int64_t)slot->grid_axis >= b->rank || b->dims[slot->grid_axis] < 0) {
        return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                              "hemax PTX FFI: grid axis out of bounds");
      }
      int64_t dim = b->dims[slot->grid_axis];
      grid_x64 = (!cover) ? dim : (dim == 0 ? 0 : (dim - 1) / (int64_t)slot->grid_div + 1);
      break;
    }
    default:
      return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                            "hemax PTX FFI: unknown grid kind");
  }
  if (grid_x64 == 0) return NULL;
  if (grid_x64 < 0 || grid_x64 > 2147483647LL) {
    return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT,
                          "hemax PTX FFI: grid dimension exceeds CUDA limit");
  }
  uint32_t grid_x = (uint32_t)grid_x64;

  /* Marshal kernel parameter values & widths. */
  uint64_t values[HEMAX_PTX_MAX_PARAMS];
  uint32_t widths[HEMAX_PTX_MAX_PARAMS];
  for (uint32_t i = 0; i < slot->num_params; ++i) {
    const ParamBind* pb = &slot->params[i];
    values[i] = 0;
    widths[i] = 8;
    switch (pb->kind) {
      case PTX_PARAM_ARG_PTR: {
        if ((int64_t)pb->index >= cf->args.size)
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, "arg index out of range");
        const HemaxXlaFfiBuffer* b = (const HemaxXlaFfiBuffer*)cf->args.args[pb->index];
        values[i] = (uint64_t)(uintptr_t)b->data;
        widths[i] = 8;
        break;
      }
      case PTX_PARAM_RET_PTR: {
        if ((int64_t)pb->index >= cf->rets.size)
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, "ret index out of range");
        const HemaxXlaFfiBuffer* b = (const HemaxXlaFfiBuffer*)cf->rets.rets[pb->index];
        values[i] = (uint64_t)(uintptr_t)b->data;
        widths[i] = 8;
        break;
      }
      case PTX_PARAM_ARG_DIM_I64:
      case PTX_PARAM_ARG_DIM_U32:
      case PTX_PARAM_RET_DIM_I64:
      case PTX_PARAM_RET_DIM_U32: {
        int is_ret = (pb->kind == PTX_PARAM_RET_DIM_I64 || pb->kind == PTX_PARAM_RET_DIM_U32);
        int is_u32 = (pb->kind == PTX_PARAM_ARG_DIM_U32 || pb->kind == PTX_PARAM_RET_DIM_U32);
        int64_t cnt = is_ret ? cf->rets.size : cf->args.size;
        if ((int64_t)pb->index >= cnt)
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, "dim buffer index out of range");
        const HemaxXlaFfiBuffer* b = (const HemaxXlaFfiBuffer*)(is_ret ? cf->rets.rets[pb->index]
                                                                       : cf->args.args[pb->index]);
        if ((int64_t)pb->axis >= b->rank)
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, "dim axis out of range");
        int64_t d = b->dims[pb->axis];
        if (is_u32 && (d < 0 || d > (int64_t)UINT32_MAX))
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, "dim overflows u32");
        values[i] = (uint64_t)d;
        widths[i] = is_u32 ? 4 : 8;
        break;
      }
      case PTX_PARAM_ARG_ELEMS_I64:
      case PTX_PARAM_ARG_ELEMS_U32:
      case PTX_PARAM_RET_ELEMS_I64:
      case PTX_PARAM_RET_ELEMS_U32: {
        int is_ret = (pb->kind == PTX_PARAM_RET_ELEMS_I64 || pb->kind == PTX_PARAM_RET_ELEMS_U32);
        int is_u32 = (pb->kind == PTX_PARAM_ARG_ELEMS_U32 || pb->kind == PTX_PARAM_RET_ELEMS_U32);
        int64_t cnt = is_ret ? cf->rets.size : cf->args.size;
        if ((int64_t)pb->index >= cnt)
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, "elems buffer index out of range");
        const HemaxXlaFfiBuffer* b = (const HemaxXlaFfiBuffer*)(is_ret ? cf->rets.rets[pb->index]
                                                                       : cf->args.args[pb->index]);
        int eok = 1;
        int64_t n = buffer_elems(b, &eok);
        if (!eok || (is_u32 && n > (int64_t)UINT32_MAX))
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, "element count overflow");
        values[i] = (uint64_t)n;
        widths[i] = is_u32 ? 4 : 8;
        break;
      }
      case PTX_PARAM_ATTR_F32: {
        void* val_ptr = NULL;
        if (lookup_attr_scalar(&cf->attrs, pb->attr_name, HEMAX_FFI_DTYPE_F32, &val_ptr) != 0) {
          snprintf(err_buf, sizeof(err_buf), "hemax PTX FFI (%s): missing f32 attribute '%s'",
                   slot->entry_name, pb->attr_name);
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
        }
        uint32_t bits = 0;
        memcpy(&bits, val_ptr, 4);
        values[i] = (uint64_t)bits;
        widths[i] = 4;
        break;
      }
      case PTX_PARAM_ATTR_I64: {
        void* val_ptr = NULL;
        if (lookup_attr_scalar(&cf->attrs, pb->attr_name, HEMAX_FFI_DTYPE_S64, &val_ptr) != 0) {
          snprintf(err_buf, sizeof(err_buf), "hemax PTX FFI (%s): missing i64 attribute '%s'",
                   slot->entry_name, pb->attr_name);
          return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
        }
        uint64_t bits = 0;
        memcpy(&bits, val_ptr, 8);
        values[i] = bits;
        widths[i] = 8;
        break;
      }
      case PTX_PARAM_CONST_U64:
        values[i] = pb->u64_val;
        widths[i] = 8;
        break;
      case PTX_PARAM_CONST_U32:
        values[i] = pb->u64_val & 0xffffffffu;
        widths[i] = 4;
        break;
      case PTX_PARAM_CONST_F32: {
        uint32_t bits = 0;
        memcpy(&bits, &pb->f32_val, 4);
        values[i] = (uint64_t)bits;
        widths[i] = 4;
        break;
      }
      default:
        return ffi_make_error(cf->api, HEMAX_FFI_ERR_INTERNAL, "unknown PTX param kind");
    }
  }

  /* Obtain XLA's CUDA stream. */
  if (!cf->api || !cf->api->stream_get) {
    return ffi_make_error(cf->api, HEMAX_FFI_ERR_INTERNAL,
                          "hemax PTX FFI: XLA_FFI_Stream_Get unavailable");
  }
  HemaxXlaFfiStreamGetArgs sargs;
  memset(&sargs, 0, sizeof(sargs));
  sargs.struct_size = sizeof(HemaxXlaFfiStreamGetArgs);
  sargs.ctx = cf->ctx;
  HemaxXlaFfiError* serr = cf->api->stream_get(&sargs);
  if (serr != NULL) return serr;

  if (g_dry_run.active) {
    g_dry_run.grid_x = grid_x;
    g_dry_run.block_x = slot->bx;
    g_dry_run.num_params = slot->num_params;
    memcpy(g_dry_run.values, values, sizeof(uint64_t) * slot->num_params);
    memcpy(g_dry_run.widths, widths, sizeof(uint32_t) * slot->num_params);
    g_dry_run.stream = sargs.stream;
    return NULL;
  }

  CachedKernel ck;
  if (get_or_load_kernel(slot, &ck, err_buf, sizeof(err_buf)) != 0) {
    return ffi_make_error(cf->api, HEMAX_FFI_ERR_INTERNAL, err_buf);
  }
  if (ck.param_bytes > 512) {
    return ffi_make_error(cf->api, HEMAX_FFI_ERR_INTERNAL,
                          "hemax PTX FFI: parameter buffer exceeds 512 bytes");
  }
  uint8_t packed[512];
  memset(packed, 0, ck.param_bytes);
  for (uint32_t i = 0; i < slot->num_params; ++i) {
    if (widths[i] != ck.layout[i].size) {
      snprintf(err_buf, sizeof(err_buf),
               "hemax PTX FFI (%s): param %u width mismatch (marshaled %u, driver expects %zu)",
               slot->entry_name, i, widths[i], ck.layout[i].size);
      return ffi_make_error(cf->api, HEMAX_FFI_ERR_INVALID_ARGUMENT, err_buf);
    }
    memcpy(packed + ck.layout[i].offset, &values[i], ck.layout[i].size);
  }
  size_t packed_size = ck.param_bytes;
  void* extra[5] = {
      (void*)(uintptr_t)1, /* CU_LAUNCH_PARAM_BUFFER_POINTER */
      packed,
      (void*)(uintptr_t)2, /* CU_LAUNCH_PARAM_BUFFER_SIZE */
      &packed_size,
      (void*)(uintptr_t)0, /* CU_LAUNCH_PARAM_END */
  };
  int lrc = g_cuda.launch_kernel(ck.cu_fn, grid_x, 1u, 1u, slot->bx, slot->by, slot->bz,
                                 slot->shared_bytes, sargs.stream, NULL, extra);
  if (lrc != 0) {
    snprintf(err_buf, sizeof(err_buf), "hemax PTX FFI: cuLaunchKernel(%s) failed (%s=%d)",
             slot->entry_name, cuda_err_name(lrc), lrc);
    return ffi_make_error(cf->api, HEMAX_FFI_ERR_INTERNAL, err_buf);
  }
  return NULL;
}

/* Generate 128 distinct XLA_FFI_Handler entry points. */
#define DEF_TRAMP(N) \
  static HemaxXlaFfiError* hemax_ptx_tramp_##N(HemaxXlaFfiCallFrame* cf) { return dispatch_slot(N, cf); }
#define DEF_TRAMP_8(B) \
  DEF_TRAMP(B##0) DEF_TRAMP(B##1) DEF_TRAMP(B##2) DEF_TRAMP(B##3) \
  DEF_TRAMP(B##4) DEF_TRAMP(B##5) DEF_TRAMP(B##6) DEF_TRAMP(B##7)
#define DEF_TRAMP_16(A, B) DEF_TRAMP_8(A) DEF_TRAMP_8(B)

DEF_TRAMP(0)  DEF_TRAMP(1)  DEF_TRAMP(2)  DEF_TRAMP(3)
DEF_TRAMP(4)  DEF_TRAMP(5)  DEF_TRAMP(6)  DEF_TRAMP(7)
DEF_TRAMP(8)  DEF_TRAMP(9)  DEF_TRAMP(10) DEF_TRAMP(11)
DEF_TRAMP(12) DEF_TRAMP(13) DEF_TRAMP(14) DEF_TRAMP(15)
DEF_TRAMP(16) DEF_TRAMP(17) DEF_TRAMP(18) DEF_TRAMP(19)
DEF_TRAMP(20) DEF_TRAMP(21) DEF_TRAMP(22) DEF_TRAMP(23)
DEF_TRAMP(24) DEF_TRAMP(25) DEF_TRAMP(26) DEF_TRAMP(27)
DEF_TRAMP(28) DEF_TRAMP(29) DEF_TRAMP(30) DEF_TRAMP(31)
DEF_TRAMP(32) DEF_TRAMP(33) DEF_TRAMP(34) DEF_TRAMP(35)
DEF_TRAMP(36) DEF_TRAMP(37) DEF_TRAMP(38) DEF_TRAMP(39)
DEF_TRAMP(40) DEF_TRAMP(41) DEF_TRAMP(42) DEF_TRAMP(43)
DEF_TRAMP(44) DEF_TRAMP(45) DEF_TRAMP(46) DEF_TRAMP(47)
DEF_TRAMP(48) DEF_TRAMP(49) DEF_TRAMP(50) DEF_TRAMP(51)
DEF_TRAMP(52) DEF_TRAMP(53) DEF_TRAMP(54) DEF_TRAMP(55)
DEF_TRAMP(56) DEF_TRAMP(57) DEF_TRAMP(58) DEF_TRAMP(59)
DEF_TRAMP(60) DEF_TRAMP(61) DEF_TRAMP(62) DEF_TRAMP(63)
DEF_TRAMP(64) DEF_TRAMP(65) DEF_TRAMP(66) DEF_TRAMP(67)
DEF_TRAMP(68) DEF_TRAMP(69) DEF_TRAMP(70) DEF_TRAMP(71)
DEF_TRAMP(72) DEF_TRAMP(73) DEF_TRAMP(74) DEF_TRAMP(75)
DEF_TRAMP(76) DEF_TRAMP(77) DEF_TRAMP(78) DEF_TRAMP(79)
DEF_TRAMP(80) DEF_TRAMP(81) DEF_TRAMP(82) DEF_TRAMP(83)
DEF_TRAMP(84) DEF_TRAMP(85) DEF_TRAMP(86) DEF_TRAMP(87)
DEF_TRAMP(88) DEF_TRAMP(89) DEF_TRAMP(90) DEF_TRAMP(91)
DEF_TRAMP(92) DEF_TRAMP(93) DEF_TRAMP(94) DEF_TRAMP(95)
DEF_TRAMP(96) DEF_TRAMP(97) DEF_TRAMP(98) DEF_TRAMP(99)
DEF_TRAMP(100) DEF_TRAMP(101) DEF_TRAMP(102) DEF_TRAMP(103)
DEF_TRAMP(104) DEF_TRAMP(105) DEF_TRAMP(106) DEF_TRAMP(107)
DEF_TRAMP(108) DEF_TRAMP(109) DEF_TRAMP(110) DEF_TRAMP(111)
DEF_TRAMP(112) DEF_TRAMP(113) DEF_TRAMP(114) DEF_TRAMP(115)
DEF_TRAMP(116) DEF_TRAMP(117) DEF_TRAMP(118) DEF_TRAMP(119)
DEF_TRAMP(120) DEF_TRAMP(121) DEF_TRAMP(122) DEF_TRAMP(123)
DEF_TRAMP(124) DEF_TRAMP(125) DEF_TRAMP(126) DEF_TRAMP(127)

typedef HemaxXlaFfiError* (*TrampFn)(HemaxXlaFfiCallFrame*);
static const TrampFn g_trampolines[HEMAX_PTX_MAX_SLOTS] = {
  hemax_ptx_tramp_0, hemax_ptx_tramp_1, hemax_ptx_tramp_2, hemax_ptx_tramp_3,
  hemax_ptx_tramp_4, hemax_ptx_tramp_5, hemax_ptx_tramp_6, hemax_ptx_tramp_7,
  hemax_ptx_tramp_8, hemax_ptx_tramp_9, hemax_ptx_tramp_10, hemax_ptx_tramp_11,
  hemax_ptx_tramp_12, hemax_ptx_tramp_13, hemax_ptx_tramp_14, hemax_ptx_tramp_15,
  hemax_ptx_tramp_16, hemax_ptx_tramp_17, hemax_ptx_tramp_18, hemax_ptx_tramp_19,
  hemax_ptx_tramp_20, hemax_ptx_tramp_21, hemax_ptx_tramp_22, hemax_ptx_tramp_23,
  hemax_ptx_tramp_24, hemax_ptx_tramp_25, hemax_ptx_tramp_26, hemax_ptx_tramp_27,
  hemax_ptx_tramp_28, hemax_ptx_tramp_29, hemax_ptx_tramp_30, hemax_ptx_tramp_31,
  hemax_ptx_tramp_32, hemax_ptx_tramp_33, hemax_ptx_tramp_34, hemax_ptx_tramp_35,
  hemax_ptx_tramp_36, hemax_ptx_tramp_37, hemax_ptx_tramp_38, hemax_ptx_tramp_39,
  hemax_ptx_tramp_40, hemax_ptx_tramp_41, hemax_ptx_tramp_42, hemax_ptx_tramp_43,
  hemax_ptx_tramp_44, hemax_ptx_tramp_45, hemax_ptx_tramp_46, hemax_ptx_tramp_47,
  hemax_ptx_tramp_48, hemax_ptx_tramp_49, hemax_ptx_tramp_50, hemax_ptx_tramp_51,
  hemax_ptx_tramp_52, hemax_ptx_tramp_53, hemax_ptx_tramp_54, hemax_ptx_tramp_55,
  hemax_ptx_tramp_56, hemax_ptx_tramp_57, hemax_ptx_tramp_58, hemax_ptx_tramp_59,
  hemax_ptx_tramp_60, hemax_ptx_tramp_61, hemax_ptx_tramp_62, hemax_ptx_tramp_63,
  hemax_ptx_tramp_64, hemax_ptx_tramp_65, hemax_ptx_tramp_66, hemax_ptx_tramp_67,
  hemax_ptx_tramp_68, hemax_ptx_tramp_69, hemax_ptx_tramp_70, hemax_ptx_tramp_71,
  hemax_ptx_tramp_72, hemax_ptx_tramp_73, hemax_ptx_tramp_74, hemax_ptx_tramp_75,
  hemax_ptx_tramp_76, hemax_ptx_tramp_77, hemax_ptx_tramp_78, hemax_ptx_tramp_79,
  hemax_ptx_tramp_80, hemax_ptx_tramp_81, hemax_ptx_tramp_82, hemax_ptx_tramp_83,
  hemax_ptx_tramp_84, hemax_ptx_tramp_85, hemax_ptx_tramp_86, hemax_ptx_tramp_87,
  hemax_ptx_tramp_88, hemax_ptx_tramp_89, hemax_ptx_tramp_90, hemax_ptx_tramp_91,
  hemax_ptx_tramp_92, hemax_ptx_tramp_93, hemax_ptx_tramp_94, hemax_ptx_tramp_95,
  hemax_ptx_tramp_96, hemax_ptx_tramp_97, hemax_ptx_tramp_98, hemax_ptx_tramp_99,
  hemax_ptx_tramp_100, hemax_ptx_tramp_101, hemax_ptx_tramp_102, hemax_ptx_tramp_103,
  hemax_ptx_tramp_104, hemax_ptx_tramp_105, hemax_ptx_tramp_106, hemax_ptx_tramp_107,
  hemax_ptx_tramp_108, hemax_ptx_tramp_109, hemax_ptx_tramp_110, hemax_ptx_tramp_111,
  hemax_ptx_tramp_112, hemax_ptx_tramp_113, hemax_ptx_tramp_114, hemax_ptx_tramp_115,
  hemax_ptx_tramp_116, hemax_ptx_tramp_117, hemax_ptx_tramp_118, hemax_ptx_tramp_119,
  hemax_ptx_tramp_120, hemax_ptx_tramp_121, hemax_ptx_tramp_122, hemax_ptx_tramp_123,
  hemax_ptx_tramp_124, hemax_ptx_tramp_125, hemax_ptx_tramp_126, hemax_ptx_tramp_127,
};

/* ---------------- Blood Builder API ---------------- */

static char* dup_str(const char* src) {
  size_t len = strlen(src);
  char* copy = (char*)malloc(len + 1);
  if (copy) memcpy(copy, src, len + 1);
  return copy;
}

int32_t hemax_ptx_begin(const char* target_name, const char* entry_name,
                        const char* ptx_source, uint32_t bx, uint32_t by, uint32_t bz,
                        uint32_t shared_bytes, int32_t grid_kind, uint32_t grid_buf,
                        uint32_t grid_axis, uint32_t grid_div) {
  if (!target_name || !target_name[0] || !entry_name || !entry_name[0] ||
      !ptx_source || !ptx_source[0]) {
    return -1;
  }
  if (bx == 0 || by == 0 || bz == 0 || (uint64_t)bx * by * bz > 1024u) {
    return -1;
  }
  pthread_mutex_lock(&g_ptx_mu);
  /* Return existing sealed slot if target_name already registered with identical PTX/entry. */
  for (int i = 0; i < HEMAX_PTX_MAX_SLOTS; ++i) {
    if (g_slots[i].in_use && strcmp(g_slots[i].target_name, target_name) == 0) {
      int same = g_slots[i].sealed &&
                 strcmp(g_slots[i].entry_name, entry_name) == 0 &&
                 strcmp(g_slots[i].ptx_source, ptx_source) == 0 &&
                 g_slots[i].bx == bx && g_slots[i].by == by && g_slots[i].bz == bz &&
                 g_slots[i].shared_bytes == shared_bytes &&
                 g_slots[i].grid_kind == grid_kind && g_slots[i].grid_buf == grid_buf &&
                 g_slots[i].grid_axis == grid_axis && g_slots[i].grid_div == grid_div;
      pthread_mutex_unlock(&g_ptx_mu);
      return same ? i : -2;
    }
  }
  int slot_id = -1;
  for (int i = 0; i < HEMAX_PTX_MAX_SLOTS; ++i) {
    if (!g_slots[i].in_use) {
      slot_id = i;
      break;
    }
  }
  if (slot_id < 0) {
    pthread_mutex_unlock(&g_ptx_mu);
    return -3;
  }
  PtxSlot* s = &g_slots[slot_id];
  memset(s, 0, sizeof(*s));
  s->target_name = dup_str(target_name);
  s->entry_name = dup_str(entry_name);
  s->ptx_source = dup_str(ptx_source);
  if (!s->target_name || !s->entry_name || !s->ptx_source) {
    free(s->target_name);
    free(s->entry_name);
    free(s->ptx_source);
    memset(s, 0, sizeof(*s));
    pthread_mutex_unlock(&g_ptx_mu);
    return -4;
  }
  s->in_use = 1;
  s->bx = bx;
  s->by = by;
  s->bz = bz;
  s->shared_bytes = shared_bytes;
  s->grid_kind = grid_kind;
  s->grid_buf = grid_buf;
  s->grid_axis = grid_axis;
  s->grid_div = grid_div;
  s->expected_args = -1;
  s->expected_rets = -1;
  for (int i = 0; i < HEMAX_PTX_MAX_EXPECT; ++i) {
    s->arg_expect[i].dtype = -1;
    s->arg_expect[i].rank = -1;
    s->arg_expect[i].alias_arg = -1;
    s->ret_expect[i].dtype = -1;
    s->ret_expect[i].rank = -1;
    s->ret_expect[i].alias_arg = -1;
  }
  pthread_mutex_unlock(&g_ptx_mu);
  return slot_id;
}

int32_t hemax_ptx_expect_arg(int32_t slot_id, uint32_t idx, int32_t dtype, int32_t rank) {
  if (slot_id < 0 || slot_id >= HEMAX_PTX_MAX_SLOTS || idx >= HEMAX_PTX_MAX_EXPECT) return -1;
  pthread_mutex_lock(&g_ptx_mu);
  PtxSlot* s = &g_slots[slot_id];
  if (!s->in_use) { pthread_mutex_unlock(&g_ptx_mu); return -1; }
  if (s->sealed) { pthread_mutex_unlock(&g_ptx_mu); return 0; }
  if ((int32_t)(idx + 1) > s->expected_args) s->expected_args = (int32_t)(idx + 1);
  s->arg_expect[idx].dtype = dtype;
  s->arg_expect[idx].rank = rank;
  pthread_mutex_unlock(&g_ptx_mu);
  return 0;
}

int32_t hemax_ptx_expect_ret(int32_t slot_id, uint32_t idx, int32_t dtype, int32_t rank,
                             int32_t alias_arg) {
  if (slot_id < 0 || slot_id >= HEMAX_PTX_MAX_SLOTS || idx >= HEMAX_PTX_MAX_EXPECT) return -1;
  pthread_mutex_lock(&g_ptx_mu);
  PtxSlot* s = &g_slots[slot_id];
  if (!s->in_use) { pthread_mutex_unlock(&g_ptx_mu); return -1; }
  if (s->sealed) { pthread_mutex_unlock(&g_ptx_mu); return 0; }
  if ((int32_t)(idx + 1) > s->expected_rets) s->expected_rets = (int32_t)(idx + 1);
  s->ret_expect[idx].dtype = dtype;
  s->ret_expect[idx].rank = rank;
  s->ret_expect[idx].alias_arg = alias_arg;
  pthread_mutex_unlock(&g_ptx_mu);
  return 0;
}

int32_t hemax_ptx_add_param(int32_t slot_id, int32_t kind, uint32_t index, uint32_t axis,
                            const char* attr_name, uint64_t u64_val, float f32_val) {
  if (slot_id < 0 || slot_id >= HEMAX_PTX_MAX_SLOTS) return -1;
  pthread_mutex_lock(&g_ptx_mu);
  PtxSlot* s = &g_slots[slot_id];
  if (!s->in_use) { pthread_mutex_unlock(&g_ptx_mu); return -1; }
  if (s->sealed) { pthread_mutex_unlock(&g_ptx_mu); return 0; }
  if (s->num_params >= HEMAX_PTX_MAX_PARAMS) {
    pthread_mutex_unlock(&g_ptx_mu);
    return -2;
  }
  ParamBind* pb = &s->params[s->num_params++];
  memset(pb, 0, sizeof(*pb));
  pb->kind = kind;
  pb->index = index;
  pb->axis = axis;
  if (attr_name && attr_name[0]) {
    size_t len = strlen(attr_name);
    if (len >= HEMAX_PTX_ATTR_NAME_MAX) {
      s->num_params--;
      pthread_mutex_unlock(&g_ptx_mu);
      return -3;
    }
    memcpy(pb->attr_name, attr_name, len + 1);
  }
  pb->u64_val = u64_val;
  pb->f32_val = f32_val;
  pthread_mutex_unlock(&g_ptx_mu);
  return 0;
}

uint64_t hemax_ptx_finish(int32_t slot_id) {
  if (slot_id < 0 || slot_id >= HEMAX_PTX_MAX_SLOTS) return 0;
  pthread_mutex_lock(&g_ptx_mu);
  PtxSlot* s = &g_slots[slot_id];
  if (!s->in_use) {
    pthread_mutex_unlock(&g_ptx_mu);
    return 0;
  }
  s->sealed = 1;
  uint64_t fp = (uint64_t)(uintptr_t)g_trampolines[slot_id];
  pthread_mutex_unlock(&g_ptx_mu);
  return fp;
}

/* ---------------- CPU Self-Test (no GPU required) ---------------- */

static char g_test_last_err[256];
static int g_test_err_marker = 0;

static HemaxXlaFfiError* test_error_create(HemaxXlaFfiErrorCreateArgs* args) {
  snprintf(g_test_last_err, sizeof(g_test_last_err), "%s", args && args->message ? args->message : "");
  return (HemaxXlaFfiError*)&g_test_err_marker;
}

static HemaxXlaFfiError* test_stream_get(HemaxXlaFfiStreamGetArgs* args) {
  if (args) args->stream = (void*)(uintptr_t)0xCAFEBABEULL;
  return NULL;
}

int32_t hemax_ptx_selftest(void) {
  int32_t slot = hemax_ptx_begin("__hemax_selftest_gate", "hemax_gate", ".version 8.0\n",
                                 32u, 1u, 1u, 0u, PTX_GRID_COVER_ARG_DIM, 0u, 1u, 32u);
  if (slot < 0) return -10;
  if (hemax_ptx_expect_arg(slot, 0, HEMAX_FFI_DTYPE_F32, 2) != 0) return -11;
  if (hemax_ptx_expect_arg(slot, 1, HEMAX_FFI_DTYPE_F32, 1) != 0) return -12;
  if (hemax_ptx_expect_arg(slot, 2, HEMAX_FFI_DTYPE_S32, 1) != 0) return -13;
  if (hemax_ptx_expect_ret(slot, 0, HEMAX_FFI_DTYPE_F32, 2, 0) != 0) return -14;
  if (hemax_ptx_add_param(slot, PTX_PARAM_RET_PTR, 0, 0, "", 0, 0.0f) != 0) return -15;
  if (hemax_ptx_add_param(slot, PTX_PARAM_ARG_PTR, 1, 0, "", 0, 0.0f) != 0) return -16;
  if (hemax_ptx_add_param(slot, PTX_PARAM_ARG_PTR, 2, 0, "", 0, 0.0f) != 0) return -17;
  if (hemax_ptx_add_param(slot, PTX_PARAM_ARG_DIM_I64, 0, 0, "", 0, 0.0f) != 0) return -18;
  if (hemax_ptx_add_param(slot, PTX_PARAM_ARG_DIM_I64, 0, 1, "", 0, 0.0f) != 0) return -19;
  if (hemax_ptx_add_param(slot, PTX_PARAM_ATTR_F32, 0, 0, "scale", 0, 0.0f) != 0) return -20;
  if (hemax_ptx_add_param(slot, PTX_PARAM_ATTR_I64, 0, 0, "enabled", 0, 0.0f) != 0) return -21;
  uint64_t fp = hemax_ptx_finish(slot);
  if (fp == 0) return -22;
  TrampFn fn = (TrampFn)(uintptr_t)fp;

  /* 1. Metadata query. */
  HemaxXlaFfiMetadata meta;
  memset(&meta, 0, sizeof(meta));
  HemaxXlaFfiMetadataExtension mext;
  memset(&mext, 0, sizeof(mext));
  mext.extension_base.struct_size = sizeof(HemaxXlaFfiInternalExtension);
  mext.extension_base.type = HEMAX_FFI_EXT_METADATA;
  mext.metadata = &meta;
  HemaxXlaFfiCallFrame cf;
  memset(&cf, 0, sizeof(cf));
  cf.extension_start = &mext.extension_base;
  if (fn(&cf) != NULL) return -30;
  if (meta.api_version.major_version != 0 || meta.api_version.minor_version != 4 || meta.traits != 0) {
    return -31;
  }

  /* 2. Full dry-run execute frame. */
  HemaxXlaFfiApi api;
  memset(&api, 0, sizeof(api));
  api.error_create = test_error_create;
  api.stream_get = test_stream_get;

  int64_t x_dims[2] = {7, 35};
  int64_t w_dims[1] = {35};
  int64_t m_dims[1] = {7};
  HemaxXlaFfiBuffer bx = {sizeof(HemaxXlaFfiBuffer), NULL, HEMAX_FFI_DTYPE_F32, (void*)0x1000, 2, x_dims};
  HemaxXlaFfiBuffer bw = {sizeof(HemaxXlaFfiBuffer), NULL, HEMAX_FFI_DTYPE_F32, (void*)0x2000, 1, w_dims};
  HemaxXlaFfiBuffer bm = {sizeof(HemaxXlaFfiBuffer), NULL, HEMAX_FFI_DTYPE_S32, (void*)0x3000, 1, m_dims};
  HemaxXlaFfiBuffer br = {sizeof(HemaxXlaFfiBuffer), NULL, HEMAX_FFI_DTYPE_F32, (void*)0x1000, 2, x_dims};

  int32_t atypes[3] = {HEMAX_FFI_ARG_BUFFER, HEMAX_FFI_ARG_BUFFER, HEMAX_FFI_ARG_BUFFER};
  void* avals[3] = {&bx, &bw, &bm};
  int32_t rtypes[1] = {HEMAX_FFI_RET_BUFFER};
  void* rvals[1] = {&br};

  float scale_val = 0.75f;
  int64_t enabled_val = 2;
  HemaxXlaFfiByteSpan n0 = {"enabled", 7};
  HemaxXlaFfiByteSpan n1 = {"scale", 5};
  HemaxXlaFfiByteSpan* attr_names[2] = {&n0, &n1};
  HemaxXlaFfiScalar s0 = {HEMAX_FFI_DTYPE_S64, &enabled_val};
  HemaxXlaFfiScalar s1 = {HEMAX_FFI_DTYPE_F32, &scale_val};
  void* attr_vals[2] = {&s0, &s1};
  int32_t attr_types[2] = {HEMAX_FFI_ATTR_SCALAR, HEMAX_FFI_ATTR_SCALAR};

  memset(&cf, 0, sizeof(cf));
  cf.api = &api;
  cf.stage = HEMAX_FFI_STAGE_EXECUTE;
  cf.args.size = 3; cf.args.types = atypes; cf.args.args = avals;
  cf.rets.size = 1; cf.rets.types = rtypes; cf.rets.rets = rvals;
  cf.attrs.size = 2; cf.attrs.types = attr_types; cf.attrs.names = attr_names; cf.attrs.attrs = attr_vals;

  memset(&g_dry_run, 0, sizeof(g_dry_run));
  g_dry_run.active = 1;
  HemaxXlaFfiError* err = fn(&cf);
  g_dry_run.active = 0;
  if (err != NULL) return -40;
  /* cols=35, div=32 -> grid_x=2, block_x=32. */
  if (g_dry_run.grid_x != 2 || g_dry_run.block_x != 32 || g_dry_run.num_params != 7) return -41;
  if (g_dry_run.values[0] != 0x1000 || g_dry_run.values[1] != 0x2000 || g_dry_run.values[2] != 0x3000) return -42;
  if (g_dry_run.values[3] != 7 || g_dry_run.values[4] != 35) return -43;
  uint32_t expected_scale_bits = 0;
  memcpy(&expected_scale_bits, &scale_val, 4);
  if (g_dry_run.values[5] != expected_scale_bits || g_dry_run.widths[5] != 4) return -44;
  if (g_dry_run.values[6] != 2 || g_dry_run.widths[6] != 8) return -45;
  if (g_dry_run.stream != (void*)(uintptr_t)0xCAFEBABEULL) return -46;

  /* 3. Unaliased output must be rejected. */
  br.data = (void*)0x9999;
  g_dry_run.active = 1;
  err = fn(&cf);
  g_dry_run.active = 0;
  if (err == NULL) return -50;
  br.data = (void*)0x1000;

  /* 4. Wrong dtype must be rejected. */
  bm.dtype = HEMAX_FFI_DTYPE_F32;
  g_dry_run.active = 1;
  err = fn(&cf);
  g_dry_run.active = 0;
  if (err == NULL) return -51;
  bm.dtype = HEMAX_FFI_DTYPE_S32;

  /* 5. Wrong stage must be rejected. */
  cf.stage = 0;
  err = fn(&cf);
  if (err == NULL) return -52;

  /* 6. Release selftest slot so it does not consume user slots. */
  pthread_mutex_lock(&g_ptx_mu);
  free(g_slots[slot].target_name);
  free(g_slots[slot].entry_name);
  free(g_slots[slot].ptx_source);
  memset(&g_slots[slot], 0, sizeof(g_slots[slot]));
  pthread_mutex_unlock(&g_ptx_mu);
  return 0;
}
