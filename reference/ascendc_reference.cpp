#include <acl/acl.h>
#include <aclnnop/aclnn_kv_quant_sparse_flash_attention_v2.h>

#include <array>
#include <cstdio>
#include <dlfcn.h>
#include <initializer_list>
#include <limits>

namespace {
struct Tensor {
    aclTensor* handle = nullptr;

    Tensor(void* ptr, aclDataType dtype, std::initializer_list<int64_t> shape)
    {
        if (!ptr) return;
        std::array<int64_t, 4> strides{};
        int64_t step = 1;
        for (size_t i = shape.size(); i > 0; --i) {
            strides[i - 1] = step;
            step *= shape.begin()[i - 1];
        }
        handle = aclCreateTensor(shape.begin(), shape.size(), dtype, strides.data(), 0,
                                 ACL_FORMAT_ND, shape.begin(), shape.size(), ptr);
    }
    ~Tensor() { if (handle) aclDestroyTensor(handle); }
    operator const aclTensor*() const { return handle; }
};

struct Workspace {
    void* ptr = nullptr;
    ~Workspace() { if (ptr) aclrtFree(ptr); }
};

int check(int status, const char* stage)
{
    if (status) {
        const char* message = aclGetRecentErrMsg();
        std::fprintf(stderr, "KvQuantSparseFlashAttentionV2 %s failed (%d) %s\n",
                     stage, status, message ? message : "");
    }
    return status;
}
}  // namespace

extern "C" int qsfa_ascendc_v2(
    void* q, void* kv, void* indices, void* table, void* seq_q, void* seq_kv, void* sinks,
    void* output, void* softmax_max, void* softmax_sum, void* raw_stream,
    int64_t tokens, int64_t batch, int64_t pages, int64_t width, double scale,
    int64_t mask, bool return_lse)
{
    Tensor tq(q, ACL_BF16, {tokens, 64, 576});
    Tensor tkv(kv, ACL_FLOAT8_E4M3FN, {pages, 128, 1, 656});
    Tensor ti(indices, ACL_INT32, {tokens, 1, 2048});
    Tensor tt(table, ACL_INT32, {batch, width});
    Tensor tq_len(seq_q, ACL_INT32, {batch});
    Tensor tkv_len(seq_kv, ACL_INT32, {batch});
    Tensor ts(sinks, ACL_FLOAT, {64});
    Tensor ty(output, ACL_BF16, {tokens, 64, 512});
    Tensor tm(softmax_max, ACL_FLOAT, return_lse ? std::initializer_list<int64_t>{1, tokens, 64}
                                               : std::initializer_list<int64_t>{0});
    Tensor tz(softmax_sum, ACL_FLOAT, return_lse ? std::initializer_list<int64_t>{1, tokens, 64}
                                               : std::initializer_list<int64_t>{0});
    if (!tq || !tkv || !ti || !tt || !tq_len || !tkv_len || !ty || !tm || !tz || (sinks && !ts)) {
        return check(-1, "tensor descriptor");
    }
    char q_layout[] = "TND";
    char kv_layout[] = "PA_BSND";
    constexpr auto unlimited = std::numeric_limits<int64_t>::max();
    uint64_t size = 0;
    aclOpExecutor* executor = nullptr;
    int rc = aclnnKvQuantSparseFlashAttentionV2GetWorkspaceSize(
        tq, tkv, tkv, ti, nullptr, nullptr, tt, tq_len, tkv_len, ts,
        scale, 2, 2, 1, q_layout, kv_layout, mask, unlimited, unlimited,
        2, 1, 128, 64, return_lse, ty, tm, tz, &size, &executor);
    if (rc) return check(rc, "workspace query");
    Workspace workspace;
    if (size && (rc = aclrtMalloc(&workspace.ptr, size, ACL_MEM_MALLOC_HUGE_FIRST))) {
        return check(rc, "workspace allocation");
    }
    auto stream = static_cast<aclrtStream>(raw_stream);
    rc = aclnnKvQuantSparseFlashAttentionV2(workspace.ptr, size, executor, stream);
    if (rc) return check(rc, "launch");
    return check(aclrtSynchronizeStream(stream), "synchronization");
}

extern "C" const char* qsfa_ascendc_opapi_path()
{
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&aclnnKvQuantSparseFlashAttentionV2), &info) == 0) {
        return nullptr;
    }
    return info.dli_fname;
}
