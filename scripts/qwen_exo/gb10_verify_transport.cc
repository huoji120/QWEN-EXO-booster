// SPDX-License-Identifier: Apache-2.0
// Fixed-width GB10 target head only. No routing tables or model code on the wire.
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <new>

extern "C" void *gb10_ucx_open(int, int) noexcept;
extern "C" void gb10_ucx_close(void *) noexcept;
extern "C" int gb10_ucx_transfer(void *, unsigned char *, size_t, int) noexcept;
extern "C" int gb10_ucx_receive_request(void *, unsigned char *, size_t) noexcept;

namespace {
struct Header {
    uint64_t magic;
    uint64_t seq;
};
static_assert(sizeof(Header) == 16 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
constexpr uint64_t magic = 0x3148384930314247ULL;  // GB10I8H1
constexpr size_t request_size = sizeof(Header) + 4 * 2560 * 2;
constexpr size_t reply_size = sizeof(Header) + 4 * 124160 * 2;

struct Connection {
    void *link;
    unsigned char *input;
    unsigned char *output;
    std::atomic<uint64_t> calls{0};
    std::atomic<int> error{0};
};
}  // namespace

// The Unix socket and both pinned buffers remain owned by the Python binding.
extern "C" Connection *gb10_head_open(int fd, int rank, unsigned char *input, size_t n,
                                       unsigned char *output, size_t m) noexcept {
    if (!input || !output || n != request_size || m != reply_size) {
        errno = EINVAL;
        return nullptr;
    }
    auto *conn = new (std::nothrow) Connection{gb10_ucx_open(fd, rank), input, output};
    if (!conn || conn->link) return conn;
    delete conn;
    return nullptr;
}

extern "C" void gb10_head_close(Connection *conn) noexcept {
    gb10_ucx_close(conn->link);
    delete conn;
}

extern "C" uint64_t gb10_head_calls(const Connection *conn) noexcept {
    return conn->calls.load();
}

extern "C" int gb10_head_error(const Connection *conn) noexcept {
    return conn->error.load();
}

// Captured cudaLaunchHostFunc node. No CUDA, allocation, Python or GIL here.
// The single projection stream serializes all callbacks and staging copies.
extern "C" void gb10_head_exchange(void *opaque) noexcept {
    auto &c = *static_cast<Connection *>(opaque);
    const Header expected{magic, c.calls.load() + 1};
    std::memcpy(c.input, &expected, sizeof(expected));
    int rc = c.error.load();
    if (!rc) rc = gb10_ucx_transfer(c.link, c.input, request_size, 1);
    if (!rc) rc = gb10_ucx_transfer(c.link, c.output, reply_size, 0);
    if (!rc && std::memcmp(c.output, &expected, sizeof(expected))) rc = EPROTO;
    if (rc) {
        // A failed receive must never expose a successful, stale projection.
        c.error.store(rc);
        std::memset(c.output, 0, reply_size);
    } else {
        c.calls.store(expected.seq);
        const int32_t ok = 1;
        std::memcpy(c.output, &ok, sizeof(ok));
    }
}

// The peer replays only its own captured graph. The header is never a handle.
// Keep the request and response separate until D2H on the peer has completed.
extern "C" int gb10_head_serve(Connection *conn, void *stream, void *graph) noexcept {
    if (!conn || !stream || !graph) return -EINVAL;
    using Launch = int (*)(void *, void *);
    using Sync = int (*)(void *);
    void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver) return -ENOENT;
    auto launch = reinterpret_cast<Launch>(dlsym(driver, "cuGraphLaunch"));
    auto sync = reinterpret_cast<Sync>(dlsym(driver, "cuStreamSynchronize"));
    int rc = launch && sync ? 0 : -ENOSYS;
    while (!rc) {
        const int n = gb10_ucx_receive_request(conn->link, conn->input, request_size);
        if (n == -ECONNRESET || n == 0) break;
        if (n < 0) { rc = -n; break; }
        const Header expected{magic, conn->calls.load() + 1};
        if (static_cast<size_t>(n) != request_size ||
            std::memcmp(conn->input, &expected, sizeof(expected))) {
            rc = EPROTO;
            break;
        }
        rc = -launch(graph, stream);
        if (!rc) rc = -sync(stream);
        if (rc) break;
        std::memcpy(conn->output, &expected, sizeof(expected));
        rc = gb10_ucx_transfer(conn->link, conn->output, reply_size, 1);
        if (!rc) conn->calls.store(expected.seq);
    }
    dlclose(driver);
    return rc;
}
