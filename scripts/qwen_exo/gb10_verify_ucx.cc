// SPDX-License-Identifier: Apache-2.0
// One serialized UCP worker per private inference session. The caller owns the
// connected, authenticated Unix fd and chooses UCX_TLS and devices externally.
// No CUDA calls here: the owner may enter from a CUDA graph host node.
#include <ucp/api/ucp.h>

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <new>
#include <poll.h>
#include <sys/socket.h>

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr size_t limit = 1u << 20;
constexpr auto timeout = 30s;
constexpr ucp_tag_t tag = 0x4742313055435800ULL;
constexpr ucp_tag_t mask = ~ucp_tag_t{0};

struct Session {
    int fd, rank, wake = -1, error = 0;
    ucp_context_h context = nullptr;
    ucp_worker_h worker = nullptr;
    ucp_ep_h ep = nullptr;
    void *pending = nullptr;
    // Keep UCX's registered memory independent of the caller's lifetimes.
    // A timed-out send or receive can still be using the buffer asynchronously.
    alignas(64) unsigned char bytes[limit];
};

int transport_error(ucs_status_t status) noexcept {
    if (status == UCS_OK) return 0;
    if (status == UCS_ERR_TIMED_OUT) return ETIMEDOUT;
    if (status == UCS_ERR_MESSAGE_TRUNCATED) return EMSGSIZE;
    if (status == UCS_ERR_NO_MEMORY) return ENOMEM;
    if (status == UCS_ERR_CANCELED) return ECANCELED;
    return EIO;
}

void ep_error(void *arg, ucp_ep_h, ucs_status_t) {
    auto &s = *static_cast<Session *>(arg);
    if (!s.error) s.error = ECONNRESET;
}

// A single deadline covers both directions, including partial stream reads.
int stream_io(int fd, void *buffer, size_t count, bool send_data,
              Clock::time_point deadline) noexcept {
    auto *p = static_cast<unsigned char *>(buffer);
    while (count) {
        auto left = deadline - Clock::now();
        if (left <= Clock::duration::zero()) return ETIMEDOUT;
        ssize_t n = send_data ? send(fd, p, count, MSG_NOSIGNAL | MSG_DONTWAIT)
                              : recv(fd, p, count, MSG_DONTWAIT);
        if (n > 0) {
            p += n;
            count -= static_cast<size_t>(n);
            continue;
        }
        if (n == 0) return ECONNRESET;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return errno;
        pollfd item{fd, static_cast<short>(send_data ? POLLOUT : POLLIN), 0};
        int ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(left).count());
        if (poll(&item, 1, ms + 1) < 0 && errno != EINTR) return errno;
    }
    return 0;
}

int exchange_address(Session &s, ucp_address_t *address, size_t length) noexcept {
    if (!length || length > limit) return EMSGSIZE;
    const auto deadline = Clock::now() + timeout;
    for (int sender = 0; sender < 2; ++sender) {
        const bool tx = s.rank == sender;
        uint32_t header[] = {htonl(0x55435030u + sender), htonl(static_cast<uint32_t>(length))};
        if (int rc = stream_io(s.fd, header, sizeof(header), tx, deadline)) return rc;
        if (ntohl(header[0]) != 0x55435030u + sender) return EPROTO;
        size_t size = ntohl(header[1]);
        if (!size || size > limit) return EMSGSIZE;
        void *data = tx ? static_cast<void *>(address) : static_cast<void *>(s.bytes);
        if (int rc = stream_io(s.fd, data, size, tx, deadline)) return rc;
    }
    return 0;
}

int initialize(Session &s) noexcept {
    ucp_config_t *options = nullptr;
    ucs_status_t status = ucp_config_read(nullptr, nullptr, &options);
    if (status != UCS_OK) return transport_error(status);
    ucp_params_t config{};
    config.field_mask = UCP_PARAM_FIELD_FEATURES;
    config.features = UCP_FEATURE_TAG | UCP_FEATURE_WAKEUP;
    status = ucp_init(&config, options, &s.context);
    ucp_config_release(options);
    if (status != UCS_OK) return transport_error(status);
    ucp_worker_params_t params{};
    params.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
    params.thread_mode = UCS_THREAD_MODE_SERIALIZED;
    status = ucp_worker_create(s.context, &params, &s.worker);
    if (status != UCS_OK) return transport_error(status);
    if (ucp_worker_get_efd(s.worker, &s.wake) != UCS_OK) s.wake = -1;
    ucp_address_t *local = nullptr;
    size_t length = 0;
    status = ucp_worker_get_address(s.worker, &local, &length);
    if (status != UCS_OK) return transport_error(status);
    int rc = exchange_address(s, local, length);
    ucp_worker_release_address(s.worker, local);
    if (rc) return rc;
    ucp_ep_params_t ep{};
    ep.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS | UCP_EP_PARAM_FIELD_ERR_HANDLER |
                    UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE;
    ep.address = reinterpret_cast<const ucp_address_t *>(s.bytes);
    ep.err_mode = UCP_ERR_HANDLING_MODE_PEER;
    ep.err_handler.cb = ep_error;
    ep.err_handler.arg = &s;
    return transport_error(ucp_ep_create(s.worker, &ep, &s.ep));
}

// Arm after progressing to avoid missing the transition to an available tag.
// The borrowed fd stays open and carries no further data after bootstrap.
int poll_peer(Session &s, bool sleep) noexcept {
    pollfd fds[] = {{s.fd, POLLIN, 0}, {s.wake, POLLIN, 0}};
    int ms = 0;
    if (sleep) {
        auto status = s.wake < 0 ? UCS_ERR_UNSUPPORTED : ucp_worker_arm(s.worker);
        if (status == UCS_OK) ms = 25;
        else if (status != UCS_ERR_BUSY) {
            fds[1].fd = -1;
            ms = 1;
        }
    }
    int result = poll(fds, 2, ms);
    if (result < 0) return errno == EINTR ? 0 : errno;
    if (fds[0].revents) return ECONNRESET;
    if (fds[1].revents & (POLLERR | POLLHUP | POLLNVAL)) return EIO;
    return 0;
}

int complete(Session &s, void *request, Clock::time_point deadline) noexcept {
    if (UCS_PTR_IS_ERR(request)) return transport_error(UCS_PTR_STATUS(request));
    if (!request) return s.error;
    s.pending = request;
    auto check = Clock::now() + 1ms;
    for (;;) {
        ucp_worker_progress(s.worker);
        auto status = ucp_request_check_status(request);
        if (status != UCS_INPROGRESS) {
            ucp_request_free(request);
            s.pending = nullptr;
            return s.error ? s.error : transport_error(status);
        }
        if (s.error) return s.error;
        const auto now = Clock::now();
        if (now >= deadline) return ETIMEDOUT;
        if (now >= check) {
            if (int rc = poll_peer(s, false)) return rc;
            check = now + 1ms;
        }
    }
}

int receive(Session &s, unsigned char *out, size_t capacity, bool variable,
            size_t &received) noexcept {
    auto begin = Clock::now();
    auto check = begin + 1ms;
    const ucp_tag_t incoming = tag | (1 - s.rank);
    ucp_tag_recv_info_t info{};
    for (;;) {
        ucp_worker_progress(s.worker);
        if (s.error) return s.error;
        // No other consumer can take this message on our serialized worker.
        if (ucp_tag_probe_nb(s.worker, incoming, mask, 0, &info)) break;
        const auto now = Clock::now();
        if (!variable && now >= begin + timeout) return ETIMEDOUT;
        // Keep progressing RC for a short interval, then yield while the
        // owner computes the next verification pass or waits for a user.
        bool idle = now >= begin + (variable ? 40ms : 5ms);
        if (idle || now >= check) {
            if (int rc = poll_peer(s, idle)) return rc;
            check = now + 1ms;
        }
    }
    if (!info.length || info.length > capacity || (!variable && info.length != capacity))
        return EMSGSIZE;
    const auto deadline = (variable ? Clock::now() : begin) + timeout;
    ucp_request_param_t params{};
    params.op_attr_mask = UCP_OP_ATTR_FIELD_MEMORY_TYPE;
    params.memory_type = UCS_MEMORY_TYPE_HOST;
    auto request = ucp_tag_recv_nbx(s.worker, s.bytes, info.length, incoming, mask, &params);
    if (int rc = complete(s, request, deadline)) return rc;
    std::memcpy(out, s.bytes, info.length);
    received = info.length;
    return 0;
}

bool drain(Session &s, void *request, Clock::time_point deadline) noexcept {
    if (!request || UCS_PTR_IS_ERR(request)) return true;
    while (ucp_request_check_status(request) == UCS_INPROGRESS) {
        if (Clock::now() >= deadline) return false;
        ucp_worker_progress(s.worker);
    }
    ucp_request_free(request);
    return true;
}

void destroy(Session *s) noexcept {
    if (!s) return;
    if (s->pending) ucp_request_cancel(s->worker, s->pending);
    if (s->ep) {
        ucp_request_param_t params{};
        params.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
        params.flags = UCP_EP_CLOSE_FLAG_FORCE;
        auto close = ucp_ep_close_nbx(s->ep, &params);
        auto deadline = Clock::now() + 2s;
        // If UCX itself stops progressing, quarantine the private worker and
        // scratch until process exit. Never free a live request or its memory.
        if (!drain(*s, close, deadline) || !drain(*s, s->pending, deadline)) return;
    }
    if (s->worker) ucp_worker_destroy(s->worker);
    if (s->context) ucp_cleanup(s->context);
    delete s;
}
} // namespace

// Calls on each handle (including close) must be serialized by its owner.
extern "C" void *gb10_ucx_open(int fd, int rank) noexcept {
    if (fd < 0 || (rank != 0 && rank != 1)) { errno = EINVAL; return nullptr; }
    auto *s = new (std::nothrow) Session;
    if (!s) { errno = ENOMEM; return nullptr; }
    s->fd = fd;
    s->rank = rank;
    if (int rc = initialize(*s)) {
        destroy(s);
        errno = rc;
        return nullptr;
    }
    return s;
}

extern "C" int gb10_ucx_transfer(void *handle, unsigned char *ptr, size_t length,
                                  int sending) noexcept {
    if (!handle || !ptr || !length || (sending != 0 && sending != 1)) return EINVAL;
    if (length > limit) return EMSGSIZE;
    auto &s = *static_cast<Session *>(handle);
    if (s.error) return s.error;
    if (sending) {
        std::memcpy(s.bytes, ptr, length);
        ucp_request_param_t params{};
        params.op_attr_mask = UCP_OP_ATTR_FIELD_MEMORY_TYPE;
        params.memory_type = UCS_MEMORY_TYPE_HOST;
        auto request = ucp_tag_send_nbx(s.ep, s.bytes, length, tag | s.rank, &params);
        s.error = complete(s, request, Clock::now() + timeout);
    } else {
        size_t received = 0;
        s.error = receive(s, ptr, length, false, received);
    }
    return s.error;
}

extern "C" int gb10_ucx_receive_request(void *handle, unsigned char *buf,
                                         size_t capacity) noexcept {
    if (!handle || !buf || !capacity) return -EINVAL;
    if (capacity > limit) return -EMSGSIZE;
    auto &s = *static_cast<Session *>(handle);
    if (s.rank != 1) return -EINVAL;
    if (s.error) return -s.error;
    size_t received = 0;
    s.error = receive(s, buf, capacity, true, received);
    return s.error ? -s.error : static_cast<int>(received);
}

extern "C" void gb10_ucx_close(void *handle) noexcept {
    destroy(static_cast<Session *>(handle));
}
