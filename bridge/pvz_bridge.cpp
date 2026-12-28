#include "pvz_bridge.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace pvz {
namespace {
using namespace std::chrono;
using namespace std::chrono_literals;
using Clock = steady_clock;
using Time = Clock::time_point;
using std::string;

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
static_assert(__atomic_always_lock_free(sizeof(uint64_t), nullptr));

uint64_t timestamp_us() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000 + ts.tv_nsec / 1000;
}

void check(int result, const char *what) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), what);
}

struct Fd {
    int fd = -1;
    Fd() = default;
    Fd(const Fd &) = delete;
    void reset(int next = -1) {
        if (fd >= 0) close(fd);
        fd = next;
    }
    ~Fd() { reset(); }
};

struct Frames {
    Fd file;
    Header *header;
    std::atomic<uint64_t> last_publish{0};

    explicit Frames(const string &path) {
        file.reset(open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600));
        check(file.fd, "open frame file");
        check(flock(file.fd, LOCK_EX | LOCK_NB), "lock frame file");
        struct stat st{};
        check(fstat(file.fd, &st), "stat frame file");
        char magic[8];
        if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1 ||
            (st.st_size && (st.st_size != off_t(file_bytes) ||
             pread(file.fd, magic, 8, 0) != 8 || memcmp(magic, "PVZFRM01", 8))))
            throw std::runtime_error("refusing to overwrite unrelated frame file");
        check(fchmod(file.fd, 0600), "restrict frame file");
        check(ftruncate(file.fd, file_bytes), "size frame file");
        auto p = mmap(nullptr, file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, file.fd, 0);
        if (p == MAP_FAILED) check(-1, "map frame file");
        header = static_cast<Header *>(p);
        // Retain the inode and advance even across an interrupted writer/restart.
        __atomic_fetch_or(&header->seq, uint64_t(1), __ATOMIC_SEQ_CST);
        memcpy(header->magic, "PVZFRM01", 8);
        header->version = header->pixel_format = 1;
        header->width = width;
        header->height = height;
        header->stride = stride;
        header->timestamp_us = 0;
        header->flags = 2;
        memset(header->reserved, 0, sizeof(header->reserved));
        memset(header + 1, 0, pixel_bytes);
        commit();
    }
    ~Frames() { munmap(header, file_bytes); }

    uint64_t sequence() const {
        return __atomic_load_n(&header->seq, __ATOMIC_ACQUIRE);
    }
    // A stale/disconnect notification may be in progress. Never stall decode:
    // changing even -> odd is also our non-blocking writer reservation.
    bool try_begin() {
        auto seq = sequence();
        return !(seq & 1) && __atomic_compare_exchange_n(
            &header->seq, &seq, seq + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    }
    void commit() {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_fetch_add(&header->seq, 1, __ATOMIC_RELEASE);
    }
    void flags(uint32_t value) {
        while (!try_begin()) std::this_thread::yield();
        header->flags = value;
        last_publish = 0;
        commit();
    }
    void check_stale() {
        uint64_t last = last_publish.load();
        if (!last || timestamp_us() - last <= 500000 || !try_begin()) return;
        if (header->flags == 1 && header->timestamp_us == last) {
            header->flags = 3;
            last_publish = 0;
        }
        commit();
    }
    bool publish(const uint8_t *pixels, size_t pitch) {
        if (!pixels || pitch < stride || !try_begin()) return false;
        if (!(header->flags & 1)) {
            commit();
            return false;
        }
        auto dst = reinterpret_cast<uint8_t *>(header + 1);
        if (pitch == stride) memcpy(dst, pixels, pixel_bytes);
        else for (unsigned y = 0; y < height; ++y)
            memcpy(dst + y * stride, pixels + y * pitch, stride);
        header->timestamp_us = timestamp_us();
        last_publish = header->timestamp_us;
        header->flags = 1;
        commit();
        return true;
    }
};

string quote(const string &s) {
    string result = "\"";
    for (unsigned char c : s) {
        if (c < 32) {
            constexpr char hex[] = "0123456789abcdef";
            result += "\\u00";
            result += hex[c >> 4];
            result += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') result += '\\';
            result += c;
        }
    }
    return result + '"';
}

constexpr std::string_view names[] = {
    "cross", "circle", "square", "triangle", "dpad_left", "dpad_right",
    "dpad_up", "dpad_down", "l1", "r1", "l3", "r3", "options", "share",
    "touchpad", "ps"
};

struct Request {
    string id = "null", cmd;
    Controller state;
    int ttl = 500, hold = 35, after = 45, duration = 120;
};

// Bounded, non-recursive v1 grammar: integer id, ASCII command/button names,
// integer controls and a string array. Reject duplicates and trailing garbage.
struct Parser {
    std::string_view s;
    void space() {
        while (!s.empty() && (s[0] == ' ' || s[0] == '\t' || s[0] == '\r'))
            s.remove_prefix(1);
    }
    bool take(char c) {
        space();
        if (s.empty() || s[0] != c) return false;
        s.remove_prefix(1);
        return true;
    }
    void expect(char c) { if (!take(c)) throw "invalid_json"; }
    string word() {
        expect('"');
        string out;
        while (!s.empty()) {
            unsigned char c = s.front();
            s.remove_prefix(1);
            if (c == '"') return out;
            if (c == '\\') {
                if (s.size() < 5 || s[0] != 'u') throw "invalid_escape";
                auto parsed = std::from_chars(s.data()+1, s.data()+5, c, 16);
                if (parsed.ec != std::errc() || parsed.ptr != s.data()+5) throw "invalid_escape";
                s.remove_prefix(5);
            }
            if (c < 32 || c > 126) throw "invalid_name";
            out += c;
        }
        throw "invalid_json";
    }
    int64_t number(int64_t lo, int64_t hi) {
        space();
        int64_t n{};
        const char *first = s.data();
        auto result = std::from_chars(first, first + s.size(), n);
        if (result.ec != std::errc() || n < lo || n > hi) throw "invalid_number";
        if (*first == '-') ++first;
        if (*first == '0' && result.ptr > first + 1) throw "invalid_number";
        s.remove_prefix(result.ptr - s.data());
        return n;
    }
    uint32_t buttons() {
        expect('[');
        uint32_t bits = 0;
        if (!take(']')) {
            do {
                auto name = word();
                auto pos = std::find(std::begin(names), std::end(names), name);
                if (pos == std::end(names)) throw "unknown_button";
                bits |= 1u << (pos - std::begin(names));
            } while (take(','));
            expect(']');
        }
        return bits;
    }
    void parse(Request &r) {
        expect('{');
        std::vector<string> fields;
        auto &v = r.state;
        do {
            auto key = word();
            if (std::find(fields.begin(), fields.end(), key) != fields.end()) throw "duplicate_field";
            fields.push_back(key);
            expect(':');
            if (key == "id") r.id = std::to_string(number(INT64_MIN, INT64_MAX));
            else if (key == "cmd") r.cmd = word();
            else if (key == "buttons") v.buttons = buttons();
            else if (key == "left_x") v.left_x = number(-32768, 32767);
            else if (key == "left_y") v.left_y = number(-32768, 32767);
            else if (key == "right_x") v.right_x = number(-32768, 32767);
            else if (key == "right_y") v.right_y = number(-32768, 32767);
            else if (key == "l2") v.l2 = number(0, 255);
            else if (key == "r2") v.r2 = number(0, 255);
            else if (key == "ttl_ms") r.ttl = number(1, 5000);
            else if (key == "hold_ms") r.hold = number(1, 5000);
            else if (key == "after_ms") r.after = number(0, 5000);
            else if (key == "duration_ms") r.duration = number(1, 5000);
            else throw "unknown_field";
        } while (take(','));
        expect('}');
        space();
        if (!s.empty() || r.id == "null" || r.cmd.empty()) throw "invalid_request";
    }
};

void configure_socket(int fd) {
    check(fcntl(fd, F_SETFL, O_NONBLOCK), "nonblocking socket");
    check(fcntl(fd, F_SETFD, FD_CLOEXEC), "socket close-on-exec");
    int yes = 1;
    check(setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes)), "TCP_NODELAY");
#ifdef SO_NOSIGPIPE
    check(setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes)), "SO_NOSIGPIPE");
#endif
}

struct Client {
    Fd socket;
    string in, out, pending;
    Time start;
    bool elapsed = false;
    void reply(const string &id, const string &extra = "") {
        out += "{\"id\":" + id + ",\"ok\":true" + extra + "}\n";
    }
    void error(const string &id, const char *what) {
        out += "{\"id\":" + id + ",\"ok\":false,\"error\":" + quote(what) + "}\n";
    }
    void reset(int fd = -1) {
        socket.reset(fd);
        in.clear();
        out.clear();
        pending.clear();
    }
};

// Open loop: assumes the game tile is focused and Close Game is first.
struct Step { uint32_t buttons; milliseconds duration; };
constexpr Step close_game[] = {
    {ps, 80ms}, {0, 650ms}, {options, 80ms}, {0, 400ms},
    {cross, 80ms}, {0, 350ms}
};

} // namespace

Config Config::environment() {
    Config c;
    if (auto p = std::getenv("PVZ_BRIDGE_SHM_PATH")) c.path = p;
    if (auto p = std::getenv("PVZ_BRIDGE_HOST")) c.host = p;
    auto setting = [](const char *name, unsigned fallback, unsigned limit) {
        auto p = std::getenv(name);
        if (!p) return fallback;
        unsigned n{};
        auto end = p + strlen(p);
        auto parsed = std::from_chars(p, end, n);
        if (parsed.ec != std::errc() || parsed.ptr != end || n > limit)
            throw std::invalid_argument(name);
        return n;
    };
    c.port = setting("PVZ_BRIDGE_PORT", c.port, 65535);
    c.manual_override_ms = setting("PVZ_BRIDGE_MANUAL_OVERRIDE_MS", 0, 60000);
    return c;
}

struct Bridge::Impl {
    Config config;
    Fd listener;
    Frames frames;
    std::atomic<bool> stopping{false};
    std::thread worker;
    std::array<Client, 16> clients;

    // The worker owns sockets. Session/Qt threads only mutate input under this lock.
    std::mutex mutex;
    bool connected = false, dirty = false;
    Controller held, input;
    enum class Mode { idle, pulse, sweep, rest, macro } mode = Mode::idle;
    size_t macro_step = 0;
    Time deadline{}, held_until{}, manual_until{};
    milliseconds after{0};
    Client *owner = nullptr;

    explicit Impl(Config c) : config(std::move(c)), frames(config.path) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(config.port);
        if (config.host == "localhost") config.host = "127.0.0.1";
        if (inet_pton(AF_INET, config.host.c_str(), &addr.sin_addr) != 1 ||
            (ntohl(addr.sin_addr.s_addr) >> 24) != 127)
            throw std::invalid_argument("PVZ_BRIDGE_HOST must be IPv4 loopback");
        listener.reset(socket(AF_INET, SOCK_STREAM, 0));
        int fd = listener.fd, yes = 1;
        check(fd, "socket");
        configure_socket(fd);
        check(setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes)), "SO_REUSEADDR");
        check(bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), "bind");
        check(listen(fd, 16), "listen");
        socklen_t len = sizeof(addr);
        check(getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len), "getsockname");
        config.port = ntohs(addr.sin_port);
        worker = std::thread([this]{ run(); });
    }
    ~Impl() {
        stopping = true;
        worker.join();
        connection(false);
    }

    void connection(bool value) {
        std::lock_guard<std::mutex> lock(mutex);
        connected = value;
        frames.flags(value ? 3 : 2);
        if (!value) clear();
    }
    void clear() {
        held_until = {};
        held = {};
        finish_action();
    }
    void finish_action() {
        input = {};
        mode = Mode::idle;
        dirty = true;
        owner = nullptr;
    }
    void step(Time now) {
        input = {close_game[macro_step].buttons};
        deadline = now + close_game[macro_step].duration;
        dirty = true;
    }
    void advance(Time now) {
        if (held_until != Time{} && now >= held_until) {
            held = {};
            held_until = {};
            dirty = true;
        }
        if (mode == Mode::idle || now < deadline) return;
        if (mode == Mode::macro && ++macro_step < std::size(close_game)) {
            step(now);
            return;
        }
        if (mode == Mode::pulse && after.count()) {
            input = {};
            dirty = true;
            mode = Mode::rest;
            deadline = now + after;
            return;
        }
        if (owner) {
            auto ms = duration_cast<milliseconds>(now - owner->start).count();
            owner->reply(owner->pending, owner->elapsed ? ",\"elapsed_ms\":" + std::to_string(ms) : "");
            owner->pending.clear();
        }
        finish_action();
    }

    void handle(Client &client, std::string_view line) {
        Request r;
        try { Parser{line}.parse(r); }
        catch (const char *reason) { return client.error(r.id, reason); }
        std::lock_guard<std::mutex> lock(mutex);
        auto now = Clock::now();
        advance(now);
        if (r.cmd == "ping") {
            return client.reply(r.id, string(",\"bridge_version\":1,\"stream_connected\":") +
                (connected ? "true" : "false") + ",\"frame_seq\":" +
                std::to_string(frames.sequence()) + ",\"shm_path\":" + quote(config.path));
        }
        if (r.cmd == "release_all") {
            clear();
            return client.reply(r.id);
        }
        if (!connected) return client.error(r.id, "disconnected");
        if (r.cmd == "emergency_close_game") {
            if (now < manual_until) return client.error(r.id, "manual_override");
            if (mode != Mode::macro) {
                clear();
                mode = Mode::macro;
                macro_step = 0;
                step(now);
            }
            return client.reply(r.id); // acknowledged scheduling, not PS5 outcome
        }
        if (mode == Mode::macro) return client.error(r.id, "busy");
        if (r.cmd == "set_state") {
            held = r.state;
            dirty = true;
            held_until = now + milliseconds(r.ttl);
            return client.reply(r.id);
        }
        bool pulse = r.cmd == "pulse";
        if (!pulse && r.cmd != "sweep_stick") return client.error(r.id, "unknown_command");
        if (pulse && !r.state.buttons) return client.error(r.id, "missing_buttons");
        if (mode != Mode::idle) return client.error(r.id, "busy");
        mode = pulse ? Mode::pulse : Mode::sweep;
        input = pulse ? Controller{r.state.buttons} : Controller{0, r.state.left_x, r.state.left_y};
        dirty = true;
        deadline = now + milliseconds(pulse ? r.hold : r.duration);
        after = milliseconds(pulse ? r.after : 0);
        client.start = now;
        client.pending = r.id;
        client.elapsed = pulse;
        owner = &client;
    }

    void drop(Client &client) {
        std::lock_guard<std::mutex> lock(mutex);
        if (owner == &client) finish_action();
        client.reset();
    }

    bool service(Client &c, short events) {
        if (events & (POLLERR | POLLHUP | POLLNVAL)) return false;
        if (events & POLLIN) {
            char buf[4096];
            auto n = recv(c.socket.fd, buf, sizeof(buf), 0);
            if (n <= 0) return n < 0 && (errno == EAGAIN || errno == EINTR);
            c.in.append(buf, size_t(n));
        }
        // One line per turn prevents a pipelined peer from monopolizing timers.
        if (c.pending.empty() && c.out.empty()) {
            size_t end = c.in.find('\n');
            if (end != string::npos) {
                if (end > 8192) return false;
                handle(c, std::string_view(c.in.data(), end));
                c.in.erase(0, end + 1);
            } else if (c.in.size() > 8192) return false;
        }
        if (!c.out.empty()) {
#ifdef MSG_NOSIGNAL
            constexpr int flags = MSG_NOSIGNAL;
#else
            constexpr int flags = 0;
#endif
            auto n = send(c.socket.fd, c.out.data(), c.out.size(), flags);
            if (n < 0) return errno == EAGAIN || errno == EINTR;
            c.out.erase(0, size_t(n));
        }
        return true;
    }

    void run() {
        auto stale_check = Clock::now();
        while (!stopping) {
            auto now = Clock::now();
            if (now >= stale_check) {
                frames.check_stale();
                stale_check = now + 50ms;
            }
            pollfd fds[1 + std::tuple_size<decltype(clients)>::value]{};
            fds[0] = {listener.fd, POLLIN, 0};
            int timeout = 20;
            {
                std::lock_guard<std::mutex> lock(mutex);
                advance(now);
                if (mode != Mode::idle)
                    timeout = std::min(timeout, int(ceil<milliseconds>(deadline - now).count()));
                if (held_until != Time{})
                    timeout = std::min(timeout, int(ceil<milliseconds>(held_until - now).count()));
                for (auto &c : clients) {
                    if (!c.pending.empty() && owner != &c) {
                        c.error(c.pending, "preempted");
                        c.pending.clear();
                    }
                }
            }
            for (size_t i = 0; i < clients.size(); ++i) {
                auto &c = clients[i];
                auto &fd = fds[i+1];
                fd.fd = c.socket.fd;
                if (!c.out.empty()) fd.events = POLLOUT;
                else if (c.in.find('\n') == string::npos && c.in.size() <= 8192) fd.events = POLLIN;
                else if (c.pending.empty()) timeout = 0;
            }
            if (poll(fds, std::size(fds), timeout) < 0) {
                if (errno == EINTR) continue;
                break;
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                advance(Clock::now());
            }
            for (size_t i = 0; i < clients.size(); ++i) {
                auto &c = clients[i];
                if (c.socket.fd >= 0 && !service(c, fds[i+1].revents)) drop(c);
            }
            if (fds[0].revents & POLLIN) {
                Fd incoming;
                incoming.reset(accept(listener.fd, nullptr, nullptr));
                if (incoming.fd < 0) continue;
                for (auto &c : clients) if (c.socket.fd < 0) {
                    try { configure_socket(incoming.fd); }
                    catch (const std::system_error &) { break; }
                    c.reset(incoming.fd);
                    incoming.fd = -1;
                    break;
                }
            }
        }
    }
};

Bridge::Bridge(Config config) : impl(std::make_unique<Impl>(std::move(config))) {}
Bridge::~Bridge() = default;
uint16_t Bridge::port() const { return impl->config.port; }
void Bridge::set_connected(bool value) { impl->connection(value); }
bool Bridge::publish_bgr(const uint8_t *pixels, size_t pitch) {
    return impl->frames.publish(pixels, pitch);
}

bool Bridge::needs_feedback() {
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->dirty || impl->mode != Impl::Mode::idle || impl->held_until != Time{};
}

Controller Bridge::merge(Controller p) {
    auto &b = *impl;
    std::lock_guard<std::mutex> lock(b.mutex);
    auto now = Clock::now();
    b.dirty = false;
    if (b.config.manual_override_ms && (p.buttons || p.l2 || p.r2)) {
        b.manual_until = now + milliseconds(b.config.manual_override_ms);
        if (b.mode == Impl::Mode::macro) b.clear(); // never resume midway through a PS menu
    }
    if (now < b.manual_until) return p;
    Controller v = now < b.held_until ? b.held : Controller{};
    if (now < b.deadline) {
        v.buttons |= b.input.buttons;
        if (b.mode == Impl::Mode::sweep) {
            v.left_x = b.input.left_x;
            v.left_y = b.input.left_y;
        }
    }
    auto axis = [](int16_t a, int16_t b) {
        return std::abs(int(a)) >= std::abs(int(b)) ? a : b;
    };
    p.buttons |= v.buttons;
    p.left_x = axis(p.left_x, v.left_x);
    p.left_y = axis(p.left_y, v.left_y);
    p.right_x = axis(p.right_x, v.right_x);
    p.right_y = axis(p.right_y, v.right_y);
    p.l2 = std::max(p.l2, v.l2);
    p.r2 = std::max(p.r2, v.r2);
    return p;
}
} // namespace pvz
