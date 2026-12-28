#include "pvz_bridge.h"
#ifdef PVZ_TEST_ADAPTER
#include "chiaki_adapter.h"
extern "C" {
#include <libavutil/frame.h>
}
#endif

#include <arpa/inet.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using namespace pvz;
using std::string;

namespace {
volatile sig_atomic_t quit = 0;
void stop(int) { quit = 1; }

std::vector<uint8_t> pattern() {
    std::vector<uint8_t> bgr(pixel_bytes);
    for (size_t i = 0; i < bgr.size(); i += 3) {
        bgr[i] = 7;
        bgr[i+1] = 31;
        bgr[i+2] = 211;
    }
    return bgr;
}

void serve() {
    signal(SIGINT, stop);
    signal(SIGTERM, stop);
    Bridge bridge;
    auto bgr = pattern();
    bridge.set_connected(true);
    bridge.publish_bgr(bgr.data());
    std::cout << "READY " << bridge.port() << std::endl;
    while (!quit) {
        std::this_thread::sleep_for(33ms);
        bridge.publish_bgr(bgr.data());
    }
}

#define REQUIRE(test) do { if (!(test)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #test); } while (false)

struct Socket {
    int fd;
    explicit Socket(uint16_t port) {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        REQUIRE(fd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        timeval timeout{2, 0};
        REQUIRE(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0);
        REQUIRE(connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
    }
    ~Socket() { close(fd); }
    void write(const string &body) {
        REQUIRE(send(fd, body.data(), body.size(), 0) == ssize_t(body.size()));
    }
    string read() {
        char ch;
        string out;
        do {
            REQUIRE(recv(fd, &ch, 1, 0) == 1);
            out += ch;
        } while (ch != '\n');
        return out;
    }
    void request(const string &body, string expected = "\"ok\":true") {
        write(body + '\n');
        auto result = read();
        if (result.find(expected) == string::npos) throw std::runtime_error("response: " + result);
    }
};

struct Temp {
    char path[64] = "/tmp/pvz-bridge-test.XXXXXX";
    Temp() {
        int fd = mkstemp(path);
        REQUIRE(fd >= 0);
        close(fd);
    }
    ~Temp() { unlink(path); }
};

template<typename Condition>
void eventually(Condition condition, int timeout_ms = 250) {
    auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (!condition()) {
        if (std::chrono::steady_clock::now() >= limit)
            throw std::runtime_error("condition timed out");
        std::this_thread::sleep_for(1ms);
    }
}

void test() {
    Temp tmp;
    Config config;
    config.path = tmp.path;
    config.port = 0;
    int fd = open(tmp.path, O_RDONLY);
    REQUIRE(fd >= 0);
    const Header *h;
    {
        Bridge b(config);
        struct stat st{};
        REQUIRE(fstat(fd, &st) == 0 && st.st_size == 2764864 && (st.st_mode & 0777) == 0600);
        h = static_cast<const Header *>(mmap(nullptr, file_bytes, PROT_READ, MAP_SHARED, fd, 0));
        REQUIRE(h != MAP_FAILED);
        REQUIRE(!memcmp(h->magic, "PVZFRM01", 8) && h->version == 1);
        REQUIRE(h->width == 1280 && h->height == 720 && h->stride == 3840);
        REQUIRE(h->pixel_format == 1 && h->flags == 2 && h->timestamp_us == 0);
        REQUIRE(std::all_of(std::begin(h->reserved), std::end(h->reserved), [](auto c){ return c == 0; }));
        Socket c(b.port()), watchdog(b.port());
        c.request(R"({"id":1,"cmd":"ping"})", "\"stream_connected\":false");
        b.set_connected(true);
        auto buf = pattern();
        auto seq = h->seq;
        REQUIRE(!b.publish_bgr(buf.data(), stride-1));
        REQUIRE(b.publish_bgr(buf.data()));
        REQUIRE(h->flags == 1 && h->timestamp_us && h->seq == seq+2 && !(h->seq & 1));
        REQUIRE(!memcmp(h+1, buf.data(), pixel_bytes));

        c.write("{\"id\":2,\"cm");
        c.write("d\":\"ping\"}\n{\"id\":3,\"cmd\":\"ping\"}\n");
        REQUIRE(c.read().find("\"frame_seq\":" + std::to_string(seq+2)) != string::npos);
        REQUIRE(c.read().find("\"id\":3") != string::npos);
        c.request("bogus", "\"ok\":false");
        c.request(R"({"id":4,"cmd":"set_state","ttl_ms":5001})", "invalid_number");
        c.request(R"({"id":5,"cmd":"pulse","buttons":["x"]})", "unknown_button");
        c.request(R"({"id":6,"cmd":"set_state","l2":-1})", "invalid_number");
        c.request(R"({"id":7,"cmd":"set_state","left_x":32768})", "invalid_number");
        c.request(R"({"id":8,"cmd":"set_state","buttons":["l1","ps"],"left_x":-32768,"right_y":3,"right_x":100,"l2":255,"ttl_ms":90})");
        auto merged = b.merge({circle, 32767, 42, -100, -10, 20, 250});
        REQUIRE(merged.buttons == (circle | l1 | ps) && merged.left_x == -32768);
        REQUIRE(merged.left_y == 42 && merged.right_x == -100 && merged.right_y == -10);
        REQUIRE(merged.l2 == 255 && merged.r2 == 250);
        eventually([&]{ return b.merge({}).buttons == 0; });

        auto start = std::chrono::steady_clock::now();
        c.write("{\"id\":9,\"cmd\":\"pulse\",\"buttons\":[\"dpad_right\"],\"hold_ms\":35,\"after_ms\":45}\n");
        eventually([&]{ return b.merge({}).buttons == dpad_right; });
        REQUIRE(c.read().find("elapsed_ms") != string::npos);
        REQUIRE(std::chrono::steady_clock::now() - start >= 80ms);
        REQUIRE(!b.merge({}).buttons);
        c.request(R"({"id":19,"cmd":"set_state","buttons":["r1"],"left_y":8000})");
        c.write("{\"id\":10,\"cmd\":\"sweep_stick\",\"left_y\":-12000,\"duration_ms\":60}\n");
        eventually([&]{ return b.merge({}).left_y == -12000; });
        REQUIRE(b.merge({}).buttons == r1);
        REQUIRE(c.read().find("\"ok\":true") != string::npos && b.merge({}).left_y == 8000);
        c.request(R"({"id":20,"cmd":"release_all"})");
        REQUIRE(b.merge({}).left_y == 0);

        c.write("{\"id\":11,\"cmd\":\"pulse\",\"buttons\":[\"l3\"],\"hold_ms\":3000}\n");
        eventually([&]{ return b.merge({}).buttons == l3; });
        start = std::chrono::steady_clock::now();
        watchdog.request(R"({"id":12,"cmd":"emergency_close_game"})");
        auto elapsed = std::chrono::steady_clock::now() - start;
        REQUIRE(b.merge({}).buttons == ps);
        REQUIRE(c.read().find("preempted") != string::npos);
        c.request(R"({"id":13,"cmd":"set_state","buttons":["r1"]})", "busy");
        eventually([&]{ return b.merge({}).buttons == options; }, 1200);
        eventually([&]{ return b.merge({}).buttons == cross; }, 850);
        watchdog.request(R"({"id":14,"cmd":"release_all"})");
        REQUIRE(!b.merge({}).buttons && h->flags == 3);
        std::cout << "Emergency preemption: "
                  << std::chrono::duration<double, std::milli>(elapsed).count() << " ms\n";
        REQUIRE(b.publish_bgr(buf.data()) && h->flags == 1);
#ifdef PVZ_TEST_ADAPTER
        AVFrame *frame = av_frame_alloc();
        REQUIRE(frame);
        frame->format = AV_PIX_FMT_YUV420P;
        frame->width = width;
        frame->height = height;
        frame->color_range = AVCOL_RANGE_MPEG;
        frame->color_trc = AVCOL_TRC_BT709;
        REQUIRE(av_frame_get_buffer(frame, 32) == 0);
        // Rec.709 limited-range red, not the BT.601 triplet.
        memset(frame->data[0], 63, height * frame->linesize[0]);
        memset(frame->data[1], 102, height/2 * frame->linesize[1]);
        memset(frame->data[2], 240, height/2 * frame->linesize[2]);
        REQUIRE(publish_frame(b, frame));
        auto pixel = reinterpret_cast<const uint8_t *>(h+1);
        REQUIRE(pixel[0] < 4 && pixel[1] < 4 && pixel[2] > 250);
        frame->color_trc = AVCOL_TRC_SMPTE2084;
        REQUIRE(!publish_frame(b, frame));
        av_frame_free(&frame);
        ChiakiControllerState pad{};
        pad.buttons = CHIAKI_CONTROLLER_BUTTON_PYRAMID;
        pad.gyro_y = .125f;
        pad.touches[0].id = 3;
        c.request(R"({"id":99,"cmd":"set_state","buttons":["circle"],"r2":111})");
        merge_feedback(b, pad);
        REQUIRE(pad.buttons == (CHIAKI_CONTROLLER_BUTTON_PYRAMID | CHIAKI_CONTROLLER_BUTTON_MOON));
        REQUIRE(pad.gyro_y == .125f && pad.touches[0].id == 3 && pad.r2_state == 111);
        std::cout << "PASS: Rec.709 YUV420P, HDR rejection, ChiakiControllerState\n";
#endif
    }
    REQUIRE(h->flags == 2 && !(h->seq & 1));
    config.manual_override_ms = 70;
    {
        Bridge b(config);
        b.set_connected(true);
        Socket c(b.port());
        c.request(R"({"id":15,"cmd":"set_state","buttons":["square"]})");
        REQUIRE(b.merge({triangle}).buttons == triangle);
        REQUIRE(!b.merge({}).buttons);
        eventually([&]{ return b.merge({}).buttons == square; });
        b.set_connected(false);
        REQUIRE(!b.merge({}).buttons && h->flags == 2);
    }
    munmap(const_cast<Header *>(h), file_bytes);
    close(fd);
    config.host = "0.0.0.0";
    try { Bridge invalid(config); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("non-loopback bind not rejected");
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && string(argv[1]) == "--serve") serve();
        else {
            test();
            std::cout << "PASS: shm, TCP, validation, controls, TTL, manual override, macro, disconnect\n";
        }
    } catch (const std::exception &e) {
        std::cerr << "pvz-bridge: " << e.what() << '\n';
        return 1;
    }
}
