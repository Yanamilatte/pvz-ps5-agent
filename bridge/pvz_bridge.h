#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace pvz {

constexpr unsigned width = 1280, height = 720, stride = width * 3;
constexpr size_t pixel_bytes = stride * height;

struct alignas(64) Header {
    char magic[8];
    uint32_t version, width, height, stride, pixel_format, flags;
    uint64_t seq, timestamp_us;
    uint8_t reserved[16];
};
static_assert(sizeof(Header) == 64 && offsetof(Header, seq) == 32 &&
              offsetof(Header, timestamp_us) == 40);
constexpr size_t file_bytes = sizeof(Header) + pixel_bytes;

// Bit positions exactly match chiaki/controller.h, not the protocol's list order.
enum Button : uint32_t {
    cross = 1, circle = 2, square = 4, triangle = 8,
    dpad_left = 16, dpad_right = 32, dpad_up = 64, dpad_down = 128,
    l1 = 256, r1 = 512, l3 = 1024, r3 = 2048,
    options = 4096, share = 8192, touchpad = 16384, ps = 32768
};
struct Controller {
    uint32_t buttons = 0;
    int16_t left_x = 0, left_y = 0, right_x = 0, right_y = 0;
    uint8_t l2 = 0, r2 = 0;
};

struct Config {
    std::string path = "/tmp/pvz_ps5_frame.shm";
    std::string host = "127.0.0.1";
    uint16_t port = 1718;
    unsigned manual_override_ms = 0;
    static Config environment();
};

// Construct once per StreamSession. The socket worker never calls into Qt.
// All public methods except destruction can run on separate threads.
class Bridge {
public:
    explicit Bridge(Config config = Config::environment());
    ~Bridge();
    uint16_t port() const;
    void set_connected(bool connected);
    bool publish_bgr(const uint8_t *pixels, size_t source_stride = stride);
    Controller merge(Controller physical);
    bool needs_feedback();  // poll even if the physical controller is idle

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace pvz
