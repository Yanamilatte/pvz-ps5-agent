#include "chiaki_adapter.h"

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libswscale/swscale.h>
}

#include <vector>

namespace pvz {
namespace {
struct Converter {
    SwsContext *ctx = nullptr;
    AVFrame *software = av_frame_alloc();
    std::vector<uint8_t> pixels;
    ~Converter() {
        sws_freeContext(ctx);
        av_frame_free(&software);
    }
};
} // namespace

bool publish_frame(Bridge &bridge, const AVFrame *frame) {
    // The session requests 720p SDR. Reject PQ/HLG rather than labelling it SDR.
    if (!frame || frame->width != int(width) || frame->height != int(height) ||
        frame->color_trc == AVCOL_TRC_SMPTE2084 || frame->color_trc == AVCOL_TRC_ARIB_STD_B67 ||
        frame->color_primaries == AVCOL_PRI_BT2020) return false;

    thread_local Converter converter;
    auto &c = converter;
    bool full_range = frame->color_range == AVCOL_RANGE_JPEG;
    if (frame->hw_frames_ctx) {
        if (!c.software) return false;
        av_frame_unref(c.software);
        if (av_hwframe_transfer_data(c.software, frame, 0) < 0) return false;
        frame = c.software;
    }
    if (!frame->data[0] || frame->width != int(width) || frame->height != int(height))
        return false;

    c.ctx = sws_getCachedContext(c.ctx, width, height, AVPixelFormat(frame->format),
                                 width, height, AV_PIX_FMT_BGR24, SWS_FAST_BILINEAR,
                                 nullptr, nullptr, nullptr);
    const auto coeff = sws_getCoefficients(SWS_CS_ITU709);
    if (!c.ctx || sws_setColorspaceDetails(c.ctx, coeff, full_range, coeff, 1,
                                            0, 1 << 16, 1 << 16) < 0) return false;
    c.pixels.resize(pixel_bytes + 64);
    uint8_t *dst[4] = {c.pixels.data()};
    int pitch[4] = {int(stride)};
    if (sws_scale(c.ctx, frame->data, frame->linesize, 0, height, dst, pitch) != int(height))
        return false;
    return bridge.publish_bgr(dst[0]);
}

void merge_feedback(Bridge &bridge, ChiakiControllerState &s) {
    static_assert(unsigned(ps) == CHIAKI_CONTROLLER_BUTTON_PS &&
                  unsigned(touchpad) == CHIAKI_CONTROLLER_BUTTON_TOUCHPAD &&
                  unsigned(dpad_left) == CHIAKI_CONTROLLER_BUTTON_DPAD_LEFT &&
                  unsigned(circle) == CHIAKI_CONTROLLER_BUTTON_MOON);
    const Controller p = bridge.merge({s.buttons, s.left_x, s.left_y, s.right_x, s.right_y,
                                        s.l2_state, s.r2_state});
    s.buttons = p.buttons;
    s.left_x = p.left_x;
    s.left_y = p.left_y;
    s.right_x = p.right_x;
    s.right_y = p.right_y;
    s.l2_state = p.l2;
    s.r2_state = p.r2;
}
} // namespace pvz
