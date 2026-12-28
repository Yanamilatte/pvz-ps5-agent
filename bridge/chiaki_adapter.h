#pragma once

#include "pvz_bridge.h"
#include <chiaki/controller.h>

struct AVFrame;

namespace pvz {
// Run on the chiaki frame thread; never retains frame ownership.
bool publish_frame(Bridge &bridge, const AVFrame *frame);
// Only overwrite v1 controls. In particular, preserve motion and touches.
void merge_feedback(Bridge &bridge, ChiakiControllerState &state);
}
