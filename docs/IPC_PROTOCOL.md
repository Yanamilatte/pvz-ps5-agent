# `pvz-bridge` IPC 通信与共享内存协议规范 (v1)

本协议定义 Layer 0（`chiaki-ng` 内部嵌入的 `pvz-bridge` 钩子）与 Layer 1（Python `pvz_agent.transport` 客户端）之间的二进制共享内存帧格式与本地 TCP 控制协议。

---

## 1. 视频帧共享内存通道（零拷贝 BGR 帧）

- **默认文件路径**：`/tmp/pvz_ps5_frame.shm`（可通过环境变量 `PVZ_BRIDGE_SHM_PATH` 覆盖）
- **固定输出分辨率**：`1280 × 720`，像素格式 `BGR24`（3 字节/像素，行步长 `stride = 3840` 字节，总像素区 `2,764,800` 字节），强制 SDR (Rec.709)。
- **文件布局（总计 `2,764,864` 字节 = `64B Header + 2,764,800B Pixel Data`）**：

| 偏移 (Bytes) | 类型 (Little-Endian) | 字段名 | 说明 |
| :--- | :--- | :--- | :--- |
| `0..7` | `char[8]` | `magic` | 固定 ASCII `"PVZFRM01"` |
| `8..11` | `uint32` | `version` | 协议版本，固定 `1` |
| `12..15` | `uint32` | `width` | 图像宽度，固定 `1280` |
| `16..19` | `uint32` | `height` | 图像高度，固定 `720` |
| `20..23` | `uint32` | `stride` | 每行字节数，固定 `3840` (`width * 3`) |
| `24..27` | `uint32` | `pixel_format` | `1 = BGR24` |
| `28..31` | `uint32` | `flags` | bit0: `stream_connected`；bit1: `paused_or_stale` |
| `32..39` | `uint64` | `seq` | **Seqlock 序列号**：写入前原子加 1（变为奇数），写完像素区后内存屏障再加 1（变为偶数） |
| `40..47` | `uint64` | `timestamp_us` | 单调时钟微秒时间戳（`CLOCK_MONOTONIC`） |
| `48..63` | `uint8[16]` | `reserved` | 保留补零（64 字节对齐） |
| `64..2764863` | `uint8[720][3840]` | `bgr_pixels` | 连续 `H×W×3` BGR 图像数据，Python 可直接 `np.frombuffer(..., dtype=np.uint8).reshape(720, 1280, 3)` |

### Seqlock 读写约定
- **Writer (`chiaki-ng` 侧)**：`seq` 为偶数 → `atomic_fetch_add(seq, 1)`（奇数，写入中）→ `memcpy` 写像素区与 `timestamp_us` → `atomic_thread_fence(release)` → `atomic_fetch_add(seq, 1)`（偶数，提交完成）。
- **Reader (Python 侧)**：读 `seq1` → 若为奇数则自旋/短让步重试 → 拷贝像素区 → 读 `seq2` → 若 `seq1 == seq2` 则读得一致帧，否则重试（最多 5 次）。

---

## 2. 本地控制通道（TCP JSON-Lines）

- **监听地址**：`127.0.0.1:1718`（可通过 `PVZ_BRIDGE_HOST` / `PVZ_BRIDGE_PORT` 覆盖，仅绑定环回地址）
- **编码**：UTF-8，每条请求与响应均以 `\n` 结尾的单行 JSON。

### 2.1 DualSense 按钮位掩码命名（对应 `ChiakiControllerButton`）

标准按钮名字符串列表：
`"cross"`, `"circle"`, `"square"`, `"triangle"`, `"dpad_up"`, `"dpad_down"`, `"dpad_left"`, `"dpad_right"`, `"l1"`, `"r1"`, `"l3"`, `"r3"`, `"options"`, `"share"`, `"ps"`, `"touchpad"`。

模拟摇杆与扳机取值范围：
- `left_x`, `left_y`, `right_x`, `right_y`：`int16` (`-32768 .. 32767`，中心为 `0`；向上/向左为负，向下/向右为正，与 `ChiakiControllerState` 保持一致)
- `l2`, `r2`：`uint8` (`0 .. 255`)

### 2.2 支持的命令

1. **`ping`（健康检查与连接态探测）**
   - Req: `{"id": 1, "cmd": "ping"}`
   - Res: `{"id": 1, "ok": true, "bridge_version": 1, "stream_connected": true, "frame_seq": 4820, "shm_path": "/tmp/pvz_ps5_frame.shm"}`

2. **`set_state`（设置持续虚拟手柄状态，带 TTL 自动归零防卡死）**
   - Req: `{"id": 2, "cmd": "set_state", "buttons": ["l1"], "left_x": 0, "left_y": 0, "right_x": 0, "right_y": 0, "l2": 0, "r2": 0, "ttl_ms": 500}`
   - 说明：若超过 `ttl_ms`（默认 `500ms`，最大 `5000ms`）未收到续期或释放，桥接层自动将该虚拟状态清零，防止 Python 崩溃导致手柄按死。
   - Res: `{"id": 2, "ok": true}`

3. **`pulse`（原子短脉冲按键——用于防 D-Pad 长按连发）**
   - Req: `{"id": 3, "cmd": "pulse", "buttons": ["dpad_right"], "hold_ms": 35, "after_ms": 45}`
   - 说明：桥接层高精度定时器按下 `hold_ms` 后释放并等待 `after_ms` 再回包。
   - Res: `{"id": 3, "ok": true, "elapsed_ms": 80}`

4. **`sweep_stick`（左摇杆定向定时拨动——用于自动吸附阳光/硬币与打地鼠）**
   - Req: `{"id": 4, "cmd": "sweep_stick", "left_x": 24000, "left_y": -12000, "duration_ms": 120}`
   - Res: `{"id": 4, "ok": true}`

5. **`release_all`（立即释放全部虚拟按键与摇杆归中）**
   - Req: `{"id": 5, "cmd": "release_all"}`
   - Res: `{"id": 5, "ok": true}`

6. **`emergency_close_game`（50ms 看门狗熔断宏：一键 PS 键强退保档）**
   - Req: `{"id": 6, "cmd": "emergency_close_game"}`
   - 说明：立即清空当前虚拟输入队列，执行 `PS` 短按切回 PS5 主界面 → 触发游戏卡片 `Options` → 关闭游戏序列，最大程度抢在游戏写盘前中断。
   - Res: `{"id": 6, "ok": true}`

### 2.3 物理手柄优先级合并规则
`chiaki-ng` 每帧发送给 PS5 的最终 `ChiakiControllerState` 由物理手柄与虚拟 IPC 状态合并而成：
- 数字按键：逻辑或（`final.buttons = physical.buttons | virtual.buttons`）
- 模拟轴：取绝对值较大者；若物理手柄任意按键按下，可触发可选的 `manual_override_ms` 临时抑制虚拟输入，方便人类随时接管调试。
