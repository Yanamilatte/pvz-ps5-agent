# pvz-bridge：chiaki-ng 的可选 PS5 会话 Hook

[IPC v1](../docs/IPC_PROTOCOL.md) 的写入端和控制服务，目标为 Apple Silicon macOS。固定上游 [chiaki-ng 1.10.1 / def191b](https://github.com/chiaki-ng/chiaki-ng/tree/def191b43e20712294dea77eab97b6696a145924)。以下命令从本项目根目录执行。

## 不接主机的验证

核心仅依赖 C++17 和 POSIX。自测在随机回环端口和独立临时文件上运行，不控制真实主机：

```sh
work=$(mktemp -d)
clang++ -std=c++17 -O2 -Wall -Wextra bridge/pvz_bridge.cpp bridge/test_bridge.cpp -o "$work/test_bridge"
"$work/test_bridge"
```

也可启动真实 C++ IPC 服务，让 Python 客户端联调。此模式不需要 chiaki；所有像素的 BGR 都是 `[7,31,211]`，约 30 Hz。使用与正式会话不同的端口和文件。看到 `READY <port>` 后连接；Ctrl-C 或 SIGTERM 正常退出。

```sh
export PVZ_BRIDGE_SHM_PATH="$work/test.shm" PVZ_BRIDGE_PORT=17189
"$work/test_bridge" --serve
```

要额外实测 FFmpeg Rec.709 转换、HDR 拒绝和真实 `ChiakiControllerState` 字段，准备上述提交的未修改源码目录并安装 CMake、pkg-config、FFmpeg：

```sh
bridge/build_chiaki_bridge.sh --check "$CHIAKI_SOURCE"
cmake -S bridge -B "$work/build" -DPVZ_CHIAKI_SOURCE="$CHIAKI_SOURCE" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build"
ctest --test-dir "$work/build" -V
```

不传 `PVZ_CHIAKI_SOURCE` 时，CMake 只构建核心库及无依赖自测。`--check` 只检查提交与补丁可应用性，不修改源码。

## 构建独立的 chiaki 应用

准备 Xcode 命令行工具、原生 arm64 Homebrew。依赖基于[该提交的 macOS ARM 构建流程](https://github.com/chiaki-ng/chiaki-ng/blob/def191b43e20712294dea77eab97b6696a145924/.github/workflows/build-macos-arm.yml)。在 Python 虚拟环境中运行：

```sh
brew install qt@6 ffmpeg pkgconf opus openssl@3 cmake ninja nasm protobuf@29 speexdsp libplacebo json-c miniupnpc libevent sdl2-compat
python3 -m pip install 'protobuf>=5,<6' setuptools
bridge/build_chiaki_bridge.sh
```

需要可由 `pkg-config --modversion sdl2` 发现的 SDL2 兼容库。脚本不安装依赖，不更新现有 chiaki，不签名打包。它在 `${PVZ_BUILD_ROOT:-$HOME/Library/Caches/pvz-ps5-agent}/<commit>/` 内获取独立源码和 third-party 子模块，再应用补丁并构建。若补丁版本冲突，可指向新的空缓存目录。

运行脚本末尾打印的命令（必须带 `PVZ_BRIDGE_ENABLE=1`）。照常在 chiaki 配对并连上 PS5，启用音视频；关闭 HDR 和客户端插帧。补丁将 PS5 连接配置固定为 1280×720 SDR，禁止分辨率自动降级。退出该进程，用原应用或不设 `PVZ_BRIDGE_ENABLE` 重新启动，即恢复无桥接行为。若要还原缓存源码，在专用源码树上执行 `git -C "$src" apply -R "$PWD/bridge/chiaki_hook.patch"`，其中 `src` 是该缓存下的 `chiaki-ng` 路径。

## 运行约定

- 正式会话默认 `PVZ_BRIDGE_HOST=127.0.0.1`、`PVZ_BRIDGE_PORT=1718`、`PVZ_BRIDGE_SHM_PATH=/tmp/pvz_ps5_frame.shm`。服务仅接受 IPv4 回环绑定或 localhost，最多 16 个连接、每行 8192 字节。**本地 TCP 无鉴权**，只在可信机器上开启，不转发端口。帧文件权限 0600，不跟随符号链接；正常断开后保留带失效标志的文件，便于下次复用。删除前先停止读写双方。
- 上游 `gui/src/libav_impl.c` 只实例化 libplacebo，不是帧回调。因此补丁接在 `qmlbackend.cpp` 的解码工作线程，准备帧后、显示效果前取样；若仍是硬件帧，先下载到软件内存。按 Rec.709 转 BGR24，不对 HDR 误做 SDR 转换。写入时用 64 位原子 CAS 取得奇数序号，冲突即丢帧，不阻塞解码；发布屏障后提交偶数。时间取 `CLOCK_MONOTONIC`。连接未出帧或超过 500 ms 没有新帧时标记 stale，正常退出为断开且 stale。进程被强杀时读端仍应检查时间戳。
- 两个反馈发送路径都保留触摸与运动字段，并尊重 chiaki 的输入阻止状态。Qt 的 4 ms 定时器在没有物理事件时补发虚拟操作及释放。按钮按位或，扳机取大，摇杆绝对值相同优先物理。配置 `PVZ_BRIDGE_MANUAL_OVERRIDE_MS=1000` 可使实体按键或扳机临时压制虚拟输入并取消正在运行的紧急宏，默认 0（关闭）。
- 请求用整数 id。持续态 TTL 默认 500 ms，范围 1–5000 ms；单次脉冲或扫杆可叠加在持续态上，结束后恢复尚未过期的持续态。脉冲和扫杆互斥；hold、duration 为 1–5000 ms，after 为 0–5000 ms。定时命令结束后回包。看门狗使用**另一连接**，不在原连接排队。
- `emergency_close_game` 清除虚拟状态，令被中断的定时请求返回 `ok:false, error:"preempted"`，异步排入 PS 80 ms → 等 650 ms → Options 80 ms → 等 400 ms → Cross 80 ms → 等 350 ms。宏期间普通输入返回 `busy`；`release_all` 随时可取消。**响应仅确认调度，不确认退游或保档。** 这是假定短按 PS 后选中游戏卡、首项为关闭游戏的开环序列；主机界面与焦点可能不同，需在无重要进度时校准。50 ms 指看门狗检查周期，不是退游耗时或写盘保证。
