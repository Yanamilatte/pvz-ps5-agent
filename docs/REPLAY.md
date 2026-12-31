# 实机控制、离线回放与性能对照

在仓库根目录安装项目及开发依赖后运行（Python 3.11+）。下面的
`pvz-ctl` 也可替换成 `PYTHONPATH=src python3 -m pvz_agent.cli`。

## 录制与回放

`record` 只读本机共享内存，不连接控制端口。目标必须是新目录。
原始 720p PNG 可能很大，建议先录 10 秒。截图可能含通知，请保存在仓库外。

```sh
base="$HOME/.pvz_agent"
session="$base/recordings/day-$(date +%Y%m%d-%H%M%S)"
profile="$base/profiles/day_1_7_calibrated.json"
empty="$base/frames/live_019_1_7_active.png"
pvz-ctl record --session "$session" --seconds 10 --fps 5
pvz-ctl replay --session "$session" --profile "$profile" --ref-empty "$empty"
pvz-ctl replay --session "$session" --profile "$profile" --ref-empty "$empty" --mode clear --sun 100
```

- 每帧写一个编号 PNG 以及一条 `frames.jsonl` 记录（index、seq、timestamp_us）。
  回放只读索引列出的帧，拒绝重复或倒退的序号。时间戳来自 Bridge。
- 也可传旧版 `record_human.py` 生成的 MP4（有损压缩可能改变分类结果）
  或纯 PNG 目录（文件名字典序，默认 5 fps；每 10 秒一张请用 `--fps 0.1`）。
- 只做视觉回放时可用仓库中的几何配置和本机空场参考图，不需要模板。
  加 `--mode` 时必须有与该局匹配的锚点图，路径相对 profile；见
  [校准说明](../profiles/README_CALIBRATION.md)。卡槽顺序默认读 profile；
  若实机不同，传 `--deck`，如泳池常用
  `--deck sunflower,lily_pad,peashooter,snow_pea,wall_nut,cherry_bomb,squash`。
- `observations` 中含时间、光标、每行最早威胁列、推车、阳光球和波次。
  策略模式只在锚点有效时给出 `proposal`，不调用 TCP、SHM 或 OCR。
  策略使用固定阳光（默认 50），不假定已种植物，也不把建议写回棋盘。
  因此可比较同一批帧的输出，但不能证明关卡可通关。打僵尸、传送带和
  砸罐子没有专用离线决策模式。

## 可选 Rust 加速

只替换僵尸检测的前景掩码。HSV 仍由 OpenCV 生成；默认使用 NumPy。
不需要 Cargo、第三方 crate 或修改 Python 环境。macOS 示例：

```sh
mkdir -p build
rustc --edition=2021 --crate-type=cdylib -O native/foreground.rs -o build/libpvz.dylib
unset PVZ_VISION_LIB
pvz-ctl benchmark --session "$session" --profile "$profile" --ref-empty "$empty" --repeat 3
PVZ_VISION_LIB="$PWD/build/libpvz.dylib" pvz-ctl benchmark --session "$session" --profile "$profile" --ref-empty "$empty" --repeat 3
```

只加载自己构建的可信动态库；路径必须是绝对路径。Linux 可将扩展名换成
`.so`。设置错误时直接报错，避免把 NumPy 性能误记成 Rust。取消环境变量即恢复默认。
计时包括共享的 `observe` 调用，不含解码、OCR、网络或手柄等待；加 `--mode` 时
单列通过锚点检查的决策耗时。帧数含重复次数。建议交替跑多轮对照。

```sh
python3 -m pytest -q tests/test_live_players.py tests/test_replay.py tests/test_foreground.py
```

测试优先使用指定的动态库，否则在 pytest 临时目录调用 rustc 构建；
两者均不存在时跳过 Rust 一致性测试。

## 实机入口变化

- `scripts/play_day.py` 和 `scripts/play_pool.py` 保留命令行入口。
  共享实现位于 `src/pvz_agent/automation/`：frames 管新帧和输入许可，
  perception 与 observation 管识别，state 保存运行状态，actions 执行动作，
  day_strategy 和 pool_strategy 提供策略。Day 和 Pool 共用主循环。
- `scripts/start_level.py OUT [PROFILE]` 默认仅识别，显式传 `--execute`
  才能操作及保存参考帧。连续三次未知界面会保存诊断图并停止，不再默认按确认。
- 实机判定依赖同机 Bridge 的 CLOCK_MONOTONIC 微秒时间戳。帧超过 500 ms、
  串流未连接、标记暂停、序号未推进时不接受。输入前再检查；保护触发时
  可能中止运行，应先排查画面、模板、OCR 耗时和串流状态，不要自动重试确认。
