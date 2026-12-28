# 运行与标定

## 离线和联机入口

在已安装项目依赖的虚拟环境里运行。无需安装即可用 `PYTHONPATH=src python3 -m pvz_agent.cli` 和 `PYTHONPATH=src python3 -m pvz_agent.mcp_server`。也可安装两个入口：

```sh
python3 -m pip install -e . --no-build-isolation --no-deps
pvz-ctl status
pvz-ctl trophies --tier T5
pvz-ctl next --limit 3
pvz-ctl recommend "Don't Pea In The Pool"
pvz-ctl cards --preset grounded --ban starfruit --max-slots 8
pvz-ctl profiles
pvz-mcp
```

MCP 使用 stdio，工具包括 `run`、`list_profiles`、`next_trophies`、`recommend_trophy`、`card_strategy`、进度查询和显式修改。进度默认写入 `~/.pvz_agent/progress.json`，可用 `PVZ_PROGRESS_PATH` 或 CLI 全局选项 `--progress` 指定。DAG 表达推荐解锁顺序，不是游戏内的全部硬性限制。单局返回完成不等于获得奖杯；手动登记用 `pvz-ctl complete spudow`，撤销用 `pvz-ctl uncomplete spudow`。同一时间只运行一个控制进程和一个进度写入者。

联机运行单局（包括 `run` 的只读模式）前，按 [桥接说明](../bridge/README.md) 启动补丁版 chiaki 并连接 PS5。IPC 默认读 `/tmp/pvz_ps5_frame.shm`、连接 `127.0.0.1:1718`。两端的 `PVZ_BRIDGE_SHM_PATH`、`PVZ_BRIDGE_HOST`、`PVZ_BRIDGE_PORT` 需相同。单局运行时只读取一致的已连接帧，拒绝暂停或超过 250 ms 的帧；执行前核对 ping 的版本和共享内存路径。只在确定活动画面时执行，菜单遮挡时也必须让锚点失配。主循环目标为 25 Hz；OCR、求解和阻塞式按键会降低决策频率，看门狗独立运行。不要用 `read(copy=False)` 做控制判断，它是随写入变化的实时视图。

## 离线标定

以下命令只读本地配置和图片，不连接 PS5 或桥接。用原始 1280×720 SDR 彩色 PNG（解码为 8 位三通道 BGR），不要从预览图裁模板。示例在配置目录中运行，坐标仅作示范；输出 PNG 不覆盖已有文件。

```sh
pvz-ctl overlay frame.png grid.png --terrain day
pvz-ctl crop frame.png active-hud.png --rect 20 62 16 12
pvz-ctl crop pause-frame.png pause.png --rect 10 30 18 12
# 先准备 day.json 草稿，例如 {"terrain":"day"}：
pvz-ctl crop frame.png empty.png --cell 3 4 24 24 --offset 0 0 --profile day.json
pvz-ctl overlay frame.png tuned.png --profile day.json
# 按下节补齐单局配置和所有模板后：
pvz-ctl validate day.json
pvz-ctl validate day.json --frame frame.png
pvz-ctl validate day.json --frame pause-frame.png
```

- `overlay` 标出 HUD、卡槽 S、小车搜索区 M、格心和行列号。它和格子裁图可选 `--terrain day|night|pool|fog|roof`（默认 day），或用 `--profile` 读取单局几何参数。可先调整 `hud`、`lawn`、`slots` 或 `deck`，无需锚点和模板。
- `crop` 的 `--rect X Y W H` 从左上角零基像素裁取，返回的 JSON `spec` 用作 `anchor` 或 `ui` 的值；`--cell 行 列 宽 高` 从 1 开始计格，`--offset DX DY` 向右、向下为正，`spec` 用作格子标签的值。模板最小 3×3，格子模板须在全盘各格都不越界。指定 `--profile` 时路径相对配置目录，否则只给文件名。
- `validate`（别名 `check-profile`）检查单局 JSON、几何、模板和看门狗配置，不接受 campaign。加 `--frame` 查看 `frame_check` 的 `anchor_active`、`matched_ui`、`layer_hits` 和唯一准星 `reticle`。**`valid: true` 不表示锚点命中**；应对比活动帧和暂停帧，确认前者命中、后者失配。

## 单局配置

以下为配置格式示例，不是已标定参数。用自己采集的 1280×720 SDR BGR 帧，在本地裁取对应 PNG，模板路径相对于配置文件。示例坐标需按实机改；仓库不包含游戏图像。所有格子和卡位从 1 开始。配置、抓帧和进度建议放在项目外。

```json
{
  "terrain": "day",
  "lang": "zh_CN",
  "anchor": [20, 62, "active-hud.png"],
  "tolerance": 12,
  "deck": ["sunflower", "peashooter", "potato_mine", "wall_nut"],
  "patches": {
    "plant": {
      "empty": ["empty.png", 0, 0],
      "sunflower": ["sunflower.png", 0, 0],
      "peashooter": ["peashooter.png", 0, 0]
    }
  },
  "policy": {
    "formation": [["sunflower", 3, 1], ["peashooter", 3, 3]],
    "reserve": 0
  },
  "collect": true,
  "watchdog": "off"
}
```

```sh
pvz-ctl run "$HOME/.pvz_agent/day.json" --seconds 10
# 核对 last、stop、frames 后，才选择实际控制：
pvz-ctl run "$HOME/.pvz_agent/day.json" --seconds 90 --execute
```

- `anchor` 为左上角 x、y 与模板文件，要求能区别菜单和关卡。按每通道均方根误差比较，`tolerance` 取 0–40。格子模板格式是文件、相对格心的 dx、dy。未匹配或多重匹配不会当成空地；不同底色可按地形分别建配置。通过 `lawn`、`hud` 覆盖 `LawnCalibration`、`HudCalibration` 的字段，ROI 用 [x,y,w,h]。例：`"hud":{"sun_roi":[20,12,150,48]}`。中文默认，英文回退可用 `"lang":"en_US"`。
- `terrain` 支持 day/night/roof（5 行）、pool/fog（6 行）。`deck` 为实际槽序，包含锁卡；入场时先采集可用卡亮度。传送带用 `"conveyor":{"wall_nut":"belt-nut.png"}` 及 `slots`，按从左到右的图标顺序匹配。卡槽选框仍需标定到实际托盘。指定 `trophy` 可叠加该杯禁卡。没有识别的格子不建阵。
- `cloudy_day:true` 启用天气窗口，天气未知时不下牌。阴雨时使用半价按 5 向上取整的估算，不假定蘑菇自动苏醒；参考 [Cloudy Day 机制](https://plantsvszombies.wiki.gg/wiki/Cloudy_Day) 与 [Replanted 价格说明](https://plantsvszombies.wiki.gg/wiki/Plants_vs._Zombies%3A_Replanted)。日照、冷却、伤害、弹道以及战斗时间均需用实际版本校正。
- 泳池无尽用 `"policy":{"endless":true,"cobs":4,"repair_at":0.35}`，无炮改 0。用 `flags_roi` 识别累计旗数，或每段固定 `flags`；不要把单波进度当累计旗数。提供 `base`（lily_pad/flower_pot）、`asleep`、`cob_ready`、`reticle` 格子模板层；后三者只看是否命中。需按换卡阶段编排不同 deck。选炮、移动和开火分步读取准星，定位失败即停止。
- `watchdog` 可为 off、breach（入侵）或 mowers（同时保护 5/6 台小车）。初始必须看清小车；50 ms 检查是调度目标，非硬实时保证。误检可能导致真实强退。I, Zombie 禁用本方入侵熔断；故意丢车的关卡也应关闭保护。手动接管请设置桥接端 `PVZ_BRIDGE_MANUAL_OVERRIDE_MS` 并停止运行器。

## 小游戏与宏

`mode` 默认 lawn。bowling 用 `min_hits` 与 `launch_col`；whack 指定墓碑区 `roi`。其余模式用 `patches.puzzle` 标记格子：stars 的 `required` 是所有目标格坐标，标签 empty/starfruit；match3 和 twist 需 5×8 完整符号；vasebreaker 用 empty/unknown/plant/sun/zombie/gargantuar；i_zombie 需左侧 5×5 植物名、empty 及 `cleared` 层标记已吃脑的行。求解器支持双人波次，实时适配器保守地每次只部署一只并重读。特殊小游戏的光标、托盘、锤击和交换操作需在对应模式核验，未覆盖所有迷你游戏的专用控制。

在单局 JSON 增加 `"macro":"t1_spudow"` 可调用 `profiles` 列出的状态机；也可以将其保存为 `$PVZ_PROFILE_DIR/t1_spudow.json`，直接运行 `pvz-ctl run t1_spudow`（默认目录 `~/.pvz_agent`）。`params` 传入宏参数。宏仍需视觉标定：

- `ui` 是具名固定模板字典，值与 anchor 同格式。例如 `"ui":{"screen:pause":[10,30,"pause.png"],"selected:mustache":[100,90,"focus.png"],"enabled:mustache":[300,90,"on.png"]}`。定义 screen 标记后仅在唯一匹配时行动；没有定义才用 OCR 分类。支持 level、victory、pause、tree、shop、zen 等状态，以及 `trophy:<id>`。
- `counters` 按名字指定 OCR ROI：tree_height、tree_food、coins_collected、mowers_used。商店另需金币 ROI。花园用 `garden` 列出植物名，`selected:1` 等标记选中序号，`need:1:water` 等指示需求；只有显式 `sell_duplicates:true` 且检测到 `duplicate:1` 才计划出售。菜单路径和购买操作必须先用只读模式核准。

## 跨关调度

用同一个 run 入口读取路线清单。例如：

```json
{
  "campaign": {
    "spudow": {
      "steps": [
        {"before":[40,40,"level-focus.png"],"button":"cross"},
        {"before":[20,62,"active-hud.png"],"profile":"mine.json","seconds":90}
      ],
      "unlocked":[880,20,"spudow-unlocked.png"]
    }
  }
}
```

只执行 DAG 已就绪且清单中存在的路线，依次验证步骤，`before` 和 `unlocked` 都需要两个不同序号的匹配帧。默认等待 5 秒，可用 `wait` 修改。菜单步骤限非铲除按键；profile 不可再嵌套清单。仅在识别到专属解锁标记后写进度；未看到通知（含通知不出现在串流里的情况）需人工核实。清单的 dry-run 只返回接下来可执行的目标。尚无实机逐关模板包，不能据此推断 38 杯、40 旗或零推车挑战已跑通。
