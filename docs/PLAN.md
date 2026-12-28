# Mac 远控 PS5《植物大战僵尸：重植版》全自动白金技术规划

本规划针对 **Apple Silicon Mac (`arm64`) 远控 PS5** 游玩 **《Plants vs. Zombies: Replanted》（植物大战僵尸：重植版，PS5 共 38 个奖杯，默认简体中文 UI，支持英文回退）** 直至达成白金（`The Complete Zombie`），采用 **「`chiaki-ng` IPC Hook 桥接 + `Python + OpenCV` 确定性实时闭环控制 + Agent 结构化策略编排」** 方案，**严禁依赖 `computer-use` 等纯视觉大模型逐帧看图点鼠标方案**。

## 1. 选定技术路线与核心事实

- **远控层（已拍板）**：基于上游 [`chiaki-ng/chiaki-ng`](https://github.com/chiaki-ng/chiaki-ng) 实现轻量级 IPC Hook（`pvz-bridge`）：
  - 视频输出锁定 `1280×720` SDR (Rec.709, 关闭 HDR 与 MetalFX 插帧)，解码回调通过 `mmap` 共享内存直出原始 BGR 帧（延迟 `< 10ms`，不依赖 ScreenCaptureKit/辅助功能权限，可后台遮挡运行）。
  - 手柄控制通过本地 TCP `127.0.0.1:1718` JSON-Lines 协议注入 `ChiakiControllerState`（与物理手柄按位合并，支持人工随时接管）。
- **PS5 手柄原生优势**：
  - 全 38 奖杯均为单人可解锁（0 强制双人/对战奖杯）。
  - 十字键（D-Pad）按草坪格离散移动（需 `35ms` 短脉冲防长按连发 + `OpenCV` 选格高亮框闭环校验）、`L1`/`R1` 切换卡槽、`✕` 种植、`○` 原地一键铲除、`□` 特殊工具（锤子等）、`L3` 切换 `2.5x` 加速、左摇杆游标靠近自动吸附阳光/硬币。
- **游戏 UI 语言**：默认面向**简体中文**（`lang="zh_CN"`），OCR 规则与关键字配置同时预留英文（`en_US`）映射表以便切换。

## 2. 全部 38 个 PS5 奖杯按 `Py + OpenCV` 实现难易度排序（T0 → T5）

### Tier 0：纯 UI 静态状态机与彩蛋开关（3 杯 · ★☆☆☆☆）
1. `Ask Me About Mustache Mode` (铜)：暂停菜单复古眼镜开启胡子模式
2. `Life Half Empty` (铜)：暂停菜单复古眼镜开启 Retro 僵尸皮肤
3. `Life Half Full` (铜)：暂停菜单复古眼镜开启 Crab Head 僵尸皮肤

### Tier 1：低压单局脚本、自动吸阳光/硬币与商店/养成宏（8 杯 · ★★☆☆☆）
4. `SPUDOW!` (铜)：`1-1` 种土豆雷炸死首只僵尸（首个端到端闭环验收基准）
5. `Last Mown Standing` (铜)：`1-1` 刻意留最后一只僵尸让小推车压死
6. `Pyromaniac` (铜)：`1-1` 仅使用爆炸类植物击杀过关
7. `Good Morning` (铜)：`1-1` 白天关仅种植蘑菇与咖啡豆过关
8. `Penny Pincher` (铜)：单局连续拾取 30 枚硬币不消失（金盏花+金磁铁+左摇杆高频扫掠）
9. `Sunny Days` (铜)：单局囤积 `8,000` 阳光（双子向日葵满列+控怪待 OCR `>= 8000` 后收尾）
10. `Morticulturalist` (银)：集齐全部 49 种植物（冒险 40 + 商店 `$98,000` 购齐 9 种）
11. `Towering Wisdom` (铜)：智慧树养至 100 英尺（商店购树肥 + 喂养宏）

### Tier 2：五地形标准网格塔防与静态规则约束（10 杯 · ★★★☆☆）
12. `Home Lawn Security` (银)：通关一周目冒险模式 50 关（含 5-10 僵王博士）
13. `Second Life` (金)：通关二周目冒险模式（Adventure+，自动适配戴夫锁 3 卡）
14. `Cryptozombologist` (银)：发现雪人僵尸（二周目 4-10）
15. `Don't Pea In The Pool` (铜)：泳池白天禁豌豆通关
16. `No Fungus Among Us` (银)：黑夜关禁蘑菇通关
17. `Grounded` (银)：屋顶关禁投掷类植物通关
18. `Explodonator` (铜)：单颗樱桃炸弹炸死 10 只僵尸
19. `Disco is Undead` (铜)：魅惑舞王僵尸
20. `Sol Invictus` (铜)：剩余 `>= 2000` 阳光通关 `Last Stand`（兼作全自动刷金币印钞机）
21. `Cloud Cover` (铜)：通关全部 12 关阴天模式（`Cloudy Day`，含阴晴天气 ROI 检测与半价窗口策略）

### Tier 3：异构小游戏高频反射控制器与限时挑战（9 杯 · ★★★★☆）
22. `Roll Some Heads` (银)：坚果保龄球单坚果撞击 `>= 5` 僵尸（45° 反弹折线几何预测）
23. `Wall-Not Attack` (铜)：禁坚果/高坚果/南瓜头通关 `ZomBotany`
24. `Sproing! Sproing!` (铜)：禁高坚果与磁力菇通关 `Pogo Party`
25. `Shooting Star` (银)：首只旗帜僵尸到来前通关 `Seeing Stars`
26. `Beyond The Grave` (金)：通关全部 20 个迷你游戏（含打地鼠、宝石迷阵/旋转、老虎机、水族馆等专项控制器）
27. `I, Win` (铜)：通关全部 9 关 `I, Zombie`
28. `Smashing!` (铜)：通关全部 9 关 `Vasebreaker`
29. `Popcorn Party` (铜)：单局用玉米加农炮击杀 2 只巨人僵尸（二段式准星闭环发射验证）
30. `Nobel Peas Prize` (金)：获得金向日葵奖杯（冒险 + 20 迷你游戏 + 18 解谜 + 10 常规生存）

### Tier 4：三大无尽博弈求解器与禅境花园全自动挂机（5 杯 · ★★★★☆+）
31. `Immortal` (银)：生存无尽存活 20 波
32. `Alive and Planting` (银)：生存无尽达成 40 旗（采用抗网络抖动的无炮/四炮冰瓜忧郁南瓜阵 + 破损度自动补套）
33. `Better Off Dead` (铜)：`I, Zombie Endless` 10 连胜（逐行确定性模拟器算净阳光收益 + 主菜单存档保护）
34. `China Shop` (铜)：`Vasebreaker Endless` 15 连胜（右向左逐列开罐 + 路灯透视 + 死局强退保连胜）
35. `Enlightened` (铜)：集齐禅境/蘑菇/水族馆全部 39 种植物（高波无尽刷礼盒 + 无人值守照料与重复自动变卖）

### Tier 5：一命零推车终极挑战与白金收官（2 杯 + 1 白金 · ★★★★★）
36. `Final Rest` (银)：完成 `R.I.P.` 一命模式 50 关
37. `Life Well Lived` (金)：不丢任何一台小推车完成 `R.I.P.` 50 关（开局 1-1/1-2 洗档清脏标记 + 50ms 小推车看门狗线程熔断强退）
38. `The Complete Zombie` (白金)：解锁全部 37 奖杯达成白金

## 3. 代码模块划分与多 Agent 协作边界

- `bridge/`：Layer 0 `chiaki-ng` C/C++ IPC Hook 源码、补丁文件、macOS arm64 编译脚本。
- `src/pvz_agent/transport/`：共享内存帧读取器（seqlock 零拷贝 `numpy` BGR）、TCP 控制客户端、本地 Mock Bridge（用于离线单测）。
- `src/pvz_agent/vision/`：界面状态机、阳光/金币/天气 OCR 与颜色检测、5 地形网格映射与选格高亮框检测、卡槽冷却与传送带图标识别、行级僵尸检测器、小推车模板监测。
- `src/pvz_agent/control/`：短脉冲按键封装、`L1/R1` 闭环切卡、D-Pad 闭环寻址、左摇杆扫屏拾取器、玉米加农炮二段瞄准器、50ms 小推车熔断看门狗。
- `src/pvz_agent/engine/`：声明式阵型策略执行器、T0/T1/T2 关卡与刷钱/花园/智慧树状态机。
- `src/pvz_agent/solvers/`：T3/T4 异构小游戏与解谜求解器（保龄球几何链、三消搜索、`I, Zombie` 模拟器、`Vasebreaker` 策略、40 旗生存无尽管理器）。
- `src/pvz_agent/planner/`：38 奖杯依赖有向图（DAG）调度器、选卡策略生成器与进度持久化。
- `src/pvz_agent/cli.py` & `mcp_server.py`：`pvz-ctl` CLI 与 `pvz-mcp` MCP Server。
- `tests/`：全链路合成图像与 Mock Bridge 单元测试套件。
