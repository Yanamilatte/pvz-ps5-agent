# PvZ: Replanted Live PS5 Calibration Checklist (`~/.pvz_agent/`)

External calibration workspace (kept strictly outside the git repository).

## Directory Layout

- `~/.pvz_agent/frames/` — Raw `1280×720` SDR 8-bit 3-channel BGR PNG captures from PS5 Remote Play (`chiaki-ng` + `pvz-bridge`). Never crop templates from `overlay` preview images.
- `~/.pvz_agent/templates/` — Cropped native-scale PNG patches (`>= 3×3` px) produced via `pvz-ctl crop`.
- `~/.pvz_agent/profiles/` — Level/macro calibration JSON profiles. Relative paths inside a profile JSON (`anchor`, `ui`, `patches`) are resolved against **that JSON file's parent directory** (`../templates/<file>.png`).

> **Running profiles**:
> - By explicit path: `pvz-ctl run ~/.pvz_agent/profiles/t1_spudow.json --seconds 15` (dry-run; add `--execute` only after verifying dry-run).
> - By macro name: `PVZ_PROFILE_DIR=~/.pvz_agent/profiles pvz-ctl run t1_spudow --seconds 15` (default `PVZ_PROFILE_DIR` is `~/.pvz_agent`).

---

## Exact Registered Macro Names (`pvz-ctl profiles`)

| Tier | Registered Macro Name | Trophies | Default `params` |
|---|---|---|---|
| **T0** | `t0_mustache_mode` | `ask_me_about_mustache_mode` | `{"targets": ["mustache"]}` |
| **T0** | `t0_retro_zombies` | `life_half_empty` | `{"targets": ["retro_zombies"]}` |
| **T0** | `t0_crab_head` | `life_half_full` | `{"targets": ["crab_head"]}` |
| **T0** | `t0_easter_eggs` | all 3 T0 trophies | `{"targets": ["mustache", "retro_zombies", "crab_head"]}` |
| **T1** | `t1_spudow` | `spudow` | `{}` (`row` defaults to `3`) |

*(Note: use exact names `t0_mustache_mode`, `t0_retro_zombies`, `t0_crab_head` — not shorthand `t0_mustache`/`t0_retro`/`t0_crab`.)*

---

## Profile JSON Schema Reference

### Core Top-Level Keys

- `macro` *(string)*: Registered profile name (e.g. `"t0_mustache_mode"`, `"t1_spudow"`).
- `terrain` *(string, default `"day"`)*: `"day" | "night" | "pool" | "fog" | "roof"`. (`day`/`night`/`roof` = 5×9; `pool`/`fog` = 6×9).
- `lang` *(string, default `"zh_CN"`)*: `"zh_CN"` (falls back to `"en_US"`) or `"en_US"`.
- `slots` *(int `1..10`, default `len(deck) or 10`)*: Seed tray slot count (`len(deck) <= slots`).
- `deck` *(list of snake_case plant names)*: Card names in exact 1-based slot order (e.g. `["peashooter", "sunflower", "potato_mine"]`).
- `tolerance` *(float `0..40`, default `12`)*: Per-channel RMSE threshold for BGR patch matching (`cv2.NORM_L2SQR <= tolerance^2 * patch.size`).
- `settle_ms` *(float `50..10000`, default `350`)*: Action settle delay.
- `watchdog` *(string, default `"off"`)*: `"off" | "breach" | "mowers"`. Keep `"off"` during initial calibration.
- `anchor` *(required `[x, y, "rel/path.png"]`)*: Fixed top-left `(x, y)` + BGR PNG template (`>= 3×3`). Must match when active and **mismatch** on unintended screens.
- `ui` *(dict of `name -> [x, y, "rel/path.png"]`)*: Fixed-position UI markers consumed by `Observer.world()`:
  - `screen:<name>`: e.g. `screen:level`, `screen:pause`, `screen:retro_glasses`, `screen:victory`.
    - **Rule**: If **any** `screen:*` key is present in `ui`, OCR screen classification is disabled and **exactly 1** `screen:*` marker must match per frame. If **no** `screen:*` keys are defined, `Observer.world()` falls back to `ScreenClassifier` OCR (`Screen.LAWN -> "level"`, `Screen.PAUSE -> "pause"`, etc.).
  - `selected:<option>`: Focus indicator for menu items (`selected:mustache`, `selected:retro_zombies`, `selected:crab_head`).
  - `enabled:<option>`: Active/checked state for retro flags (`enabled:mustache`, `enabled:retro_zombies`, `enabled:crab_head`).
  - `trophy:<trophy_id>`: Optional PS5 trophy toast marker (`trophy:spudow`, `trophy:ask_me_about_mustache_mode`, etc.).
- `patches` *(dict of `layer -> { label: ["rel/path.png", dx, dy] }`)*: Cell-relative templates scanned at **every** grid cell `(cx + dx - w//2, cy + dy - h//2, w, h)` (must stay within `1280×720` for all 45/54 cells).
  - Layers scanned by `Observer._tiles()`: `plant` (`"empty"`, `"potato_mine"`, ...), `base`, `asleep`, `cob_ready`, `reticle`.
- `params` *(dict)*: Macro-specific parameters.

### `hud` Defaults (`HudCalibration`)

Keys ending in `_roi` take `[x, y, w, h]`:

```json
{
  "sun_roi": [20, 12, 150, 48],
  "coin_roi": [1090, 12, 170, 46],
  "slot_origin": [270, 14],
  "slot_size": [66, 86],
  "slot_gap": 6,
  "slot_inner_margin": 6,
  "slot_min_brightness": 18.0,
  "slot_ready_ratio": 0.92,
  "slot_identity_threshold": 0.90,
  "selected_border": 4,
  "selected_v_min": 185,
  "selected_white_s_max": 85,
  "selected_yellow_h_low": 16,
  "selected_yellow_h_high": 40,
  "selected_yellow_s_min": 105,
  "selected_min_score": 0.45,
  "conveyor_roi": [270, 112, 700, 70],
  "wave_roi": [920, 676, 300, 18],
  "weather_roi": [1030, 90, 210, 120]
}
```

### `lawn` Defaults (`terrain: "day"`, `LawnCalibration`)

```json
{
  "col_centers": [180.0, 292.0, 404.0, 516.0, 628.0, 740.0, 852.0, 964.0, 1076.0],
  "row_centers": [175.0, 275.0, 375.0, 475.0, 575.0],
  "cell_width": 104.0,
  "cell_height": 86.0
}
```

---

## Live Calibration Workflow

### Milestone 0: T0 Easter Eggs (`t0_mustache_mode` / `t0_retro_zombies` / `t0_crab_head` / `t0_easter_eggs`)

**Important `anchor` rule for T0**: Both `Observer.world()` and `GridServo.fresh()` require `anchor` to match on every frame while the macro sends buttons.
- **Recommended**: Open the Pause / Retro Glasses menu manually before running the T0 macro, crop a static ornament on that menu as `anchor`, and set `ui["screen:retro_glasses"]` (or `ui["screen:pause"]`).
- If you instead start on the active lawn and let the macro press `options`, your `anchor` must remain visible on **both** the lawn and the pause menu (otherwise `GridServo` raises `left active board` once the menu opens).
- Always define `selected:<option>` and `enabled:<option>` for each target so the macro navigates deterministically (instead of blind `fallback_buttons`) and confirms toggle completion within `confirm_polls` (default `2`).
- Sun OCR is automatically skipped by `Observer.world()` when `macro` starts with `t0_`.

Steps:
1. Capture frames into `~/.pvz_agent/frames/`:
   - `t0_menu_mustache_focus.png` (cursor on Mustache Mode, OFF)
   - `t0_menu_mustache_on.png` (Mustache Mode toggled ON)
   - Same pairs for `retro_zombies` and `crab_head` if running all three.
2. Crop fixed UI patches into `~/.pvz_agent/templates/`:
   ```sh
   pvz-ctl crop ~/.pvz_agent/frames/t0_menu_mustache_focus.png ~/.pvz_agent/templates/t0_anchor.png --rect X Y W H --profile ~/.pvz_agent/profiles/t0_mustache_mode.json
   pvz-ctl crop ~/.pvz_agent/frames/t0_menu_mustache_focus.png ~/.pvz_agent/templates/t0_screen_retro.png --rect X Y W H --profile ~/.pvz_agent/profiles/t0_mustache_mode.json
   pvz-ctl crop ~/.pvz_agent/frames/t0_menu_mustache_focus.png ~/.pvz_agent/templates/t0_sel_mustache.png --rect X Y W H --profile ~/.pvz_agent/profiles/t0_mustache_mode.json
   pvz-ctl crop ~/.pvz_agent/frames/t0_menu_mustache_on.png ~/.pvz_agent/templates/t0_on_mustache.png --rect X Y W H --profile ~/.pvz_agent/profiles/t0_mustache_mode.json
   ```
3. Paste the returned `spec` values into `t0_mustache_mode.json` (and `t0_easter_eggs.json`).
4. Validate offline against both focus-OFF and ON frames (plus a non-menu frame to confirm `anchor_active: false`):
   ```sh
   pvz-ctl validate ~/.pvz_agent/profiles/t0_mustache_mode.json --frame ~/.pvz_agent/frames/t0_menu_mustache_focus.png
   pvz-ctl validate ~/.pvz_agent/profiles/t0_mustache_mode.json --frame ~/.pvz_agent/frames/t0_menu_mustache_on.png
   ```
5. Dry-run live before `--execute`:
   ```sh
   pvz-ctl run ~/.pvz_agent/profiles/t0_mustache_mode.json --seconds 10
   pvz-ctl run ~/.pvz_agent/profiles/t0_mustache_mode.json --seconds 20 --execute
   ```

### Milestone 1: T1 SPUDOW! (`t1_spudow`, Level 1-1 Day)

Requirements from `macro_spudow` + `Observer.world()`:
- `deck` must list `"potato_mine"` at its exact 1-based slot index; `slots` must match tray size (`<= 10`).
- `anchor` must match during active 1-1 gameplay and **fail** on the pause menu / victory overlay.
- `hud.sun_roi`, `hud.slot_origin`, `hud.slot_size`, `hud.slot_gap` and `lawn.col_centers`, `lawn.row_centers`, `lawn.cell_width`, `lawn.cell_height` must align with the real PS5 1280×720 capture (verify with `pvz-ctl overlay`).
- `patches.plant.potato_mine` is **required** so `macro_spudow` detects when the mine is planted and when it detonates to clear the first zombie.
- `patches.plant.empty` is **recommended** so unoccupied tiles decode as empty instead of `"unknown"`.
- `params.row` defaults to `3` (middle lane on 1-1). `macro_spudow` plants at `(row, max(1, min(8, floor(zombie.col) - 2)))`.

Steps:
1. Capture 1-1 active gameplay frames into `~/.pvz_agent/frames/`:
   - `t1_1_1_lawn.png` (active 1-1 lawn, empty cells visible)
   - `t1_1_1_pause.png` (pause overlay open — negative check for `anchor`)
   - `t1_1_1_potato_mine.png` (a planted Potato Mine on the lawn)
2. Generate grid/HUD overlay and tune `hud`/`lawn` in `t1_spudow.json` until boxes and grid centers align:
   ```sh
   pvz-ctl overlay ~/.pvz_agent/frames/t1_1_1_lawn.png ~/.pvz_agent/frames/t1_1_1_overlay.png --profile ~/.pvz_agent/profiles/t1_spudow.json
   ```
3. Crop templates into `~/.pvz_agent/templates/`:
   ```sh
   pvz-ctl crop ~/.pvz_agent/frames/t1_1_1_lawn.png ~/.pvz_agent/templates/t1_spudow_anchor.png --rect X Y W H --profile ~/.pvz_agent/profiles/t1_spudow.json
   pvz-ctl crop ~/.pvz_agent/frames/t1_1_1_lawn.png ~/.pvz_agent/templates/t1_screen_level.png --rect X Y W H --profile ~/.pvz_agent/profiles/t1_spudow.json
   pvz-ctl crop ~/.pvz_agent/frames/t1_1_1_lawn.png ~/.pvz_agent/templates/t1_empty.png --cell 3 4 24 24 --offset 0 0 --profile ~/.pvz_agent/profiles/t1_spudow.json
   pvz-ctl crop ~/.pvz_agent/frames/t1_1_1_potato_mine.png ~/.pvz_agent/templates/t1_potato_mine.png --cell ROW COL 24 24 --offset 0 0 --profile ~/.pvz_agent/profiles/t1_spudow.json
   ```
4. Update `t1_spudow.json` with the returned `spec` values, then validate offline against both active and paused frames:
   ```sh
   pvz-ctl validate ~/.pvz_agent/profiles/t1_spudow.json --frame ~/.pvz_agent/frames/t1_1_1_lawn.png
   pvz-ctl validate ~/.pvz_agent/profiles/t1_spudow.json --frame ~/.pvz_agent/frames/t1_1_1_pause.png
   pvz-ctl validate ~/.pvz_agent/profiles/t1_spudow.json --frame ~/.pvz_agent/frames/t1_1_1_potato_mine.png
   ```
   Confirm `anchor_active: true` on lawn/mine frames, `anchor_active: false` on pause frame, `matched_ui: ["screen:level"]`, and `layer_hits.plant` matches the planted Potato Mine cell.
5. Dry-run live, inspect planned actions, then run with `--execute`:
   ```sh
   pvz-ctl run ~/.pvz_agent/profiles/t1_spudow.json --seconds 10
   pvz-ctl run ~/.pvz_agent/profiles/t1_spudow.json --seconds 90 --execute
   ```
