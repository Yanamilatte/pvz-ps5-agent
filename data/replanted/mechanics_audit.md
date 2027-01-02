# Plants vs. Zombies: Replanted (v1.4.1461.0) — IL2CPP Mechanics & Rules Audit

Binary-verified technical reference extracted from `global-metadata.dat` (IL2CPP v31, 114 images, 18,192 types; `Assembly-CSharp.dll` = 1,020 types / 132 enums), `GameAssembly.dll` (x86-64 PE, `Assembly-CSharp` `Il2CppCodeGenModule` at VA `0x183DA9690`, 8,506 method slots), and Addressables bundles under `Replanted_Data/StreamingAssets/aa/StandaloneWindows64/`.

Exact C# enum maps are exported to [`data/replanted/il2cpp_enums.json`](il2cpp_enums.json) via [`scripts/probe_il2cpp_metadata.py`](../../scripts/probe_il2cpp_metadata.py).

---

## 1. Trophy / Achievement Architecture & Trigger Audit

### 1.1 Pipeline & Anti-Cheat / Speed Gating
* **All 37 non-platinum achievements** are enumerated in `Reloaded.Data.AchievementType` (`0..36`, `MaxAchievements = 37`). On PS5, trophy #38 (`The Complete Zombie`, `$NEW_ACHIEVEMENTS_TITLE_THE_COMPLETE_ZOMBIE`) is the platform platinum unlocked by PSN when `psn=1..37` are earned.
* **Grant call chain**: `Board.GrantAchievement(AchievementType, bool)` → tail-calls `GameplayActivity.SetAchievement` → `IAchievementService.SetAchievement` (`AchievementService.SetAchievement` → `AchievementServicePlatforms.OnSetAchievement` + `SaveUserProfile`).
* **ZERO gating on Turbo / Half Speed / Cosmetic Toggles / Cheats**: Disassembly of `Board.GrantAchievement`, `GameplayActivity.SetAchievement`, `AchievementService.SetAchievement`, and `Board.CheckForPostGameAchievements` confirms **no checks** on `TimeUtil` / `TimeCycler` speed scale, `HalfSpeed`, `mHarderEnabled`, `mHasUsedCheatKeys`, or visual toggles (`mMustacheMode`, `mFutureMode`, `mRetroContentMode`, etc.). Using Turbo (`1.5x`/`2.0x`/`2.5x`) or Half Speed (`0.5x`) **never blocks any trophy**.
* **Retroactive grant on main menu**: `FrontendActivity.CheckPassingAchievements()` runs on frontend entry, calls `SendPendingAchievements()`, and retroactively checks `HomeSecurity`, `SecondLife`, `GoldSunflower`, `Zombologist`, `ToweringWisdom`, `Morticulturalist`, `CloudCover`, `IWin`, `Smashing`, and `Enlightened`.

### 1.2 Exact Trigger Logic & Edge Cases (All 37 Non-Platinum Trophies)

| `AchievementType` | PSN ID | Official PS5 Name | Code Trigger Site & Exact Condition |
|---|---:|---|---|
| `HomeSecurity = 0` | 1 | Home Lawn Security | `Board.CheckForPostGameAchievements`: `IsAdventureMode() && mLevel == 50` (also `AwardScreenActivity` / `FrontendActivity`). |
| `GoldSunflower = 1` | 2 | Nobel Peas Prize | `AwardScreenActivity.CheckAchievements` / `FrontendActivity.CheckPassingAchievements` via `GameplayService.EarnedGoldTrophy()` & `TrophiesNeedForGoldSunflower()`: `HasFinishedAdventure()` + all **48** classic trophies (`20` MiniGame + `18` Puzzle + `10` Survival). **Does NOT require Survival Endless, Limbo, Cloudy Day, R.I.P., Co-op, or Versus.** |
| `BetterOffDead = 2` | 3 | Better Off Dead | `Challenge.IZombieInitLevel`: `GameMode == PuzzleIZombieEndless (70) && mSurvivalStage == 10` (exact `==`, fires when loading board #11 after 10 wins). |
| `ChinaShop = 3` | 4 | China Shop | `Challenge.ScaryPotterPopulate`: `mSurvivalStage == 15` (exact `==`, fires when loading board #16 after 15 wins). |
| `Spudow = 4` | 5 | SPUDOW! | `Plant.DoSpecial`: Potato Mine `Board.KillAllZombiesInRadius(radius=60, rowRange=0, burn=false) >= 1`. |
| `Explodonator = 5` | 6 | Explodonator | `Plant.DoSpecial`: Cherry Bomb `Board.KillAllZombiesInRadius(radius=115, rowRange=1, burn=true) >= 10`. |
| `Morticulturalist = 6` | 7 | Morticulturalist | `StoreModel` / `FrontendActivity.CheckPassingAchievements`: loops `SeedType` `40..48` (`Gatlingpea..Imitater`, all 9 shop plants) and checks `HasSeedType(i)` for all 9 (40 Adventure + 9 Shop = 49). |
| `DontPeaInPool = 7` | 8 | Don't Pea in the Pool | `Board.CheckForPostGameAchievements` (blocked in Whack/ScaryPotter/Bowling/Challenge): `mBackground == BackgroundType.Pool (2) && !mPeaShooterUsed`. |
| `RollSomeHeads = 8` | 9 | Roll Some Heads | `Plant.UpdateBowling`: single bowling Wall-nut hits `>= 5` zombies (`Board.GrantAchievement(8, true)`). |
| `Grounded = 9` | 10 | Grounded | `Board.CheckForPostGameAchievements` (blocked in Whack/ScaryPotter/Bowling/Challenge): `(mBackground == Roof (4) || mBackground == Boss (5)) && !HasConveyorBeltSeedBank() && !mCatapultUsed`. Excludes 5-10 conveyor belt. |
| `Zombologist = 10` | 11 | Cryptozombologist | `Board.AddZombieInRow`: `zombieType == ZombieType.Yeti (19) && IsAdventureMode() && mLevel == 40 (4-10) && wave >= 0`. Grants **immediately upon spawn** — killing the Yeti is not required. |
| `PennyPincher = 11` | 12 | Penny Pincher | `Coin.ScoreCoin`: increments `Board.mCoinsCollectedInRow` **only for `CoinType.Silver (1)` and `CoinType.Gold (2)`** (Diamonds do **not** increment it); triggers at `== 30`. |
| `SunnyDays = 12` | 13 | Sunny Days | `Board.AddSunMoney`: caps sun at `9990 (0x2706)`; grants when `sun >= 8000 (0x1F40)`. |
| `PopcornParty = 13` | 14 | Popcorn Party | `Projectile.UpdateLobMotion`: Cob Cannon blast (`radius=115`) diffs `GetLiveGargantuarCount()` before/after, adds to `Board.mGargantuarsKilledByCob`, grants at `>= 2` cumulative in a single level (does not need to be one cob). |
| `GoodMorning = 14` | 15 | Good Morning | `Board.CheckForPostGameAchievements` (blocked in Whack/ScaryPotter/Bowling/Challenge): `mBackground NOT IN {Night(1), Fog(3), Boss(5), MushroomGarden(6), Zombiquarium(8)}` and `mOnlyMushroomsAndCoffeeUsed != 0`. |
| `NoFungusAmongUs = 15` | 16 | No Fungus Among Us | `Board.CheckForPostGameAchievements` (blocked in Whack/ScaryPotter/Bowling/Challenge): `mBackground IN {Night(1), Fog(3), Boss(5), MushroomGarden(6), Zombiquarium(8)} && !IsIZombieLevel() && !mMushroomUsed`. |
| `BeatAllMiniGames = 16` | 17 | Beyond the Grave | `Board.CheckForPostGameAchievements`: `IsChallengeMode()` marks `mChallengeCompleted[idx]`, then verifies all 20 indices `0..19`. **Limbo levels are not required.** |
| `Immortal = 17` | 18 | Immortal | `Board.StartLevel`: `IsSurvivalEndless(GameMode) && Board.GetSurvivalFlagsCompleted() >= 20` (**20 flags** = 10 two-flag rounds, not 20 individual waves). |
| `ToweringWisdom = 18` | 19 | Towering Wisdom | `Challenge.TreeOfWisdomGrow`: `height == 100`; also `FrontendActivity.CheckPassingAchievements`: `mChallengeRecords[49] >= 100`. |
| `MustacheMode = 19` | 20 | Mustache Mode (`Ask Me About Mustache Mode`) | `Board.SetMustacheMode(true)` grants `MustacheMode` when toggled/applied on an active `Board`. **Unlock gate**: `UserService.GetMustacheModeAvailable()` requires `mFinishedAdventure > 0 || mLevel > 41` (reached Adventure **5-2**). |
| `HypnotizeDancer = 20` | 21 | Disco is Undead | `Zombie.StartMindControlled`: triggers on `ZombieType.Dancer (8)` (lead Dancing Zombie, not Backup Dancer). |
| `FinalRest = 21` | 22 | Final Rest | `Board.CheckForPostGameAchievements`: `IsRipAdventureMode() && mLevel == 50`. |
| `LifeWellLived = 22` | 23 | Life Well Lived | `Board.CheckForPostGameAchievements`: `IsRipAdventureMode() && mLevel == 50 && !UserService.GetRipUsedLawnMower()`. |
| `CloudCover = 23` | 24 | Cloud Cover | `Board.CheckForPostGameAchievements` / `FrontendActivity`: all 12 bytes of `UserProfile.mCloudyDayLevelsCompleted[0..11]` nonzero. |
| `Pyromaniac = 24` | 25 | Pyromaniac | `Board.CheckForPostGameAchievements`: `(IsAdventureMode() || IsCloudyDayMode() || IsRipAdventureMode()) && mOnlyExplosivesKilledZombies`. |
| `AliveAndPlanting = 25` | 26 | Alive and Planting | `Board.StartLevel`: `IsSurvivalEndless(GameMode) && Board.GetSurvivalFlagsCompleted() >= 40` (**40 flags**). |
| `WallNotAttack = 26` | 27 | Wall-Not Attack | `Board.CheckForPostGameAchievements`: `GameMode == ChallengeWarAndPeas (16)` (ZomBotany 1 only) and `!mUsedWallnutTallnutPumpkin`. |
| `ShootingStar = 27` | 28 | Shooting Star | `Board.CheckForPostGameAchievements`: `GameMode == ChallengeSeeingStars (22)` and `!mFlagZombieArrived` (flag set in `Board.AddZombieInRow` when `ZombieType.Flag (1)` spawns). |
| `SolInvictus = 28` | 29 | Sol Invictus | `Board.CheckForPostGameAchievements`: `GameMode == ChallengeLastStand (31) && mSunMoney >= 2000`. |
| `SproingSproing = 29` | 30 | Sproing! Sproing! | `Board.CheckForPostGameAchievements`: `GameMode == ChallengePogoParty (34)` and `!mUsedTallnutOrMagnet`. |
| `IWin = 30` | 31 | I, Win | `AwardScreenActivity.CheckAchievements` / `FrontendActivity`: `HasCompletedAllIZombie()` (all 9 non-endless I, Zombie puzzles `61..69`). |
| `Smashing = 31` | 32 | Smashing! | `AwardScreenActivity.CheckAchievements` / `FrontendActivity`: `HasCompletedAllScaryPotter()` (all 9 non-endless Vasebreaker puzzles `51..59`). |
| `LastMownStanding = 32` | 33 | Last Mown Standing | `Board.CheckForPostGameAchievements`: `(IsAdventureMode() || IsCloudyDayMode() || IsRipAdventureMode()) && mLastZombieKilledByMower`. |
| `Enlightened = 33` | 34 | Enlightened | `ZenGarden.AddPottedPlant` / `FrontendActivity`: `GameplayService.HasCollectedAllZenGardenSeedTypes()` loops `SeedType` `0..39` (`MAX_SEEDS_TYPE_FOR_ZEN = 40`), **skipping `Flowerpot (33)` and `Marigold (38)`**, requiring all **38** distinct species to have `UserProfile.mZenGardenSeedTypesCollected[i] == true`. Because it tracks historical collection in `UserProfile`, plants can be sold immediately after being obtained. |
| `SecondLife = 34` | 35 | Second Life | `Board.CheckForPostGameAchievements`: `IsAdventureMode() && mLevel == 50 && HasFinishedAdventure()` (also `AwardScreenActivity` / `FrontendActivity`). |
| `LifeHalfEmpty = 35` | 36 | Life Half Empty | `SettingsDataModel.SetRetroContent(true)` grants `LifeHalfEmpty (35)`. `PlatformService.get_RetroContentAvailable()` unconditionally returns `true` (available from Level 1). |
| `LifeHalfFull = 36` | 37 | Life Half Full | `SettingsDataModel.SetPlatformContent(true)` grants `LifeHalfFull (36)` (UI label `$OPTIONS_HEADCRAB_TITLE = "Head Crab"`). `PlatformService.get_PlatformContentAvailable()` unconditionally returns `true` (available from Level 1). |

### 1.3 Discrepancies Found vs. `src/pvz_agent/planner/trophies.py`
1. **`ask_me_about_mustache_mode` is NOT Tier 0**: `trophies.py` places it in T0 with `depends_on=()`, but `UserService.GetMustacheModeAvailable()` gates the toggle behind `mFinishedAdventure > 0 || mLevel > 41` (reaching Adventure **5-2**), and `Board.SetMustacheMode(true)` must execute on an active board. (`life_half_empty` and `life_half_full` ARE true T0 trophies.)
2. **`enlightened` requires 38 species (not 39)** and does not require holding them concurrently: `HasCollectedAllZenGardenSeedTypes()` checks `SeedType` `0..39` excluding `Flowerpot (33)` and `Marigold (38)` via persistent boolean flags.
3. **`immortal` requires 20 flags (not 20 waves)**: `Board.StartLevel` checks `GetSurvivalFlagsCompleted() >= 20` (10 two-flag rounds).
4. **`nobel_peas_prize` does not depend on `immortal`**: `TrophiesNeedForGoldSunflower()` counts `48 - (MiniGame + Puzzle + Survival)` non-endless trophies plus `HasFinishedAdventure()`.

---

## 2. Replanted-Specific Mechanics & Constants

### 2.1 Simulation Tick Rate, Turbo (Fast-Forward), & Accessibility Speed
* **Base fixed-timestep loop** (`GameplayActivity.UpdateGame`, `Reloaded.Constants+Gameplay`):
  * Classic PvZ1 ran at `100 Hz` (`SECONDS_PER_UPDATE = 0.01`, `TICKS_PER_SECOND = 100.0`).
  * Replanted dynamically sets `Constants.Gameplay.TIME_FOR_UPDATE` via `SetReplantedTimeForUpdate(bool slow)` (called from `UserService.SetActiveProfile` and `UserService.SetHarderEnabled`):
    * Default (`mHarderEnabled == false`): `TIME_FOR_UPDATE = 1/120` (`0.008333333333333333 s`, **120 ticks/sec = 1.2× classic PvZ1 speed**).
    * `mHarderEnabled == true` (`$HARDMODE = "Harder?"`): `TIME_FOR_UPDATE = 0.01 s` (**100 ticks/sec = 1.0× classic speed**).
* **In-game Turbo / Fast-Forward (`TimeCycler` + `TimeUtil`)**:
  * Serialized `TimeCycler.m_cycles` in `gameplayscene` and `uipanels` defines **4 player-selectable speed steps**:
    * **`1.0×`** (`TimeScale = 1.0`, `AudioTimescale = 1.0`)
    * **`1.5×`** (`TimeScale = 1.5`, `AudioTimescale = 1.0`)
    * **`2.0×`** (`TimeScale = 2.0`, `AudioTimescale = 1.0`)
    * **`2.5×`** (`TimeScale = 2.5`, `AudioTimescale = 1.0`)
  * `TimeUtil.SetFlowingTimeScale` automatically resets `TimeScale` to `1.0` on `Board.FadeOutLevel` and `Board.ZombiesWon`.
  * Effective simulation rate at `120 Hz` base × `2.5×` Turbo = **300 ticks/sec** (`3.0×` classic PvZ1 wall-clock speed).
* **Accessibility Half Speed & Debug Speeds**:
  * `SettingsDataModel.SetHalfSpeed(bool)` / `TimeUtil.s_accessibilityTimeScale` toggles **0.5×** speed (`$HALF_SPEED`).
  * `Reloaded.Services.GameplaySpeed` + `GameplaySpeedExtensions.GetMultiplier()` also define enum values `_Normal=0 (1.0f)`, `_Half=1 (0.5f)`, `_2X=2 (2.0f)`, `_4x=3 (4.0f)`, `_8X=4 (8.0f)` for settings/debug.

### 2.2 Cloudy Day Mode (`ReloadedGameMode.CloudyDay = 0`)
* **Unlock condition**: `UserService.IsCloudyDayAvailable()` → `mFinishedAdventure > 0 || mLevel > 40` (unlocked at Adventure **5-1**, after clearing 4-10).
* **12 Levels** (`Constants.Gameplay.MAX_CLOUDY_DAY_LEVELS = 12`), all starting with **`m_initialSun = 100`** (double standard Adventure's 50 sun):
  * **CD 1–4 (Day)**: Adventure `1-6` (10w), `1-7` (20w), `1-8` (10w), `1-9` (30w).
  * **CD 5–8 (Pool)**: Adventure `3-6` (20w), `3-7` (30w), `3-8` (20w), `3-9` (30w).
  * **CD 9–12 (Roof)**: Adventure `5-6` (20w), `5-7` (30w), `5-8` (20w), `5-9` (30w).
* **Exact Config (`CloudyDayModeConfig.asset` in `reloadedmodeconfig_*.bundle`)**:
  * `NumWavesTillCloudyDay = 3`, `WavesVarianceFactor = 1` → sunny windows last `3 ± 1` (`2–4`) waves.
  * `NumWavesTillSunnyDay = 2` → cloudy windows last `2` waves.
  * `CountDownVarianceFactor = 100`, `WeatherMessageDelay = 1800` ticks (or `200` ticks on flag waves) before announcing `$CLOUDS_ARE_ROLLING_IN` / `$CLOUDS_ARE_ROLLING_OUT`.
  * **`CostReductionFactor = 0.5`** → `Plant.GetCost()` computes `raw = (int)(baseCost * CostScale)` and **rounds UP to the nearest multiple of 5** (e.g., Peashooter `100 → 50`, Wall-nut `50 → 25`, Potato Mine `25 → 15`, Repeater `200 → 100`, Snow Pea `175 → 90`, Cherry Bomb `150 → 75`, Melon-pult `300 → 150`).
  * **`CoolDownReductionFactor = 0.125`** → `Plant.GetRefreshTime()` multiplies `m_refreshTime * CooldownScale` = **12.5% of normal recharge time (8× faster planting during clouds!)** — e.g., `750 → 93` ticks (`0.93 s`), `3000 → 375` ticks (`3.75 s`), `5000 → 625` ticks (`6.25 s`).
  * **Sun blocking**: During cloudy phases (`CloudyDayMode.IsCloudy == true`), sky sun stops and sunflowers transition to `'anim_sleep-transition'` after `SunflowerAnimationDelayMin..Max = 2.0..3.5 s` (`BaseSunChance = 54`, `SunChanceReductionFactor = 1.8`).

### 2.3 Rest in Peace (R.I.P. / Permadeath) Mode (`ReloadedGameMode.RestInPeace = 1`)
* **Unlock condition**: `GameplayService.get_RIPAvailable()` → `UserService.HasFinishedAdventure()` (complete Adventure Mode once).
* **Single random lawnmower rule** (`Board.InitLawnMowers`, `$HELP_RIP_02 = "...you also only get one random mower."`):
  * Counts active rows (`mPlantRow[r] != 0`), picks **1 random active row**, and spawns a mower **only in that row**.
  * On Roof/Boss (`BackgroundType.Roof (4)` / `Boss (5)`), still requires `mPurchases[StoreItem.RoofCleaner (23)] > 0` to spawn that single Roof Cleaner.
* **Permadeath & Run History**:
  * Tracked separately in `UserProfile`: `mRipLevel`, `mFinishedRipAdventure`, `mRipModeActive`, `mRipUsedLawnMower`. Run history uses `RunEntryType` (`InProgress=0`, `Completed=1`, `Lost=2`, `Reset=3`).
  * Losing any level (`Board.ZombiesWon`) terminates the run permanently back to 1-1.
* **`Life Well Lived` mower tracking**:
  * `LawnMower.MowZombie()` immediately checks `IsRipAdventureMode()` and calls `UserService.SetRipUsedLawnMower(true)` the moment a mower hits a zombie.
  * `Board.CheckForPostGameAchievements` grants `LifeWellLived (22)` at R.I.P. level 50 only if `!GetRipUsedLawnMower()`.

### 2.4 Skins, Classic Cheat Codes (Settings Toggles), Limbo Page, & Secret China Level
Classic PvZ1 typed cheat codes have been converted into **Settings/Pause UI toggles** (`Reloaded.DataModels.SettingsDataModel`, `UserProfile.m*ModeActive`), gated by Adventure progress or Tree of Wisdom height (`mChallengeRecords[49]`):

| Feature / Code | `UserProfile` / `Board` Flag | UI Label (`Sony_Loc_English`) | Exact Binary Unlock Condition |
|---|---|---|---|
| **Retro Zombie** | `mRetroContentActive` / `m_retroContentMode` | `$OPTIONS_RETRO_ZOMBIE` | Always `true` (`PlatformService.get_RetroContentAvailable()`). Toggling ON grants `LifeHalfEmpty (35)`. |
| **Head Crab Zombie** | `mPlatformContentActive` (`SetPlatformContent`) | `$OPTIONS_HEADCRAB_TITLE` | Always `true` (`PlatformService.get_PlatformContentAvailable()`). Toggling ON grants `LifeHalfFull (36)`. |
| **Mustache Mode** (`mustache`) | `mMustacheModeActive` / `mMustacheMode` | `$GAMEPLAY_TOGGLE_MOUSTASHES` | `mFinishedAdventure > 0 \|\| mLevel > 41` (Adventure **5-2**). Applying on `Board` grants `MustacheMode (19)`. |
| **Sukhbir** (`sukhbir`) | `mSukhbirModeActive` / `m_sukhbirMode` | `$GAMEPLAY_TOGGLE_BRAINS` | `mFinishedAdventure > 0 \|\| mLevel > 41` (Adventure **5-2**). |
| **Future** (`future`) | `mFutureModeActive` / `mFutureMode` | `$GAMEPLAY_TOGGLE_SUNGLASSES` | Tree of Wisdom `>= 50 ft` (`0x32`). |
| **Tricked Out** (`trickedout`) | `mTrickedOutModeActive` | `$GAMEPLAY_TOGGLE_LAWNMOWER` | Tree of Wisdom `>= 50 ft` (`0x32`). |
| **Daisies** (`daisies`) | `mDaisesModeActive` (`SetDaisyMode`) | `$GAMEPLAY_TOGGLE_DAISIES` | Tree of Wisdom `>= 100 ft` (`0x64`). |
| **Dance** (`dance`) | `mDanceModeActive` / `mDanceMode` | `$GAMEPLAY_TOGGLE_DANCE` | Tree of Wisdom `>= 500 ft` (`0x1F4`). |
| **Piñata** (`pinata`) | `mPinataModeActive` / `mPinataMode` | `$GAMEPLAY_TOGGLE_CANDY` | Tree of Wisdom `>= 1000 ft` (`0x3E8`). |
| **Pre-Order Peashooter** | `mPreOrderContentActive` | `$GAMEPLAY_TOGGLE_PEASHOOTER` | `PlatformService.get_PreOrderDLCAvailable()`. |

* **Limbo Page** (`ChallengePage.Limbo = 2`, `ChallengeEntryType.Limbo = 6`):
  * Unlocked via `UserService.IsLimboContentAvailable()` → `mFinishedAdventure > 0 || mLevel > 41` (Adventure **5-2**).
  * Contains **13 playable levels** in `LevelData`: `ArtChallengeWallnut (36)`, `SunnyDay (37)`, `Unsodded (38)`, `BigTime (39)`, `ArtChallengeSunflower (40)`, `AirRaid (41)`, `IceLevel (42)`, `HighGravity (44)`, `GraveDanger (45)`, `CanYouDigIt (46)`, `DarkStormyNight (47)`, `BungeeBlitz (48)`, and `Squirrel (49)`.
* **Secret China / Great Wall Bonus Level** (`GameMode.BonusChina = 73`, `ReloadedGameMode.China = 4`, `BackgroundType.China = 10`, `GameArea.China = 8`):
  * Launched from `UI.Scripts.AchievementsUI._goToChina()` via the `$DISCOVER_CHINA_BUTTON` ("Discover China!") easter egg in the Achievements screen. Plants and zombies have dedicated `m_chinaGameObject` / `m_chinaPlantImage` skin fields in `PlantDefinition` and `ZombieDefinition`.

---

## 3. Core Gameplay Classes & Constants vs. Classic PvZ1

| Class (`Reloaded.Gameplay.*`) | Metadata Size | Key Constants & Differences from Classic PvZ1 |
|---|---|---|
| `Board` | 148 fields, 317 methods | Preserves classic logical coordinates (`BOARD_WIDTH = 800`, `BOARD_HEIGHT = 600`, `GRIDSIZEX = 9`, `MAX_GRIDSIZEY = 6`, `LAWN_XMIN = 40`, `LAWN_YMIN = 80`, `ROOF_SLOPE_PER_ROW = 20`) scaled onto `3840×2160` (`BOARD_AUTHOR_WIDTH/HEIGHT`, `BOARD_SCALE_AMOUNT = 2.82`, `REFERENCE_RESOLUTION_WIDTH = 4096`). Supports dual cursors/sun pools for Co-op (`GameMode.Coop = 74`, `MAX_COOP_LEVELS = 11`) and Versus (`GameMode.Versus = 75`, `VersusPhase`, `VersusMode`). |
| `Constants+Gameplay` | 197 fields, 3 methods | Wave timers match classic PvZ1 in ticks: `ZOMBIE_COUNTDOWN_FIRST_WAVE = 1800`, `ZOMBIE_COUNTDOWN = 2500`, `ZOMBIE_COUNTDOWN_RANGE = 600`, `ZOMBIE_COUNTDOWN_BEFORE_FLAG = 4500`, `ZOMBIE_COUNTDOWN_BEFORE_REPICK = 5500`, `ZOMBIE_COUNTDOWN_MIN = 400`; sky sun `SUN_COUNTDOWN = 425`, `SUN_COUNTDOWN_RANGE = 275`, `SUN_COUNTDOWN_MAX = 950`; `CRATER_TIME = 18000`; `GRAVE_BUSTER_EAT_TIME = 400`; `SEEDBANK_MAX = 10`; `NUM_BASE_SEED_SLOTS = 6`. **Important**: because default `TIME_FOR_UPDATE` is `1/120 s` instead of `0.01 s`, all tick-counted durations elapse **20% faster in wall-clock seconds** than classic PvZ1 unless `mHarderEnabled` is on. |
| `Plant` / `PlantDefinition` | 52 fields, 112 methods | Standard PvZ1 sun costs and refresh ticks (`750` fast, `3000` slow, `5000` very slow) plus upgrade escalation in Survival Endless (`+50` per existing upgrade in `Board.GetCurrentPlantCost`, `imull $0x32`). Adds dynamic `GameplayActivity.CostScale` & `CooldownScale` hooks for Cloudy Day and separate `m_versusCost` / Versus refresh fields. |
| `Zombie` / `ZombieDefinition` | 97 fields, 229 methods | `ZombieType` adds console/Versus types (`Zombatar = 33`, `Target = 34`, `TrashCan = 35`, `Gravestone = 36`, `NumZombieTypes = 37`). `CHILLED_SPEED_FACTOR = 0.4` (`Constants.Zombie`), `TICKS_BETWEEN_EATS = 4`, `POGO_BOUNCE_TIME = 80`, `DOLPHIN_JUMP_TIME = 120`, `BOBSLED_CRASH_TIME = 150`. Adds `mIsRetro` skin toggle and `mMustacheType` (`Mustache1..3`). |
| `Challenge` | 37 fields, 167 methods | Handles all minigames, Vasebreaker (`ScaryPotter1..9` + `ScaryPotterEndless`, `MAX_SCARY_POTS = 54`), I, Zombie (`PuzzleIZombie1..9` + `PuzzleIZombieEndless`, `IZOMBIE_WINNING_SCORE = 5`), Beghouled (`BEGHOULED_WINNING_SCORE = 75`), Slot Machine (`2000`), Zombiquarium (`1000`), Tree of Wisdom (`50`), and Limbo (`ChallengeSquirrel`, `NUM_SQUIRRELS = 7`, `ICE_CHALLANGE_DELAY = 3000`). |
| `SeedBank` / `SeedPacket` | 9 / 21 fields | Supports conveyor belt (`CONVEYOR_BASE_WIDTH = 515`, `CONVEYOR_COOP_WIDTH = 258`, `CONVEYOR_SPEED = 4`), dual Co-op/Versus seed banks, and Cloudy Day `0.125×` cooldown scaling. |
| `CutScene` | 70 fields, 60 methods | Drives Adventure intro, Lawn/Boss pan, Seed Chooser slide (`SEED_CHOOSER_OFFSETSCREEN_OFFSET = 516`), and fog reveal (`FOG_CUTSCENE_TIME = 200`). |
| `ZenGarden` | 8 fields, 104 methods | Supports `MAX_POTTED_PLANTS = 200` across `GardenType` (Main, Mushroom, Wheelbarrow, Aquarium) and persists per-species unlock flags in `UserProfile.mZenGardenSeedTypesCollected[]` (`MAX_SEEDS_TYPE_FOR_ZEN = 40`). |
