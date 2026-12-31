# Human Whack-a-Zombie (2-5) Gameplay Analysis & Imitation Rules

Analyzed from `/Users/minazuki/Downloads/1a2c6e21b3481-master_playlist.MP4` (1920x1080 @ 59.93fps, 137.7s, clean win with 0 mowers lost).

## 4 Key Differences vs Our Old `play_whack.py`
1. **Spawn-camp the grave centroid (`avg_col = 5.65`, cols 4–7)**:
   - Never park at `(1, 1)` waiting for zombies to reach col 1–3!
   - Keep the mallet parked in the centroid of active graves (`col 5–6`). Every emerging zombie is only 1–2 tiles away (~0.2s travel) and gets hammered immediately upon spawning (`砰！砰！`), so zero zombies ever reach col 3.
2. **Use Grave Buster (75 sun, Slot 2) to eat leftmost graves (`col 4`)**:
   - Eating the leftmost graves shrinks the spawn area into a tight right-side cluster (`col 5–7`) and keeps the lawn wide open.
3. **Mallet + Seed Slot UI quirk**:
   - In `2-5`, a seed slot (e.g. Slot 2 Grave Buster) can stay popped up *while the mallet is still equipped*! Do NOT assume `detect_selected_slot != None` means the mallet is unequipped — check for the mallet sprite on the cursor or the orange `砰！` impact burst.
4. **Fast diagonal analog stick movement**:
   - Moving diagonally with the left stick (`(1,1) -> (2,3)` in 0.5s) cuts cross-board travel time in half compared to Manhattan D-pad stepping.
