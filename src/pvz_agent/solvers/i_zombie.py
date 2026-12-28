"""Deterministic I, Zombie lane model and five-lane budget search.

The calibration is deliberately explicit: HP and quarter-second ticks, not
claims about exact PS5 animation timings. The only credit is collected sun
from a *consumed* sunflower, never a vaulted one. Replan from observed sun.
"""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product


@dataclass(frozen=True)
class Zombie:
    cost: int
    hp: int
    walk_ticks: int
    can_vault: bool = False


ZOMBIES = {
    "imp": Zombie(50, 100, 12),
    "zombie": Zombie(50, 200, 18),
    "conehead": Zombie(75, 570, 18),
    "pole_vaulting": Zombie(75, 340, 10, True),
    "buckethead": Zombie(125, 1300, 18),
    "football": Zombie(175, 1600, 9),
}
# (bite ticks at full health, ranged damage per six ticks)
PLANTS = {
    "sunflower": (12, 0), "peashooter": (12, 20), "repeater": (12, 40),
    "snow_pea": (12, 20), "threepeater": (12, 20), "split_pea": (12, 20),
    "gatling_pea": (12, 80), "starfruit": (12, 20), "puff_shroom": (12, 20),
    "fume_shroom": (12, 20), "scaredy_shroom": (12, 20),
    "wall_nut": (160, 0), "tall_nut": (320, 0), "cactus": (12, 20),
    "potato_mine": (0, 0), "squash": (0, 0), "chomper": (12, 0),
    "magnet_shroom": (12, 0), "spikeweed": (0, 0), "torchwood": (12, 0),
    "kernel_pult": (12, 15), "cabbage_pult": (12, 20), "melon_pult": (12, 40),
}


@dataclass(frozen=True)
class Attack:
    row: int
    zombies: tuple[str, ...]
    cost: int
    income: int
    won: bool
    ticks: int

    @property
    def delta_sun(self) -> int:
        return self.income - self.cost


def simulate(plants: Sequence[str], zombies: Sequence[str], *, row: int = 1,
             crossfire: Sequence[int] = (0, 0, 0, 0, 0), sunflower_sun: int = 200) -> Attack:
    """Right-to-left cell events for a compact group; shielded front takes fire.

    Single-use traps consume the leader, fume attacks hit the whole group.
    Crossfire is the per-column damage from neighboring threepeaters.
    """
    if len(plants) != 5 or len(crossfire) != 5 or not zombies:
        raise ValueError("expected five plants and a nonempty wave")
    if any(p and p not in PLANTS for p in plants):
        raise ValueError("unsupported plant")
    wave = [ZOMBIES[name] for name in zombies]
    cost = sum(z.cost for z in wave)
    hp = [z.hp for z in wave]
    walk = [z.walk_ticks for z in wave]
    vault = len(wave) == 1 and wave[0].can_vault
    income = ticks = 0

    def hit(damage: int) -> None:
        if hp:
            hp[0] -= damage
            if hp[0] <= 0:
                hp.pop(0)
                walk.pop(0)

    for col in reversed(range(5)):
        plant = plants[col]
        shooters = [(j, p) for j, p in enumerate(plants[:col + 1]) if p]
        if any(p == "magnet_shroom" and col - j <= 2 for j, p in shooters):
            hp[0] = min(hp[0], 200)
        slow = any(p == "snow_pea" for _, p in shooters)
        fire = sum(crossfire[:col + 1])
        piercing = 0
        for j, p in shooters:
            if p == "fume_shroom":
                if col - j <= 3:
                    piercing += PLANTS[p][1]
                continue
            if p == "puff_shroom" and col - j > 2 or p == "scaredy_shroom" and col - j < 2:
                continue
            damage = PLANTS[p][1]
            if p in ("peashooter", "repeater", "gatling_pea") and "torchwood" in plants[j+1:col+1]:
                damage *= 2
            fire += damage
        travel = walk[0] * (2 if slow else 1)
        vault_here = bool(plant) and vault and plant != "tall_nut"
        bite = 0 if vault_here or not plant else PLANTS[plant][0]
        if len(hp) > 1:
            bite = (bite + len(hp) - 1) // len(hp)
        # Count each attack clock boundary once, including fractional cells.
        for phase, dt in enumerate((travel, bite)):
            shots = (ticks + dt) // 6 - ticks // 6
            ticks += dt
            for _ in range(shots):
                if piercing:
                    walk = [speed for speed, v in zip(walk, hp) if v > piercing]
                    hp = [v - piercing for v in hp if v > piercing]
                hit(fire)
                if not hp:
                    break
            if not hp or vault_here:
                break
            if phase == 0:
                if plant in ("potato_mine", "squash", "chomper"):
                    hp.pop(0)
                    walk.pop(0)
                elif plant == "spikeweed":
                    hit(80)
                if not hp:
                    break
        if not hp:
            break
        if vault_here:
            vault = False
        elif plant == "sunflower":
            income += sunflower_sun
    return Attack(row, tuple(zombies), cost, income, bool(hp), ticks)


def plan(board: Sequence[Sequence[str]], sun: int, *, available: Iterable[str] | None = None,
         cleared: Iterable[int] = (), sunflower_sun: int = 200,
         max_group: int = 2) -> list[Attack]:
    """Maximize brains, then closing sun, then speed. Never borrow against future income.

    Search single zombies and two-zombie groups. Recompute exposed lanes when
    an adjacent threepeater is removed. Unknown detections suppress deployment.
    """
    if len(board) != 5 or any(len(line) != 5 for line in board):
        raise ValueError("I, Zombie requires a 5x5 board")
    if sun < 0 or sunflower_sun < 0:
        raise ValueError("sun balances must be nonnegative")
    if max_group not in (1, 2):
        raise ValueError("only single and paired deployments supported")
    if any(p and p not in PLANTS for line in board for p in line):
        return []
    done = set(cleared)
    if not done.issubset(range(1, 6)):
        raise ValueError("cleared rows are one-based")
    names = sorted(set(ZOMBIES if available is None else available).intersection(ZOMBIES))
    waves = [(z,) for z in names]
    if max_group == 2:
        waves.extend(product(names, repeat=2))
    waves.sort(key=lambda wave: sum(ZOMBIES[z].cost for z in wave))

    @lru_cache(maxsize=None)
    def choices(row: int, cross: tuple[int, ...]) -> tuple[Attack, ...]:
        possible = []
        for wave in waves:
            attack = simulate(board[row - 1], wave, row=row, crossfire=cross,
                              sunflower_sun=sunflower_sun)
            if attack.won and not any(a.delta_sun >= attack.delta_sun and a.ticks <= attack.ticks
                                      for a in possible):
                possible.append(attack)
        return tuple(possible)

    def rank(route: tuple[Attack, ...]):
        return len(route), sum(a.delta_sun for a in route), -sum(a.ticks for a in route)

    @lru_cache(maxsize=None)
    def search(remaining: tuple[int, ...], balance: int) -> tuple[Attack, ...]:
        best = ()
        for row in remaining:
            cross = tuple(sum(20 for j in (row - 1, row + 1)
                              if j in remaining and board[j - 1][c] == "threepeater")
                          for c in range(5))
            for attack in choices(row, cross):
                if attack.cost <= balance:
                    rest = tuple(r for r in remaining if r != row)
                    route = (attack,) + search(rest, balance + attack.delta_sun)
                    if rank(route) > rank(best):
                        best = route
        return best

    return list(search(tuple(r for r in range(1, 6) if r not in done), sun))
