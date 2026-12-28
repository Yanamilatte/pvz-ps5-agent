"""Tests for deterministic subgame solvers: I, Zombie; Vasebreaker; minigames."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pvz_agent.solvers.i_zombie import (
    PLANTS,
    ZOMBIES,
    Attack,
    Zombie,
    plan,
    simulate,
)
from pvz_agent.solvers.minigames import (
    best_bowling_lane,
    best_swap,
    best_twist,
    bowling_trace,
    seeing_stars,
    whack_targets,
)
from pvz_agent.solvers.vasebreaker import Move, decide


# ---------------------------------------------------------------------------
# I, Zombie: model tables and simulate()
# ---------------------------------------------------------------------------


def test_zombie_and_plant_tables():
    assert ZOMBIES["imp"] == Zombie(50, 100, 12)
    assert ZOMBIES["zombie"] == Zombie(50, 200, 18)
    assert ZOMBIES["conehead"] == Zombie(75, 570, 18)
    assert ZOMBIES["pole_vaulting"] == Zombie(75, 340, 10, True)
    assert ZOMBIES["buckethead"] == Zombie(125, 1300, 18)
    assert ZOMBIES["football"] == Zombie(175, 1600, 9)
    assert ZOMBIES["pole_vaulting"].can_vault is True
    assert ZOMBIES["imp"].can_vault is False
    assert PLANTS["sunflower"] == (12, 0)
    assert PLANTS["peashooter"] == (12, 20)
    assert PLANTS["wall_nut"] == (160, 0)
    assert PLANTS["tall_nut"] == (320, 0)
    assert PLANTS["potato_mine"] == (0, 0)
    assert PLANTS["spikeweed"] == (0, 0)
    with pytest.raises(FrozenInstanceError):
        ZOMBIES["imp"].cost = 1  # type: ignore[misc]


def test_attack_delta_sun_property():
    assert Attack(1, ("imp",), 50, 200, True, 72).delta_sun == 150
    assert Attack(1, ("imp",), 50, 0, True, 60).delta_sun == -50
    assert Attack(1, ("imp",), 0, 0, True, 0).delta_sun == 0
    with pytest.raises(FrozenInstanceError):
        Attack(1, ("imp",), 50, 0, True, 60).cost = 1  # type: ignore[misc]


@pytest.mark.parametrize("plants,zombies,crossfire", [
    (["peashooter"] * 4, ["imp"], (0, 0, 0, 0, 0)),
    (["peashooter"] * 6, ["imp"], (0, 0, 0, 0, 0)),
    (["peashooter"] * 5, [], (0, 0, 0, 0, 0)),
    (["peashooter"] * 5, ["imp"], (0, 0, 0, 0)),
    (["peashooter"] * 5, ["imp"], (0, 0, 0, 0, 0, 0)),
])
def test_simulate_shape_validation(plants, zombies, crossfire):
    with pytest.raises(ValueError, match="expected five plants and a nonempty wave"):
        simulate(plants, zombies, crossfire=crossfire)


def test_simulate_rejects_unsupported_plant_and_unknown_zombie():
    with pytest.raises(ValueError, match="unsupported plant"):
        simulate(["banana", "", "", "", ""], ["imp"])
    with pytest.raises(KeyError):
        simulate(["", "", "", "", ""], ["not_a_zombie"])


def test_simulate_empty_lawn_imp():
    assert simulate(["", "", "", "", ""], ["imp"]) == Attack(
        1, ("imp",), 50, 0, True, 60)
    assert simulate(["", "", "", "", ""], ["imp"], row=4) == Attack(
        4, ("imp",), 50, 0, True, 60)


def test_simulate_peashooter_kills_imp():
    assert simulate(["peashooter", "", "", "", ""], ["imp"]) == Attack(
        1, ("imp",), 50, 0, False, 36)


def test_simulate_sunflower_income():
    attack = simulate(["sunflower", "", "", "", ""], ["imp"])
    assert attack == Attack(1, ("imp",), 50, 200, True, 72)
    assert attack.delta_sun == 150
    assert simulate(["sunflower", "", "", "", ""], ["imp"],
                    sunflower_sun=50).income == 50
    assert simulate(["sunflower", "", "", "", ""], ["imp"],
                    sunflower_sun=0).income == 0


def test_simulate_wall_nut_only_delays():
    assert simulate(["wall_nut", "", "", "", ""], ["zombie"]) == Attack(
        1, ("zombie",), 50, 0, True, 250)


def test_simulate_group_bite_is_split_across_zombies():
    assert simulate(["wall_nut", "", "", "", ""], ["zombie", "imp"]) == Attack(
        1, ("zombie", "imp"), 100, 0, True, 170)


def test_simulate_potato_mine_consumes_front_zombie():
    assert simulate(["potato_mine", "", "", "", ""], ["zombie", "conehead"]) == Attack(
        1, ("zombie", "conehead"), 125, 0, True, 90)


def test_simulate_squash_and_chomper_consume_leader():
    assert simulate(["squash", "", "", "", ""], ["zombie"]) == Attack(
        1, ("zombie",), 50, 0, False, 90)
    assert simulate(["chomper", "", "", "", ""], ["zombie"]) == Attack(
        1, ("zombie",), 50, 0, False, 90)
    # With a second zombie, the chomper is busy and only delays the group.
    assert simulate(["chomper", "", "", "", ""], ["zombie", "imp"]) == Attack(
        1, ("zombie", "imp"), 100, 0, True, 96)


def test_simulate_spikeweed_damages_each_zombie_that_steps_on_it():
    assert simulate(["spikeweed", "", "", "", ""], ["imp"]) == Attack(
        1, ("imp",), 50, 0, True, 60)
    assert simulate(["spikeweed", "spikeweed", "", "", ""], ["imp"]) == Attack(
        1, ("imp",), 50, 0, False, 60)
    assert simulate(["spikeweed", "spikeweed", "", "", ""], ["imp", "imp"]) == Attack(
        1, ("imp", "imp"), 100, 0, True, 60)


def test_simulate_torchwood_doubles_peashooter_damage():
    assert simulate(["peashooter", "torchwood", "", "", ""], ["imp"]) == Attack(
        1, ("imp",), 50, 0, False, 24)
    # Torchwood alone deals no damage.
    assert simulate(["torchwood", "", "", "", ""], ["imp"]).won is True


def test_simulate_snow_pea_slows_advance():
    assert simulate(["snow_pea", "", "", "", ""], ["imp"]) == Attack(
        1, ("imp",), 50, 0, False, 48)


def test_simulate_fume_shroom_pierces_group_within_range():
    assert simulate(["fume_shroom", "", "", "", ""], ["imp", "zombie"]) == Attack(
        1, ("imp", "zombie"), 100, 0, False, 78)


def test_simulate_puff_and_scaredy_shroom_ranges():
    assert simulate(["puff_shroom", "", "", "", ""], ["imp"]) == Attack(
        1, ("imp",), 50, 0, False, 60)
    assert simulate(["scaredy_shroom", "", "", "", ""], ["imp"]) == Attack(
        1, ("imp",), 50, 0, False, 36)


def test_simulate_pole_vaulting_skips_bite_unless_tall_nut():
    assert simulate(["wall_nut", "", "", "", ""], ["pole_vaulting"]) == Attack(
        1, ("pole_vaulting",), 75, 0, True, 50)
    assert simulate(["peashooter", "", "", "", ""], ["pole_vaulting"]) == Attack(
        1, ("pole_vaulting",), 75, 0, True, 50)
    assert simulate(["tall_nut", "", "", "", ""], ["pole_vaulting"]) == Attack(
        1, ("pole_vaulting",), 75, 0, True, 370)
    # Vaulting is only modelled for a lone vaulter.
    assert simulate(["wall_nut", "", "", "", ""], ["pole_vaulting", "imp"]) == Attack(
        1, ("pole_vaulting", "imp"), 125, 0, True, 130)


def test_simulate_multiple_sunflowers_accumulate_income():
    attack = simulate(["sunflower"] * 5, ["imp"])
    assert attack == Attack(1, ("imp",), 50, 1000, True, 120)
    assert attack.delta_sun == 950


def test_simulate_crossfire_slices_by_column():
    assert simulate(["", "", "", "", ""], ["imp"],
                    crossfire=(10, 10, 10, 10, 10)) == Attack(
        1, ("imp",), 50, 0, False, 12)
    assert simulate(["", "", "", "", ""], ["imp"],
                    crossfire=(5, 0, 0, 0, 0)) == Attack(
        1, ("imp",), 50, 0, True, 60)
    # A single column-4 crossfire only hits while the zombie is at column 4.
    assert simulate(["", "", "", "", ""], ["imp"],
                    crossfire=(0, 0, 0, 0, 20)) == Attack(
        1, ("imp",), 50, 0, True, 60)


def test_simulate_magnet_shroom_caps_front_hp_to_200():
    assert simulate(["magnet_shroom", "", "", "", ""], ["buckethead"]) == Attack(
        1, ("buckethead",), 125, 0, True, 102)
    assert simulate(["magnet_shroom", "", "", "", ""], ["buckethead", "imp"]) == Attack(
        1, ("buckethead", "imp"), 175, 0, True, 96)


# ---------------------------------------------------------------------------
# I, Zombie: plan()
# ---------------------------------------------------------------------------


def empty_board():
    return [["", "", "", "", ""] for _ in range(5)]


def test_plan_validation():
    with pytest.raises(ValueError, match="5x5"):
        plan([[""] * 5] * 4, 50)
    with pytest.raises(ValueError, match="5x5"):
        plan([[""] * 4] * 5, 50)
    with pytest.raises(ValueError, match="nonnegative"):
        plan(empty_board(), -1)
    with pytest.raises(ValueError, match="nonnegative"):
        plan(empty_board(), 50, sunflower_sun=-1)
    with pytest.raises(ValueError, match="cleared rows are one-based"):
        plan(empty_board(), 50, cleared=[0])
    with pytest.raises(ValueError, match="cleared rows are one-based"):
        plan(empty_board(), 50, cleared=[6])
    with pytest.raises(ValueError, match="cleared rows are one-based"):
        plan(empty_board(), 50, cleared=[-1])


def test_plan_unknown_plant_suppresses_deployment():
    board = empty_board()
    board[2][2] = "mystery_plant"
    assert plan(board, 9999) == []
    assert plan(board, 9999, available=["imp"]) == []


def test_plan_empty_available_pool_returns_nothing():
    assert plan(empty_board(), 9999, available=[]) == []
    assert plan(empty_board(), 9999, available=["banana"]) == []


def test_plan_spends_only_affordable_singles_on_empty_lawn():
    assert plan(empty_board(), 50, available=["imp"]) == [
        Attack(1, ("imp",), 50, 0, True, 60)]
    assert plan(empty_board(), 100, available=["imp"]) == [
        Attack(1, ("imp",), 50, 0, True, 60),
        Attack(2, ("imp",), 50, 0, True, 60),
    ]
    assert len(plan(empty_board(), 250, available=["imp"])) == 5
    assert plan(empty_board(), 49, available=["imp"]) == []


def test_plan_pareto_dominance_prefers_faster_attack_for_same_delta():
    # imp and zombie both cost 50 on an empty lawn, but imp is faster.
    result = plan(empty_board(), 50, available=["zombie", "imp"])
    assert result == [Attack(1, ("imp",), 50, 0, True, 60)]
    assert plan(empty_board(), 50) == [Attack(1, ("imp",), 50, 0, True, 60)]


def test_plan_uses_collected_sunflower_income_to_fund_more_lanes():
    board = empty_board()
    board[0][0] = "sunflower"
    result = plan(board, 50, available=["imp"])
    assert len(result) == 5
    assert result[0] == Attack(1, ("imp",), 50, 200, True, 72)
    assert [a.row for a in result] == [1, 2, 3, 4, 5]
    assert sum(a.delta_sun for a in result) == -50
    # Never borrow against future income.
    assert plan(board, 0, available=["imp"]) == []
    # Custom income: first lane is sun-neutral, then one more imp is affordable.
    custom = plan(board, 50, available=["imp"], sunflower_sun=50)
    assert [a.row for a in custom] == [1, 2]
    assert custom[0] == Attack(1, ("imp",), 50, 50, True, 72)


def test_plan_single_peashooter_blocks_some_single_waves():
    board = empty_board()
    board[0][0] = "peashooter"
    # A single imp loses (peashooter needs 36 ticks for 100 hp); a pair of imps
    # also loses (exactly 200 damage = 200 hp). So row 1 is skipped.
    result = plan(board, 1000, available=["imp"])
    assert [a.row for a in result] == [2, 3, 4, 5]
    assert all(a.zombies == ("imp",) for a in result)
    # Pole vaulters alone beat a peashooter.
    result = plan(board, 1000, available=["pole_vaulting"])
    assert result[0] == Attack(1, ("pole_vaulting",), 75, 0, True, 50)
    assert len(result) == 5
    # Two plain zombies beat a peashooter (cost 100), while singles lose.
    result = plan(board, 1000, available=["zombie"])
    assert result[0] == Attack(1, ("zombie", "zombie"), 100, 0, True, 102)
    assert [a.row for a in result] == [1, 2, 3, 4, 5]
    # With every zombie available, row 1 uses the cheapest winning wave.
    result = plan(board, 1000)
    assert result[0] == Attack(1, ("pole_vaulting",), 75, 0, True, 50)
    assert [a.zombies for a in result[1:]] == [("imp",)] * 4


def test_plan_pairs_are_considered_when_singles_fail():
    spike_row = ["spikeweed", "spikeweed", "", "", ""]
    board = [list(spike_row) for _ in range(5)]
    assert plan(board, 99, available=["imp"]) == []
    result = plan(board, 100, available=["imp"])
    assert result == [Attack(1, ("imp", "imp"), 100, 0, True, 60)]
    # One row only: 100 sun buys the pair, not two empty-lane singles.
    assert simulate(spike_row, ["imp"]).won is False
    assert simulate(spike_row, ["imp", "imp"]).won is True


def test_plan_ranks_brains_then_closing_sun_then_speed():
    board = empty_board()
    board[0][0] = "sunflower"
    board[1] = ["spikeweed", "spikeweed", "", "", ""]
    result = plan(board, 50, available=["imp"])
    # Four lanes are cleared either way; skipping the expensive pair keeps
    # closing sun at zero instead of negative.
    assert [a.row for a in result] == [1, 3, 4, 5]
    assert sum(a.delta_sun for a in result) == 0
    assert result[0].income == 200


def test_plan_cleared_rows_are_excluded():
    board = empty_board()
    board[0][0] = "sunflower"
    assert plan(board, 50, available=["imp"], cleared=[1]) == [
        Attack(2, ("imp",), 50, 0, True, 60)]
    assert plan(board, 250, available=["imp"], cleared={1, 2, 3, 4, 5}) == []
    assert [a.row for a in plan(board, 250, available=["imp"], cleared={1, 5})] == [
        2, 3, 4]


def test_plan_threepeater_crossfire_blocks_adjacent_rows():
    board = empty_board()
    board[0][0] = "threepeater"
    # Row 1 is shot by the threepeater; row 2 takes crossfire from row 1 while
    # row 1 is still uncleared.
    result = plan(board, 50, available=["imp"])
    assert result == [Attack(3, ("imp",), 50, 0, True, 60)]
    # Clearing row 1 removes the crossfire and unlocks row 2.
    assert plan(board, 50, available=["imp"], cleared=[1]) == [
        Attack(2, ("imp",), 50, 0, True, 60)]
    assert [a.row for a in plan(board, 100, available=["imp"], cleared=[1])] == [2, 3]


def test_plan_threepeater_crossfire_depends_on_threepeater_column():
    # Threepeater at column 2 hits rows 1..2 zombies until column 2: enough to
    # kill an imp.
    board = empty_board()
    board[0][2] = "threepeater"
    result = plan(board, 50, available=["imp"])
    assert result == [Attack(3, ("imp",), 50, 0, True, 60)]
    # Threepeater at column 4 only damages a zombie while it is in column 4,
    # so an imp in row 2 survives.
    board2 = empty_board()
    board2[0][4] = "threepeater"
    result2 = plan(board2, 50, available=["imp"])
    assert result2 == [Attack(2, ("imp",), 50, 0, True, 60)]


def test_threepeater_in_same_row_does_not_double_count_itself():
    assert simulate(["threepeater", "", "", "", ""], ["imp"]) == Attack(
        1, ("imp",), 50, 0, False, 36)


def test_plan_is_pure_and_independent_between_calls():
    board = empty_board()
    snapshot = [row[:] for row in board]
    first = plan(board, 50, available=["imp"])
    board[0][0] = "sunflower"
    second = plan(board, 50, available=["imp"])
    assert board[0][0] == "sunflower"
    assert len(first) == 1 and first[0].income == 0
    assert len(second) == 5 and second[0].income == 200
    # Calling again with the original board returns the original answer.
    board[0][0] = ""
    assert board == snapshot
    assert plan(board, 50, available=["imp"]) == first


# ---------------------------------------------------------------------------
# Vasebreaker
# ---------------------------------------------------------------------------


def test_move_defaults_and_frozen():
    m = Move("wait")
    assert m.cell is None
    with pytest.raises(FrozenInstanceError):
        m.kind = "break"  # type: ignore[misc]
    assert Move("break", (1, 2)).cell == (1, 2)


@pytest.mark.parametrize("zombie_cols", [[1.0], [0.5], [0.0], [-2.0], [1.0, 9.0]])
def test_emergency_when_frontmost_zombie_reaches_column_one(zombie_cols):
    assert decide({(1, 5): "plant"}, zombie_cols) == Move("emergency")
    assert decide({}, zombie_cols) == Move("emergency")


@pytest.mark.parametrize("zombie_cols", [[1.0001], [2.0], [3.0], [1.0001, 8.0]])
def test_wait_while_zombie_is_in_columns_one_to_three(zombie_cols):
    assert decide({(1, 5): "plant"}, zombie_cols) == Move("wait")
    assert decide({}, zombie_cols) == Move("wait")


def test_no_vases_and_no_close_zombie_returns_none():
    assert decide({}) is None
    assert decide({}, []) is None
    assert decide({}, [4.0, 9.0]) is None
    assert decide({}, lantern_ready=True) is None


def test_zombie_just_past_three_does_not_stop_breaking_safe_vases():
    assert decide({(1, 5): "plant"}, [3.0001]) == Move("break", (1, 5))
    assert decide({(1, 5): "plant"}, []) == Move("break", (1, 5))


@pytest.mark.parametrize("cell", [(0, 1), (6, 1), (1, 0), (1, 10), (-1, 5), (3, 11)])
def test_invalid_vase_coordinates_raise_when_past_emergency_range(cell):
    with pytest.raises(ValueError, match="invalid vase coordinate"):
        decide({cell: "plant"})
    with pytest.raises(ValueError, match="invalid vase coordinate"):
        decide({cell: "plant"}, [4.0])
    # Emergency / wait checks happen before coordinate validation.
    assert decide({cell: "plant"}, [2.0]) == Move("wait")
    assert decide({cell: "plant"}, [0.5]) == Move("emergency")


def test_frontier_is_always_the_rightmost_column():
    vases = {(1, 2): "plant", (2, 5): "zombie"}
    assert decide(vases) == Move("break", (2, 5))
    assert decide(vases, [6.0]) == Move("wait")
    # Even when the rightmost column holds a plant, lower columns are ignored.
    vases2 = {(1, 2): "zombie", (2, 5): "plant"}
    assert decide(vases2) == Move("break", (2, 5))


def test_frontier_rank_prefers_safe_vases_over_risky_ones():
    vases = {(1, 5): "zombie", (2, 5): "plant"}
    assert decide(vases) == Move("break", (2, 5))
    assert decide(vases, [8.0]) == Move("break", (2, 5))
    # "sun" is ranked with plants and tie-broken by row.
    assert decide({(1, 5): "sun", (2, 5): "plant"}) == Move("break", (1, 5))
    assert decide({(3, 5): "sun", (2, 5): "plant"}) == Move("break", (2, 5))


def test_frontier_rank_orders_unknown_zombie_and_gargantuar():
    vases = {(1, 5): "gargantuar", (2, 5): "zombie", (3, 5): "unknown"}
    assert decide(vases) == Move("break", (3, 5))
    assert decide(vases, [9.0]) == Move("wait")
    # Without unknown: zombie before gargantuar; lower row breaks ties.
    vases2 = {(1, 5): "gargantuar", (3, 5): "zombie", (2, 5): "zombie"}
    assert decide(vases2) == Move("break", (2, 5))
    assert decide(vases2, [9.0]) == Move("wait")
    # Unrecognised contents behave like unknown (rank 1).
    assert decide({(1, 5): "mystery"}) == Move("break", (1, 5))
    assert decide({(1, 5): "mystery"}, [9.0]) == Move("wait")
    # Gargantuar alone is broken only when no zombie is close.
    assert decide({(4, 5): "gargantuar", (2, 5): "gargantuar"}) == Move("break", (2, 5))
    assert decide({(4, 5): "gargantuar"}, [9.0]) == Move("wait")


def test_lantern_not_used_when_disabled_or_frontier_is_known():
    assert decide({(1, 5): "unknown"}, lantern_ready=False) == Move("break", (1, 5))
    vases = {(1, 5): "plant", (1, 4): "unknown"}
    assert decide(vases, lantern_ready=True) == Move("break", (1, 5))


def test_lantern_reveals_frontier_unknown_at_left_and_right_edges():
    assert decide({(1, 1): "unknown"}, lantern_ready=True) == Move("lantern", (1, 2))
    assert decide({(5, 9): "unknown"}, lantern_ready=True) == Move("lantern", (4, 9))


def test_lantern_maximizes_revealed_count_then_column_then_row():
    trio = {(2, 5): "unknown", (3, 5): "unknown", (4, 5): "unknown"}
    assert decide(trio, lantern_ready=True) == Move("lantern", (3, 6))
    single = {(3, 5): "unknown"}
    assert decide(single, lantern_ready=True) == Move("lantern", (2, 6))
    # Unknown vases behind the frontier still count toward the 3x3 window.
    behind = {(3, 3): "unknown", (3, 5): "unknown"}
    assert decide(behind, lantern_ready=True) == Move("lantern", (2, 4))


def test_lantern_respects_observed_empty_tiles():
    vases = {(3, 5): "unknown"}
    assert decide(vases, lantern_ready=True, empty={(2, 6)}) == Move("lantern", (2, 6))
    assert decide(vases, lantern_ready=True, empty={(2, 5)}) == Move("lantern", (2, 5))
    # No permitted empty cell -> fall back to breaking.
    assert decide(vases, lantern_ready=True, empty=()) == Move("break", (3, 5))
    # An observed "empty" tile that actually holds a vase is never chosen.
    assert decide(vases, lantern_ready=True, empty={(3, 5)}) == Move("break", (3, 5))


def test_lantern_still_used_when_zombies_are_far():
    assert decide({(3, 5): "unknown"}, [4.0], lantern_ready=True) == Move(
        "lantern", (2, 6))


def test_vasebreaker_accepts_iterables_for_zombie_cols_and_empty():
    assert decide({(3, 5): "unknown"}, (x for x in [4.0]), lantern_ready=True) == Move(
        "lantern", (2, 6))
    assert decide({(3, 5): "unknown"}, lantern_ready=True,
                  empty=(cell for cell in [(2, 6)])) == Move("lantern", (2, 6))


# ---------------------------------------------------------------------------
# Minigames: bowling geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs", [
    {"bounce": 0}, {"bounce": 2}, {"bounce": -2},
    {"rows": 1}, {"rows": 0}, {"lane": 0}, {"lane": 6}, {"lane": -1},
])
def test_bowling_trace_validation(kwargs):
    args = {"lane": 1, "bounce": 1}
    args.update(kwargs)
    with pytest.raises(ValueError, match="invalid bowling lane or direction"):
        bowling_trace([], args["lane"], args["bounce"], rows=kwargs.get("rows", 5))


def test_bowling_trace_empty_lawn_has_no_hits():
    assert bowling_trace([], 1, 1) == ()
    assert bowling_trace([], 5, -1) == ()
    assert bowling_trace([], 3, 1, cols=0) == ()


def test_bowling_trace_positive_bounce_chain():
    zombies = {(3, 2), (4, 3), (5, 4), (4, 5), (3, 6), (2, 7), (1, 8)}
    assert bowling_trace(zombies, 3, 1) == ((3, 2), (4, 3), (2, 7), (1, 8))


def test_bowling_trace_negative_bounce_chain():
    zombies = {(3, 2), (2, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8)}
    assert bowling_trace(zombies, 3, -1) == ((3, 2), (2, 3), (4, 7), (5, 8))


def test_bowling_trace_keeps_lane_until_first_hit():
    # Before any impact dr == 0, so edge reflection does not happen yet.
    assert bowling_trace({(4, 2), (5, 3)}, 5, 1) == ((5, 3),)
    assert bowling_trace({(2, 2), (1, 3)}, 1, -1) == ((1, 3),)


def test_bowling_trace_reflects_off_top_and_bottom_edges():
    # First hit at (5,3) sets dr=+1, edge flips it to -1, next hit at (4,4).
    assert bowling_trace({(5, 3), (4, 4)}, 5, 1) == ((5, 3), (4, 4))
    assert bowling_trace({(1, 3), (2, 4)}, 1, -1) == ((1, 3), (2, 4))


def test_bowling_trace_reverses_diagonal_on_every_hit():
    # Hit at (3,2) reverses to -1 (row 4); (4,3) reverses to +1 (row 3).
    zombies = {(3, 2), (4, 3), (3, 4)}
    assert bowling_trace(zombies, 3, 1) == ((3, 2), (4, 3), (3, 4))


def test_bowling_trace_ignores_cells_outside_grid_and_limits_columns():
    zombies = {(3, 1), (3, 10), (0, 3), (6, 3), (3, 5)}
    assert bowling_trace(zombies, 3, 1, cols=5) == ((3, 1), (3, 5))
    assert bowling_trace(zombies, 3, 1, cols=1) == ((3, 1),)


def test_bowling_trace_two_row_board_and_single_column():
    assert bowling_trace({(1, 1)}, 1, -1, rows=2, cols=1) == ((1, 1),)
    assert bowling_trace({(2, 1)}, 1, 1, rows=2, cols=1) == ()
    assert bowling_trace({(1, 1), (2, 2)}, 1, 1, rows=2, cols=2) == ((1, 1), (2, 2))


def test_best_bowling_lane_returns_none_without_hits():
    assert best_bowling_lane([]) is None
    assert best_bowling_lane([(1, 0.4)]) is None  # rounds to column 0 (off-grid)


def test_best_bowling_lane_finds_lane_with_most_hits():
    assert best_bowling_lane([(1, 1)]) == (1, 1)
    assert best_bowling_lane([(5, 1)]) == (5, 1)
    assert best_bowling_lane([(3, 2), (4, 3), (2, 7)]) == (3, 3)


def test_best_bowling_lane_tie_breaks_to_smallest_lane():
    assert best_bowling_lane([(1, 1), (2, 1)]) == (1, 1)
    assert best_bowling_lane([(2, 1), (3, 1)]) == (2, 1)


def test_best_bowling_lane_rounds_fractional_zombie_columns():
    # 2.4 rounds to column 2 (hit after the bounce); 2.6 rounds to column 3.
    assert best_bowling_lane([(1, 1), (2, 2.4)]) == (1, 2)
    assert best_bowling_lane([(1, 1), (2, 2.6)]) == (1, 1)


def test_best_bowling_lane_custom_geometry_and_generator():
    assert best_bowling_lane((c for c in [(1, 1), (2, 2)]), rows=2, cols=3) == (1, 2)
    assert best_bowling_lane([(1, 1), (2, 2)], rows=2, cols=2) == (1, 2)
    assert best_bowling_lane([(2, 5)], rows=2, cols=3) is None


# ---------------------------------------------------------------------------
# Minigames: Bejeweled-style swap / twist search
# ---------------------------------------------------------------------------


def latin_board():
    return [["ABCD"[(r + c) % 4] for c in range(8)] for r in range(5)]


def test_match_search_shape_validation():
    for bad in ([["A"] * 8] * 4, [["A"] * 7] * 5, [["A"] * 8] * 5 + [["A"] * 8]):
        with pytest.raises(ValueError, match="five rows of eight"):
            best_swap(bad)
        with pytest.raises(ValueError, match="five rows of eight"):
            best_twist(bad)


def test_match_search_ignores_pre_existing_matches():
    uniform = [[ch] * 8 for ch in "ABCDE"]
    assert best_swap(uniform) is None
    assert best_twist(uniform) is None


def test_match_search_handles_none_and_empty_cells():
    assert best_swap([[None] * 8 for _ in range(5)]) is None
    assert best_twist([[""] * 8 for _ in range(5)]) is None
    mixed = [[""] * 8 for _ in range(5)]
    assert best_swap(mixed) is None
    assert best_twist(mixed) is None


def test_best_swap_finds_horizontal_swap():
    board = latin_board()
    board[0][0], board[0][1], board[0][2], board[0][3] = "X", "Y", "X", "X"
    snapshot = [row[:] for row in board]
    assert best_swap(board) == ((1, 1), (1, 2))
    # Pure twist board has no single swap that creates a match.
    assert best_swap(board) is not None
    assert board == snapshot


def test_best_swap_finds_vertical_swap():
    board = latin_board()
    board[0][0], board[1][0], board[2][0], board[3][0] = "X", "Y", "X", "X"
    assert best_swap(board) == ((1, 1), (2, 1))


def test_best_twist_finds_clockwise_rotation_creating_column_match():
    board = latin_board()
    board[0][0], board[0][1], board[1][1], board[1][0], board[2][1] = (
        "X", "X", "Y", "Z", "X")
    snapshot = [row[:] for row in board]
    assert best_swap(board) is None
    assert best_twist(board) == (1, 1)
    assert board == snapshot


def test_best_twist_prefers_first_cell_in_scan_order_on_tie():
    board = latin_board()
    board[0][0], board[0][1], board[1][1], board[1][0], board[2][1] = (
        "X", "X", "Y", "Z", "X")
    board[2][5], board[2][6], board[3][6], board[3][5], board[4][6] = (
        "X", "X", "Y", "Z", "X")
    assert best_twist(board) == (1, 1)


def test_match_search_accepts_tuple_rows():
    board = tuple(tuple(row) for row in latin_board())
    assert best_swap(board) is None
    assert best_twist(board) is None


def test_match_search_ignores_identical_swap_and_borders():
    board = latin_board()
    # No crash at the bottom-right corner; nothing creates a match.
    assert best_swap(board) is None
    assert best_twist(board) is None


# ---------------------------------------------------------------------------
# Minigames: whack-a-mole frame differencing on synthetic 1280x720 BGR frames
# ---------------------------------------------------------------------------


def black_frame():
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def frame_with_blobs(*blobs):
    frame = black_frame()
    for y, x, h, w in blobs:
        frame[y:y + h, x:x + w] = 255
    return frame


def test_whack_targets_identical_frames_return_nothing():
    prev = black_frame()
    assert whack_targets(prev, prev.copy()) == []


def test_whack_targets_single_blob_center():
    prev = black_frame()
    frame = frame_with_blobs((100, 200, 20, 20))
    assert whack_targets(prev, frame) == [(210, 110)]


def test_whack_targets_ranks_largest_changed_regions_first():
    prev = black_frame()
    frame = frame_with_blobs((100, 200, 20, 20), (300, 500, 10, 10),
                             (500, 700, 4, 4))
    assert whack_targets(prev, frame) == [(210, 110), (504, 304)]


def test_whack_targets_min_area_boundary():
    prev = black_frame()
    assert whack_targets(prev, frame_with_blobs((100, 200, 7, 7))) == []
    assert whack_targets(prev, frame_with_blobs((100, 200, 8, 8))) == [(204, 104)]
    assert whack_targets(prev, frame_with_blobs((100, 200, 20, 20)),
                         min_area=401) == []
    assert whack_targets(prev, frame_with_blobs((100, 200, 20, 20)),
                         min_area=400) == [(210, 110)]


def test_whack_targets_threshold_boundary():
    prev = black_frame()
    frame = black_frame()
    frame[100:120, 200:220] = 28
    assert whack_targets(prev, frame) == []
    frame[100:120, 200:220] = 29
    assert whack_targets(prev, frame) == [(210, 110)]
    # Custom threshold: 150 is below 200, 255 is above.
    frame2 = black_frame()
    frame2[100:120, 200:220] = 150
    assert whack_targets(prev, frame2, threshold=200) == []
    frame2[100:120, 200:220] = 255
    assert whack_targets(prev, frame2, threshold=200) == [(210, 110)]


def test_whack_targets_roi_offsets_and_filters():
    prev = black_frame()
    frame = frame_with_blobs((100, 200, 20, 20), (600, 1000, 20, 20))
    # Only the first blob is inside the ROI.
    assert whack_targets(prev, frame, roi=(100, 50, 400, 300)) == [(210, 110)]
    # Edge-aligned ROI covering the whole frame is valid.
    assert whack_targets(prev, frame, roi=(0, 0, 1280, 720)) == [(210, 110), (1010, 610)]
    assert whack_targets(prev, frame, roi=(1000, 600, 280, 120)) == [(1010, 610)]


@pytest.mark.parametrize("roi", [
    (-1, 0, 100, 100),
    (0, -1, 100, 100),
    (0, 0, 0, 100),
    (0, 0, 100, 0),
    (0, 0, -10, 100),
    (0, 0, 100, -10),
    (1200, 0, 100, 100),
    (0, 680, 100, 100),
])
def test_whack_targets_rejects_invalid_roi(roi):
    with pytest.raises(ValueError, match="ROI outside frame"):
        whack_targets(black_frame(), black_frame(), roi=roi)


def test_whack_targets_skips_scene_wide_transitions():
    prev = black_frame()
    full = black_frame()
    full[100:200, 200:300] = 255  # entire 100x100 ROI changed -> > 50%
    assert whack_targets(prev, full, roi=(200, 100, 100, 100)) == []
    # Exactly 50% changed is not treated as a scene transition.
    half = black_frame()
    half[100:200, 200:250] = 255
    assert whack_targets(prev, half, roi=(200, 100, 100, 100)) == [(224, 150)]
    # 51% crosses the cutoff.
    over = black_frame()
    over[100:200, 200:251] = 255
    assert whack_targets(prev, over, roi=(200, 100, 100, 100)) == []
    # Default ROI (whole frame): a small blob is far below 50%.
    assert whack_targets(prev, frame_with_blobs((100, 200, 20, 20))) == [(210, 110)]


def test_whack_targets_grayscale_frames():
    prev = np.zeros((720, 1280), dtype=np.uint8)
    frame = prev.copy()
    frame[100:120, 200:220] = 255
    assert whack_targets(prev, frame) == [(210, 110)]


def test_whack_targets_validates_shapes_and_dimensions():
    prev = black_frame()
    with pytest.raises(ValueError, match="identical in shape"):
        whack_targets(prev, black_frame()[:719])
    with pytest.raises(ValueError, match="identical in shape"):
        whack_targets(prev, np.zeros((720, 1280), dtype=np.uint8))
    with pytest.raises(ValueError, match="identical in shape"):
        whack_targets(np.zeros((1, 720, 1280, 3), np.uint8),
                      np.zeros((1, 720, 1280, 3), np.uint8))
    with pytest.raises(ValueError, match="identical in shape"):
        whack_targets(np.zeros((720,), np.uint8), np.zeros((720,), np.uint8))


def test_whack_targets_detects_colour_change_via_grayscale_difference():
    prev = black_frame()
    dim = black_frame()
    dim[100:120, 200:220] = (10, 10, 10)  # gray ~10 < 28
    assert whack_targets(prev, dim) == []
    red = black_frame()
    red[100:120, 200:220] = (0, 0, 255)  # gray ~76 >= 28
    assert whack_targets(prev, red) == [(210, 110)]
    blue = black_frame()
    blue[100:120, 200:220] = (255, 0, 0)  # gray ~29 >= 28
    assert whack_targets(prev, blue) == [(210, 110)]


def test_whack_targets_does_not_mutate_inputs():
    prev = black_frame()
    frame = frame_with_blobs((100, 200, 20, 20))
    prev_copy, frame_copy = prev.copy(), frame.copy()
    whack_targets(prev, frame)
    assert np.array_equal(prev, prev_copy)
    assert np.array_equal(frame, frame_copy)


# ---------------------------------------------------------------------------
# Minigames: Seeing Stars placement priority
# ---------------------------------------------------------------------------


def test_seeing_stars_returns_none_when_nothing_missing():
    assert seeing_stars([], []) is None
    assert seeing_stars([], [(1, 1)]) is None
    assert seeing_stars([(1, 1), (2, 2)], [(1, 1), (2, 2)]) is None
    assert seeing_stars([(1, 1)], [(1, 1), (5, 9)]) is None


def test_seeing_stars_single_missing_cell():
    assert seeing_stars([(4, 6)], []) == (4, 6)
    assert seeing_stars([(4, 6), (1, 1)], [(1, 1)]) == (4, 6)


def test_seeing_stars_maximizes_lane_coverage():
    all_cells = {(r, c) for r in range(1, 6) for c in range(1, 10)}
    assert seeing_stars(all_cells, set()) == (3, 7)
    # (3,7) is already occupied -> next-best coverage cell wins.
    best_remaining = seeing_stars(all_cells, {(3, 7)})
    assert best_remaining in {(2, 6), (2, 7), (3, 6), (4, 6), (4, 7)}


def test_seeing_stars_tie_breaks_by_row_distance_then_col_then_row():
    # Same coverage: closer to the middle row (row 3) wins.
    assert seeing_stars({(2, 7), (4, 7)}, set()) == (2, 7)
    assert seeing_stars({(2, 7), (3, 6)}, set()) == (3, 6)
    # Same coverage and distance: smaller column wins.
    assert seeing_stars({(2, 6), (2, 7)}, set()) == (2, 6)


def test_seeing_stars_accepts_generators_and_ignores_extra_occupied():
    required = (cell for cell in [(2, 6), (2, 7)])
    occupied = (cell for cell in [(3, 3)])
    assert seeing_stars(required, occupied) == (2, 6)
