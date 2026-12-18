"""Healthy Starting 5 selection, regular rotation builder, and injury minute redistribution."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .models import CoachTactics, PlayerProfile

POSITIONS = ("PG", "SG", "SF", "PF", "C")

# Positional compatibility score for filling a starting slot
POS_COMPAT: Dict[str, Dict[str, float]] = {
    "PG": {"PG": 1.00, "SG": 0.65, "SF": 0.25, "PF": 0.05, "C": 0.00},
    "SG": {"PG": 0.68, "SG": 1.00, "SF": 0.70, "PF": 0.15, "C": 0.00},
    "SF": {"PG": 0.20, "SG": 0.72, "SF": 1.00, "PF": 0.72, "C": 0.12},
    "PF": {"PG": 0.05, "SG": 0.18, "SF": 0.70, "PF": 1.00, "C": 0.72},
    "C":  {"PG": 0.00, "SG": 0.02, "SF": 0.12, "PF": 0.68, "C": 1.00},
}


@dataclass
class RotationPlan:
    """Resolved Starting 5, regular rotation (8-10 players), emergency bench, and target minutes."""

    team: str
    starters: List[PlayerProfile]                # Exactly 5 players ordered [PG, SG, SF, PF, C]
    bench_rotation: List[PlayerProfile]          # Primary bench rotation players (3-5 players)
    deep_bench: List[PlayerProfile]              # Emergency / garbage-time reserves
    target_minutes: Dict[str, float]             # player_id -> target minutes (sums to 240.0)
    out_players: List[PlayerProfile]             # Unavailable / injured players excluded
    active_players: List[PlayerProfile]          # All dressed players (starters + bench + deep)

    def summary_rows(self) -> List[Dict[str, Any]]:
        rows = []
        starter_ids = {p.player_id for p in self.starters}
        for idx, p in enumerate(self.starters + self.bench_rotation):
            role = f"首发 {POSITIONS[idx]}" if idx < 5 else f"轮换替补 #{idx - 4}"
            rows.append(
                {
                    "player_id": p.player_id,
                    "name": p.name,
                    "pos": p.position,
                    "role": role,
                    "is_starter": p.player_id in starter_ids,
                    "ovr": p.ovr,
                    "target_min": round(self.target_minutes.get(p.player_id, 0.0), 1),
                    "injury_status": p.injury_status,
                    "play_prob": p.play_prob,
                    "recent_form_off": p.recent_form_off,
                }
            )
        return rows


def build_rotation_plan(
    roster: List[PlayerProfile],
    coach: CoachTactics,
    rng: Optional[random.Random] = None,
    deterministic: bool = True,
    forced_starter_ids: Optional[List[str]] = None,
    forced_active_ids: Optional[set[str]] = None,
) -> RotationPlan:
    """Resolve Starting 5 and regular rotation with realistic positional fit & injury redistribution.

    - If `deterministic=True`: players with `play_prob >= 0.45` dress (used for display / median run).
    - If `deterministic=False`: each player dresses stochastically according to `play_prob` (Monte Carlo!).
    - If `forced_starter_ids` / `forced_active_ids` are supplied (e.g. walk-forward backtesting with known
      pre-game confirmed active rosters), respects those cleanly without leaking stats.
    """
    available: List[PlayerProfile] = []
    out_list: List[PlayerProfile] = []

    for p in roster:
        if forced_active_ids is not None:
            if p.player_id in forced_active_ids:
                available.append(p)
            else:
                out_list.append(p)
            continue

        if deterministic:
            if p.play_prob >= 0.45:
                available.append(p)
            else:
                out_list.append(p)
        else:
            if p.play_prob >= 0.999:
                available.append(p)
            elif p.play_prob <= 0.001:
                out_list.append(p)
            else:
                u = rng.random() if rng else random.random()
                if u < p.play_prob:
                    available.append(p)
                else:
                    out_list.append(p)

    # Safety fallback: guarantee at least 8 dressed players
    if len(available) < 8:
        out_sorted = sorted(out_list, key=lambda x: (-x.play_prob, -x.ovr))
        while len(available) < 8 and out_sorted:
            available.append(out_sorted.pop(0))

    # Score every available player for Starting 5 priority
    def _starter_score(p: PlayerProfile) -> float:
        start_ratio = (p.games_started / max(1, p.games_played)) if p.games_played > 0 else 0.0
        depth_bonus = 24.0 if p.depth_rank == 1 else (8.0 if p.depth_rank == 2 else 0.0)
        recent_start_bonus = p.recent_starts_l5 * 7.5
        return (
            recent_start_bonus
            + depth_bonus
            + start_ratio * 22.0
            + p.mpg * 0.95
            + (p.ovr - 70) * 1.15
            + (p.recent_mpg - p.mpg) * 0.35
        )

    # Pick Starting 5 across [PG, SG, SF, PF, C]
    starters: List[PlayerProfile] = []
    used_ids: set[str] = set()

    if forced_starter_ids:
        id_map = {p.player_id: p for p in available}
        for fid in forced_starter_ids[:5]:
            if fid in id_map and fid not in used_ids:
                starters.append(id_map[fid])
                used_ids.add(fid)

    # Fill remaining starting slots with positional balance
    if len(starters) < 5:
        # Order positions hardest-to-fill first (C, PG, PF, SG, SF) then reorder to [PG..C]
        slot_picks: Dict[str, PlayerProfile] = {}
        already = list(starters)
        for p in already:
            if p.position not in slot_picks:
                slot_picks[p.position] = p
            else:
                for pos in POSITIONS:
                    if pos not in slot_picks:
                        slot_picks[pos] = p
                        break

        fill_order = ("C", "PG", "PF", "SG", "SF")
        for slot in fill_order:
            if slot in slot_picks:
                continue
            candidates = [p for p in available if p.player_id not in used_ids]
            if not candidates:
                break
            best = max(
                candidates,
                key=lambda p: _starter_score(p) * (0.45 + 0.55 * POS_COMPAT[slot].get(p.position, 0.25))
                + 18.0 * POS_COMPAT[slot].get(p.position, 0.25),
            )
            slot_picks[slot] = best
            used_ids.add(best.player_id)

        starters = [slot_picks[pos] for pos in POSITIONS if pos in slot_picks]

    # Sort remaining players for bench rotation
    remaining = [p for p in available if p.player_id not in used_ids]
    remaining.sort(
        key=lambda p: (
            p.recent_mpg * 0.55 + p.mpg * 0.45 + (p.ovr - 70) * 0.9 + (8.0 if p.depth_rank <= 2 else 0.0)
        ),
        reverse=True,
    )

    rot_bench_count = max(3, min(6, coach.rotation_size - 5))
    bench_rotation = remaining[:rot_bench_count]
    deep_bench = remaining[rot_bench_count : rot_bench_count + 4]

    # Allocate target minutes summing to 240.0
    raw_mins: Dict[str, float] = {}
    for p in starters:
        base_m = max(25.0, min(37.5, 0.55 * p.recent_mpg + 0.45 * p.mpg if p.recent_games_n >= 3 else p.mpg))
        # Promoted backup starter gets bumped into starter minutes (26-31 min)
        if base_m < 26.0:
            base_m = 26.0 + max(0.0, (p.ovr - 73) * 0.45)
        raw_mins[p.player_id] = base_m * coach.starter_min_load * (0.94 + 0.06 * p.health_factor)

    for idx, p in enumerate(bench_rotation):
        base_m = max(9.0, min(26.0, 0.55 * p.recent_mpg + 0.45 * p.mpg if p.recent_games_n >= 3 else p.mpg))
        # Decay by bench depth if raw mpg is stale
        cap_by_rank = max(11.0, 26.0 - idx * 3.2)
        raw_mins[p.player_id] = min(base_m, cap_by_rank) * (0.94 + 0.06 * p.health_factor)

    # Normalize rotation minutes to 240.0 while respecting realistic min/max bounds
    rot_players = starters + bench_rotation
    starter_ids = {p.player_id for p in starters}
    total_raw = sum(raw_mins.values()) or 240.0
    scale = 240.0 / total_raw
    target_minutes: Dict[str, float] = {}
    for p in rot_players:
        m = raw_mins[p.player_id] * scale
        if p.player_id in starter_ids:
            m = max(23.0, min(39.0, m))
        else:
            m = max(6.0, min(28.0, m))
        target_minutes[p.player_id] = m

    # Final exact renormalization to 240.0
    s2 = sum(target_minutes.values()) or 240.0
    for pid in target_minutes:
        target_minutes[pid] = round(target_minutes[pid] * (240.0 / s2), 2)

    for p in deep_bench:
        target_minutes[p.player_id] = 0.0

    return RotationPlan(
        team=coach.team,
        starters=starters,
        bench_rotation=bench_rotation,
        deep_bench=deep_bench,
        target_minutes=target_minutes,
        out_players=out_list,
        active_players=starters + bench_rotation + deep_bench,
    )
