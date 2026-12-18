"""Team tactical styles, NBA head coach playbooks, tactical matchup matrix, and referee officiating engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .config import (
    CANONICAL_TEAMS,
    TEAM_ALTITUDE_FT,
    TEAM_FULL_NAMES,
    normalize_player_name,
)
from .models import CoachTactics, RefereeCrew, RefereeProfile, TeamProfile

# Coach Tactical Knowledge Base keyed by normalized coach name.
# Automatically blended with each team's live 2026-27 empirical offensive/defensive tendencies!
COACH_BLUEPRINTS: Dict[str, Dict[str, Any]] = {
    "joe mazzulla": {
        "off_style_label": "5-Out 空间三分体系 (Mazulla 5-Out Spacing)",
        "play_pnr": 0.22, "play_motion": 0.20, "play_drive_kick": 0.28, "play_transition": 0.14, "play_iso": 0.12, "play_post_hub": 0.04,
        "def_scheme": "switch", "def_scheme_alt": "drop",
        "three_point_emphasis": 1.16, "orb_crash_rate": 0.98, "transition_push": 1.02,
        "rotation_size": 9, "starter_min_load": 1.03, "stagger_stars": True, "coach_iq_rating": 90,
    },
    "mark daigneault": {
        "off_style_label": "5-Out 突破分球 + 全场压迫反击 (5-Out Drive & Kick)",
        "play_pnr": 0.23, "play_motion": 0.19, "play_drive_kick": 0.27, "play_transition": 0.17, "play_iso": 0.10, "play_post_hub": 0.04,
        "def_scheme": "aggressive_deny", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.06, "orb_crash_rate": 0.94, "transition_push": 1.10,
        "rotation_size": 10, "starter_min_load": 0.96, "stagger_stars": True, "coach_iq_rating": 93,
    },
    "steve kerr": {
        "off_style_label": "传切跑动 + 无球掩护体系 (Motion Split-Action)",
        "play_pnr": 0.14, "play_motion": 0.38, "play_drive_kick": 0.18, "play_transition": 0.17, "play_iso": 0.05, "play_post_hub": 0.08,
        "def_scheme": "switch", "def_scheme_alt": "zone_pack",
        "three_point_emphasis": 1.12, "orb_crash_rate": 0.96, "transition_push": 1.08,
        "rotation_size": 10, "starter_min_load": 0.94, "stagger_stars": True, "coach_iq_rating": 91,
    },
    "erik spoelstra": {
        "off_style_label": "纪律化传切 + 灵活联防变阵 (Heat Motion & Zone)",
        "play_pnr": 0.22, "play_motion": 0.26, "play_drive_kick": 0.20, "play_transition": 0.12, "play_iso": 0.09, "play_post_hub": 0.11,
        "def_scheme": "zone_pack", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.02, "orb_crash_rate": 0.97, "transition_push": 0.95,
        "rotation_size": 9, "starter_min_load": 1.01, "stagger_stars": True, "coach_iq_rating": 94,
    },
    "rick carlisle": {
        "off_style_label": "极速早攻 + 挡拆空间流 (High-Tempo Early Offense)",
        "play_pnr": 0.28, "play_motion": 0.20, "play_drive_kick": 0.20, "play_transition": 0.22, "play_iso": 0.06, "play_post_hub": 0.04,
        "def_scheme": "aggressive_deny", "def_scheme_alt": "drop",
        "three_point_emphasis": 1.04, "orb_crash_rate": 0.95, "transition_push": 1.15,
        "rotation_size": 10, "starter_min_load": 0.96, "stagger_stars": True, "coach_iq_rating": 88,
    },
    "jj redick": {
        "off_style_label": "持球核心挡拆 + 空间无球切入 (Spread PnR & Cut)",
        "play_pnr": 0.30, "play_motion": 0.21, "play_drive_kick": 0.21, "play_transition": 0.14, "play_iso": 0.10, "play_post_hub": 0.04,
        "def_scheme": "switch", "def_scheme_alt": "drop",
        "three_point_emphasis": 1.07, "orb_crash_rate": 0.98, "transition_push": 1.02,
        "rotation_size": 9, "starter_min_load": 1.03, "stagger_stars": True, "coach_iq_rating": 84,
    },
    "kenny atkinson": {
        "off_style_label": "快节奏空间转移 + 双塔挡拆 (Pace & Space Motion)",
        "play_pnr": 0.26, "play_motion": 0.24, "play_drive_kick": 0.22, "play_transition": 0.16, "play_iso": 0.07, "play_post_hub": 0.05,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.08, "orb_crash_rate": 1.02, "transition_push": 1.06,
        "rotation_size": 10, "starter_min_load": 0.96, "stagger_stars": True, "coach_iq_rating": 89,
    },
    "chris finch": {
        "off_style_label": "自由流动进攻 + 护筐沉退防守 (Flow Offense & Drop)",
        "play_pnr": 0.24, "play_motion": 0.21, "play_drive_kick": 0.22, "play_transition": 0.14, "play_iso": 0.12, "play_post_hub": 0.07,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.05, "orb_crash_rate": 1.01, "transition_push": 1.00,
        "rotation_size": 8, "starter_min_load": 1.05, "stagger_stars": True, "coach_iq_rating": 86,
    },
    "ime udoka": {
        "off_style_label": "身体对抗冲击篮板 + 无限换防 (Physical Crash & Switch)",
        "play_pnr": 0.22, "play_motion": 0.16, "play_drive_kick": 0.21, "play_transition": 0.16, "play_iso": 0.11, "play_post_hub": 0.14,
        "def_scheme": "switch", "def_scheme_alt": "aggressive_deny",
        "three_point_emphasis": 0.96, "orb_crash_rate": 1.14, "transition_push": 1.04,
        "rotation_size": 9, "starter_min_load": 1.03, "stagger_stars": True, "coach_iq_rating": 88,
    },
    "jamahl mosley": {
        "off_style_label": "高大锋线冲击禁区 + 窒息换防 (Length & Physical D)",
        "play_pnr": 0.22, "play_motion": 0.18, "play_drive_kick": 0.24, "play_transition": 0.14, "play_iso": 0.12, "play_post_hub": 0.10,
        "def_scheme": "switch", "def_scheme_alt": "blitz",
        "three_point_emphasis": 0.94, "orb_crash_rate": 1.06, "transition_push": 0.98,
        "rotation_size": 9, "starter_min_load": 1.01, "stagger_stars": True, "coach_iq_rating": 85,
    },
    "david adelman": {
        "off_style_label": "高位中锋策应 + 手递手切入 (High-Post Hub & DHO)",
        "play_pnr": 0.24, "play_motion": 0.24, "play_drive_kick": 0.14, "play_transition": 0.15, "play_iso": 0.05, "play_post_hub": 0.18,
        "def_scheme": "drop", "def_scheme_alt": "blitz",
        "three_point_emphasis": 0.97, "orb_crash_rate": 1.05, "transition_push": 1.04,
        "rotation_size": 8, "starter_min_load": 1.06, "stagger_stars": True, "coach_iq_rating": 85,
    },
    "michael malone": {
        "off_style_label": "高位中锋策应 + 双人挡拆 (Two-Man Game & Hub)",
        "play_pnr": 0.25, "play_motion": 0.23, "play_drive_kick": 0.14, "play_transition": 0.15, "play_iso": 0.05, "play_post_hub": 0.18,
        "def_scheme": "drop", "def_scheme_alt": "blitz",
        "three_point_emphasis": 0.96, "orb_crash_rate": 1.05, "transition_push": 1.04,
        "rotation_size": 8, "starter_min_load": 1.06, "stagger_stars": True, "coach_iq_rating": 86,
    },
    "tom thibodeau": {
        "off_style_label": "铁血主力长轮换 + 持球挡拆单打 (Heavy-Minute PnR & Iso)",
        "play_pnr": 0.28, "play_motion": 0.16, "play_drive_kick": 0.19, "play_transition": 0.11, "play_iso": 0.16, "play_post_hub": 0.10,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 0.99, "orb_crash_rate": 1.12, "transition_push": 0.92,
        "rotation_size": 8, "starter_min_load": 1.12, "stagger_stars": True, "coach_iq_rating": 85,
    },
    "mike brown": {
        "off_style_label": "高速手递手传切 (High-Tempo DHO Motion)",
        "play_pnr": 0.24, "play_motion": 0.26, "play_drive_kick": 0.20, "play_transition": 0.17, "play_iso": 0.06, "play_post_hub": 0.07,
        "def_scheme": "switch", "def_scheme_alt": "drop",
        "three_point_emphasis": 1.05, "orb_crash_rate": 1.02, "transition_push": 1.06,
        "rotation_size": 9, "starter_min_load": 1.02, "stagger_stars": True, "coach_iq_rating": 84,
    },
    "jason kidd": {
        "off_style_label": "挡拆外弹 + 空接护筐沉退 (PnR Lob & Corner 3)",
        "play_pnr": 0.30, "play_motion": 0.16, "play_drive_kick": 0.22, "play_transition": 0.15, "play_iso": 0.12, "play_post_hub": 0.05,
        "def_scheme": "drop", "def_scheme_alt": "zone_pack",
        "three_point_emphasis": 1.02, "orb_crash_rate": 1.03, "transition_push": 1.03,
        "rotation_size": 9, "starter_min_load": 1.02, "stagger_stars": True, "coach_iq_rating": 83,
    },
    "nick nurse": {
        "off_style_label": "多变夹击联防 + 核心持球创造 (Aggressive Blitz & Box-and-1)",
        "play_pnr": 0.26, "play_motion": 0.19, "play_drive_kick": 0.20, "play_transition": 0.14, "play_iso": 0.12, "play_post_hub": 0.09,
        "def_scheme": "blitz", "def_scheme_alt": "zone_pack",
        "three_point_emphasis": 1.03, "orb_crash_rate": 1.02, "transition_push": 1.01,
        "rotation_size": 9, "starter_min_load": 1.04, "stagger_stars": True, "coach_iq_rating": 86,
    },
    "tyronn lue": {
        "off_style_label": "点名单打 + 精密临场换防 (Mismatch Iso & Matchup Switching)",
        "play_pnr": 0.27, "play_motion": 0.18, "play_drive_kick": 0.20, "play_transition": 0.12, "play_iso": 0.15, "play_post_hub": 0.08,
        "def_scheme": "switch", "def_scheme_alt": "zone_pack",
        "three_point_emphasis": 1.02, "orb_crash_rate": 0.99, "transition_push": 0.96,
        "rotation_size": 9, "starter_min_load": 1.02, "stagger_stars": True, "coach_iq_rating": 88,
    },
    "doc rivers": {
        "off_style_label": "球星双人挡拆 + 沉退护筐 (Star PnR & Drop)",
        "play_pnr": 0.28, "play_motion": 0.17, "play_drive_kick": 0.21, "play_transition": 0.14, "play_iso": 0.12, "play_post_hub": 0.08,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.04, "orb_crash_rate": 0.95, "transition_push": 1.01,
        "rotation_size": 9, "starter_min_load": 1.03, "stagger_stars": True, "coach_iq_rating": 79,
    },
    "quin snyder": {
        "off_style_label": "高位连续挡拆 + 极速节奏 (High PnR & Pace)",
        "play_pnr": 0.32, "play_motion": 0.20, "play_drive_kick": 0.20, "play_transition": 0.17, "play_iso": 0.07, "play_post_hub": 0.04,
        "def_scheme": "drop", "def_scheme_alt": "blitz",
        "three_point_emphasis": 1.06, "orb_crash_rate": 1.03, "transition_push": 1.08,
        "rotation_size": 9, "starter_min_load": 1.00, "stagger_stars": True, "coach_iq_rating": 83,
    },
    "mitch johnson": {
        "off_style_label": "马刺团队传导 + 超级护筐沉退 (Spurs Motion & Rim Funnel)",
        "play_pnr": 0.24, "play_motion": 0.27, "play_drive_kick": 0.20, "play_transition": 0.15, "play_iso": 0.06, "play_post_hub": 0.08,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.04, "orb_crash_rate": 1.00, "transition_push": 1.03,
        "rotation_size": 10, "starter_min_load": 0.97, "stagger_stars": True, "coach_iq_rating": 83,
    },
    "jb bickerstaff": {
        "off_style_label": "强硬防守反击 + 挡拆突破 (Physical Defense & PnR)",
        "play_pnr": 0.27, "play_motion": 0.19, "play_drive_kick": 0.22, "play_transition": 0.16, "play_iso": 0.09, "play_post_hub": 0.07,
        "def_scheme": "drop", "def_scheme_alt": "aggressive_deny",
        "three_point_emphasis": 0.98, "orb_crash_rate": 1.06, "transition_push": 1.04,
        "rotation_size": 9, "starter_min_load": 1.02, "stagger_stars": True, "coach_iq_rating": 83,
    },
    "tuomas iisalo": {
        "off_style_label": "欧洲高速无挡拆轮转体系 (Iisalo Fast-Pace Cut & Wheel)",
        "play_pnr": 0.18, "play_motion": 0.30, "play_drive_kick": 0.24, "play_transition": 0.20, "play_iso": 0.05, "play_post_hub": 0.03,
        "def_scheme": "aggressive_deny", "def_scheme_alt": "blitz",
        "three_point_emphasis": 1.04, "orb_crash_rate": 1.08, "transition_push": 1.14,
        "rotation_size": 10, "starter_min_load": 0.94, "stagger_stars": True, "coach_iq_rating": 85,
    },
    "jordi fernandez": {
        "off_style_label": "现代空间传导 + 积极夹击外线 (Modern Spacing & Blitz)",
        "play_pnr": 0.25, "play_motion": 0.24, "play_drive_kick": 0.22, "play_transition": 0.15, "play_iso": 0.08, "play_post_hub": 0.06,
        "def_scheme": "blitz", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.07, "orb_crash_rate": 1.00, "transition_push": 1.02,
        "rotation_size": 10, "starter_min_load": 0.98, "stagger_stars": True, "coach_iq_rating": 82,
    },
    "darko rajakovic": {
        "off_style_label": "0.5秒快速决策传切 + 全场压迫 (0.5-Second Motion & Pressure)",
        "play_pnr": 0.21, "play_motion": 0.28, "play_drive_kick": 0.21, "play_transition": 0.18, "play_iso": 0.06, "play_post_hub": 0.06,
        "def_scheme": "aggressive_deny", "def_scheme_alt": "blitz",
        "three_point_emphasis": 0.99, "orb_crash_rate": 1.06, "transition_push": 1.08,
        "rotation_size": 10, "starter_min_load": 0.98, "stagger_stars": True, "coach_iq_rating": 81,
    },
    "billy donovan": {
        "off_style_label": "快节奏三分转换 + 收缩防守 (Pace & 3PT Transition)",
        "play_pnr": 0.24, "play_motion": 0.22, "play_drive_kick": 0.23, "play_transition": 0.19, "play_iso": 0.07, "play_post_hub": 0.05,
        "def_scheme": "drop", "def_scheme_alt": "zone_pack",
        "three_point_emphasis": 1.07, "orb_crash_rate": 0.97, "transition_push": 1.10,
        "rotation_size": 10, "starter_min_load": 0.99, "stagger_stars": True, "coach_iq_rating": 80,
    },
    "will hardy": {
        "off_style_label": "高位手递手 + 空间无球掩护 (Motion & DHO Spacing)",
        "play_pnr": 0.24, "play_motion": 0.26, "play_drive_kick": 0.20, "play_transition": 0.16, "play_iso": 0.07, "play_post_hub": 0.07,
        "def_scheme": "drop", "def_scheme_alt": "zone_pack",
        "three_point_emphasis": 1.05, "orb_crash_rate": 1.04, "transition_push": 1.04,
        "rotation_size": 10, "starter_min_load": 0.96, "stagger_stars": True, "coach_iq_rating": 82,
    },
    "charles lee": {
        "off_style_label": "马祖拉系 5-Out 大量三分 + 换防 (5-Out High-3PA)",
        "play_pnr": 0.24, "play_motion": 0.20, "play_drive_kick": 0.26, "play_transition": 0.16, "play_iso": 0.09, "play_post_hub": 0.05,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.11, "orb_crash_rate": 1.03, "transition_push": 1.04,
        "rotation_size": 10, "starter_min_load": 0.98, "stagger_stars": True, "coach_iq_rating": 80,
    },
    "chauncey billups": {
        "off_style_label": "持球突破冲击 + 积极换防压迫 (Drive & Aggressive Switch)",
        "play_pnr": 0.25, "play_motion": 0.18, "play_drive_kick": 0.23, "play_transition": 0.17, "play_iso": 0.10, "play_post_hub": 0.07,
        "def_scheme": "switch", "def_scheme_alt": "aggressive_deny",
        "three_point_emphasis": 1.00, "orb_crash_rate": 1.06, "transition_push": 1.05,
        "rotation_size": 9, "starter_min_load": 1.00, "stagger_stars": True, "coach_iq_rating": 78,
    },
    "brian keefe": {
        "off_style_label": "年轻快速转换 + 空间培养体系 (Fast Pace Development)",
        "play_pnr": 0.24, "play_motion": 0.22, "play_drive_kick": 0.22, "play_transition": 0.19, "play_iso": 0.08, "play_post_hub": 0.05,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.04, "orb_crash_rate": 0.99, "transition_push": 1.09,
        "rotation_size": 10, "starter_min_load": 0.95, "stagger_stars": True, "coach_iq_rating": 77,
    },
    "micah nori": {
        "off_style_label": "高速转换空间 + 沉退护筐体系 (Fast Spacing & Drop)",
        "play_pnr": 0.25, "play_motion": 0.21, "play_drive_kick": 0.24, "play_transition": 0.18, "play_iso": 0.07, "play_post_hub": 0.05,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.06, "orb_crash_rate": 1.04, "transition_push": 1.08,
        "rotation_size": 9, "starter_min_load": 1.01, "stagger_stars": True, "coach_iq_rating": 83,
    },
    "dusty may": {
        "off_style_label": "快节奏流动转换 + 外线夹击 (Up-Tempo Flow & Blitz)",
        "play_pnr": 0.26, "play_motion": 0.22, "play_drive_kick": 0.22, "play_transition": 0.19, "play_iso": 0.07, "play_post_hub": 0.04,
        "def_scheme": "blitz", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.05, "orb_crash_rate": 1.02, "transition_push": 1.10,
        "rotation_size": 9, "starter_min_load": 1.01, "stagger_stars": True, "coach_iq_rating": 82,
    },
    "sean sweeney": {
        "off_style_label": "强硬防守反击 + 锋线空间挡拆 (Physical Defense & Spacing)",
        "play_pnr": 0.24, "play_motion": 0.20, "play_drive_kick": 0.24, "play_transition": 0.14, "play_iso": 0.10, "play_post_hub": 0.08,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.03, "orb_crash_rate": 1.05, "transition_push": 0.99,
        "rotation_size": 9, "starter_min_load": 1.02, "stagger_stars": True, "coach_iq_rating": 83,
    },
    "jordan ott": {
        "off_style_label": "均衡持球挡拆 + 外线压迫追防 (Balanced PnR & Deny)",
        "play_pnr": 0.27, "play_motion": 0.21, "play_drive_kick": 0.21, "play_transition": 0.15, "play_iso": 0.10, "play_post_hub": 0.06,
        "def_scheme": "aggressive_deny", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.04, "orb_crash_rate": 0.99, "transition_push": 1.02,
        "rotation_size": 9, "starter_min_load": 1.02, "stagger_stars": True, "coach_iq_rating": 81,
    },
    "tiago splitter": {
        "off_style_label": "马刺系快节奏传导 + 无限换防 (Spurs-Tree Pace & Switch)",
        "play_pnr": 0.23, "play_motion": 0.25, "play_drive_kick": 0.24, "play_transition": 0.18, "play_iso": 0.05, "play_post_hub": 0.05,
        "def_scheme": "switch", "def_scheme_alt": "drop",
        "three_point_emphasis": 1.07, "orb_crash_rate": 0.98, "transition_push": 1.09,
        "rotation_size": 10, "starter_min_load": 0.97, "stagger_stars": True, "coach_iq_rating": 81,
    },
    "adam caporn": {
        "off_style_label": "均衡现代挡拆 + 双大个护筐沉退 (Modern PnR & Rim Drop)",
        "play_pnr": 0.26, "play_motion": 0.20, "play_drive_kick": 0.21, "play_transition": 0.16, "play_iso": 0.09, "play_post_hub": 0.08,
        "def_scheme": "drop", "def_scheme_alt": "zone_pack",
        "three_point_emphasis": 1.01, "orb_crash_rate": 1.02, "transition_push": 1.03,
        "rotation_size": 10, "starter_min_load": 0.97, "stagger_stars": True, "coach_iq_rating": 79,
    },
    "taylor jenkins": {
        "off_style_label": "快节奏三分空间 + 保护篮筐沉退 (Pace & Space Drop)",
        "play_pnr": 0.25, "play_motion": 0.22, "play_drive_kick": 0.24, "play_transition": 0.17, "play_iso": 0.07, "play_post_hub": 0.05,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 1.07, "orb_crash_rate": 1.02, "transition_push": 1.06,
        "rotation_size": 10, "starter_min_load": 0.97, "stagger_stars": True, "coach_iq_rating": 83,
    },
    "mike woodson": {
        "off_style_label": "经典挡拆与低位单打体系 (Classic PnR & Post Iso)",
        "play_pnr": 0.27, "play_motion": 0.17, "play_drive_kick": 0.18, "play_transition": 0.15, "play_iso": 0.13, "play_post_hub": 0.10,
        "def_scheme": "drop", "def_scheme_alt": "switch",
        "three_point_emphasis": 0.97, "orb_crash_rate": 1.00, "transition_push": 1.01,
        "rotation_size": 9, "starter_min_load": 1.01, "stagger_stars": True, "coach_iq_rating": 78,
    },
}

DEF_SCHEME_LABELS: Dict[str, str] = {
    "drop": "护筐沉退 (Drop Coverage — 守篮下放中距/急停三分)",
    "switch": "无限换防 (Switch Everything — 锁挡拆传导逼单打)",
    "blitz": "延误夹击 (Blitz/Trap — 强造失误但漏底角三分)",
    "zone_pack": "联防收缩 (Zone/Pack Paint — 收缩禁区赌外线手感)",
    "aggressive_deny": "全场压迫绕前 (Aggressive Deny — 提速造抢断但易犯规)",
}

# Tactical Interaction Matrix: (offensive play-type, defensive scheme) -> simulation deltas
# Keys: rim_fg, mid_fg, three_fg, tov_mult, foul_mult, ast_mult, three_freq_mult, rim_freq_mult, orb_mult
TACTICAL_MATRIX: Dict[Tuple[str, str], Dict[str, float]] = {
    # Spread Pick & Roll
    ("pnr", "drop"):            {"rim_fg": -0.022, "mid_fg": +0.020, "three_fg": +0.012, "tov_mult": 0.95, "foul_mult": 0.96, "three_freq_mult": 1.06, "rim_freq_mult": 0.90},
    ("pnr", "switch"):          {"rim_fg": -0.010, "mid_fg": -0.010, "three_fg": -0.008, "tov_mult": 1.02, "foul_mult": 1.02, "three_freq_mult": 0.96, "rim_freq_mult": 0.98},
    ("pnr", "blitz"):           {"rim_fg": +0.015, "mid_fg": -0.012, "three_fg": +0.018, "tov_mult": 1.18, "foul_mult": 1.08, "three_freq_mult": 1.10, "rim_freq_mult": 0.96},
    ("pnr", "zone_pack"):       {"rim_fg": -0.025, "mid_fg": +0.005, "three_fg": +0.016, "tov_mult": 1.04, "foul_mult": 0.92, "three_freq_mult": 1.15, "rim_freq_mult": 0.85},
    ("pnr", "aggressive_deny"): {"rim_fg": +0.012, "mid_fg": -0.008, "three_fg": -0.012, "tov_mult": 1.14, "foul_mult": 1.10, "three_freq_mult": 0.94, "rim_freq_mult": 1.06},

    # Motion / Off-Ball Split Action
    ("motion", "drop"):            {"rim_fg": -0.008, "mid_fg": +0.008, "three_fg": +0.015, "tov_mult": 0.98, "foul_mult": 0.97, "three_freq_mult": 1.08, "rim_freq_mult": 0.96},
    ("motion", "switch"):          {"rim_fg": -0.006, "mid_fg": -0.008, "three_fg": -0.014, "tov_mult": 1.06, "foul_mult": 1.00, "three_freq_mult": 0.92, "rim_freq_mult": 0.96},
    ("motion", "blitz"):           {"rim_fg": +0.018, "mid_fg": +0.004, "three_fg": +0.014, "tov_mult": 1.10, "foul_mult": 1.05, "three_freq_mult": 1.06, "rim_freq_mult": 1.04},
    ("motion", "zone_pack"):       {"rim_fg": -0.016, "mid_fg": +0.010, "three_fg": +0.020, "tov_mult": 1.00, "foul_mult": 0.93, "three_freq_mult": 1.14, "rim_freq_mult": 0.88},
    ("motion", "aggressive_deny"): {"rim_fg": +0.022, "mid_fg": -0.005, "three_fg": -0.015, "tov_mult": 1.12, "foul_mult": 1.09, "three_freq_mult": 0.92, "rim_freq_mult": 1.08},

    # 5-Out / Drive & Kick
    ("drive_kick", "drop"):            {"rim_fg": -0.015, "mid_fg": +0.006, "three_fg": +0.016, "tov_mult": 0.96, "foul_mult": 1.02, "three_freq_mult": 1.10, "rim_freq_mult": 0.95},
    ("drive_kick", "switch"):          {"rim_fg": +0.004, "mid_fg": -0.006, "three_fg": -0.010, "tov_mult": 1.01, "foul_mult": 1.05, "three_freq_mult": 0.96, "rim_freq_mult": 1.04},
    ("drive_kick", "blitz"):           {"rim_fg": +0.012, "mid_fg": -0.008, "three_fg": +0.016, "tov_mult": 1.14, "foul_mult": 1.08, "three_freq_mult": 1.10, "rim_freq_mult": 0.98},
    ("drive_kick", "zone_pack"):       {"rim_fg": -0.022, "mid_fg": +0.002, "three_fg": +0.022, "tov_mult": 0.98, "foul_mult": 0.94, "three_freq_mult": 1.18, "rim_freq_mult": 0.84},
    ("drive_kick", "aggressive_deny"): {"rim_fg": +0.016, "mid_fg": -0.006, "three_fg": -0.010, "tov_mult": 1.12, "foul_mult": 1.12, "three_freq_mult": 0.95, "rim_freq_mult": 1.08},

    # Transition / Early Offense
    ("transition", "drop"):            {"rim_fg": +0.018, "mid_fg": +0.004, "three_fg": +0.010, "tov_mult": 1.06, "foul_mult": 1.08, "three_freq_mult": 1.02, "rim_freq_mult": 1.14},
    ("transition", "switch"):          {"rim_fg": +0.015, "mid_fg": +0.002, "three_fg": +0.006, "tov_mult": 1.08, "foul_mult": 1.06, "three_freq_mult": 1.00, "rim_freq_mult": 1.12},
    ("transition", "blitz"):           {"rim_fg": +0.024, "mid_fg": +0.004, "three_fg": +0.012, "tov_mult": 1.12, "foul_mult": 1.10, "three_freq_mult": 1.04, "rim_freq_mult": 1.16},
    ("transition", "zone_pack"):       {"rim_fg": +0.010, "mid_fg": +0.005, "three_fg": +0.014, "tov_mult": 1.04, "foul_mult": 1.02, "three_freq_mult": 1.08, "rim_freq_mult": 1.08},
    ("transition", "aggressive_deny"): {"rim_fg": +0.026, "mid_fg": +0.002, "three_fg": +0.004, "tov_mult": 1.16, "foul_mult": 1.12, "three_freq_mult": 0.98, "rim_freq_mult": 1.16},

    # Isolation / Star Hunting
    ("iso", "drop"):            {"rim_fg": -0.014, "mid_fg": +0.012, "three_fg": +0.006, "tov_mult": 0.92, "foul_mult": 1.04, "three_freq_mult": 1.02, "rim_freq_mult": 0.95},
    ("iso", "switch"):          {"rim_fg": +0.010, "mid_fg": +0.008, "three_fg": +0.004, "tov_mult": 0.94, "foul_mult": 1.08, "three_freq_mult": 0.98, "rim_freq_mult": 1.04},
    ("iso", "blitz"):           {"rim_fg": -0.010, "mid_fg": -0.014, "three_fg": +0.012, "tov_mult": 1.16, "foul_mult": 1.04, "three_freq_mult": 1.08, "rim_freq_mult": 0.90},
    ("iso", "zone_pack"):       {"rim_fg": -0.024, "mid_fg": +0.004, "three_fg": +0.010, "tov_mult": 1.00, "foul_mult": 0.94, "three_freq_mult": 1.10, "rim_freq_mult": 0.84},
    ("iso", "aggressive_deny"): {"rim_fg": +0.014, "mid_fg": -0.004, "three_fg": -0.008, "tov_mult": 1.08, "foul_mult": 1.12, "three_freq_mult": 0.94, "rim_freq_mult": 1.06},

    # Post-Up / High-Post Hub
    ("post_hub", "drop"):            {"rim_fg": +0.004, "mid_fg": +0.010, "three_fg": +0.008, "tov_mult": 0.98, "foul_mult": 1.06, "three_freq_mult": 0.94, "rim_freq_mult": 1.08},
    ("post_hub", "switch"):          {"rim_fg": +0.026, "mid_fg": +0.014, "three_fg": +0.008, "tov_mult": 0.95, "foul_mult": 1.14, "three_freq_mult": 0.92, "rim_freq_mult": 1.14},
    ("post_hub", "blitz"):           {"rim_fg": -0.006, "mid_fg": -0.006, "three_fg": +0.020, "tov_mult": 1.14, "foul_mult": 1.04, "three_freq_mult": 1.12, "rim_freq_mult": 0.92},
    ("post_hub", "zone_pack"):       {"rim_fg": -0.018, "mid_fg": +0.014, "three_fg": +0.016, "tov_mult": 1.02, "foul_mult": 0.96, "three_freq_mult": 1.06, "rim_freq_mult": 0.92},
    ("post_hub", "aggressive_deny"): {"rim_fg": +0.012, "mid_fg": +0.006, "three_fg": -0.006, "tov_mult": 1.10, "foul_mult": 1.12, "three_freq_mult": 0.94, "rim_freq_mult": 1.06},
}


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def build_team_profiles(
    teams_meta: Dict[str, Dict[str, Any]],
    completed_games: List[Dict[str, Any]],
    team_residuals: Optional[Dict[str, Dict[str, float]]] = None,
    as_of_date: Optional[str] = None,
) -> Dict[str, TeamProfile]:
    """Compute empirical 2026-27 tactical profiles + head coach blueprints for all 30 NBA teams."""
    team_residuals = team_residuals or {}

    agg: Dict[str, Dict[str, float]] = {
        c: {
            "g": 0, "w": 0, "l": 0, "poss": 0.0, "pace_sum": 0.0,
            "pts": 0.0, "opp_pts": 0.0, "fgm": 0.0, "fga": 0.0, "fg3m": 0.0, "fg3a": 0.0,
            "fta": 0.0, "ast": 0.0, "tov": 0.0, "orb": 0.0, "drb": 0.0,
            "pip": 0.0, "fbp": 0.0, "tov_pts": 0.0,
            "opp_fgm": 0.0, "opp_fga": 0.0, "opp_fg3m": 0.0, "opp_fg3a": 0.0,
            "opp_fta": 0.0, "opp_tov": 0.0, "opp_orb": 0.0, "opp_drb": 0.0,
            "opp_pip": 0.0,
        }
        for c in CANONICAL_TEAMS
    }

    for g in completed_games:
        if as_of_date and g["game_date"] >= as_of_date:
            continue
        ht, at = g["home_team"], g["away_team"]
        if ht not in agg or at not in agg:
            continue
        tb = g["team_box"]
        if ht not in tb or at not in tb:
            continue
        for code, opp in ((ht, at), (at, ht)):
            s = agg[code]
            mine, theirs = tb[code], tb[opp]
            s["g"] += 1
            if mine["pts"] > theirs["pts"]:
                s["w"] += 1
            else:
                s["l"] += 1
            s["poss"] += g["possessions"]
            s["pace_sum"] += g["pace_48"]
            s["pts"] += mine["pts"]
            s["opp_pts"] += theirs["pts"]
            s["fgm"] += mine["fgm"]
            s["fga"] += mine["fga"]
            s["fg3m"] += mine["fg3m"]
            s["fg3a"] += mine["fg3a"]
            s["fta"] += mine["fta"]
            s["ast"] += mine["ast"]
            s["tov"] += mine["tov"]
            s["orb"] += mine["orb"]
            s["drb"] += mine["drb"]
            s["pip"] += mine.get("points_in_paint", 46.0)
            s["fbp"] += mine.get("fast_break_points", 14.0)
            s["tov_pts"] += mine.get("turnover_points", 17.0)
            s["opp_fgm"] += theirs["fgm"]
            s["opp_fga"] += theirs["fga"]
            s["opp_fg3m"] += theirs["fg3m"]
            s["opp_fg3a"] += theirs["fg3a"]
            s["opp_fta"] += theirs["fta"]
            s["opp_tov"] += theirs["tov"]
            s["opp_orb"] += theirs["orb"]
            s["opp_drb"] += theirs["drb"]
            s["opp_pip"] += theirs.get("points_in_paint", 46.0)

    teams: Dict[str, TeamProfile] = {}

    for code in CANONICAL_TEAMS:
        s = agg[code]
        meta = teams_meta.get(code, {})
        g_cnt = max(1, s["g"])
        poss = max(100.0, s["poss"])
        fga = max(100.0, s["fga"])
        opp_fga = max(100.0, s["opp_fga"])

        pace = s["pace_sum"] / g_cnt if s["g"] > 0 else 99.5
        ortg = 100.0 * s["pts"] / poss if s["g"] > 0 else 114.5
        drtg = 100.0 * s["opp_pts"] / poss if s["g"] > 0 else 114.5
        efg = (s["fgm"] + 0.5 * s["fg3m"]) / fga if s["g"] > 0 else 0.545
        opp_efg = (s["opp_fgm"] + 0.5 * s["opp_fg3m"]) / opp_fga if s["g"] > 0 else 0.545
        tov_pct = 100.0 * s["tov"] / poss if s["g"] > 0 else 13.5
        opp_tov_pct = 100.0 * s["opp_tov"] / poss if s["g"] > 0 else 13.5
        orb_pct = 100.0 * s["orb"] / max(1.0, s["orb"] + s["opp_drb"]) if s["g"] > 0 else 25.0
        drb_pct = 100.0 * s["drb"] / max(1.0, s["drb"] + s["opp_orb"]) if s["g"] > 0 else 75.0
        ftr = s["fta"] / fga if s["g"] > 0 else 0.250
        opp_ftr = s["opp_fta"] / opp_fga if s["g"] > 0 else 0.250
        three_par = s["fg3a"] / fga if s["g"] > 0 else 0.415
        ast_pct = 100.0 * s["ast"] / max(1.0, s["fgm"]) if s["g"] > 0 else 63.0
        fbp_per_100 = 100.0 * s["fbp"] / poss if s["g"] > 0 else 14.5
        pip_per_100 = 100.0 * s["pip"] / poss if s["g"] > 0 else 48.0
        opp_pip_per_100 = 100.0 * s["opp_pip"] / poss if s["g"] > 0 else 48.0
        opp_3par = s["opp_fg3a"] / opp_fga if s["g"] > 0 else 0.415

        coach_name = meta.get("coach", "Head Coach") or "Head Coach"
        cnorm = normalize_player_name(coach_name)
        bp = COACH_BLUEPRINTS.get(cnorm)

        # Data-driven tactical inference (blended with coach blueprint when known!)
        emp_trans = _clip(0.15 + (fbp_per_100 - 14.5) * 0.012 + (pace - 99.5) * 0.006, 0.09, 0.25)
        emp_motion = _clip(0.20 + (ast_pct - 63.0) * 0.010, 0.12, 0.34)
        emp_drive_kick = _clip(0.20 + (three_par - 0.415) * 0.65, 0.13, 0.30)
        emp_post = _clip(0.07 + (pip_per_100 - 48.5) * 0.008 - (three_par - 0.415) * 0.25, 0.03, 0.18)
        emp_iso = _clip(0.11 - (ast_pct - 63.0) * 0.007, 0.05, 0.18)
        emp_pnr = max(0.14, 1.0 - (emp_trans + emp_motion + emp_drive_kick + emp_post + emp_iso))

        # Infer defensive scheme empirically if coach not in knowledge base
        if opp_tov_pct >= 15.2:
            emp_def = "aggressive_deny" if opp_ftr >= 0.265 else "blitz"
        elif opp_pip_per_100 <= 46.5 and opp_3par >= 0.430:
            emp_def = "drop"
        elif opp_pip_per_100 <= 47.0 and opp_3par >= 0.425:
            emp_def = "zone_pack"
        elif opp_3par <= 0.400:
            emp_def = "switch"
        else:
            emp_def = "drop"

        if bp:
            # Blend 55% coach philosophy + 45% actual 2026-27 on-court empirical profile
            w_bp = 0.55
            p_pnr = w_bp * bp["play_pnr"] + (1 - w_bp) * emp_pnr
            p_mot = w_bp * bp["play_motion"] + (1 - w_bp) * emp_motion
            p_dk = w_bp * bp["play_drive_kick"] + (1 - w_bp) * emp_drive_kick
            p_tr = w_bp * bp["play_transition"] + (1 - w_bp) * emp_trans
            p_iso = w_bp * bp["play_iso"] + (1 - w_bp) * emp_iso
            p_post = w_bp * bp["play_post_hub"] + (1 - w_bp) * emp_post
            def_scheme = bp["def_scheme"]
            def_alt = bp["def_scheme_alt"]
            off_label = bp["off_style_label"]
            three_emph = 0.5 * bp["three_point_emphasis"] + 0.5 * _clip(three_par / 0.415, 0.86, 1.18)
            orb_crash = 0.5 * bp["orb_crash_rate"] + 0.5 * _clip(orb_pct / 25.0, 0.85, 1.18)
            trans_push = 0.5 * bp["transition_push"] + 0.5 * _clip(fbp_per_100 / 14.5, 0.85, 1.18)
            rot_size = int(bp["rotation_size"])
            starter_load = float(bp["starter_min_load"])
            stagger = bool(bp["stagger_stars"])
            coach_iq = int(bp["coach_iq_rating"])
        else:
            p_pnr, p_mot, p_dk, p_tr, p_iso, p_post = emp_pnr, emp_motion, emp_drive_kick, emp_trans, emp_iso, emp_post
            def_scheme = emp_def
            def_alt = "switch" if emp_def != "switch" else "drop"
            if three_par >= 0.44:
                off_label = "现代空间三分体系 (High-Volume 3PT Spacing)"
            elif fbp_per_100 >= 16.5:
                off_label = "高速转换冲击体系 (Fast-Break Transition)"
            elif ast_pct >= 66.0:
                off_label = "团队传导跑动体系 (High-Assist Motion)"
            elif pip_per_100 >= 51.0:
                off_label = "内线强攻冲筐体系 (Paint Pressure)"
            else:
                off_label = "均衡挡拆空间体系 (Balanced Spread PnR)"
            three_emph = _clip(three_par / 0.415, 0.86, 1.18)
            orb_crash = _clip(orb_pct / 25.0, 0.85, 1.18)
            trans_push = _clip(fbp_per_100 / 14.5, 0.85, 1.18)
            rot_size = 9
            starter_load = 1.00
            stagger = True
            coach_iq = 79

        psum = p_pnr + p_mot + p_dk + p_tr + p_iso + p_post
        coach = CoachTactics(
            coach_name=coach_name,
            team=code,
            play_pnr=round(p_pnr / psum, 4),
            play_motion=round(p_mot / psum, 4),
            play_drive_kick=round(p_dk / psum, 4),
            play_transition=round(p_tr / psum, 4),
            play_iso=round(p_iso / psum, 4),
            play_post_hub=round(p_post / psum, 4),
            def_scheme=def_scheme,
            def_scheme_alt=def_alt,
            def_scheme_desc=DEF_SCHEME_LABELS.get(def_scheme, def_scheme),
            off_style_label=off_label,
            pace_pref=round(pace, 2),
            three_point_emphasis=round(three_emph, 3),
            orb_crash_rate=round(orb_crash, 3),
            transition_push=round(trans_push, 3),
            rotation_size=rot_size,
            starter_min_load=round(starter_load, 3),
            stagger_stars=stagger,
            coach_iq_rating=coach_iq,
        )

        res = team_residuals.get(code, {})
        teams[code] = TeamProfile(
            team=code,
            name=meta.get("name", TEAM_FULL_NAMES.get(code, code)),
            wins=s["w"] if as_of_date else int(meta.get("wins", s["w"])),
            losses=s["l"] if as_of_date else int(meta.get("losses", s["l"])),
            pace=round(pace, 2),
            ortg=round(ortg, 2),
            drtg=round(drtg, 2),
            net_rtg=round(ortg - drtg, 2),
            efg_pct=round(efg, 4),
            tov_pct=round(tov_pct, 2),
            orb_pct=round(orb_pct, 2),
            ftr=round(ftr, 4),
            three_par=round(three_par, 4),
            opp_efg_pct=round(opp_efg, 4),
            opp_tov_pct=round(opp_tov_pct, 2),
            drb_pct=round(drb_pct, 2),
            opp_ftr=round(opp_ftr, 4),
            ast_pct=round(ast_pct, 2),
            altitude_ft=TEAM_ALTITUDE_FT.get(code, 300),
            coach=coach,
            off_residual=round(float(res.get("off_residual", 0.0)), 5),
            def_residual=round(float(res.get("def_residual", 0.0)), 5),
            pace_residual=round(float(res.get("pace_residual", 0.0)), 3),
        )

    return teams


def compute_tactical_matchup(off_team: TeamProfile, def_team: TeamProfile) -> Dict[str, Any]:
    """Compute offensive scheme vs defensive scheme interaction summary & expected edge."""
    c_off = off_team.coach
    c_def = def_team.coach
    plays = {
        "pnr": c_off.play_pnr,
        "motion": c_off.play_motion,
        "drive_kick": c_off.play_drive_kick,
        "transition": c_off.play_transition,
        "iso": c_off.play_iso,
        "post_hub": c_off.play_post_hub,
    }
    agg = {
        "rim_fg": 0.0, "mid_fg": 0.0, "three_fg": 0.0,
        "tov_mult": 0.0, "foul_mult": 0.0,
        "three_freq_mult": 0.0, "rim_freq_mult": 0.0,
    }
    for ptype, w in plays.items():
        m = TACTICAL_MATRIX.get((ptype, c_def.def_scheme), {})
        agg["rim_fg"] += w * m.get("rim_fg", 0.0)
        agg["mid_fg"] += w * m.get("mid_fg", 0.0)
        agg["three_fg"] += w * m.get("three_fg", 0.0)
        agg["tov_mult"] += w * m.get("tov_mult", 1.0)
        agg["foul_mult"] += w * m.get("foul_mult", 1.0)
        agg["three_freq_mult"] += w * m.get("three_freq_mult", 1.0)
        agg["rim_freq_mult"] += w * m.get("rim_freq_mult", 1.0)

    # Extra transition edge if opponent crashes offensive glass aggressively
    if c_def.orb_crash_rate > 1.05 and c_off.transition_push > 1.04:
        agg["rim_fg"] += 0.006
        agg["rim_freq_mult"] *= 1.03

    # Build human-readable tactical insight
    notes: List[str] = []
    if agg["three_freq_mult"] >= 1.07:
        notes.append(f"{off_team.team}三分空间克制{def_team.team}的{c_def.def_scheme}防线(+三分出手/命中)")
    if agg["tov_mult"] >= 1.09:
        notes.append(f"{def_team.team}高压防线({c_def.def_scheme})对{off_team.team}制造较高失误压力")
    if agg["rim_fg"] >= 0.008:
        notes.append(f"{off_team.team}内线/反击错位在篮下占优")
    elif agg["rim_fg"] <= -0.012:
        notes.append(f"{def_team.team}护筐体系有效压缩{off_team.team}篮下终结")
    if agg["foul_mult"] >= 1.06:
        notes.append(f"身体对抗强度高，{off_team.team}造犯规机会增加")
    if not notes:
        notes.append(f"攻防体系相对均衡 ({c_off.off_style_label} vs {c_def.def_scheme})")

    return {
        "off_team": off_team.team,
        "def_team": def_team.team,
        "off_coach": c_off.coach_name,
        "def_coach": c_def.coach_name,
        "off_style": c_off.off_style_label,
        "def_scheme": c_def.def_scheme,
        "def_scheme_desc": c_def.def_scheme_desc,
        "deltas": {k: round(v, 4) for k, v in agg.items()},
        "notes": notes,
    }


def build_referee_profiles(
    completed_games: List[Dict[str, Any]], as_of_date: Optional[str] = None
) -> Dict[str, RefereeProfile]:
    """Compute Empirical-Bayes shrunk officiating profiles for all active NBA referees from real 2026-27 games."""
    games_used = [
        g for g in completed_games
        if (not as_of_date or g["game_date"] < as_of_date) and g.get("officials")
    ]
    if not games_used:
        return {}

    # Compute league-wide baseline averages across the dataset
    lg_pf = []
    lg_fta = []
    lg_pace = []
    lg_pts = []
    lg_home_pf_diff = []
    lg_home_fta_diff = []

    ref_acc: Dict[str, Dict[str, Any]] = {}

    for g in games_used:
        tb = g["team_box"]
        ht, at = g["home_team"], g["away_team"]
        if ht not in tb or at not in tb:
            continue
        h, a = tb[ht], tb[at]
        # Normalize to 48-minute regulation equivalent so OT games don't bias foul/FTA counts
        scale_48 = 48.0 / (48.0 + 5.0 * g.get("overtime_periods", 0))
        tot_pf = (h["pf"] + a["pf"]) * scale_48
        tot_fta = (h["fta"] + a["fta"]) * scale_48
        tot_pts = (h["pts"] + a["pts"]) * scale_48
        pace = g["pace_48"]
        home_pf_diff = (h["pf"] - a["pf"]) * scale_48
        home_fta_diff = (h["fta"] - a["fta"]) * scale_48
        home_won = 1.0 if h["pts"] > a["pts"] else 0.0

        lg_pf.append(tot_pf)
        lg_fta.append(tot_fta)
        lg_pace.append(pace)
        lg_pts.append(tot_pts)
        lg_home_pf_diff.append(home_pf_diff)
        lg_home_fta_diff.append(home_fta_diff)

        for raw_name in g["officials"]:
            norm = normalize_player_name(raw_name)
            if not norm:
                continue
            r = ref_acc.setdefault(
                norm,
                {
                    "name": raw_name, "g": 0, "pf": 0.0, "fta": 0.0, "pace": 0.0, "pts": 0.0,
                    "home_pf_diff": 0.0, "home_fta_diff": 0.0, "home_w": 0.0,
                },
            )
            r["g"] += 1
            r["pf"] += tot_pf
            r["fta"] += tot_fta
            r["pace"] += pace
            r["pts"] += tot_pts
            r["home_pf_diff"] += home_pf_diff
            r["home_fta_diff"] += home_fta_diff
            r["home_w"] += home_won

    if not lg_pf:
        return {}

    mean_pf = sum(lg_pf) / len(lg_pf)
    mean_fta = sum(lg_fta) / len(lg_fta)
    mean_pace = sum(lg_pace) / len(lg_pace)
    mean_pts = sum(lg_pts) / len(lg_pts)
    mean_h_pf_diff = sum(lg_home_pf_diff) / len(lg_home_pf_diff)
    mean_h_fta_diff = sum(lg_home_fta_diff) / len(lg_home_fta_diff)

    profiles: Dict[str, RefereeProfile] = {}
    # Shrinkage prior k=14 games so 1-3 game sample doesn't create extreme multipliers
    k_shrink = 14.0

    for norm, r in ref_acc.items():
        g_n = r["g"]
        w = g_n / (g_n + k_shrink)
        pf_avg = r["pf"] / g_n
        fta_avg = r["fta"] / g_n
        pace_avg = r["pace"] / g_n
        pts_avg = r["pts"] / g_n
        h_pf_diff = r["home_pf_diff"] / g_n
        h_fta_diff = r["home_fta_diff"] / g_n
        home_win = (r["home_w"] + 7.0 * 0.55) / (g_n + 7.0)

        pf_rel = pf_avg - mean_pf
        fta_rel = fta_avg - mean_fta
        pace_rel = pace_avg - mean_pace
        pts_rel = pts_avg - mean_pts
        h_pf_diff_rel = h_pf_diff - mean_h_pf_diff      # negative => fewer home fouls => favors home
        h_fta_diff_rel = h_fta_diff - mean_h_fta_diff   # positive => more home FTAs => favors home

        # Convert shrunk relative stats into bounded simulation multipliers
        foul_mult = _clip(1.0 + w * (pf_rel / max(25.0, mean_pf)), 0.86, 1.16)
        fta_mult = _clip(1.0 + w * (fta_rel / max(25.0, mean_fta)), 0.85, 1.18)
        pace_mult = _clip(1.0 + w * (pace_rel / max(80.0, mean_pace)) * 0.70, 0.965, 1.035)
        # Positive home_whistle_bias = favors home team (reduces home foul prob, increases away foul prob)
        home_bias_raw = (-h_pf_diff_rel / 18.0 + h_fta_diff_rel / 26.0) * 0.5
        home_bias = _clip(w * home_bias_raw, -0.075, 0.075)

        if foul_mult >= 1.045:
            style = "紧哨/高罚球 (Tight Whistle)"
        elif foul_mult <= 0.955:
            style = "宽松/鼓励对抗 (Physical Whistle)"
        elif home_bias >= 0.025:
            style = "主队偏哨倾向 (Home-Leaning)"
        elif home_bias <= -0.025:
            style = "严控主队/客队友好 (Road-Friendly)"
        elif pace_mult >= 1.012:
            style = "快节奏流畅型 (Fast Flow)"
        else:
            style = "尺度均衡型 (Balanced)"

        profiles[norm] = RefereeProfile(
            name=r["name"],
            norm_name=norm,
            games=g_n,
            pf_per_g=round(pf_avg, 2),
            pf_rel=round(pf_rel, 2),
            fta_per_g=round(fta_avg, 2),
            fta_rel=round(fta_rel, 2),
            fga_rel=round(pace_rel, 2),
            pts_rel=round(pts_rel, 2),
            home_win_pct=round(home_win, 3),
            home_pf_diff_rel=round(h_pf_diff_rel, 2),
            home_fta_diff_rel=round(h_fta_diff_rel, 2),
            foul_rate_mult=round(foul_mult, 4),
            fta_rate_mult=round(fta_mult, 4),
            pace_mult=round(pace_mult, 4),
            home_whistle_bias=round(home_bias, 4),
            style_label=style,
        )

    return profiles


def build_referee_crew(
    official_names: List[str],
    ref_db: Dict[str, RefereeProfile],
    is_official: bool = True,
) -> RefereeCrew:
    """Combine a 3-referee crew (Crew Chief 40%, Referee 30%, Umpire 30%) into game officiating modifiers."""
    if not official_names:
        return RefereeCrew(is_official=False, style_summary="裁判名单未公布 (使用联盟平均尺度)")

    matched: List[RefereeProfile] = []
    for raw in official_names[:3]:
        norm = normalize_player_name(raw)
        if norm in ref_db:
            matched.append(ref_db[norm])
        else:
            matched.append(RefereeProfile(name=raw, norm_name=norm, games=0, style_label="样本不足(默认均衡)"))

    weights = [0.40, 0.30, 0.30][: len(matched)]
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    foul_m = sum(w * r.foul_rate_mult for w, r in zip(weights, matched))
    fta_m = sum(w * r.fta_rate_mult for w, r in zip(weights, matched))
    pace_m = sum(w * r.pace_mult for w, r in zip(weights, matched))
    home_b = sum(w * r.home_whistle_bias for w, r in zip(weights, matched))

    tags = []
    if foul_m >= 1.03:
        tags.append(f"偏紧哨(犯规x{foul_m:.2f})")
    elif foul_m <= 0.97:
        tags.append(f"偏松哨/鼓励对抗(犯规x{foul_m:.2f})")
    else:
        tags.append(f"尺度适中(犯规x{foul_m:.2f})")

    if fta_m >= 1.035:
        tags.append(f"罚球偏多(x{fta_m:.2f})")
    elif fta_m <= 0.965:
        tags.append(f"罚球偏少(x{fta_m:.2f})")

    if home_b >= 0.02:
        tags.append("略偏向主场")
    elif home_b <= -0.02:
        tags.append("客队哨友好")

    return RefereeCrew(
        crew_chief=matched[0] if len(matched) > 0 else None,
        referee=matched[1] if len(matched) > 1 else None,
        umpire=matched[2] if len(matched) > 2 else None,
        is_official=is_official,
        foul_rate_mult=round(foul_m, 4),
        fta_rate_mult=round(fta_m, 4),
        pace_mult=round(pace_m, 4),
        home_whistle_bias=round(home_b, 4),
        style_summary=" | ".join(tags),
    )
