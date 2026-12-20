/*
 * _sim_core.c — Fast C99 possession-by-possession 5v5 NBA Monte Carlo kernel.
 * Compiled automatically via `gcc -O3 -shared -fPIC -lm` into `_sim_core.so`.
 * Simulates 4,000 full 48-min (+OT) games in ~0.1-0.25s with zero Python overhead.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_PLAYERS 16
#define N_POS 5
#define N_PLAYS 6
#define N_ZONES 5

/* ---- xoshiro256** PRNG ---- */
typedef struct {
    uint64_t s[4];
} RngState;

static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(RngState *r, uint64_t seed) {
    uint64_t x = seed + 0x123456789abcdefULL;
    r->s[0] = splitmix64(&x);
    r->s[1] = splitmix64(&x);
    r->s[2] = splitmix64(&x);
    r->s[3] = splitmix64(&x);
}

static inline uint64_t rng_next(RngState *r) {
    const uint64_t result = rotl(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl(r->s[3], 45);
    return result;
}

static inline double rng_u(RngState *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double rng_gauss(RngState *r, double mean, double std) {
    double u1 = rng_u(r);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_u(r);
    double z = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
    return mean + z * std;
}

static inline double clipd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int weighted_idx(const double *w, int n, RngState *r) {
    double tot = 0.0;
    for (int i = 0; i < n; i++) tot += w[i];
    if (tot <= 0.0) return 0;
    double u = rng_u(r) * tot;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        acc += w[i];
        if (u <= acc) return i;
    }
    return n - 1;
}

static const double POS_COMPAT[5][5] = {
    {1.00, 0.65, 0.25, 0.05, 0.00},
    {0.68, 1.00, 0.70, 0.15, 0.00},
    {0.20, 0.72, 1.00, 0.72, 0.12},
    {0.05, 0.18, 0.70, 1.00, 0.72},
    {0.00, 0.02, 0.12, 0.68, 1.00},
};
static const int FILL_ORDER[5] = {4, 0, 3, 1, 2}; /* C, PG, PF, SG, SF */
static const double BASE_SF[5] = {0.172, 0.121, 0.066, 0.015, 0.021};
static const double BLK_MULT[5] = {1.35, 0.90, 0.30, 0.12, 0.10};

/* Packed player features (29 doubles per player) */
#define P_STRIDE 29
enum {
    P_POS = 0, P_IS_STARTER, P_IS_DEEP, P_OVR, P_TARGET_MIN,
    P_PLAY_PROB, P_HEALTH, P_USG, P_TOV, P_AST,
    P_STL, P_BLK, P_PF, P_ORB, P_DRB,
    P_FREQ0, P_FREQ1, P_FREQ2, P_FREQ3, P_FREQ4,
    P_FG0, P_FG1, P_FG2, P_FG3, P_FG4,
    P_FT_PCT, P_FTR, P_UNAST2, P_UNAST3
};
/* Extended player features passed in separate array (7 doubles per player):
 * [stamina, shot_creation, three_point, rim_finishing, perim_def, rim_prot, dbpm]
 * plus recent_form_off, recent_form_usg -> 9 doubles
 */
#define PX_STRIDE 9
enum {
    PX_STAMINA = 0, PX_CREATION, PX_THREE_PT, PX_RIM_FIN,
    PX_PERIM_D, PX_RIM_PROT, PX_DBPM, PX_FORM_OFF, PX_FORM_USG
};

/* Tactical table flattened: (6 plays x 5 def_schemes) x 7 metrics:
 * [rim_fg, mid_fg, three_fg, tov_mult, foul_mult, three_freq_mult, rim_freq_mult]
 */
static inline void get_tactical_deltas(
    const double *tac_table, int play_type, int def_scheme, int enabled,
    double *rim_fg, double *mid_fg, double *three_fg,
    double *tov_m, double *foul_m, double *t3_fm, double *rm_fm
) {
    if (!enabled || !tac_table) {
        *rim_fg = 0.0; *mid_fg = 0.0; *three_fg = 0.0;
        *tov_m = 1.0; *foul_m = 1.0; *t3_fm = 1.0; *rm_fm = 1.0;
        return;
    }
    int base = (play_type * 5 + def_scheme) * 7;
    *rim_fg = tac_table[base + 0];
    *mid_fg = tac_table[base + 1];
    *three_fg = tac_table[base + 2];
    *tov_m = tac_table[base + 3];
    *foul_m = tac_table[base + 4];
    *t3_fm = tac_table[base + 5];
    *rm_fm = tac_table[base + 6];
}

typedef struct {
    int n_players;
    const double *p;   /* [n_players * P_STRIDE] */
    const double *px;  /* [n_players * PX_STRIDE] */
    double pace;
    double pace_residual;
    double off_residual;
    double def_residual;
    double ortg;
    double drtg;
    double opp_efg;
    double opp_tov_pct;
    double coach_iq;
    double play_probs[6];
    int def_scheme;
    int def_scheme_alt;
    double three_emph;
    double orb_crash;
    double trans_push;
    double clutch_iso_boost;
    int stagger_stars;
    int rest_days;
    int games_in_last_4;
    double travel_miles;
    int altitude_ft;
    int creator_a;
    int creator_b;
} TeamData;

static inline int in_foul_trouble(int pf, int quarter, double clock_left) {
    if (pf >= 6) return 1;
    if (quarter == 1 && pf >= 2) return 1;
    if (quarter == 2 && pf >= 3) return 1;
    if (quarter == 3 && pf >= 4) return 1;
    if (quarter == 4 && clock_left > 270.0 && pf >= 5) return 1;
    return 0;
}

static void select_lineup(
    const TeamData *td,
    const int *active_mask,
    int quarter, double clock_left, int score_diff,
    const double *played_sec, const double *fatigue, const int *fouls,
    const int *current_5, int *out_5
) {
    int n = td->n_players;
    double elapsed_min = (quarter <= 4) ? ((quarter - 1) * 12.0 + (720.0 - clock_left) / 60.0) : 48.0;
    double frac_elapsed = clipd(elapsed_min / 48.0, 0.02, 1.0);

    int eligible[MAX_PLAYERS];
    int n_elig = 0;
    for (int i = 0; i < n; i++) {
        if (active_mask[i] && fouls[i] < 6) eligible[n_elig++] = i;
    }
    if (n_elig < 5) {
        n_elig = 0;
        for (int i = 0; i < n; i++) if (active_mask[i]) eligible[n_elig++] = i;
    }
    if (n_elig < 5) {
        n_elig = n < MAX_PLAYERS ? n : MAX_PLAYERS;
        for (int i = 0; i < n_elig; i++) eligible[i] = i;
    }

    int is_garbage = (quarter == 4 && clock_left <= 300.0 && abs(score_diff) >= 22);
    int is_clutch = ((quarter == 4 && clock_left <= 330.0 && abs(score_diff) <= 13) || quarter >= 5);
    int is_opener = ((quarter == 1 || quarter == 3) && clock_left >= 690.0);

    if (is_opener) {
        int picked = 0;
        int pf_lim = (quarter == 3) ? 4 : 6;
        for (int k = 0; k < n_elig && picked < 5; k++) {
            int i = eligible[k];
            if (td->p[i * P_STRIDE + P_IS_STARTER] > 0.5 && fouls[i] < pf_lim) {
                out_5[picked++] = i;
            }
        }
        if (picked == 5) return;
    }

    if (is_garbage) {
        int ns[MAX_PLAYERS], n_ns = 0;
        for (int k = 0; k < n_elig; k++) {
            int i = eligible[k];
            if (td->p[i * P_STRIDE + P_IS_STARTER] < 0.5) ns[n_ns++] = i;
        }
        if (n_ns >= 5) {
            /* simple selection sort by (played_sec asc, ovr desc) */
            for (int a = 0; a < 5; a++) {
                int best = a;
                for (int b = a + 1; b < n_ns; b++) {
                    int ib = ns[b], ibest = ns[best];
                    if (played_sec[ib] < played_sec[ibest] - 1e-6 ||
                        (fabs(played_sec[ib] - played_sec[ibest]) <= 1e-6 &&
                         td->p[ib * P_STRIDE + P_OVR] > td->p[ibest * P_STRIDE + P_OVR])) {
                        best = b;
                    }
                }
                int tmp = ns[a]; ns[a] = ns[best]; ns[best] = tmp;
                out_5[a] = ns[a];
            }
            return;
        }
    }

    int pool[MAX_PLAYERS], n_pool = 0;
    for (int k = 0; k < n_elig; k++) {
        int i = eligible[k];
        if (td->p[i * P_STRIDE + P_IS_DEEP] < 0.5) pool[n_pool++] = i;
    }
    if (n_pool < 5) {
        memcpy(pool, eligible, sizeof(int) * n_elig);
        n_pool = n_elig;
    }

    if (is_clutch) {
        int used[MAX_PLAYERS] = {0};
        for (int s = 0; s < 5; s++) {
            int slot = FILL_ORDER[s];
            int best_i = pool[0];
            double best_sc = -1e18;
            for (int k = 0; k < n_pool; k++) {
                int i = pool[k];
                if (used[i]) continue;
                int pos = (int)td->p[i * P_STRIDE + P_POS];
                double sc = (td->p[i * P_STRIDE + P_IS_STARTER] > 0.5 ? 18.0 : 0.0)
                          + (td->p[i * P_STRIDE + P_OVR] - 70.0) * 1.4
                          - fatigue[i] * 14.0
                          + 12.0 * POS_COMPAT[slot][pos];
                if (sc > best_sc) { best_sc = sc; best_i = i; }
            }
            out_5[s] = best_i;
            used[best_i] = 1;
        }
        return;
    }

    double scores[MAX_PLAYERS];
    for (int i = 0; i < n; i++) scores[i] = -1e18;
    int is_bench_win = ((quarter == 1 || quarter == 3) && clock_left < 240.0) ||
                       ((quarter == 2 || quarter == 4) && clock_left > 390.0);

    for (int k = 0; k < n_pool; k++) {
        int i = pool[k];
        double tgt_m = td->p[i * P_STRIDE + P_TARGET_MIN];
        if (tgt_m < 4.0) tgt_m = 4.0;
        double played_m = played_sec[i] / 60.0;
        double deficit = tgt_m * frac_elapsed - played_m;
        int ft = in_foul_trouble(fouls[i], quarter, clock_left);
        double ft_pen = ft ? -38.0 : 0.0;
        double over_pen = (played_m > tgt_m + 2.5) ? -15.0 : 0.0;
        double fat_pen = -fatigue[i] * 26.0;
        int is_cur = 0;
        for (int c = 0; c < 5; c++) if (current_5[c] == i) { is_cur = 1; break; }
        double stay_bonus = (is_cur && fatigue[i] < 0.42 && !ft) ? 2.2 : 0.0;
        int is_st = td->p[i * P_STRIDE + P_IS_STARTER] > 0.5;
        double win_adj = is_bench_win ? (is_st ? -3.8 : 3.5) : (is_st ? 3.2 : -2.2);
        scores[i] = deficit * 2.4 + fat_pen + ft_pen + over_pen + stay_bonus + win_adj;
    }

    int used[MAX_PLAYERS] = {0};
    for (int s = 0; s < 5; s++) {
        int slot = FILL_ORDER[s];
        int best_i = pool[0];
        double best_sc = -1e18;
        for (int k = 0; k < n_pool; k++) {
            int i = pool[k];
            if (used[i]) continue;
            int pos = (int)td->p[i * P_STRIDE + P_POS];
            double sc = scores[i] + 9.5 * POS_COMPAT[slot][pos];
            if (sc > best_sc) { best_sc = sc; best_i = i; }
        }
        out_5[s] = best_i;
        used[best_i] = 1;
    }

    if (td->stagger_stars) {
        int has_star = 0;
        for (int s = 0; s < 5; s++) {
            if (out_5[s] == td->creator_a || out_5[s] == td->creator_b) { has_star = 1; break; }
        }
        if (!has_star) {
            int best_star = -1;
            double best_ssc = -1e18;
            for (int k = 0; k < n_pool; k++) {
                int i = pool[k];
                if ((i == td->creator_a || i == td->creator_b) && !used[i] &&
                    !in_foul_trouble(fouls[i], quarter, clock_left) && fatigue[i] < 0.55) {
                    if (scores[i] > best_ssc) { best_ssc = scores[i]; best_star = i; }
                }
            }
            if (best_star >= 0) {
                int rep = 0;
                double min_sc = 1e18;
                for (int s = 0; s < 5; s++) {
                    int i = out_5[s];
                    double pos_b = ((int)td->p[i * P_STRIDE + P_POS] == 4) ? 8.0 : 0.0;
                    if (scores[i] + pos_b < min_sc) { min_sc = scores[i] + pos_b; rep = s; }
                }
                out_5[rep] = best_star;
            }
        }
    }
}

/*
 * Main batch simulator entry point called from Python via ctypes.
 * cfg[0..25] holds scalar simulation parameters & dynamic league baselines.
 */
void run_batch_sim(
    int n_sims,
    uint64_t base_seed,
    const double *cfg,          /* length 26 */
    const double *tac_table,    /* 6*5*7 = 210 doubles */
    int use_tactical_matrix,
    int stochastic_injuries,
    /* Home team */
    int h_n, const double *h_p, const double *h_px, const double *h_scalars, const int *h_ints,
    /* Away team */
    int a_n, const double *a_p, const double *a_px, const double *a_scalars, const int *a_ints,
    /* Referee crew */
    double ref_foul_m, double ref_fta_m, double ref_pace_m, double ref_home_bias,
    /* Market prior */
    double mp_pace_delta, double mp_fg_home, double mp_fg_away,
    /* Outputs (each length n_sims) */
    double *out_h_score, double *out_a_score, double *out_poss,
    double *out_h_pf, double *out_a_pf,
    double *out_h_fta, double *out_a_fta,
    double *out_h_3pa, double *out_a_3pa,
    double *out_h_tov, double *out_a_tov,
    double *out_h_orb, double *out_a_orb,
    int *out_ot
) {
    /* Unpack cfg */
    const double pace_cal = cfg[0];
    const double fg2_off = cfg[1];
    const double fg3_off = cfg[2];
    const double three_rate_m = cfg[3];
    const double foul_cal = cfg[4];
    const double tov_cal = cfg[5];
    const double orb_cal = cfg[6];
    const double hca_boost = cfg[7];
    const double ref_w = cfg[8];
    const double tac_w = cfg[9];
    const double def_w = cfg[10];
    const double playm_w = cfg[11];
    const double form_w = cfg[12];
    const double fat_scale = cfg[13];
    const double b2b_pen = cfg[14];
    const double alt_pen = cfg[15];
    const double res_w = cfg[16];
    const double sys_w = cfg[17];
    const double usg_exp = cfg[18];
    const double lg_ortg = cfg[19];
    const double lg_drtg = cfg[20];
    const double lg_opp_efg = cfg[21];
    const double lg_tov_pct = cfg[22];

    TeamData teams[2];
    /* index 0 = away, index 1 = home */
    teams[0].n_players = a_n < MAX_PLAYERS ? a_n : MAX_PLAYERS;
    teams[0].p = a_p; teams[0].px = a_px;
    teams[0].pace = a_scalars[0]; teams[0].pace_residual = a_scalars[1];
    teams[0].off_residual = a_scalars[2]; teams[0].def_residual = a_scalars[3];
    teams[0].ortg = a_scalars[4]; teams[0].drtg = a_scalars[5];
    teams[0].opp_efg = a_scalars[6]; teams[0].opp_tov_pct = a_scalars[7];
    teams[0].coach_iq = a_scalars[8];
    for (int i = 0; i < 6; i++) teams[0].play_probs[i] = a_scalars[9 + i];
    teams[0].three_emph = a_scalars[15]; teams[0].orb_crash = a_scalars[16];
    teams[0].trans_push = a_scalars[17]; teams[0].clutch_iso_boost = a_scalars[18];
    teams[0].travel_miles = a_scalars[19];
    teams[0].def_scheme = a_ints[0]; teams[0].def_scheme_alt = a_ints[1];
    teams[0].stagger_stars = a_ints[2]; teams[0].rest_days = a_ints[3];
    teams[0].games_in_last_4 = a_ints[4]; teams[0].altitude_ft = a_ints[5];
    teams[0].creator_a = a_ints[6]; teams[0].creator_b = a_ints[7];

    teams[1].n_players = h_n < MAX_PLAYERS ? h_n : MAX_PLAYERS;
    teams[1].p = h_p; teams[1].px = h_px;
    teams[1].pace = h_scalars[0]; teams[1].pace_residual = h_scalars[1];
    teams[1].off_residual = h_scalars[2]; teams[1].def_residual = h_scalars[3];
    teams[1].ortg = h_scalars[4]; teams[1].drtg = h_scalars[5];
    teams[1].opp_efg = h_scalars[6]; teams[1].opp_tov_pct = h_scalars[7];
    teams[1].coach_iq = h_scalars[8];
    for (int i = 0; i < 6; i++) teams[1].play_probs[i] = h_scalars[9 + i];
    teams[1].three_emph = h_scalars[15]; teams[1].orb_crash = h_scalars[16];
    teams[1].trans_push = h_scalars[17]; teams[1].clutch_iso_boost = h_scalars[18];
    teams[1].travel_miles = h_scalars[19];
    teams[1].def_scheme = h_ints[0]; teams[1].def_scheme_alt = h_ints[1];
    teams[1].stagger_stars = h_ints[2]; teams[1].rest_days = h_ints[3];
    teams[1].games_in_last_4 = h_ints[4]; teams[1].altitude_ft = h_ints[5];
    teams[1].creator_a = h_ints[6]; teams[1].creator_b = h_ints[7];

    const double crew_foul_m = 1.0 + ref_w * (ref_foul_m - 1.0);
    const double crew_fta_m = 1.0 + ref_w * (ref_fta_m - 1.0);
    const double crew_pace_m = 1.0 + ref_w * (ref_pace_m - 1.0);
    const double crew_home_bias = ref_w * ref_home_bias;

    const double h_rest_pen = (teams[1].rest_days == 0) ? b2b_pen : (teams[1].games_in_last_4 >= 3 ? 0.004 : 0.0);
    double a_rest_pen = (teams[0].rest_days == 0) ? b2b_pen : (teams[0].games_in_last_4 >= 3 ? 0.004 : 0.0);
    if (teams[0].travel_miles >= 1800.0 && teams[0].rest_days == 0) a_rest_pen += 0.005;
    double vis_alt_pen = 0.0;
    if (teams[1].altitude_ft >= 4000) vis_alt_pen = alt_pen * (teams[1].altitude_ft >= 5000 ? 1.2 : 0.9);

    double raw_pace = (0.5 * (teams[1].pace + teams[0].pace)
                     + 0.5 * (teams[1].pace_residual + teams[0].pace_residual)
                     + mp_pace_delta) * crew_pace_m * pace_cal;
    raw_pace = clipd(raw_pace, 82.0, 120.0);
    const double base_poss_sec = (2880.0 / (2.0 * raw_pace)) / 1.060;

    for (int sim = 0; sim < n_sims; sim++) {
        RngState rng;
        rng_seed(&rng, base_seed + (uint64_t)sim * 7919ULL);

        int active_mask[2][MAX_PLAYERS];
        double played_sec[2][MAX_PLAYERS];
        double fatigue[2][MAX_PLAYERS];
        int fouls[2][MAX_PLAYERS];
        memset(active_mask, 0, sizeof(active_mask));
        memset(played_sec, 0, sizeof(played_sec));
        memset(fouls, 0, sizeof(fouls));

        for (int s = 0; s < 2; s++) {
            int n_act = 0;
            double init_fat = (teams[s].rest_days == 0) ? 0.05 : 0.0;
            for (int i = 0; i < teams[s].n_players; i++) {
                fatigue[s][i] = init_fat;
                double pp = teams[s].p[i * P_STRIDE + P_PLAY_PROB];
                int dress = 0;
                if (!stochastic_injuries) {
                    dress = (pp >= 0.45) ? 1 : 0;
                } else {
                    if (pp >= 0.999) dress = 1;
                    else if (pp <= 0.001) dress = 0;
                    else dress = (rng_u(&rng) < pp) ? 1 : 0;
                }
                active_mask[s][i] = dress;
                if (dress) n_act++;
            }
            if (n_act < 8) {
                for (int i = 0; i < teams[s].n_players && n_act < 8; i++) {
                    if (!active_mask[s][i]) { active_mask[s][i] = 1; n_act++; }
                }
            }
        }

        int on_court[2][5];
        for (int s = 0; s < 2; s++) {
            int picked = 0;
            for (int i = 0; i < teams[s].n_players && picked < 5; i++) {
                if (active_mask[s][i] && teams[s].p[i * P_STRIDE + P_IS_STARTER] > 0.5) on_court[s][picked++] = i;
            }
            for (int i = 0; i < teams[s].n_players && picked < 5; i++) {
                if (!active_mask[s][i]) continue;
                int dup = 0;
                for (int k = 0; k < picked; k++) if (on_court[s][k] == i) { dup = 1; break; }
                if (!dup) on_court[s][picked++] = i;
            }
        }

        int scores[2] = {0, 0};
        int poss_cnt[2] = {0, 0};
        int pf_cnt[2] = {0, 0};
        int fta_cnt[2] = {0, 0};
        int pa3_cnt[2] = {0, 0};
        int tov_cnt[2] = {0, 0};
        int orb_cnt[2] = {0, 0};

        double c_away = teams[0].p[on_court[0][4] * P_STRIDE + P_DRB];
        double c_home = teams[1].p[on_court[1][4] * P_STRIDE + P_DRB];
        double jump_h = clipd(0.50 + (c_home - c_away) * 0.8, 0.35, 0.65);
        int opening_winner = (rng_u(&rng) < jump_h) ? 1 : 0;

        int quarter = 1;
        while (1) {
            double period_len = (quarter <= 4) ? 720.0 : 300.0;
            double clock = period_len;
            int team_fouls_q[2] = {0, 0};
            double since_sub = 0.0;

            int off_side;
            if (quarter == 1 || quarter == 4) off_side = opening_winner;
            else if (quarter == 2 || quarter == 3) off_side = 1 - opening_winner;
            else off_side = (rng_u(&rng) < jump_h) ? 1 : 0;

            if (quarter == 1 || quarter == 3 || quarter >= 5) {
                for (int s = 0; s < 2; s++) {
                    select_lineup(&teams[s], active_mask[s], quarter, clock,
                                  scores[s] - scores[1 - s], played_sec[s], fatigue[s], fouls[s],
                                  on_court[s], on_court[s]);
                }
            }

            int prev_live_tov = 0;
            int prev_drb = 0;

            while (clock > 0.5) {
                int def_side = 1 - off_side;
                const TeamData *off_t = &teams[off_side];
                const TeamData *def_t = &teams[def_side];

                int need_sub = (since_sub >= 36.0);
                if (!need_sub) {
                    for (int s = 0; s < 2; s++)
                        for (int k = 0; k < 5; k++)
                            if (fouls[s][on_court[s][k]] >= 6) need_sub = 1;
                }
                if (need_sub) {
                    for (int s = 0; s < 2; s++) {
                        select_lineup(&teams[s], active_mask[s], quarter, clock,
                                      scores[s] - scores[1 - s], played_sec[s], fatigue[s], fouls[s],
                                      on_court[s], on_court[s]);
                    }
                    since_sub = 0.0;
                }

                const int *off_5 = on_court[off_side];
                const int *def_5 = on_court[def_side];

                int is_clutch = (quarter >= 4 && clock <= 180.0 && abs(scores[1] - scores[0]) <= 8);
                int is_end_foul = (quarter >= 4 && clock <= 42.0 &&
                                   (scores[off_side] - scores[def_side]) >= 2 &&
                                   (scores[off_side] - scores[def_side]) <= 7);

                if (is_end_foul) {
                    double dur = 2.5 + rng_u(&rng) * 3.0;
                    if (dur > clock) dur = clock;
                    clock -= dur;
                    since_sub += dur;
                    for (int s = 0; s < 2; s++)
                        for (int k = 0; k < 5; k++) played_sec[s][on_court[s][k]] += dur;
                    int fouler = def_5[(int)(rng_u(&rng) * 5.0) % 5];
                    fouls[def_side][fouler]++;
                    pf_cnt[def_side]++;
                    team_fouls_q[def_side]++;
                    int shooter = off_5[0];
                    double best_u = -1.0;
                    for (int k = 0; k < 5; k++) {
                        double u = off_t->p[off_5[k] * P_STRIDE + P_USG] + 0.02 * rng_u(&rng);
                        if (u > best_u) { best_u = u; shooter = off_5[k]; }
                    }
                    poss_cnt[off_side]++;
                    int made_last = 0;
                    double ftp = off_t->p[shooter * P_STRIDE + P_FT_PCT];
                    for (int fi = 0; fi < 2; fi++) {
                        fta_cnt[off_side]++;
                        if (rng_u(&rng) < ftp) { scores[off_side]++; made_last = (fi == 1); }
                    }
                    if (!made_last) {
                        double orb_w = 0.0, drb_w = 0.0;
                        for (int k = 0; k < 5; k++) {
                            orb_w += off_t->p[off_5[k] * P_STRIDE + P_ORB];
                            drb_w += def_t->p[def_5[k] * P_STRIDE + P_DRB];
                        }
                        orb_w *= 0.55;
                        if (rng_u(&rng) < orb_w / (orb_w + drb_w + 1e-6)) {
                            orb_cnt[off_side]++;
                            continue;
                        }
                    }
                    off_side = def_side;
                    prev_live_tov = 0; prev_drb = 0;
                    continue;
                }

                poss_cnt[off_side]++;
                int is_orb_reset = 0;
                int active_def = is_clutch ? def_t->def_scheme_alt : def_t->def_scheme;

                double pw[6];
                pw[0] = off_t->play_probs[0] * (is_clutch ? off_t->clutch_iso_boost : 1.0);
                pw[1] = off_t->play_probs[1] * (is_clutch ? 0.85 : 1.0);
                pw[2] = off_t->play_probs[2];
                pw[3] = off_t->play_probs[3] * (prev_live_tov ? 2.6 * off_t->trans_push : (prev_drb ? 1.35 * off_t->trans_push : 0.55)) * (is_clutch ? 0.65 : 1.0);
                pw[4] = off_t->play_probs[4] * (is_clutch ? off_t->clutch_iso_boost * 1.35 : 1.0);
                pw[5] = off_t->play_probs[5];
                int play_type = weighted_idx(pw, 6, &rng);
                prev_live_tov = 0; prev_drb = 0;

                double t_rim_fg, t_mid_fg, t_3_fg, t_tov_m, t_foul_m, t_3f_m, t_rf_m;
                get_tactical_deltas(tac_table, play_type, active_def, use_tactical_matrix,
                                    &t_rim_fg, &t_mid_fg, &t_3_fg, &t_tov_m, &t_foul_m, &t_3f_m, &t_rf_m);

                int cycle = 0;
                while (clock > 0.5 && cycle < 5) {
                    cycle++;
                    double dur;
                    if (is_orb_reset) dur = clipd(rng_gauss(&rng, 8.5, 2.5), 3.0, 14.0);
                    else if (play_type == 3) dur = clipd(rng_gauss(&rng, base_poss_sec * 0.62, 2.2), 4.0, 13.0);
                    else if (is_clutch) dur = clipd(rng_gauss(&rng, base_poss_sec * 1.18, 3.2), 7.0, 23.0);
                    else dur = clipd(rng_gauss(&rng, base_poss_sec * 1.04, 3.4), 5.5, 23.5);
                    if (dur > clock) dur = clock;
                    clock -= dur;
                    since_sub += dur;

                    /* Fatigue & played seconds */
                    for (int s = 0; s < 2; s++) {
                        double alt_m = (s == 0 && teams[1].altitude_ft >= 4000) ? 1.18 : 1.0;
                        double b2b_m = (teams[s].rest_days == 0) ? 1.15 : 1.0;
                        for (int i = 0; i < teams[s].n_players; i++) {
                            if (!active_mask[s][i]) continue;
                            int on = 0;
                            for (int k = 0; k < 5; k++) if (on_court[s][k] == i) { on = 1; break; }
                            if (on) {
                                played_sec[s][i] += dur;
                                double stam = teams[s].px[i * PX_STRIDE + PX_STAMINA];
                                double drain = (0.048 - 0.00028 * stam) * (dur / 60.0) * alt_m * b2b_m;
                                double nf = fatigue[s][i] + drain;
                                fatigue[s][i] = nf > 1.0 ? 1.0 : nf;
                            } else {
                                double nf = fatigue[s][i] - 0.068 * (dur / 60.0);
                                fatigue[s][i] = nf < 0.0 ? 0.0 : nf;
                            }
                        }
                    }

                    /* 1. Turnover */
                    double tov_num = 0.0, usg_den = 0.0, def_stl_sum = 0.0, avg_off_fat = 0.0;
                    for (int k = 0; k < 5; k++) {
                        int oi = off_5[k], di = def_5[k];
                        double ou = off_t->p[oi * P_STRIDE + P_USG];
                        tov_num += off_t->p[oi * P_STRIDE + P_TOV] * ou;
                        usg_den += ou;
                        def_stl_sum += def_t->p[di * P_STRIDE + P_STL];
                        avg_off_fat += fatigue[off_side][oi];
                    }
                    avg_off_fat *= 0.2;
                    double avg_tov = tov_num / (usg_den > 0.01 ? usg_den : 0.01);
                    double stl_press = 1.0 + def_w * ((def_stl_sum / 0.074) - 1.0) * 0.42;
                    double sys_tov_p = 1.0 + sys_w * clipd((def_t->opp_tov_pct - lg_tov_pct) / 28.0, -0.15, 0.18);
                    double tac_tov = 1.0 + tac_w * (t_tov_m - 1.0);
                    double tov_prob = clipd(avg_tov * 1.08 * stl_press * sys_tov_p * tac_tov * tov_cal * (1.0 + 0.14 * avg_off_fat * fat_scale), 0.04, 0.28);
                    if (rng_u(&rng) < tov_prob) {
                        tov_cnt[off_side]++;
                        if (rng_u(&rng) < 0.58) prev_live_tov = 1;
                        break;
                    }

                    /* 2. Non-shooting defensive foul */
                    double bias_m = (off_side == 1) ? (1.0 + crew_home_bias) : (1.0 - crew_home_bias);
                    double def_pf_sum = 0.0;
                    for (int k = 0; k < 5; k++) def_pf_sum += def_t->p[def_5[k] * P_STRIDE + P_PF];
                    double def_pf_ratio = (def_pf_sum * 0.2) / 0.0407;
                    double tac_foul = 1.0 + tac_w * (t_foul_m - 1.0);
                    double nsf_prob = clipd(0.112 * def_pf_ratio * crew_foul_m * bias_m * tac_foul * foul_cal, 0.020, 0.19);
                    if (rng_u(&rng) < nsf_prob) {
                        double fw[5];
                        for (int k = 0; k < 5; k++) fw[k] = def_t->p[def_5[k] * P_STRIDE + P_PF];
                        int fouler = def_5[weighted_idx(fw, 5, &rng)];
                        fouls[def_side][fouler]++;
                        pf_cnt[def_side]++;
                        team_fouls_q[def_side]++;
                        int in_bonus = (team_fouls_q[def_side] >= 5) || (clock <= 120.0 && team_fouls_q[def_side] >= 2);
                        if (in_bonus) {
                            double sw[5];
                            for (int k = 0; k < 5; k++) {
                                int oi = off_5[k];
                                sw[k] = off_t->p[oi * P_STRIDE + P_USG] * (0.6 + off_t->p[oi * P_STRIDE + P_FTR]);
                            }
                            int sh = off_5[weighted_idx(sw, 5, &rng)];
                            double ftp = off_t->p[sh * P_STRIDE + P_FT_PCT];
                            int made_last = 0;
                            for (int fi = 0; fi < 2; fi++) {
                                fta_cnt[off_side]++;
                                if (rng_u(&rng) < ftp) { scores[off_side]++; made_last = (fi == 1); }
                            }
                            if (!made_last) {
                                double orb_w = 0.0, drb_w = 0.0;
                                for (int k = 0; k < 5; k++) {
                                    orb_w += off_t->p[off_5[k] * P_STRIDE + P_ORB];
                                    drb_w += def_t->p[def_5[k] * P_STRIDE + P_DRB];
                                }
                                orb_w *= 0.50 * orb_cal;
                                if (rng_u(&rng) < orb_w / (orb_w + drb_w + 1e-6)) {
                                    orb_cnt[off_side]++; is_orb_reset = 1; continue;
                                } else {
                                    prev_drb = 1;
                                }
                            }
                            break;
                        } else {
                            is_orb_reset = 1;
                            continue;
                        }
                    }

                    /* 3. Shooter & defender selection */
                    double shw[5];
                    for (int k = 0; k < 5; k++) {
                        int oi = off_5[k];
                        double base_u = pow(off_t->p[oi * P_STRIDE + P_USG], usg_exp)
                                      * (1.0 + form_w * (off_t->px[oi * PX_STRIDE + PX_FORM_USG] - 1.0));
                        double fat_u = 1.0 - 0.12 * fatigue[off_side][oi] * fat_scale;
                        int pos = (int)off_t->p[oi * P_STRIDE + P_POS];
                        double sc_c = off_t->px[oi * PX_STRIDE + PX_CREATION];
                        double t3_r = off_t->px[oi * PX_STRIDE + PX_THREE_PT];
                        double rf_r = off_t->px[oi * PX_STRIDE + PX_RIM_FIN];
                        double ovr = off_t->p[oi * P_STRIDE + P_OVR];
                        double aff = 1.0;
                        if (play_type == 4) aff = 0.55 + 0.014 * (sc_c > 55.0 ? sc_c - 55.0 : 0.0) + ((is_clutch && ovr >= 84.0) ? 0.25 : 0.0);
                        else if (play_type == 0) aff = 0.75 + 0.010 * (sc_c > 60.0 ? sc_c - 60.0 : 0.0) + (pos == 4 ? 0.20 : 0.0);
                        else if (play_type == 1) aff = 0.75 + 0.012 * (t3_r > 60.0 ? t3_r - 60.0 : 0.0);
                        else if (play_type == 5) aff = (pos >= 3) ? 1.45 : 0.75;
                        else if (play_type == 3) aff = 0.80 + 0.008 * (rf_r > 60.0 ? rf_r - 60.0 : 0.0) + (pos <= 2 ? 0.15 : 0.0);
                        double w = base_u * fat_u * aff;
                        shw[k] = w > 0.02 ? w : 0.02;
                    }
                    int sh_k = weighted_idx(shw, 5, &rng);
                    int shooter = off_5[sh_k];
                    int sh_pos = (int)off_t->p[shooter * P_STRIDE + P_POS];

                    double dw[5];
                    for (int k = 0; k < 5; k++) {
                        int d_pos = (int)def_t->p[def_5[k] * P_STRIDE + P_POS];
                        double c = POS_COMPAT[sh_pos][d_pos];
                        double w = c * c + 0.10;
                        dw[k] = w > 0.08 ? w : 0.08;
                    }
                    int defender = def_5[weighted_idx(dw, 5, &rng)];

                    /* 4. Zone selection */
                    double tac_3m = 1.0 + tac_w * (t_3f_m - 1.0);
                    double tac_rm = 1.0 + tac_w * (t_rf_m - 1.0);
                    double t_3_emph = off_t->three_emph * 1.12 * three_rate_m * tac_3m;
                    double zw[5];
                    const double *sp = &off_t->p[shooter * P_STRIDE];
                    if (is_orb_reset) {
                        zw[0] = sp[P_FREQ0] * 1.95 * tac_rm;
                        zw[1] = sp[P_FREQ1] * 1.35;
                        zw[2] = sp[P_FREQ2] * 0.55;
                        zw[3] = sp[P_FREQ3] * 0.85 * t_3_emph;
                        zw[4] = sp[P_FREQ4] * 0.70 * t_3_emph;
                    } else {
                        zw[0] = sp[P_FREQ0] * tac_rm;
                        zw[1] = sp[P_FREQ1];
                        zw[2] = sp[P_FREQ2];
                        zw[3] = sp[P_FREQ3] * t_3_emph;
                        zw[4] = sp[P_FREQ4] * t_3_emph;
                    }
                    int zone = weighted_idx(zw, 5, &rng);
                    int is_three = (zone >= 3);

                    /* 5. Make probability */
                    double base_fg = sp[P_FG0 + zone];
                    double tac_fg = (zone == 0) ? t_rim_fg :
                                    (zone == 1) ? (0.6 * t_rim_fg + 0.4 * t_mid_fg) :
                                    (zone == 2) ? t_mid_fg : t_3_fg;

                    double tm_ast_sum = 0.0;
                    for (int k = 0; k < 5; k++) if (k != sh_k) tm_ast_sum += off_t->p[off_5[k] * P_STRIDE + P_AST];
                    double tm_ast_avg = tm_ast_sum * 0.25;
                    double assist_share = is_three ? (1.0 - sp[P_UNAST3]) : (1.0 - sp[P_UNAST2]);
                    double playm_delta = playm_w * (tm_ast_avg - 0.145) * 0.24 * assist_share;

                    double def_dbpm_sum = 0.0;
                    double def_delta;
                    if (zone <= 1) {
                        double max_rp = -1e9, sum_rp = 0.0;
                        for (int k = 0; k < 5; k++) {
                            int di = def_5[k];
                            double rp = def_t->px[di * PX_STRIDE + PX_RIM_PROT];
                            if (rp > max_rp) max_rp = rp;
                            sum_rp += rp;
                            def_dbpm_sum += def_t->px[di * PX_STRIDE + PX_DBPM];
                        }
                        double rp_avg = max_rp * 0.55 + (sum_rp * 0.2) * 0.45;
                        def_delta = -def_w * ((rp_avg - 80.5) * 0.0022 + (def_dbpm_sum * 0.2) * 0.0085);
                    } else {
                        double sum_pd = 0.0;
                        for (int k = 0; k < 5; k++) {
                            int di = def_5[k];
                            sum_pd += def_t->px[di * PX_STRIDE + PX_PERIM_D];
                            def_dbpm_sum += def_t->px[di * PX_STRIDE + PX_DBPM];
                        }
                        double pd_avg = def_t->px[defender * PX_STRIDE + PX_PERIM_D] * 0.60 + (sum_pd * 0.2) * 0.40;
                        def_delta = -def_w * ((pd_avg - 76.0) * 0.0018 + (def_dbpm_sum * 0.2) * 0.0070);
                    }

                    /* Use dynamic 2026-27 league baselines (fixes hardcoded 114.5/0.545 bias!) */
                    double sys_delta = sys_w * (
                        ((off_t->ortg - lg_ortg) + (def_t->drtg - lg_drtg)) * 0.0018
                        + (def_t->opp_efg - lg_opp_efg) * 0.35
                        + (off_t->coach_iq - def_t->coach_iq) * 0.00035
                    );
                    double res_delta = res_w * (off_t->off_residual + def_t->def_residual);
                    int gap = scores[off_side] - scores[def_side];
                    double score_eff = 0.0;
                    if (abs(gap) >= 10) {
                        double em = (double)(abs(gap) - 10);
                        if (em > 18.0) em = 18.0;
                        em *= 0.00075;
                        score_eff = (gap > 0) ? -em : em;
                    }
                    double form_d = form_w * off_t->px[shooter * PX_STRIDE + PX_FORM_OFF];
                    double fat_v = fatigue[off_side][shooter];
                    double fat_d = -0.055 * (fat_v > 0.22 ? fat_v - 0.22 : 0.0) * fat_scale
                                 - (1.0 - sp[P_HEALTH]) * 0.35;
                    double rest_d = -(off_side == 1 ? h_rest_pen : a_rest_pen);
                    double alt_d = (off_side == 0) ? -vis_alt_pen : 0.0;
                    double hca_d = (off_side == 1) ? hca_boost : -hca_boost;
                    double cal_d = is_three ? fg3_off : fg2_off;
                    double mp_d = (off_side == 1) ? mp_fg_home : mp_fg_away;

                    double make_prob = clipd(
                        base_fg + tac_w * tac_fg + playm_delta + def_delta + sys_delta
                        + res_delta + score_eff + form_d + fat_d + rest_d + alt_d
                        + hca_d + cal_d + mp_d,
                        0.12, 0.85
                    );

                    /* 6. Shooting foul check */
                    double sh_ftr_m = clipd(sp[P_FTR] / 0.245, 0.45, 2.25);
                    double df_m = clipd(def_t->p[defender * P_STRIDE + P_PF] / 0.0407, 0.60, 1.65);
                    double sf_prob = clipd(BASE_SF[zone] * sh_ftr_m * df_m * crew_foul_m * crew_fta_m * bias_m * tac_foul * foul_cal, 0.005, 0.46);
                    if (rng_u(&rng) < sf_prob) {
                        fouls[def_side][defender]++;
                        pf_cnt[def_side]++;
                        team_fouls_q[def_side]++;
                        double and1_p = make_prob * (zone == 0 ? 0.42 : (!is_three ? 0.30 : 0.24));
                        int is_and1 = (rng_u(&rng) < and1_p);
                        if (is_and1) {
                            scores[off_side] += (is_three ? 3 : 2);
                            if (is_three) pa3_cnt[off_side]++;
                        }
                        int ft_n = is_and1 ? 1 : (is_three ? 3 : 2);
                        double ftp = sp[P_FT_PCT];
                        int made_last = 0;
                        for (int fi = 0; fi < ft_n; fi++) {
                            fta_cnt[off_side]++;
                            if (rng_u(&rng) < ftp) { scores[off_side]++; made_last = (fi == ft_n - 1); }
                        }
                        if (!made_last) {
                            double orb_w = 0.0, drb_w = 0.0;
                            for (int k = 0; k < 5; k++) {
                                orb_w += off_t->p[off_5[k] * P_STRIDE + P_ORB];
                                drb_w += def_t->p[def_5[k] * P_STRIDE + P_DRB];
                            }
                            orb_w *= 0.48 * orb_cal;
                            if (rng_u(&rng) < orb_w / (orb_w + drb_w + 1e-6)) {
                                orb_cnt[off_side]++; is_orb_reset = 1; continue;
                            } else {
                                prev_drb = 1;
                            }
                        }
                        break;
                    }

                    /* 7. Normal FGA (blocks attributed on misses — empirical fg_rim already includes blocks!) */
                    if (is_three) pa3_cnt[off_side]++;
                    if (rng_u(&rng) < make_prob) {
                        scores[off_side] += (is_three ? 3 : 2);
                        break;
                    } else {
                        double orb_w = 0.0, drb_w = 0.0;
                        for (int k = 0; k < 5; k++) {
                            orb_w += off_t->p[off_5[k] * P_STRIDE + P_ORB];
                            drb_w += def_t->p[def_5[k] * P_STRIDE + P_DRB];
                        }
                        orb_w *= off_t->orb_crash * orb_cal * 0.96 * (is_three ? 1.06 : 1.0);
                        if (rng_u(&rng) < orb_w / (orb_w + drb_w + 1e-6)) {
                            orb_cnt[off_side]++;
                            is_orb_reset = 1;
                            continue;
                        } else {
                            prev_drb = 1;
                            break;
                        }
                    }
                }
                off_side = def_side;
            }

            if (quarter >= 4 && scores[0] != scores[1]) break;
            quarter++;
            if (quarter > 8) {
                if (scores[0] == scores[1]) scores[1] += 2;
                break;
            }
        }

        out_h_score[sim] = (double)scores[1];
        out_a_score[sim] = (double)scores[0];
        out_poss[sim] = 0.5 * (poss_cnt[0] + poss_cnt[1]);
        out_h_pf[sim] = (double)pf_cnt[1];
        out_a_pf[sim] = (double)pf_cnt[0];
        out_h_fta[sim] = (double)fta_cnt[1];
        out_a_fta[sim] = (double)fta_cnt[0];
        out_h_3pa[sim] = (double)pa3_cnt[1];
        out_a_3pa[sim] = (double)pa3_cnt[0];
        out_h_tov[sim] = (double)tov_cnt[1];
        out_a_tov[sim] = (double)tov_cnt[0];
        out_h_orb[sim] = (double)orb_cnt[1];
        out_a_orb[sim] = (double)orb_cnt[0];
        out_ot[sim] = (quarter > 4) ? 1 : 0;
    }
}
