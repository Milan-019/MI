"""MI auction model v2: IPL + SMAT domestic data, phase-weighted surplus,
XI overseas opportunity cost, walk-away ceilings, and Empirical-Bayes uncertainty.

Run:  python model.py            (uses the settings below, writes CSVs + charts)
      python model.py --purse 32.6 --no-charts
Ball-by-ball data: Cricsheet (ODC-BY), IPL (to 31 May 2026) + SMAT (2022/23-2026/27).
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

# ---- assumptions: change these and re-run ----
SEASONS = {2023: .3, 2024: .45, 2025: .7, 2026: 1.0}  # recency weights
WANKHEDE_WEIGHT = 1.5      # extra weight for balls at Wankhede
WICKET_RUNS = 6.0          # run value of one wicket
SHRINK = {"bat": 150, "bowl": 200}   # "average player" balls mixed in
MIN_BALLS = 60             # below this a player is left unrated
MIN_SPLIT_BALLS = 24       # min balls at home/away to report a split rating
SMAT_WEIGHT = 0.30         # domestic SMAT ball weight vs IPL (1.0)
SMAT_TRANS = {"bat": (-0.04, 0.40), "bowl": (-0.03, 0.25)}  # (intercept, slope) SMAT -> IPL
PHASE_GAP_GAIN = 10.0      # extra Step 4 bowling weight per 100% phase shortfall vs league
WALK_AWAY_ALPHA = 0.20     # min marginal MI RAA/match per extra Rs 1 Cr over pivot option
CONTENTION_BUMP = 0.08     # price multiplier bump per high-purse rival targeting same gap
RIVAL_COMMIT_CAP = 90.0    # rivals under Rs 90 Cr committed have major auction firepower
CI80_Z = 1.2816            # 80% Empirical-Bayes credible interval z-score
# role slots to buy: (name, Indian only)
SLOTS = [("keeper", True), ("spinner", True), ("spinner", False),
         ("pacer", True), ("pacer", False), ("allrounder", False)]
BACKUPS, BACKUP_COST = 3, 0.30


def load():
    d = pd.read_csv("data/deliveries.csv", low_memory=False)
    m = pd.read_csv("data/matches.csv")[["match_id", "venue"]]
    d["season"] = d.season.astype(str).str[:4].astype(int)
    d = d[d.season.isin(list(SEASONS)) & (d.innings <= 2)].merge(m, on="match_id")
    d["comp"] = "IPL"
    d["wk"] = d.venue.str.contains("Wankhede")
    d["w"] = d.season.map(SEASONS) * np.where(d.wk, WANKHEDE_WEIGHT, 1.0)
    d["conceded"] = d.total_runs - np.where(d.extras_type.isin(["byes", "legbyes"]), d.extras_runs, 0)
    d["faced"] = 1 - d.is_wide
    d["out"] = (d.player_out == d.batter).astype(int)

    if os.path.exists("data/smat_deliveries.csv"):
        s = pd.read_csv("data/smat_deliveries.csv", low_memory=False)
        s = s[s.season.isin(list(SEASONS)) & (s.innings <= 2)].copy()
        s["comp"] = "SMAT"
        s["wk"] = False
        s["w"] = s.season.map(SEASONS) * SMAT_WEIGHT
        s["faced"] = 1 - s.is_wide
        s["out"] = (s.player_out == s.batter).astype(int)
        cols = ["match_id", "season", "innings", "batting_team", "bowling_team", "over",
                "batter", "bowler", "runs_batter", "total_runs", "is_wide", "is_noball",
                "conceded", "player_out", "bowler_wicket", "venue", "comp", "wk", "w", "faced", "out"]
        d = pd.concat([d[cols], s[cols]], ignore_index=True)

    d["phase"] = pd.cut(d.over, [0, 6, 15, 20], labels=["powerplay", "middle", "death"])
    return d


def _ball_residuals(d, bowl_weights=None):
    """Attach season/phase/venue-adjusted per-ball values, with SMAT->IPL translation."""
    d = d.copy()
    base = d.groupby(["comp", "season", "phase"], observed=True)[["conceded", "runs_batter", "bowler_wicket", "out"]].transform("mean")
    comp_mean = d.groupby("comp").total_runs.transform("mean")
    venue = d.groupby(["comp", "venue"]).total_runs.agg(["mean", "size"]).reset_index()
    venue = venue.merge(d.groupby("comp").total_runs.mean().rename("cmean"), on="comp")
    venue["factor"] = 1 + (venue["mean"] / venue["cmean"] - 1) * venue["size"] / (venue["size"] + 3000)
    f = d[["comp", "venue"]].merge(venue[["comp", "venue", "factor"]], on=["comp", "venue"], how="left")["factor"].to_numpy()
    bowl_runs = base.conceded * f - d.conceded
    bowl_wkt = WICKET_RUNS * (d.bowler_wicket - base.bowler_wicket)
    if bowl_weights is not None:
        p = d.phase.astype(str)
        bowl_runs = p.map(bowl_weights["runs"]) * bowl_runs
        bowl_wkt = p.map(bowl_weights["wkt"]) * bowl_wkt
    d["bowl"] = bowl_runs + bowl_wkt
    d["bat"] = d.runs_batter - base.runs_batter * f - WICKET_RUNS * (d.out - base.out)
    is_smat = d.comp == "SMAT"
    if is_smat.any():
        b_int, b_slp = SMAT_TRANS["bat"]
        w_int, w_slp = SMAT_TRANS["bowl"]
        d.loc[is_smat, "bat"] = b_int + b_slp * d.loc[is_smat, "bat"]
        d.loc[is_smat, "bowl"] = w_int + w_slp * d.loc[is_smat, "bowl"]
    return d


def _aggregate_ratings(d, shrink=SHRINK, mw_ref=None):
    """Aggregate ball-level residuals into Empirical-Bayes impact and posterior SD."""
    out = {}
    for kind, col, rows in [("bat", "batter", d[d.faced == 1]), ("bowl", "bowler", d)]:
        sigma2 = rows.loc[rows.comp == "IPL", kind].var() if (rows.comp == "IPL").any() else rows[kind].var()
        r = rows.assign(wv=rows[kind] * rows.w, w2=rows.w ** 2, ipl_b=(rows.comp == "IPL").astype(int))
        g = r.groupby(col).agg(wv=("wv", "sum"), w=("w", "sum"), w2=("w2", "sum"),
                               balls=("w", "size"), ipl_balls=("ipl_b", "sum"), games=("match_id", "nunique"))
        if mw_ref is not None:
            mw = mw_ref[kind]
        else:
            ipl_rows = r[r.comp == "IPL"]
            mw = ipl_rows.w.mean() if len(ipl_rows) > 0 else r.w.mean()
        g["per_ball"] = g.wv / (g.w + shrink[kind] * mw)
        cap = 24 if kind == "bowl" else 40
        bpg = (g.balls / g.games).clip(upper=cap)
        g["impact"] = g.per_ball * bpg
        # Effective sample size in IPL-equivalent ball units (accounts for SMAT 0.30x & recency)
        n_eff = (g.w / mw).clip(upper=(g.w ** 2) / g.w2.replace(0, np.nan))
        g["sd"] = np.sqrt(sigma2 / (n_eff + shrink[kind])) * bpg
        out[kind] = g
    return out


def rate(d, bowl_weights=None):
    """Runs above an average player, per match, adjusted for season, phase and venue."""
    res = _ball_residuals(d, bowl_weights=bowl_weights)
    return _aggregate_ratings(res)


def rate_splits(d, bowl_weights=None):
    """Home (Wankhede) and Away IPL ratings on the same league-adjusted ball residuals."""
    ipl = d[d.comp == "IPL"]
    res = _ball_residuals(ipl, bowl_weights=bowl_weights)
    mw_ref = {"bat": res.loc[res.faced == 1, "w"].mean(), "bowl": res["w"].mean()}
    split_shrink = {"bat": SHRINK["bat"] * 0.5, "bowl": SHRINK["bowl"] * 0.5}
    return {
        "home": _aggregate_ratings(res[res.wk], shrink=split_shrink, mw_ref=mw_ref),
        "away": _aggregate_ratings(res[~res.wk], shrink=split_shrink, mw_ref=mw_ref),
    }


def backtest(d):
    """Do 2023-25 IPL ratings predict 2026 IPL? Correlation of per-ball ratings."""
    ipl = d[d.comp == "IPL"]
    past, now = rate(ipl[ipl.season < 2026]), rate(ipl[ipl.season == 2026])
    res = {}
    for k in ("bat", "bowl"):
        j = past[k].join(now[k], lsuffix="_past", rsuffix="_now", how="inner")
        j = j[(j.balls_past >= MIN_BALLS) & (j.balls_now >= MIN_BALLS)]
        res[k] = (np.corrcoef(j.per_ball_past, j.per_ball_now)[0, 1], len(j))
    return res


def player_value(name, names, ratings, lookup, min_balls=MIN_BALLS):
    keys = [name] + str(lookup.get(name, "")).split("|")
    total, var_sum = 0.0, 0.0
    balls = {"bat": 0, "bowl": 0}
    ipl_balls = 0
    for kind in ("bat", "bowl"):
        hit = [k for k in keys if k in ratings[kind].index]
        if hit:
            row = ratings[kind].loc[hit[0]]
            balls[kind] = int(row.balls)
            ipl_balls += int(row.get("ipl_balls", row.balls))
            if row.balls >= min_balls:
                total += row.impact
                if "sd" in row and pd.notna(row.sd):
                    var_sum += float(row.sd) ** 2
    rated = max(balls.values()) >= min_balls
    src = "Unrated" if not rated else ("IPL" if ipl_balls == sum(balls.values()) else ("SMAT" if ipl_balls == 0 else "IPL+SMAT"))
    return (round(total, 2) if rated else np.nan), balls["bat"], balls["bowl"], (round(np.sqrt(var_sum), 2) if rated else np.nan), src


# hand-checked: initials alone would pick the wrong person or nobody
OVERRIDES = {"Rohit Sharma": "RG Sharma", "Suryakumar Yadav": "SA Yadav",
             "Chris Green": "CJ Green", "Sachin Yadav": "Sachin Yadav"}


def find_name(name, universe):
    """Match 'Jasprit Bumrah' to Cricsheet's 'JJ Bumrah' (surname + first initial, unique only)."""
    if name in OVERRIDES:
        return OVERRIDES[name]
    if name in universe:
        return name
    first, last = name.split()[0], name.split()[-1]
    hits = [u for u in universe if u.split()[-1] == last and u[0] == first[0]]
    return hits[0] if len(hits) == 1 else ""


def _split_tag(home_val, away_val):
    if pd.notna(home_val) and pd.notna(away_val):
        if home_val > 0 and away_val > 0:
            return "14-Game Core"
        if home_val > 0:
            return "Wankhede Specialist"
        if away_val > 0:
            return "Away/Grip Specialist"
        return "Depth/Negative"
    if pd.notna(home_val):
        return "Wankhede Only (>0)" if home_val > 0 else "Wankhede Only (<=0)"
    if pd.notna(away_val):
        return "Away Only (>0)" if away_val > 0 else "Away Only (<=0)"
    return "Unrated"


def _risk_tier(val, ci_lo, ci_hi, balls):
    if pd.isna(val):
        return "Unrated"
    if ci_lo > 0:
        return "High-Floor Core"
    if val > 0 and balls < 250:
        return "High-Ceiling Sleeper"
    if val > 0:
        return "Positive / Moderate Var"
    return "Low-Floor / Negative"


def build_pool(ratings, mi_ratings=None, splits=None):
    pool = pd.read_csv("data/players_2027.csv")
    nm = pd.read_csv("data/name_map.csv").fillna("")
    lookup = dict(zip(nm.pool_name, nm.cricsheet_names))
    nm_status = dict(zip(nm.pool_name, nm.status))
    prof = pd.read_csv("data/player_profiles.csv").set_index("name").tags.fillna("").to_dict()
    universe = set(ratings["bat"].index) | set(ratings["bowl"].index)
    rows = []
    for p in pool.itertuples():
        if p.name in OVERRIDES:
            lookup[p.name] = OVERRIDES[p.name]
        elif not lookup.get(p.name) and nm_status.get(p.name) != "override_not_found":
            lookup[p.name] = find_name(p.name, universe)
        value, bb, wb, _, src = player_value(p.name, universe, ratings, lookup)
        if mi_ratings is not None:
            mi_value, _, _, mi_sd, _ = player_value(p.name, universe, mi_ratings, lookup)
        else:
            mi_value, _, _, mi_sd, _ = player_value(p.name, universe, ratings, lookup)
        ci_lo = round(mi_value - CI80_Z * mi_sd, 2) if pd.notna(mi_value) and pd.notna(mi_sd) else np.nan
        ci_hi = round(mi_value + CI80_Z * mi_sd, 2) if pd.notna(mi_value) and pd.notna(mi_sd) else np.nan
        raa_home = splits["home"] and player_value(p.name, universe, splits["home"], lookup, MIN_SPLIT_BALLS)[0] if splits else np.nan
        raa_away = splits["away"] and player_value(p.name, universe, splits["away"], lookup, MIN_SPLIT_BALLS)[0] if splits else np.nan
        tags = set(str(prof.get(p.name, "")).split(";"))
        role = None
        if p.role == "Wicketkeeper":
            role = "keeper"
        elif p.role == "All-rounder":
            role = "allrounder"
        elif p.role == "Bowler":
            role = "spinner" if tags & {"spin", "wrist", "finger", "mystery"} else (
                "pacer" if tags & {"pace", "express", "newball"} else None)
        rows.append(dict(
            name=p.name, country=p.country, role=role, source=src, tags=";".join(sorted(t for t in tags if t)),
            value=value, mi_value=mi_value, mi_sd=mi_sd, ci80_lo=ci_lo, ci80_hi=ci_hi,
            risk_tier=_risk_tier(mi_value, ci_lo, ci_hi, bb + wb),
            raa_home=raa_home, raa_away=raa_away, split_tag=_split_tag(raa_home, raa_away),
            bat_balls=bb, bowl_balls=wb, base_cr=p.base_lakh / 100,
        ))
    return pd.DataFrame(rows)


def assumed_price(pool):
    """Rough guess, not a forecast: last recorded auction/retention price if known,
    else base price plus Rs 0.6 cr per run/match of value."""
    price = pool.base_cr + 0.6 * pool.value.clip(lower=0).fillna(0)
    last = pd.read_csv("data/price_anchors.csv").sort_values("year").groupby("name").price_cr.last()
    price = pool.name.map(last).fillna(price)
    try:  # your own estimates win: columns name,price_cr
        own = pd.read_csv("data/my_prices.csv").set_index("name").price_cr
        price = pool.name.map(own).fillna(price)
    except FileNotFoundError:
        pass
    return price.clip(lower=pool.base_cr).round(2)


def rival_bottlenecks():
    """Count high-purse rivals (< Rs 90 Cr committed) short in each key role/skill."""
    sq = pd.read_csv("data/squads_2027.csv")
    rivals = sq[sq.team != "MI"]
    spend = rivals.groupby("team").salary_cr.sum()
    big = spend[spend < RIVAL_COMMIT_CAP].index
    sub = rivals[rivals.team.isin(big)]
    needs = {}
    for team, g in sub.groupby("team"):
        sk = g.skills.fillna("")
        needs[team] = {
            "keeper": int((g.role == "WK").sum() < 2),
            "death": int(sk.str.contains("death").sum() < 2),
            "spinner": int(sk.str.contains("spin").sum() < 5),
            "pacer": int(sk.str.contains("pace").sum() < 7),
            "allrounder": int(((g.role == "AR") & sk.str.contains("pace")).sum() < 2),
        }
    return pd.DataFrame(needs).T


def apply_contention(pool, bottlenecks):
    """Adjust estimated prices upward for roles targeted by high-purse rivals."""
    demand = bottlenecks.sum().to_dict()
    counts = []
    for row in pool.itertuples():
        tags = set(str(row.tags).split(";"))
        d_cnt = 0
        if row.role == "keeper":
            d_cnt = demand.get("keeper", 0)
        elif row.role == "pacer":
            d_cnt = demand.get("death", 0) if "death" in tags else demand.get("pacer", 0)
        elif row.role == "spinner":
            d_cnt = demand.get("spinner", 0)
        elif row.role == "allrounder":
            d_cnt = demand.get("allrounder", 0) if "pace" in tags else demand.get("spinner", 0)
        counts.append(int(d_cnt))
    out = pool.copy()
    out["rival_demand"] = counts
    out["contested_price_cr"] = (out.price_cr * (1.0 + CONTENTION_BUMP * out.rival_demand)).clip(lower=out.base_cr).round(2)
    return out


def attach_walk_away(plan, pool, alpha=WALK_AWAY_ALPHA, price_col="price_cr"):
    """For each pick, compute P_max = P_next + (R_MI,i - R_MI,next) / alpha."""
    picked = set(plan.name)
    os_picked = int((plan.country != "India").sum())
    pmax_list, pivot_list = [], []
    for row in plan.itertuples():
        role = row.slot.replace("Indian ", "")
        indian = row.slot.startswith("Indian ")
        # Respect overseas headroom if the 2-OS auction cap is already saturated by other picks
        other_os = os_picked - (0 if row.country == "India" else 1)
        must_indian = indian or (other_os >= 2)
        alts = pool[
            (pool.role == role)
            & (True if not must_indian else (pool.country == "India"))
            & (pool.mi_value.notna())
            & (~pool.name.isin(picked))
        ]
        lower = alts[alts.mi_value <= row.mi_value].copy()
        if len(lower) > 0:
            lower["pmax"] = lower[price_col] + (row.mi_value - lower.mi_value) / alpha
            pivot = lower.sort_values("pmax").iloc[0]
            pmax_list.append(round(float(pivot.pmax), 2))
            pivot_list.append(f"{pivot['name']} (Rs {pivot[price_col]:.2f}Cr, {pivot.mi_value:+.2f})")
        else:
            pmax_list.append(round(float(getattr(row, price_col)), 2))
            pivot_list.append("No cheaper pivot")
    out = plan.copy()
    out["p_max_cr"] = pmax_list
    out["pivot_player"] = pivot_list
    return out


def optimise(pool, purse, banned=(), score_col="mi_value", price_col="price_cr"):
    score_col = score_col if score_col in pool.columns else "value"
    price_col = price_col if price_col in pool.columns else "price_cr"
    c = pool[pool[score_col].notna() & pool.role.notna() & ~pool.name.isin(banned)].reset_index(drop=True)
    pairs = [(i, s) for i in range(len(c)) for s, (role, indian) in enumerate(SLOTS)
             if c.role[i] == role and (not indian or c.country[i] == "India")]
    A, lo, hi = [], [], []

    def add(mask, low, high):
        A.append([float(m) for m in mask]); lo.append(low); hi.append(high)

    for s in range(len(SLOTS)):
        add([q == s for _, q in pairs], 1, 1)
    for i in range(len(c)):
        add([p == i for p, _ in pairs], 0, 1)
    add([c.country[i] != "India" for i, _ in pairs], 0, 2)
    add([c[price_col][i] for i, _ in pairs], 0, purse - BACKUPS * BACKUP_COST)
    res = milp(-np.array([c[score_col][i] for i, _ in pairs]), constraints=LinearConstraint(A, lo, hi),
               integrality=np.ones(len(pairs)), bounds=Bounds(0, 1))
    if not res.success:
        raise SystemExit("No squad fits these constraints: " + res.message)
    picks = [(SLOTS[s], c.iloc[i]) for (i, s), x in zip(pairs, res.x) if x > .5]
    return pd.DataFrame([dict(
        slot=("Indian " if ind else "") + r, name=p["name"], country=p.country, source=p.get("source", ""),
        value=p.value, mi_value=p[score_col], ci80_lo=p.get("ci80_lo", np.nan), ci80_hi=p.get("ci80_hi", np.nan),
        raa_home=p.get("raa_home", np.nan), raa_away=p.get("raa_away", np.nan), split_tag=p.get("split_tag", ""),
        price_cr=p.price_cr, contested_price_cr=p.get("contested_price_cr", p.price_cr),
        bat_balls=p.bat_balls, bowl_balls=p.bowl_balls,
    ) for (r, ind), p in picks])


def xi_scenarios(pool, retained_df, purse):
    """Joint Auction + Best Playing XI MILP quantifying the Overseas WK opportunity cost."""
    ret = retained_df[retained_df.mi_value.notna()].copy().reset_index(drop=True)
    ret["retained"] = True
    c_pool = pool[pool.mi_value.notna() & pool.role.notna()].copy().reset_index(drop=True)
    c_pool["retained"] = False
    cols = ["name", "country", "role", "mi_value", "bat_balls", "bowl_balls", "price_cr", "retained"]
    ret["price_cr"] = 0.0

    def solve_joint(ret_sub, force_os_wk=False, force_ind_wk=False, allow_skip_ind_wk=False):
        all_p = pd.concat([ret_sub[cols], c_pool[cols]], ignore_index=True)
        n_ret, n_pool, n_all = len(ret_sub), len(c_pool), len(all_p)
        active_slots = [s for s in SLOTS if not (allow_skip_ind_wk and s == ("keeper", True))]
        pairs = [(i, s) for i in range(n_pool) for s, (role, indian) in enumerate(active_slots)
                 if c_pool.role[i] == role and (not indian or c_pool.country[i] == "India")]
        n_pairs = len(pairs)
        A, lo, hi = [], [], []
        def add(coeffs, l, h): A.append(coeffs); lo.append(l); hi.append(h)

        for s in range(len(active_slots)):
            add([1.0 if q == s else 0.0 for _, q in pairs] + [0.0] * n_all, 1, 1)
        for i in range(n_pool):
            add([1.0 if p == i else 0.0 for p, _ in pairs] + [0.0] * n_all, 0, 1)
        add([1.0 if c_pool.country[i] != "India" else 0.0 for i, _ in pairs] + [0.0] * n_all, 0, 2)
        add([float(c_pool.price_cr[i]) for i, _ in pairs] + [0.0] * n_all, 0, purse - BACKUPS * BACKUP_COST)
        for i in range(n_pool):
            row = [-1.0 if p == i else 0.0 for p, _ in pairs] + [0.0] * n_all
            row[n_pairs + n_ret + i] = 1.0
            add(row, -1.0, 0.0)
        add([0.0] * n_pairs + [1.0] * n_all, 11, 11)
        add([0.0] * n_pairs + [1.0 if all_p.country[j] != "India" else 0.0 for j in range(n_all)], 0, 4)
        add([0.0] * n_pairs + [1.0 if all_p.role[j] == "keeper" else 0.0 for j in range(n_all)], 1, 2)
        add([0.0] * n_pairs + [1.0 if all_p.bowl_balls[j] >= 60 else 0.0 for j in range(n_all)], 5, 11)
        if force_os_wk:
            add([0.0] * n_pairs + [1.0 if (all_p.role[j] == "keeper" and all_p.country[j] != "India") else 0.0 for j in range(n_all)], 1, 2)
        if force_ind_wk:
            add([0.0] * n_pairs + [1.0 if (all_p.role[j] == "keeper" and all_p.country[j] == "India") else 0.0 for j in range(n_all)], 1, 2)
            add([0.0] * n_pairs + [1.0 if (all_p.role[j] == "keeper" and all_p.country[j] != "India") else 0.0 for j in range(n_all)], 0, 0)

        obj = np.array([-0.02 * float(c_pool.mi_value[i]) for i, _ in pairs] + [-float(all_p.mi_value[j]) for j in range(n_all)])
        res = milp(obj, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(n_pairs + n_all), bounds=Bounds(0, 1))
        xi = all_p[res.x[n_pairs:] > 0.5].sort_values("mi_value", ascending=False)
        buys = [c_pool.iloc[i]["name"] for (i, _), v in zip(pairs, res.x[:n_pairs]) if v > 0.5]
        return xi, buys, round(float(xi.mi_value.sum()), 2)

    xi_a, buys_a, val_a = solve_joint(ret, force_os_wk=True, allow_skip_ind_wk=True)
    xi_b, buys_b, val_b = solve_joint(ret, force_ind_wk=True)
    ret_no_rick = ret[ret.name != "Ryan Rickelton"].reset_index(drop=True)
    xi_c1, buys_c1, val_c1 = solve_joint(ret_no_rick, force_os_wk=True, allow_skip_ind_wk=True)
    xi_c2, buys_c2, val_c2 = solve_joint(ret_no_rick, force_ind_wk=True)

    def summarize(label, xi, buys, val, base_val, note):
        os_list = xi[xi.country != "India"].name.tolist()
        wks = xi[xi.role == "keeper"].name.tolist()
        wk_row = xi[xi.role == "keeper"].iloc[0]
        unused = [b for b in buys if b not in set(xi.name)]
        return dict(
            scenario=label, xi_mi_value=val, delta_vs_base=round(val - base_val, 2),
            os_starters=", ".join(os_list), wk_starter=", ".join(wks),
            bench_buys=", ".join(unused) if unused else "None",
            note=note.format(wk=wk_row["name"], wk_val=wk_row.mi_value),
        )

    return pd.DataFrame([
        summarize("A: Overseas WK starts (Rickelton)", xi_a, buys_a, val_a, val_a, "3 non-WK OS slots; {wk} ({wk_val:+.2f}) leads WK"),
        summarize("B: Indian WK starts (4th OS unlocked)", xi_b, buys_b, val_b, val_a, "Unlocks 4th OS slot; {wk} ({wk_val:+.2f}) keeps"),
        summarize("C1: Contingency (Rickelton out, de Kock OS WK)", xi_c1, buys_c1, val_c1, val_c1, "{wk} ({wk_val:+.2f}) keeps; 3 non-WK OS slots"),
        summarize("C2: Contingency (Rickelton out, Indian WK starts)", xi_c2, buys_c2, val_c2, val_c1, "Unlocks 4th OS slot; {wk} ({wk_val:+.2f}) keeps"),
    ])


def phase_gap(d):
    s = d[(d.comp == "IPL") & (d.season == 2026)]
    out = []
    for label, x in [("MI", s[s.bowling_team == "Mumbai Indians"]), ("League", s)]:
        g = x.groupby("phase", observed=True).agg(runs=("conceded", "sum"), balls=("faced", "size"),
                                                 legal=("is_noball", "size"), wkts=("bowler_wicket", "sum"),
                                                 wides=("is_wide", "sum"), nb=("is_noball", "sum"))
        legal = g.balls - g.wides - g.nb
        out.append(pd.DataFrame({f"{label}_econ": g.runs / legal * 6, f"{label}_balls_per_wkt": legal / g.wkts}))
    return pd.concat(out, axis=1).round(2)


def phase_weights(gap, gain=PHASE_GAP_GAIN):
    """Turn MI's 2026 phase bowling shortfalls into Step 4 (runs, wicket) weights."""
    runs = 1.0 + gain * (gap.MI_econ / gap.League_econ - 1).clip(lower=0)
    wkt = 1.0 + gain * (gap.MI_balls_per_wkt / gap.League_balls_per_wkt - 1).clip(lower=0)
    return pd.DataFrame({"runs": runs, "wkt": wkt}).round(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--purse", type=float, default=30.25)
    ap.add_argument("--no-charts", action="store_true")
    args = ap.parse_args()
    purse = args.purse

    d = load()
    ratings = rate(d)
    print("BACKTEST (2023-25 rating vs 2026):")
    for k, (r, n) in backtest(d).items():
        print(f"  {k}: correlation {r:.2f} over {n} players")

    gaps = phase_gap(d)
    weights = phase_weights(gaps)
    print("\nMI BOWLING 2026 vs LEAGUE:\n", gaps.to_string())
    print("\nSTEP 4 PHASE WEIGHTS (runs, wkt):\n", weights.to_string())

    mi_ratings = rate(d, bowl_weights=weights)
    splits = rate_splits(d, bowl_weights=weights)
    universe = set(ratings["bat"].index) | set(ratings["bowl"].index)
    squad = pd.read_csv("data/squads_2027.csv").query("team == 'MI'")
    ret_rows = []
    for row in squad.itertuples():
        v, bb, wb, _, _ = player_value(row.player, universe, ratings, {row.player: find_name(row.player, universe)})
        mv, _, _, msd, _ = player_value(row.player, universe, mi_ratings, {row.player: find_name(row.player, universe)})
        role = {"WK": "keeper", "AR": "allrounder", "BAT": "batter", "BOWL": "bowler"}[row.role]
        ret_rows.append(dict(
            player=row.player, name=row.player, country="OS" if row.overseas else "India",
            role=role, value=v, mi_value=mv, mi_sd=msd, bat_balls=bb, bowl_balls=wb,
        ))
    squad_v = pd.DataFrame(ret_rows).sort_values("value", ascending=False)
    print("\nRETAINED SQUAD (runs per match above average):\n",
          squad_v[["player", "country", "role", "value", "mi_value", "bat_balls", "bowl_balls"]].to_string(index=False))

    pool = build_pool(ratings, mi_ratings, splits)
    pool["price_cr"] = assumed_price(pool)
    bottlenecks = rival_bottlenecks()
    pool = apply_contention(pool, bottlenecks)
    pool.sort_values("mi_value", ascending=False).to_csv("output_pool_ratings.csv", index=False)
    squad_v[["player", "value", "mi_value", "bat_balls", "bowl_balls"]].to_csv("output_mi_squad.csv", index=False)
    print(f"\nPool: {len(pool)} players, {pool.value.notna().sum()} rated ({pool.source.value_counts().to_dict()})")
    print("\nHIGH-PURSE RIVAL BOTTLENECKS (< Rs 90 Cr spent):\n", bottlenecks.to_string())

    plan = attach_walk_away(optimise(pool, purse), pool)
    plan.to_csv("output_plan.csv", index=False)
    cols = ["slot", "name", "country", "source", "value", "mi_value", "ci80_lo", "ci80_hi", "raa_home", "raa_away",
            "price_cr", "contested_price_cr", "p_max_cr", "pivot_player"]
    print(f"\nPLAN A (purse {purse}):\n", plan[cols].to_string(index=False),
          "\nspend:", round(plan.price_cr.sum(), 2), "| contested spend:", round(plan.contested_price_cr.sum(), 2))

    plan_b = attach_walk_away(optimise(pool, purse, banned=set(plan.name)), pool)
    print("\nPLAN B (if Plan A players are lost):\n", plan_b[cols].to_string(index=False),
          "\nspend:", round(plan_b.price_cr.sum(), 2))

    plan_cont = attach_walk_away(optimise(pool, purse, price_col="contested_price_cr"), pool, price_col="contested_price_cr")
    print("\nCONTESTED PLAN (under rival bidding-war prices):\n", plan_cont[cols].to_string(index=False),
          "\ncontested spend:", round(plan_cont.contested_price_cr.sum(), 2))

    xi_df = xi_scenarios(pool, squad_v, purse)
    xi_df.to_csv("output_xi_scenarios.csv", index=False)
    print("\nPLAYING-XI OVERSEAS OPPORTUNITY COST (Scenario A vs B):\n", xi_df.to_string(index=False))

    if not args.no_charts:
        import charts
        os.makedirs("charts", exist_ok=True)
        charts.generate_all(gaps, weights, xi_df, plan, pool, out_dir="charts")
        print("\nSaved slide visuals to mi_model/charts/")
