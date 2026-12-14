"""Shared IPL + SMAT ball-by-ball rating engine, phase diagnostics, and pool builder."""
import os
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")

SEASONS = {2023: .3, 2024: .45, 2025: .7, 2026: 1.0}  # recency weights
WICKET_RUNS = 6.0          # run value of one wicket
SHRINK = {"bat": 150, "bowl": 200}   # "average player" balls mixed in
MIN_BALLS = 60             # below this a player is left unrated
MIN_SPLIT_BALLS = 24       # min balls at home/away or single phase to report split
SMAT_WEIGHT = 0.30         # domestic SMAT ball weight vs IPL (1.0)
SMAT_TRANS = {"bat": (-0.04, 0.40), "bowl": (-0.03, 0.25)}  # (intercept, slope) SMAT -> IPL
PHASE_GAP_GAIN = 10.0      # extra bowling weight per 100% phase shortfall vs league
WALK_AWAY_ALPHA = 0.20     # min marginal RAA/match per extra Rs 1 Cr over pivot option
CONTENTION_BUMP = 0.08     # price multiplier bump per high-purse rival targeting same gap
RIVAL_COMMIT_CAP = 90.0    # rivals under Rs 90 Cr committed have major auction firepower
CI80_Z = 1.2816            # 80% Empirical-Bayes credible interval z-score

# hand-checked: initials alone would pick the wrong person or nobody
OVERRIDES = {
    "Rohit Sharma": "RG Sharma",
    "Suryakumar Yadav": "SA Yadav",
    "Bhuvneshwar Kumar": "B Kumar",
    "Chris Green": "CJ Green",
    "Sachin Yadav": "Sachin Yadav",
}


def data_path(filename):
    return os.path.join(DATA_DIR, filename)


def load(home_venues=("Wankhede",), home_weight=1.5):
    """Load IPL + SMAT deliveries; weight IPL balls at any venue matching `home_venues`."""
    if isinstance(home_venues, str):
        home_venues = (home_venues,)
    pattern = "|".join(home_venues) if home_venues else "$^"

    d = pd.read_csv(data_path("deliveries.csv"), low_memory=False)
    m = pd.read_csv(data_path("matches.csv"))[["match_id", "venue"]]
    d["season"] = d.season.astype(str).str[:4].astype(int)
    d = d[d.season.isin(list(SEASONS)) & (d.innings <= 2)].merge(m, on="match_id")
    d["comp"] = "IPL"
    d["is_home"] = d.venue.str.contains(pattern, na=False)
    d["w"] = d.season.map(SEASONS) * np.where(d.is_home, home_weight, 1.0)
    d["conceded"] = d.total_runs - np.where(d.extras_type.isin(["byes", "legbyes"]), d.extras_runs, 0)
    d["faced"] = 1 - d.is_wide
    d["out"] = (d.player_out == d.batter).astype(int)

    smat_file = data_path("smat_deliveries.csv")
    if os.path.exists(smat_file):
        s = pd.read_csv(smat_file, low_memory=False)
        s = s[s.season.isin(list(SEASONS)) & (s.innings <= 2)].copy()
        s["comp"] = "SMAT"
        s["is_home"] = False
        s["w"] = s.season.map(SEASONS) * SMAT_WEIGHT
        s["faced"] = 1 - s.is_wide
        s["out"] = (s.player_out == s.batter).astype(int)
        cols = ["match_id", "season", "innings", "batting_team", "bowling_team", "over",
                "batter", "bowler", "runs_batter", "total_runs", "is_wide", "is_noball",
                "conceded", "player_out", "bowler_wicket", "venue", "comp", "is_home", "w", "faced", "out"]
        d = pd.concat([d[cols], s[cols]], ignore_index=True)

    d["phase"] = pd.cut(d.over, [0, 6, 15, 20], labels=["powerplay", "middle", "death"])
    return d


def _ball_residuals(d, bowl_weights=None):
    """Attach season/phase/venue-adjusted per-ball values, with SMAT->IPL translation."""
    d = d.copy()
    base = d.groupby(["comp", "season", "phase"], observed=True)[
        ["conceded", "runs_batter", "bowler_wicket", "out"]
    ].transform("mean")
    venue = d.groupby(["comp", "venue"]).total_runs.agg(["mean", "size"]).reset_index()
    venue = venue.merge(d.groupby("comp").total_runs.mean().rename("cmean"), on="comp")
    venue["factor"] = 1 + (venue["mean"] / venue["cmean"] - 1) * venue["size"] / (venue["size"] + 3000)
    f = d[["comp", "venue"]].merge(venue[["comp", "venue", "factor"]], on=["comp", "venue"], how="left")["factor"].to_numpy()
    bowl_runs = base.conceded * f - d.conceded
    bowl_wkt = WICKET_RUNS * (d.bowler_wicket - base.bowler_wicket)
    d["bowl_wkt_raw"] = bowl_wkt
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
        d.loc[is_smat, "bowl_wkt_raw"] = w_slp * d.loc[is_smat, "bowl_wkt_raw"]
    return d


def _aggregate_ratings(d, shrink=SHRINK, mw_ref=None):
    """Aggregate ball-level residuals into Empirical-Bayes impact and posterior SD."""
    out = {}
    for kind, col, rows in [("bat", "batter", d[d.faced == 1]), ("bowl", "bowler", d)]:
        sigma2 = rows.loc[rows.comp == "IPL", kind].var() if (rows.comp == "IPL").any() else rows[kind].var()
        r = rows.assign(wv=rows[kind] * rows.w, w2=rows.w ** 2, ipl_b=(rows.comp == "IPL").astype(int))
        g = r.groupby(col).agg(
            wv=("wv", "sum"), w=("w", "sum"), w2=("w2", "sum"),
            balls=("w", "size"), ipl_balls=("ipl_b", "sum"), games=("match_id", "nunique"),
        )
        if mw_ref is not None:
            mw = mw_ref[kind]
        else:
            ipl_rows = r[r.comp == "IPL"]
            mw = ipl_rows.w.mean() if len(ipl_rows) > 0 else r.w.mean()
        g["per_ball"] = g.wv / (g.w + shrink[kind] * mw)
        cap = 24 if kind == "bowl" else 40
        bpg = (g.balls / g.games).clip(upper=cap)
        g["impact"] = g.per_ball * bpg
        n_eff = (g.w / mw).clip(upper=(g.w ** 2) / g.w2.replace(0, np.nan))
        g["sd"] = np.sqrt(sigma2 / (n_eff + shrink[kind])) * bpg
        out[kind] = g
    return out


def rate(d, bowl_weights=None):
    """Runs above an average player, per match, adjusted for season, phase and venue."""
    res = _ball_residuals(d, bowl_weights=bowl_weights)
    return _aggregate_ratings(res)


def rate_by_phase(d, bowl_weights=None):
    """Rate bowlers separately in powerplay, middle, and death (plus middle wicket value)."""
    res = _ball_residuals(d, bowl_weights=bowl_weights)
    ipl_rows = res[res.comp == "IPL"]
    mw = ipl_rows.w.mean() if len(ipl_rows) > 0 else res.w.mean()
    phase_shrink = SHRINK["bowl"] * 0.4
    out = {}
    for ph in ("powerplay", "middle", "death"):
        sub = res[res.phase == ph]
        r = sub.assign(wv=sub["bowl"] * sub.w, ww=sub["bowl_wkt_raw"] * sub.w)
        g = r.groupby("bowler").agg(wv=("wv", "sum"), ww=("ww", "sum"), w=("w", "sum"),
                                    balls=("w", "size"), games=("match_id", "nunique"))
        cap = 12
        bpg = (g.balls / g.games).clip(upper=cap)
        g["impact"] = g.wv / (g.w + phase_shrink * mw) * bpg
        g["wkt_impact"] = g.ww / (g.w + phase_shrink * mw) * bpg
        out[ph] = g
    return out


def rate_splits(d, bowl_weights=None):
    """Home and Away IPL ratings on the same league-adjusted ball residuals."""
    ipl = d[d.comp == "IPL"]
    res = _ball_residuals(ipl, bowl_weights=bowl_weights)
    mw_ref = {"bat": res.loc[res.faced == 1, "w"].mean(), "bowl": res["w"].mean()}
    split_shrink = {"bat": SHRINK["bat"] * 0.5, "bowl": SHRINK["bowl"] * 0.5}
    return {
        "home": _aggregate_ratings(res[res.is_home], shrink=split_shrink, mw_ref=mw_ref),
        "away": _aggregate_ratings(res[~res.is_home], shrink=split_shrink, mw_ref=mw_ref),
    }


def backtest(d):
    """Do 2023-25 IPL ratings predict 2026 IPL? Correlation of per-ball ratings."""
    ipl = d[d.comp == "IPL"]
    past, now = rate(ipl[ipl.season < 2026]), rate(ipl[ipl.season == 2026])
    res = {}
    for k in ("bat", "bowl"):
        j = past[k].join(now[k], lsuffix="_past", rsuffix="_now", how="inner")
        j = j[(j.balls_past >= MIN_BALLS) & (j.balls_now >= MIN_BALLS)]
        res[k] = (round(float(np.corrcoef(j.per_ball_past, j.per_ball_now)[0, 1]), 2), len(j))
    return res


def find_name(name, universe):
    """Match 'Jasprit Bumrah' to Cricsheet's 'JJ Bumrah' (surname + first initial, unique only)."""
    if name in OVERRIDES:
        return OVERRIDES[name]
    if name in universe:
        return name
    first, last = name.split()[0], name.split()[-1]
    hits = [u for u in universe if u.split()[-1] == last and u[0] == first[0]]
    return hits[0] if len(hits) == 1 else ""


def player_value(name, ratings, lookup, min_balls=MIN_BALLS):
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


def _phase_bowler_stats(name, phase_ratings, lookup):
    keys = [name] + str(lookup.get(name, "")).split("|")
    res = {}
    for ph in ("powerplay", "middle", "death"):
        tbl = phase_ratings[ph]
        hit = [k for k in keys if k in tbl.index]
        if hit and tbl.loc[hit[0], "balls"] >= MIN_SPLIT_BALLS:
            res[f"{ph}_bowl"] = round(float(tbl.loc[hit[0], "impact"]), 2)
            if ph == "middle":
                res["mid_wkt_bowl"] = round(float(tbl.loc[hit[0], "wkt_impact"]), 2)
        else:
            res[f"{ph}_bowl"] = np.nan
            if ph == "middle":
                res["mid_wkt_bowl"] = np.nan
    return res


def classify_spin_style(tags):
    if not (tags & {"spin", "wrist", "finger", "mystery"}):
        return ""
    if "mystery" in tags:
        return "mystery"
    if "wrist" in tags:
        return "wrist"
    if "leftarm" in tags:
        return "leftarm"
    if "finger" in tags:
        return "finger"
    return "spin_other"


def classify_pace_style(tags):
    if not (tags & {"pace", "express", "newball", "death"}):
        return ""
    if "death" in tags:
        return "death"
    if "newball" in tags:
        return "newball"
    if "leftarm" in tags:
        return "leftarm_pace"
    return "pace"


def _split_tag(home_val, away_val):
    if pd.notna(home_val) and pd.notna(away_val):
        if home_val > 0 and away_val > 0:
            return "14-Game Core"
        if home_val > 0:
            return "Home Specialist"
        if away_val > 0:
            return "Away/Grip Specialist"
        return "Depth/Negative"
    if pd.notna(home_val):
        return "Home Only (>0)" if home_val > 0 else "Home Only (<=0)"
    if pd.notna(away_val):
        return "Away Only (>0)" if away_val > 0 else "Away Only (<=0)"
    return "Unrated"


def _risk_tier(val, ci_lo, balls):
    if pd.isna(val):
        return "Unrated"
    if ci_lo > 0:
        return "High-Floor Core"
    if val > 0 and balls < 250:
        return "High-Ceiling Sleeper"
    if val > 0:
        return "Positive / Moderate Var"
    return "Low-Floor / Negative"


def build_pool(ratings, team_ratings=None, splits=None, phase_ratings=None):
    pool = pd.read_csv(data_path("players_2027.csv"))
    nm = pd.read_csv(data_path("name_map.csv")).fillna("")
    lookup = dict(zip(nm.pool_name, nm.cricsheet_names))
    nm_status = dict(zip(nm.pool_name, nm.status))
    prof = pd.read_csv(data_path("player_profiles.csv")).set_index("name").tags.fillna("").to_dict()
    universe = set(ratings["bat"].index) | set(ratings["bowl"].index)
    rows = []
    for p in pool.itertuples():
        if p.name in OVERRIDES:
            lookup[p.name] = OVERRIDES[p.name]
        elif not lookup.get(p.name) and nm_status.get(p.name) != "override_not_found":
            lookup[p.name] = find_name(p.name, universe)
        value, bb, wb, _, src = player_value(p.name, ratings, lookup)
        if team_ratings is not None:
            team_val, _, _, sd, _ = player_value(p.name, team_ratings, lookup)
        else:
            team_val, _, _, sd, _ = player_value(p.name, ratings, lookup)
        ci_lo = round(team_val - CI80_Z * sd, 2) if pd.notna(team_val) and pd.notna(sd) else np.nan
        ci_hi = round(team_val + CI80_Z * sd, 2) if pd.notna(team_val) and pd.notna(sd) else np.nan
        raa_home = player_value(p.name, splits["home"], lookup, MIN_SPLIT_BALLS)[0] if splits else np.nan
        raa_away = player_value(p.name, splits["away"], lookup, MIN_SPLIT_BALLS)[0] if splits else np.nan
        tags = {t for t in str(prof.get(p.name, "")).split(";") if t}
        role = None
        if p.role == "Wicketkeeper":
            role = "keeper"
        elif p.role == "All-rounder":
            role = "allrounder"
        elif p.role == "Bowler":
            role = "spinner" if tags & {"spin", "wrist", "finger", "mystery"} else (
                "pacer" if tags & {"pace", "express", "newball"} else None)
        elif p.role == "Batter":
            role = "batter"
        sp_style = classify_spin_style(tags)
        pc_style = classify_pace_style(tags) if p.role == "Bowler" else ""
        top_order = p.role in ("Batter", "Wicketkeeper", "All-rounder") and (
            bool(tags & {"opener", "top"}) or (p.role == "Batter" and "finisher" not in tags)
        )
        ph_stats = _phase_bowler_stats(p.name, phase_ratings, lookup) if phase_ratings else {}
        rows.append(dict(
            name=p.name, country=p.country, raw_role=p.role, role=role,
            spin_style=sp_style, pace_style=pc_style, top_order=top_order,
            source=src, tags=";".join(sorted(tags)),
            value=value, team_value=team_val, sd=sd, ci80_lo=ci_lo, ci80_hi=ci_hi,
            risk_tier=_risk_tier(team_val, ci_lo, bb + wb),
            raa_home=raa_home, raa_away=raa_away, split_tag=_split_tag(raa_home, raa_away),
            bat_balls=bb, bowl_balls=wb, base_cr=p.base_lakh / 100, **ph_stats,
        ))
    return pd.DataFrame(rows)


def assumed_price(pool):
    """Rough guess, not a forecast: last recorded auction/retention price if known,
    else base price plus Rs 0.6 cr per run/match of value."""
    price = pool.base_cr + 0.6 * pool.value.clip(lower=0).fillna(0)
    last = pd.read_csv(data_path("price_anchors.csv")).sort_values("year").groupby("name").price_cr.last()
    price = pool.name.map(last).fillna(price)
    my_prices = data_path("my_prices.csv")
    if os.path.exists(my_prices):
        own = pd.read_csv(my_prices).set_index("name").price_cr
        price = pool.name.map(own).fillna(price)
    return price.clip(lower=pool.base_cr).round(2)


def rival_bottlenecks(exclude_team="MI"):
    """Count high-purse rivals (< Rs 90 Cr committed) short in each key role/skill."""
    sq = pd.read_csv(data_path("squads_2027.csv"))
    rivals = sq[sq.team != exclude_team]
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


def phase_gap(d, team_name="Mumbai Indians", col_prefix="MI", season=2026):
    s = d[(d.comp == "IPL") & (d.season == season)]
    out = []
    for label, x in [(col_prefix, s[s.bowling_team == team_name]), ("League", s)]:
        g = x.groupby("phase", observed=True).agg(
            runs=("conceded", "sum"), balls=("faced", "size"),
            wkts=("bowler_wicket", "sum"), wides=("is_wide", "sum"), nb=("is_noball", "sum"),
        )
        legal = g.balls - g.wides - g.nb
        out.append(pd.DataFrame({f"{label}_econ": g.runs / legal * 6, f"{label}_balls_per_wkt": legal / g.wkts}))
    return pd.concat(out, axis=1).round(2)


def phase_weights(gap, col_prefix="MI", gain=PHASE_GAP_GAIN):
    """Turn a team's 2026 phase bowling shortfalls into Step 4 (runs, wicket) weights."""
    runs = 1.0 + gain * (gap[f"{col_prefix}_econ"] / gap.League_econ - 1).clip(lower=0)
    wkt = 1.0 + gain * (gap[f"{col_prefix}_balls_per_wkt"] / gap.League_balls_per_wkt - 1).clip(lower=0)
    return pd.DataFrame({"runs": runs, "wkt": wkt}).round(2)


def rate_squad(team_code, ratings, team_ratings=None, phase_ratings=None):
    """Rate all retained players for a franchise from squads_2027.csv."""
    universe = set(ratings["bat"].index) | set(ratings["bowl"].index)
    sq = pd.read_csv(data_path("squads_2027.csv")).query("team == @team_code")
    rows = []
    for row in sq.itertuples():
        lookup = {row.player: find_name(row.player, universe)}
        v, bb, wb, _, src = player_value(row.player, ratings, lookup)
        if team_ratings is not None:
            tv, _, _, tsd, _ = player_value(row.player, team_ratings, lookup)
        else:
            tv, _, _, tsd, _ = player_value(row.player, ratings, lookup)
        tags = {t for t in str(row.skills).split(";") if t and t != "nan"}
        role = {"WK": "keeper", "AR": "allrounder", "BAT": "batter", "BOWL": "bowler"}[row.role]
        ph = _phase_bowler_stats(row.player, phase_ratings, lookup) if phase_ratings else {}
        rows.append(dict(
            player=row.player, name=row.player, country="OS" if row.overseas else "India",
            role=role, salary_cr=row.salary_cr, skills=str(row.skills),
            spin_style=classify_spin_style(tags), pace_style=classify_pace_style(tags) if row.role == "BOWL" else "",
            source=src, value=v, team_value=tv, sd=tsd, bat_balls=bb, bowl_balls=wb, **ph,
        ))
    return pd.DataFrame(rows).sort_values("team_value", ascending=False, na_position="last")
