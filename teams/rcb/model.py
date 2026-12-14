"""RCB auction model: Chinnaswamy 1.5x, SMAT layer, middle-overs spin focus,
bowling styles, marginal-upgrade objective, 50% purse cap, and stress tests.

Run from repo root:
  python teams/rcb/model.py
  python teams/rcb/model.py --include-raipur   (only if Raipur is confirmed for 2027)
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT_DIR = os.path.join(HERE, "output")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import core

# ---- RCB assumptions ----
DEFAULT_PURSE = 14.15       # Rs 130 Cr cap - Rs 115.85 Cr retained (20 players, 7 OS)
MAX_SLOTS = 5
MAX_OS_AUCTION = 1
BENCH_WEIGHT = 0.30         # bench/rotation picks count at 0.3x starter upgrades
MAX_PLAYER_SHARE = 0.50     # cap any single target at 50% of purse (Rs 7.08 Cr)
SMALL_SAMPLE_BALLS = 120    # flag targets below this in small-sample warnings


def _incumbents(squad_v):
    """Look up RCB's current baseline RAA in each target slot from squads_2027.csv."""
    by_name = squad_v.set_index("player")["rcb_value"].to_dict()
    names = {"suyash": "Suyash Sharma", "dayal": "Yash Dayal",
             "shepherd": "Romario Shepherd", "duffy": "Jacob Duffy",
             "padikkal": "Devdutt Padikkal"}
    out = {}
    for key, name in names.items():
        v = by_name.get(name, np.nan)
        if pd.isna(v):
            print(f"WARNING: {name} is unrated, baseline set to 0.00")
            v = 0.0
        out[key] = float(v)
    return out


def build_rcb_slots(incumbents, hazlewood_out=False):
    """Define RCB's 4 targeted slots + 1 optional value-only 5th slot."""
    os_weight = 1.0 if hazlewood_out else BENCH_WEIGHT
    os_base = incumbents["duffy"] if hazlewood_out else incumbents["shepherd"]
    os_inc_name = "Jacob Duffy (Hazlewood out -> starter)" if hazlewood_out else "Romario Shepherd (bench)"
    return [
        dict(
            slot="middle_spinner", required=False, weight=1.0, indian_only=False,
            incumbent_name="Suyash Sharma", incumbent_val=incumbents["suyash"],
            mask_fn=lambda p: (p.role == "spinner"),
        ),
        dict(
            slot="indian_quick", required=False, weight=1.0, indian_only=True,
            incumbent_name="Yash Dayal", incumbent_val=incumbents["dayal"],
            mask_fn=lambda p: (p.role == "pacer") & (p.country == "India"),
        ),
        dict(
            slot="overseas_allrounder", required=False, weight=os_weight, indian_only=False,
            incumbent_name=os_inc_name, incumbent_val=os_base,
            mask_fn=lambda p: (p.country != "India") & (
                (p.role == "allrounder") | (hazlewood_out & (p.role == "pacer"))
            ),
        ),
        dict(
            slot="indian_top_backup", required=False, weight=BENCH_WEIGHT, indian_only=True,
            incumbent_name="Devdutt Padikkal (bench)", incumbent_val=incumbents["padikkal"],
            mask_fn=lambda p: p.top_order & (p.country == "India"),
        ),
        dict(
            slot="optional_5th", required=False, weight=BENCH_WEIGHT, indian_only=False,
            incumbent_name="Replacement (>0.00)", incumbent_val=0.0,
            mask_fn=lambda p: p.role.notna(),
        ),
    ]


def _slot_upgrade(player_val, slot_cfg):
    # Bench-only slots should only claim an upgrade if the candidate is positive above replacement
    if slot_cfg["weight"] < 1.0 and player_val <= 0:
        return 0.0
    raw_diff = player_val - slot_cfg["incumbent_val"]
    if raw_diff <= 0:
        return 0.0
    return round(float(slot_cfg["weight"] * raw_diff), 3)


def optimise_rcb(pool, purse, slots, banned=(), price_mult=1.0):
    """Maximize total marginal upgrade over RCB's current players under 50% cap & 1 OS limit."""
    max_single = MAX_PLAYER_SHARE * purse
    c = pool[pool.team_value.notna() & ~pool.name.isin(banned)].copy().reset_index(drop=True)
    c["eff_price"] = (c.price_cr * price_mult).clip(lower=c.base_cr).round(2)
    c = c[c.eff_price <= max_single].reset_index(drop=True)

    c["adj_value"] = (0.7 * c.team_value + 0.3 * c.ci80_lo).fillna(c.team_value)

    pairs, upgrades = [], []
    for s_idx, cfg in enumerate(slots):
        eligible = cfg["mask_fn"](c)
        if cfg["indian_only"]:
            eligible = eligible & (c.country == "India")
        for i in np.where(eligible)[0]:
            upg = _slot_upgrade(float(c.loc[i, "adj_value"]), cfg)
            if upg > 0:
                pairs.append((int(i), s_idx))
                upgrades.append(upg)

    if not pairs:
        return pd.DataFrame()

    A, lo, hi = [], [], []
    def add(mask, l, h):
        A.append([float(m) for m in mask]); lo.append(l); hi.append(h)

    for s_idx, cfg in enumerate(slots):
        add([q == s_idx for _, q in pairs], 1 if cfg["required"] else 0, 1)
    for i in range(len(c)):
        add([p == i for p, _ in pairs], 0, 1)
    add([c.country[i] != "India" for i, _ in pairs], 0, MAX_OS_AUCTION)
    add([c.eff_price[i] for i, _ in pairs], 0, purse)

    # Small cost tie-breaker (-1e-4 * price) ensures ties favor higher upgrade-per-crore
    obj = np.array([-(u - 1e-4 * float(c.eff_price[i])) for (i, _), u in zip(pairs, upgrades)])
    res = milp(obj, constraints=LinearConstraint(A, lo, hi),
               integrality=np.ones(len(pairs)), bounds=Bounds(0, 1))
    if not res.success:
        raise SystemExit("RCB optimisation failed: " + res.message)

    picks = []
    for (i, s_idx), u, x in zip(pairs, upgrades, res.x):
        if x > 0.5:
            p = c.iloc[i]
            cfg = slots[s_idx]
            style = p.spin_style or p.pace_style or p.raw_role
            picks.append(dict(
                slot=cfg["slot"], name=p["name"], country=p.country, style=style,
                source=p.source, rcb_value=p.team_value, incumbent=cfg["incumbent_name"],
                incumbent_val=round(cfg["incumbent_val"], 2), slot_weight=cfg["weight"],
                marginal_upgrade=round(u, 2), eff_price_cr=p.eff_price,
                upgrade_per_cr=round(u / max(p.eff_price, 0.01), 2),
                ci80_lo=p.ci80_lo, ci80_hi=p.ci80_hi,
                mid_bowl=p.get("mid_bowl", np.nan), mid_wkt_bowl=p.get("mid_wkt_bowl", np.nan),
                bat_balls=p.bat_balls, bowl_balls=p.bowl_balls,
            ))
    plan = pd.DataFrame(picks)
    kept = attach_rcb_walk_away(plan, c, slots, purse)
    rejected = set(plan.get("name", [])) - set(kept.get("name", []))
    if rejected:
        return optimise_rcb(pool, purse, slots, set(banned) | rejected, price_mult)
    return kept


def attach_rcb_walk_away(plan, c_pool, slots, purse, alpha=core.WALK_AWAY_ALPHA):
    """Walk-away ceiling capped at 50% of purse using marginal upgrade vs next-best pivot."""
    if plan.empty:
        return plan
    max_single = round(MAX_PLAYER_SHARE * purse, 2)
    picked = set(plan.name)
    os_used = int((plan.country != "India").sum())
    slot_map = {cfg["slot"]: cfg for cfg in slots}
    pmax_list, pivot_list, warn_list = [], [], []

    for row in plan.itertuples():
        room = purse - (plan.eff_price_cr.sum() - row.eff_price_cr)
        limit = round(float(min(max_single, room)), 2)
        cfg = slot_map[row.slot]
        other_os = os_used - (0 if row.country == "India" else 1)
        must_indian = cfg["indian_only"] or (other_os >= MAX_OS_AUCTION)
        mask = cfg["mask_fn"](c_pool) & (~c_pool.name.isin(picked))
        if must_indian:
            mask = mask & (c_pool.country == "India")
        alts = c_pool[mask].copy()
        alts["alt_upg"] = alts.adj_value.apply(lambda v: _slot_upgrade(float(v), cfg))
        lower = alts[alts.alt_upg <= row.marginal_upgrade].copy()
        if len(lower) > 0:
            lower["pmax"] = lower.eff_price + (row.marginal_upgrade - lower.alt_upg) / alpha
            pivot = lower.sort_values("pmax").iloc[0]
            pmax = min(limit, round(float(pivot.pmax), 2))
            pmax_list.append(pmax)
            pivot_list.append(f"{pivot['name']} (Rs {pivot.eff_price:.2f}Cr, +{pivot.alt_upg:.2f})")
        else:
            pmax_list.append(limit)
            pivot_list.append("No cheaper pivot (purse/50% cap)")
        tot_balls = int(row.bat_balls + row.bowl_balls)
        if row.source == "SMAT":
            warn = f"SMAT-only ({tot_balls}b)"
        elif tot_balls < SMALL_SAMPLE_BALLS:
            warn = f"Low sample ({tot_balls}b)"
        else:
            warn = "OK"
        warn_list.append(warn)

    out = plan.copy()
    out["p_max_cr"] = pmax_list
    out["pivot_player"] = pivot_list
    out["sample_flag"] = warn_list
    thin = out.sample_flag != "OK"
    out.loc[thin, "p_max_cr"] = np.minimum(
        out.loc[thin, "p_max_cr"], (3 * out.loc[thin, "eff_price_cr"]).round(2)
    )
    out = out[(out.marginal_upgrade >= 0.5) & (out.eff_price_cr <= out.p_max_cr)].reset_index(drop=True)
    return out


def run_stress_tests(pool, purse, incumbents, plan_a):
    """Run the 3 required stress tests: +30% prices, no first choice, Hazlewood out."""
    slots_base = build_rcb_slots(incumbents, hazlewood_out=False)
    slots_no_haz = build_rcb_slots(incumbents, hazlewood_out=True)

    plan_p30 = optimise_rcb(pool, purse, slots_base, price_mult=1.30)
    plan_b = optimise_rcb(pool, purse, slots_base, banned=set(plan_a.name))
    plan_no_haz = optimise_rcb(pool, purse, slots_no_haz)

    rows = []
    for label, df in [
        ("Baseline (Plan A)", plan_a),
        ("Stress 1: Prices +30%", plan_p30),
        ("Stress 2: Plan A Lost (Plan B)", plan_b),
        ("Stress 3: Hazlewood Unavailable", plan_no_haz),
    ]:
        rows.append(dict(
            scenario=label,
            comparable_to_plan_a="No" if "Hazlewood" in label else "Yes",
            slots_filled=f"{len(df)}/{MAX_SLOTS}",
            total_upgrade=round(float(df.marginal_upgrade.sum()), 2) if not df.empty else 0.0,
            total_spend_cr=round(float(df.eff_price_cr.sum()), 2) if not df.empty else 0.0,
            os_pick=", ".join(df[df.country != "India"].name.tolist()) if not df.empty else "None",
            picks=" | ".join(f"{r.slot}: {r.name} (Rs {r.eff_price_cr:.2f}Cr, +{r.marginal_upgrade:.2f})" for r in df.itertuples()),
        ))
    return pd.DataFrame(rows), plan_b, plan_p30, plan_no_haz


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--purse", type=float, default=DEFAULT_PURSE)
    ap.add_argument("--include-raipur", action="store_true", help="Include Raipur alongside Chinnaswamy at 1.5x")
    ap.add_argument("--no-charts", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    home_venues = ("Chinnaswamy", "Raipur") if args.include_raipur else ("Chinnaswamy",)
    d = core.load(home_venues=home_venues, home_weight=1.5)
    ratings = core.rate(d)

    bt = core.backtest(d)
    print(f"RCB MODEL | Purse: Rs {args.purse:.2f} Cr | Home 1.5x: {home_venues} | Max single bid (50%): Rs {MAX_PLAYER_SHARE * args.purse:.2f} Cr")
    print("BACKTEST (2023-25 IPL vs 2026 IPL):")
    for k, (r, n) in bt.items():
        print(f"  {k}: correlation {r:.2f} over {n} players")

    gaps = core.phase_gap(d, team_name="Royal Challengers Bengaluru", col_prefix="RCB")
    weights = core.phase_weights(gaps, col_prefix="RCB")
    gaps.to_csv(os.path.join(OUT_DIR, "phase_gaps.csv"))
    print("\nRCB BOWLING 2026 vs LEAGUE:\n", gaps.to_string())
    print("\nRCB STEP 4 PHASE WEIGHTS (runs, wkt):\n", weights.to_string())

    rcb_ratings = core.rate(d, bowl_weights=weights)
    phase_ratings = core.rate_by_phase(d, bowl_weights=weights)
    splits = core.rate_splits(d, bowl_weights=weights)

    squad_v = core.rate_squad("RCB", ratings, rcb_ratings, phase_ratings).rename(columns={"team_value": "rcb_value"})
    squad_v.to_csv(os.path.join(OUT_DIR, "squad_ratings.csv"), index=False)
    print("\nRCB RETAINED SQUAD (20 players, 7 OS, Rs 115.85 Cr committed):")
    print(squad_v[["player", "country", "role", "spin_style", "pace_style", "source", "value", "rcb_value", "bat_balls", "bowl_balls"]].to_string(index=False))

    spin_counts = squad_v[squad_v.spin_style != ""].groupby("spin_style").size().to_dict()
    print(f"\nRCB RETAINED SPIN STYLES: {spin_counts} (mystery=0; wrist relies solely on Suyash Sharma at {squad_v.set_index('player').loc['Suyash Sharma', 'rcb_value']:+.2f})")

    pool = core.build_pool(ratings, rcb_ratings, splits, phase_ratings).rename(columns={"team_value": "rcb_value"})
    # Keep compatibility with core.py columns cleanly
    pool["team_value"] = pool["rcb_value"]
    pool["price_cr"] = core.assumed_price(pool)
    pool.sort_values("rcb_value", ascending=False).to_csv(os.path.join(OUT_DIR, "pool_ratings.csv"), index=False)

    unrated_squad = squad_v[squad_v.rcb_value.isna()].player.tolist()
    print(f"\nHONEST DIAGNOSTICS: Pool {len(pool)} players -> {pool.rcb_value.notna().sum()} rated ({pool.source.value_counts().to_dict()}), "
          f"{pool.rcb_value.isna().sum()} unrated | Unrated retained: {unrated_squad}")

    inc = _incumbents(squad_v)
    slots = build_rcb_slots(inc, hazlewood_out=False)
    plan_a = optimise_rcb(pool, args.purse, slots)
    plan_a.to_csv(os.path.join(OUT_DIR, "plan_a.csv"), index=False)

    if not plan_a.empty:
        card = plan_a[["slot", "name", "eff_price_cr", "p_max_cr", "pivot_player", "sample_flag"]].copy()
        card["left_if_paid_max"] = (args.purse - plan_a.eff_price_cr.sum()
                                    + plan_a.eff_price_cr - plan_a.p_max_cr).round(2)
        card.to_csv(os.path.join(OUT_DIR, "bid_card.csv"), index=False)
        print("\nBID CARD (each P_max assumes other targets bought at assumed prices):\n", card.to_string(index=False))

    stress_df, plan_b, plan_p30, plan_no_haz = run_stress_tests(pool, args.purse, inc, plan_a)
    plan_b.to_csv(os.path.join(OUT_DIR, "plan_b.csv"), index=False)
    stress_df.to_csv(os.path.join(OUT_DIR, "stress_tests.csv"), index=False)

    show_cols = ["slot", "name", "country", "style", "source", "rcb_value", "incumbent", "marginal_upgrade",
                 "eff_price_cr", "upgrade_per_cr", "p_max_cr", "sample_flag"]
    if not plan_a.empty:
        print(f"\nPLAN A (Best upgrade/Cr, 50% cap Rs {MAX_PLAYER_SHARE*args.purse:.2f}Cr):\n",
              plan_a[show_cols].to_string(index=False), f"\ntotal spend: Rs {plan_a.eff_price_cr.sum():.2f} Cr | total upgrade: +{plan_a.marginal_upgrade.sum():.2f}")
    else:
        print("\nPLAN A: No rated target clears >=0.50 RAA and walk-away discipline.")
    if not plan_b.empty:
        print("\nPLAN B (if Plan A targets are lost):\n",
              plan_b[show_cols].to_string(index=False), f"\ntotal spend: Rs {plan_b.eff_price_cr.sum():.2f} Cr | total upgrade: +{plan_b.marginal_upgrade.sum():.2f}")
    else:
        print("\nPLAN B (if Plan A targets are lost): None — no remaining rated target clears >=0.50 RAA and walk-away discipline.")
    print("\nSTRESS TESTS (+30% prices | Plan A lost | Hazlewood unavailable):\n",
          stress_df[["scenario", "comparable_to_plan_a", "slots_filled", "total_upgrade", "total_spend_cr", "os_pick", "picks"]].to_string(index=False))

    if not args.no_charts:
        import charts
        charts.generate_rcb_chart(gaps, squad_v, plan_a, stress_df, os.path.join(OUT_DIR, "rcb_auction_chart.png"))
        if not plan_a.empty:
            charts.generate_bid_card(card, plan_a, plan_b, args.purse, os.path.join(OUT_DIR, "rcb_bid_card.png"))
        print(f"\nSaved RCB outputs & charts to {OUT_DIR}")
