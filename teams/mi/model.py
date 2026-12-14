"""MI auction model: isolated runner using shared core.py and data/.

Run from repo root:  python teams/mi/model.py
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

# MI-specific auction constraints
SLOTS = [("keeper", True), ("spinner", True), ("spinner", False),
         ("pacer", True), ("pacer", False), ("allrounder", False)]
BACKUPS, BACKUP_COST = 3, 0.30
MAX_OS_AUCTION = 2
MI_ROLE_ALLOWED = {"keeper", "spinner", "pacer", "allrounder"}


def attach_walk_away(plan, pool, alpha=core.WALK_AWAY_ALPHA, price_col="price_cr"):
    picked = set(plan.name)
    os_picked = int((plan.country != "India").sum())
    pmax_list, pivot_list = [], []
    for row in plan.itertuples():
        role = row.slot.replace("Indian ", "")
        indian = row.slot.startswith("Indian ")
        other_os = os_picked - (0 if row.country == "India" else 1)
        must_indian = indian or (other_os >= MAX_OS_AUCTION)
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
    c = pool[pool[score_col].notna() & pool.role.isin(MI_ROLE_ALLOWED) & ~pool.name.isin(banned)].reset_index(drop=True)
    pairs = [(i, s) for i in range(len(c)) for s, (role, indian) in enumerate(SLOTS)
             if c.role[i] == role and (not indian or c.country[i] == "India")]
    A, lo, hi = [], [], []
    def add(mask, low, high):
        A.append([float(m) for m in mask]); lo.append(low); hi.append(high)
    for s in range(len(SLOTS)):
        add([q == s for _, q in pairs], 1, 1)
    for i in range(len(c)):
        add([p == i for p, _ in pairs], 0, 1)
    add([c.country[i] != "India" for i, _ in pairs], 0, MAX_OS_AUCTION)
    add([c[price_col][i] for i, _ in pairs], 0, purse - BACKUPS * BACKUP_COST)
    res = milp(-np.array([c[score_col][i] for i, _ in pairs]), constraints=LinearConstraint(A, lo, hi),
               integrality=np.ones(len(pairs)), bounds=Bounds(0, 1))
    if not res.success:
        raise SystemExit("No squad fits these constraints: " + res.message)
    picks = [(SLOTS[s], c.iloc[i]) for (i, s), x in zip(pairs, res.x) if x > .5]
    return pd.DataFrame([dict(
        slot=("Indian " if ind else "") + r, name=p["name"], country=p.country, source=p.source,
        value=p.value, mi_value=p[score_col], ci80_lo=p.ci80_lo, ci80_hi=p.ci80_hi,
        raa_home=p.raa_home, raa_away=p.raa_away, split_tag=p.split_tag,
        price_cr=p.price_cr, contested_price_cr=p.contested_price_cr,
        bat_balls=p.bat_balls, bowl_balls=p.bowl_balls,
    ) for (r, ind), p in picks])


def xi_scenarios(pool, retained_df, purse):
    ret = retained_df[retained_df.mi_value.notna()].copy().reset_index(drop=True)
    ret["retained"] = True
    c_pool = pool[pool.mi_value.notna() & pool.role.isin(MI_ROLE_ALLOWED)].copy().reset_index(drop=True)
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
        add([1.0 if c_pool.country[i] != "India" else 0.0 for i, _ in pairs] + [0.0] * n_all, 0, MAX_OS_AUCTION)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--purse", type=float, default=30.25)
    ap.add_argument("--no-charts", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    d = core.load(home_venues=("Wankhede",), home_weight=1.5)
    ratings = core.rate(d)
    print("BACKTEST (2023-25 IPL vs 2026 IPL):")
    for k, (r, n) in core.backtest(d).items():
        print(f"  {k}: correlation {r:.2f} over {n} players")

    gaps = core.phase_gap(d, team_name="Mumbai Indians", col_prefix="MI")
    weights = core.phase_weights(gaps, col_prefix="MI")
    gaps.to_csv(os.path.join(OUT_DIR, "phase_gaps.csv"))
    print("\nMI BOWLING 2026 vs LEAGUE:\n", gaps.to_string())
    print("\nSTEP 4 PHASE WEIGHTS (runs, wkt):\n", weights.to_string())

    mi_ratings = core.rate(d, bowl_weights=weights)
    splits = core.rate_splits(d, bowl_weights=weights)
    squad_v = core.rate_squad("MI", ratings, mi_ratings).rename(columns={"team_value": "mi_value"})
    squad_v[["player", "value", "mi_value", "bat_balls", "bowl_balls"]].to_csv(os.path.join(OUT_DIR, "output_mi_squad.csv"), index=False)
    print("\nRETAINED SQUAD:\n", squad_v[["player", "country", "role", "value", "mi_value", "bat_balls", "bowl_balls"]].to_string(index=False))

    pool = core.build_pool(ratings, mi_ratings, splits).rename(columns={"team_value": "mi_value"})
    pool["price_cr"] = core.assumed_price(pool)
    bottlenecks = core.rival_bottlenecks(exclude_team="MI")
    pool = core.apply_contention(pool, bottlenecks)
    pool.sort_values("mi_value", ascending=False).to_csv(os.path.join(OUT_DIR, "output_pool_ratings.csv"), index=False)

    plan = attach_walk_away(optimise(pool, args.purse), pool)
    plan.to_csv(os.path.join(OUT_DIR, "output_plan.csv"), index=False)
    cols = ["slot", "name", "country", "source", "value", "mi_value", "ci80_lo", "ci80_hi",
            "raa_home", "raa_away", "price_cr", "contested_price_cr", "p_max_cr", "pivot_player"]
    print(f"\nPLAN A (purse {args.purse}):\n", plan[cols].to_string(index=False),
          "\nspend:", round(plan.price_cr.sum(), 2), "| contested spend:", round(plan.contested_price_cr.sum(), 2))

    plan_b = attach_walk_away(optimise(pool, args.purse, banned=set(plan.name)), pool)
    print("\nPLAN B:\n", plan_b[cols].to_string(index=False), "\nspend:", round(plan_b.price_cr.sum(), 2))

    xi_df = xi_scenarios(pool, squad_v, args.purse)
    xi_df.to_csv(os.path.join(OUT_DIR, "output_xi_scenarios.csv"), index=False)
    print("\nPLAYING-XI OVERSEAS OPPORTUNITY COST:\n", xi_df.to_string(index=False))

    if not args.no_charts:
        import charts
        charts.generate_all(gaps, weights, xi_df, plan, pool, out_dir=os.path.join(OUT_DIR, "charts"))
        print(f"\nSaved MI outputs & charts to {OUT_DIR}")
