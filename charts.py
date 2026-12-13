"""Publication-ready matplotlib visuals for the MI auction model outputs."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#0B3C6D"
GOLD = "#D4A017"
CORAL = "#D94E41"
TEAL = "#1F8A70"
SLATE = "#64748B"
BG = "#F8FAFC"


def _style(ax):
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")


def plot_phase_gaps(gaps, weights, out_path):
    """Slide 1: MI 2026 Phase Bowling Gaps vs League & Derived Step 4 Weights."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), dpi=180)
    phases = ["powerplay", "middle", "death"]
    labels = ["Powerplay\n(1-6)", "Middle\n(7-15)", "Death\n(16-20)"]
    x = np.arange(len(phases))
    w = 0.35

    ax = axes[0]
    _style(ax)
    ax.bar(x - w / 2, gaps.loc[phases, "MI_econ"], w, label="MI 2026", color=NAVY)
    ax.bar(x + w / 2, gaps.loc[phases, "League_econ"], w, label="League 2026", color="#94A3B8")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Economy (Runs / Over)")
    ax.set_ylim(0, max(gaps.MI_econ.max(), gaps.League_econ.max()) * 1.20)
    ax.set_title("Economy Rate vs League", fontweight="bold", color=NAVY)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for i, ph in enumerate(phases):
        diff = gaps.loc[ph, "MI_econ"] - gaps.loc[ph, "League_econ"]
        ax.text(i - w / 2, gaps.loc[ph, "MI_econ"] + 0.18, f"{gaps.loc[ph, 'MI_econ']:.2f}\n({diff:+.2f})",
                ha="center", va="bottom", fontsize=8, color=CORAL if diff > 0.5 else NAVY, fontweight="bold")

    ax = axes[1]
    _style(ax)
    ax.bar(x - w / 2, gaps.loc[phases, "MI_balls_per_wkt"], w, label="MI 2026", color=NAVY)
    ax.bar(x + w / 2, gaps.loc[phases, "League_balls_per_wkt"], w, label="League 2026", color="#94A3B8")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Balls per Wicket (Lower = Better)")
    ax.set_ylim(0, max(gaps.MI_balls_per_wkt.max(), gaps.League_balls_per_wkt.max()) * 1.20)
    ax.set_title("Wicket Strike Rate vs League", fontweight="bold", color=NAVY)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for i, ph in enumerate(phases):
        diff = gaps.loc[ph, "MI_balls_per_wkt"] - gaps.loc[ph, "League_balls_per_wkt"]
        ax.text(i - w / 2, gaps.loc[ph, "MI_balls_per_wkt"] + 0.4, f"{gaps.loc[ph, 'MI_balls_per_wkt']:.1f}\n({diff:+.1f})",
                ha="center", va="bottom", fontsize=8, color=CORAL if diff > 1.5 else NAVY, fontweight="bold")

    ax = axes[2]
    _style(ax)
    ax.bar(x - w / 2, weights.loc[phases, "runs"], w, label="Runs Weight", color=GOLD)
    ax.bar(x + w / 2, weights.loc[phases, "wkt"], w, label="Wicket Weight", color=TEAL)
    ax.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Step 4 Multiplier (1.0 = Neutral)")
    ax.set_ylim(0, max(weights.runs.max(), weights.wkt.max()) * 1.15)
    ax.set_title("Derived Step 4 Phase Weights", fontweight="bold", color=NAVY)
    ax.legend(frameon=False, fontsize=9)
    for i, ph in enumerate(phases):
        ax.text(i - w / 2, weights.loc[ph, "runs"] + 0.05, f"{weights.loc[ph, 'runs']:.2f}x", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i + w / 2, weights.loc[ph, "wkt"] + 0.05, f"{weights.loc[ph, 'wkt']:.2f}x", ha="center", fontsize=8.5, fontweight="bold")

    fig.suptitle("MI Bowling Phase Deficit Diagnosis (2026) -> Step 4 Target Weights", fontsize=13, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_wk_unlock(xi_df, out_path):
    """Slide 2: Overseas Slot Opportunity Cost (Scenario A vs B & Contingency)."""
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=180)
    _style(ax)
    short_labels = [
        "A: OS WK Starts\n(Rickelton +3.79)",
        "B: Indian WK Starts\n(4th OS Unlocked)",
        "C1: Contingency\n(de Kock OS WK)",
        "C2: Contingency\n(Indian WK Unlocked)",
    ]
    vals = xi_df["xi_mi_value"].values
    colors = [NAVY, GOLD, SLATE, TEAL]
    y = np.arange(len(vals))
    bars = ax.barh(y, vals, height=0.55, color=colors)
    ax.set_yticks(y, short_labels, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Best Playing XI Total MI-Weighted RAA / Match", fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.62)

    for idx, (bar, row) in enumerate(zip(bars, xi_df.itertuples())):
        delta_txt = "" if idx in (0, 2) else f"  ({row.delta_vs_base:+.2f} vs baseline)"
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f"{row.xi_mi_value:.2f}{delta_txt}\nOS XI: {row.os_starters}",
                va="center", fontsize=8.3, color="#1E293B")

    ax.set_title("Playing-XI Overseas Opportunity Cost: Overseas WK vs Indian WK", fontsize=12.5, fontweight="bold", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_plan_walkaway(plan, out_path):
    """Slide 3: Plan A 6-Player Basket — Estimated, Contested, and Walk-Away Ceilings."""
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=180)
    _style(ax)
    df = plan.sort_values("price_cr", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    ylabels = [f"{r.name}\n({r.slot}, MI {r.mi_value:+.2f})" for r in df.itertuples()]

    ax.barh(y - 0.16, df["price_cr"], height=0.28, label="Assumed Price (Rs Cr)", color=NAVY)
    ax.barh(y + 0.16, df["contested_price_cr"], height=0.28, label="Contested Price (Rival Demand)", color=GOLD)
    ax.scatter(df["p_max_cr"], y, marker="|", s=260, linewidths=2.5, color=CORAL, zorder=5, label="Walk-Away Ceiling (P_max)")
    for i, r in enumerate(df.itertuples()):
        top_x = max(r.price_cr, r.contested_price_cr, r.p_max_cr)
        ax.plot([r.price_cr, r.p_max_cr], [i, i], color=CORAL, linestyle=":", linewidth=1.2, alpha=0.8)
        ax.text(top_x + 0.35, i, f"P_max Rs {r.p_max_cr:.2f}Cr | Pivot: {r.pivot_player}",
                va="center", fontsize=8, color="#1E293B")

    ax.set_yticks(y, ylabels, fontsize=8.8)
    ax.set_xlabel("Auction Price / Ceiling (Rs Crore)", fontweight="bold")
    ax.set_xlim(0, max(df["p_max_cr"].max(), df["contested_price_cr"].max()) * 1.48)
    ax.set_title("Plan A Optimal Basket: Clearing Price vs Contested Risk vs Walk-Away Ceiling (alpha = 0.20 RAA/Cr)",
                 fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty_and_splits(pool, out_path):
    """Slide 4: Empirical-Bayes 80% Credible Intervals + Home (Wankhede) vs Away Split."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)

    # Left panel: top 14 pool players by mi_value with 80% CI
    ax = axes[0]
    _style(ax)
    top = pool[pool.mi_value.notna() & pool.role.notna()].sort_values("mi_value", ascending=False).head(14).iloc[::-1]
    y = np.arange(len(top))
    color_map = {"High-Floor Core": TEAL, "High-Ceiling Sleeper": GOLD, "Positive / Moderate Var": NAVY, "Low-Floor / Negative": CORAL}
    colors = [color_map.get(t, SLATE) for t in top["risk_tier"]]
    xerr_lo = (top["mi_value"] - top["ci80_lo"]).clip(lower=0)
    xerr_hi = (top["ci80_hi"] - top["mi_value"]).clip(lower=0)
    ax.axvline(0, color=SLATE, linestyle="--", linewidth=1)
    for i, r in enumerate(top.itertuples()):
        c = color_map.get(r.risk_tier, SLATE)
        ax.errorbar(r.mi_value, i, xerr=[[r.mi_value - r.ci80_lo], [r.ci80_hi - r.mi_value]],
                    fmt="o", color=c, ecolor=c, elinewidth=2, capsize=3.5, markersize=6)
    ax.set_yticks(y, [f"{r.name} ({r.role})" for r in top.itertuples()], fontsize=8.3)
    ax.set_xlabel("MI-Weighted RAA / Match (Mean & 80% Credible Interval)")
    ax.set_title("Posterior Uncertainty & Shrinkage Diagnostics", fontweight="bold", color=NAVY)
    handles = [plt.Line2D([0], [0], marker="o", color=c, lw=2, label=lbl) for lbl, c in color_map.items() if lbl in set(top["risk_tier"])]
    if handles:
        ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")

    # Right panel: Home vs Away split scatter for players with both splits rated
    ax = axes[1]
    _style(ax)
    both = pool[pool.raa_home.notna() & pool.raa_away.notna() & pool.role.notna()].copy()
    ax.axhline(0, color=SLATE, linestyle="--", linewidth=1)
    ax.axvline(0, color=SLATE, linestyle="--", linewidth=1)
    if len(both) > 0:
        for tag, col in [("14-Game Core", TEAL), ("Wankhede Specialist", NAVY), ("Away/Grip Specialist", GOLD), ("Depth/Negative", CORAL)]:
            sub = both[both.split_tag == tag]
            if len(sub) > 0:
                ax.scatter(sub["raa_away"], sub["raa_home"], s=55, color=col, alpha=0.88, label=tag, edgecolors="white", linewidth=0.6)
        placed = []
        for r in both.sort_values("raa_home", ascending=False).itertuples():
            if abs(r.raa_home) > 1.2 or abs(r.raa_away) > 1.5 or (r.raa_home > 0 and r.raa_away > 0):
                lx, ly = r.raa_away + 0.14, r.raa_home + 0.12
                while any(abs(lx - px) < 1.3 and abs(ly - py) < 0.55 for px, py in placed):
                    ly -= 0.55
                placed.append((lx, ly))
                ax.text(lx, ly, r.name.split()[-1], fontsize=8, color="#1E293B")
    ax.set_xlabel("Away / Grip Index (RAA_away)")
    ax.set_ylabel("Wankhede Home Index (RAA_home)")
    ax.set_title("Home (Wankhede) vs Away Split Robustness", fontweight="bold", color=NAVY)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.suptitle("Decision Risk: Bayesian Credible Intervals & Venue Split Robustness", fontsize=13, fontweight="bold", color=NAVY, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all(gaps, weights, xi_df, plan, pool, out_dir="charts"):
    os.makedirs(out_dir, exist_ok=True)
    plot_phase_gaps(gaps, weights, os.path.join(out_dir, "slide1_phase_gaps.png"))
    plot_wk_unlock(xi_df, os.path.join(out_dir, "slide2_wk_unlock.png"))
    plot_plan_walkaway(plan, os.path.join(out_dir, "slide3_plan_walkaway.png"))
    plot_uncertainty_and_splits(pool, os.path.join(out_dir, "slide4_home_away_ci.png"))
