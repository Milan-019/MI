"""Publication-ready matplotlib summary visual for RCB's 2027 auction model."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CRIMSON = "#B91C1C"
GOLD = "#D97706"
CHARCOAL = "#1F2937"
TEAL = "#0F766E"
SLATE = "#94A3B8"
BG = "#F8FAFC"


def _style(ax):
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")


def generate_rcb_chart(gaps, squad_v, plan_a, stress_df, out_path):
    """3-panel RCB executive post chart: phase gap, Plan A walk-aways, stress tests."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.35, 1.05]})

    # Panel 1: 2026 Bowling Phase Wicket Strike Rate
    ax = axes[0]
    _style(ax)
    phases = ["powerplay", "middle", "death"]
    labels = ["Powerplay\n(1-6)", "Middle\n(7-15)", "Death\n(16-20)"]
    x = np.arange(len(phases))
    w = 0.35
    ax.bar(x - w / 2, gaps.loc[phases, "RCB_balls_per_wkt"], w, label="RCB 2026", color=CRIMSON)
    ax.bar(x + w / 2, gaps.loc[phases, "League_balls_per_wkt"], w, label="League 2026", color=SLATE)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Balls / Wicket (Lower = Better)")
    ax.set_ylim(0, max(gaps.RCB_balls_per_wkt.max(), gaps.League_balls_per_wkt.max()) * 1.24)
    ax.set_title("1. Only Gap: Middle-Overs Wickets", fontweight="bold", color=CHARCOAL)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for i, ph in enumerate(phases):
        diff = gaps.loc[ph, "RCB_balls_per_wkt"] - gaps.loc[ph, "League_balls_per_wkt"]
        col = CRIMSON if diff > 0 else TEAL
        ax.text(i - w / 2, gaps.loc[ph, "RCB_balls_per_wkt"] + 0.45,
                f"{gaps.loc[ph, 'RCB_balls_per_wkt']:.1f}\n({diff:+.1f})",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col)

    # Panel 2: Plan A Marginal Upgrades & Walk-Away Ceilings
    ax = axes[1]
    _style(ax)
    if not plan_a.empty:
        df = plan_a.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(df))
        ax.barh(y, df["eff_price_cr"], height=0.45, color=CHARCOAL, label="Est. Price (Rs Cr)")
        ax.scatter(df["p_max_cr"], y, marker="|", s=280, linewidths=2.5, color=CRIMSON, zorder=5, label="Walk-Away P_max")
        ax.axvline(7.08, color=GOLD, linestyle="--", linewidth=1.3, label="50% Purse Cap (Rs 7.08Cr)")
        for i, r in enumerate(df.itertuples()):
            ax.plot([r.eff_price_cr, r.p_max_cr], [i, i], color=CRIMSON, linestyle=":", linewidth=1.3)
            top_x = max(r.eff_price_cr, r.p_max_cr)
            ax.text(top_x + 0.18, i,
                    f"+{r.marginal_upgrade:.2f} RAA ({r.upgrade_per_cr:.2f}/Cr) | P_max Rs {r.p_max_cr:.2f}Cr",
                    va="center", fontsize=8, color=CHARCOAL, fontweight="bold")
        ax.set_yticks(y, [f"{r.name}\n({r.slot}, {r.style})" for r in df.itertuples()], fontsize=8.3)
        ax.set_xlim(0, max(df["p_max_cr"].max(), 7.5) * 1.85)
        ax.set_ylim(-0.85, max(len(df) - 0.15, 0.85))
    ax.set_xlabel("Price / Ceiling (Rs Crore)")
    ax.set_title("2. Plan A Upgrades & 50% Purse Cap", fontweight="bold", color=CHARCOAL)
    ax.legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)

    # Panel 3: Stress Tests
    ax = axes[2]
    _style(ax)
    s_labels = ["Baseline\nPlan A", "Prices\n+30%", "Plan A Lost\n(Plan B)", "Hazlewood\nOut"]
    y_s = np.arange(len(stress_df))
    s_cols = [TEAL, GOLD, CHARCOAL, CRIMSON]
    bars = ax.barh(y_s, stress_df["total_upgrade"], height=0.5, color=s_cols[:len(stress_df)])
    ax.set_yticks(y_s, s_labels[:len(stress_df)], fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Total Marginal Upgrade (+RAA / Match)")
    ax.set_xlim(0, max(stress_df["total_upgrade"].max(), 1.0) * 1.42)
    ax.set_title("3. Stress-Test Resilience", fontweight="bold", color=CHARCOAL)
    for bar, r in zip(bars, stress_df.itertuples()):
        ax.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
                f"+{r.total_upgrade:.2f} RAA\nRs {r.total_spend_cr:.2f}Cr ({r.slots_filled})",
                va="center", fontsize=8, color=CHARCOAL)

    fig.suptitle("RCB 2027 Auction Blueprint (Rs 14.15 Cr | 5 Slots | 1 OS): Middle-Overs Spin & Upgrade-per-Crore",
                 fontsize=13, fontweight="bold", color=CRIMSON, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_bid_card(card, plan_a, plan_b, purse, out_path):
    """Executive auction-table Bid Card PNG with walk-away ceilings, pivots, and action badges."""
    from matplotlib.patches import FancyBboxPatch

    n_rows = max(len(card), 1)
    row_h = 19.5 if n_rows <= 2 else min(17.0, 52.0 / n_rows)
    row_top = 70.0
    fy = max(3.0, row_top - n_rows * (row_h + 2.0) - 16.5)
    fig_h = 3.6 + 1.05 * n_rows
    fig, ax = plt.subplots(figsize=(15.5, fig_h), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(max(0, fy - 2.0), 100)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Header banner
    hdr = FancyBboxPatch((1.0, 82), 98.0, 16, boxstyle="round,pad=0.6,rounding_size=1.8",
                         facecolor=CHARCOAL, edgecolor="none")
    ax.add_patch(hdr)
    accent = FancyBboxPatch((1.0, 82), 1.4, 16, boxstyle="round,pad=0.0,rounding_size=0.8",
                            facecolor=CRIMSON, edgecolor="none")
    ax.add_patch(accent)
    ax.text(4.2, 92.2, "RCB 2027 AUCTION ROOM BID CARD", fontsize=15.5, fontweight="bold", color="#FFFFFF", va="center")
    spend = float(plan_a.eff_price_cr.sum()) if not plan_a.empty else 0.0
    upg = float(plan_a.marginal_upgrade.sum()) if not plan_a.empty else 0.0
    ax.text(4.2, 86.0,
            f"Purse: Rs {purse:.2f} Cr   |   50% Single-Player Cap: Rs {0.5*purse:.2f} Cr   |   "
            f"Plan A Spend: Rs {spend:.2f} Cr ({len(plan_a)}/5 Slots)   |   Risk-Adj. Upgrade: +{upg:.2f} RAA/match",
            fontsize=9.5, color="#FDE68A", fontweight="bold", va="center")

    # Table column headers
    cols = [
        (3.0, "SLOT", "left"),
        (15.5, "TARGET PLAYER", "left"),
        (34.5, "UPGRADE", "center"),
        (43.5, "EST. PRICE", "center"),
        (53.0, "WALK-AWAY (P_max)", "center"),
        (65.0, "SIGNAL", "center"),
        (74.5, "PIVOT ALTERNATIVE", "left"),
        (93.5, "LEFT @ MAX", "center"),
    ]
    th = FancyBboxPatch((1.0, 72.5), 98.0, 7.2, boxstyle="round,pad=0.3,rounding_size=0.8",
                        facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.8)
    ax.add_patch(th)
    for cx, title, ha in cols:
        ax.text(cx, 76.1, title, fontsize=8.6, fontweight="bold", color=CHARCOAL, ha=ha, va="center")

    # Data rows
    merged = card.merge(plan_a[["slot", "name", "style", "incumbent", "marginal_upgrade", "upgrade_per_cr"]],
                        on=["slot", "name"], how="left")
    for idx, r in enumerate(merged.itertuples()):
        y0 = row_top - (idx + 1) * row_h - idx * 2.0
        bg_col = "#FFFFFF" if idx % 2 == 0 else "#F8FAFC"
        box = FancyBboxPatch((1.0, y0), 98.0, row_h, boxstyle="round,pad=0.3,rounding_size=1.0",
                             facecolor=bg_col, edgecolor="#E2E8F0", linewidth=0.9)
        ax.add_patch(box)
        yc = y0 + row_h / 2

        ax.text(3.0, yc + 2.2, r.slot, fontsize=9.2, fontweight="bold", color=CRIMSON, ha="left", va="center")
        ax.text(3.0, yc - 2.6, f"Style: {r.style}", fontsize=8.0, color="#64748B", ha="left", va="center")

        ax.text(15.5, yc + 2.2, r.name, fontsize=10.5, fontweight="bold", color=CHARCOAL, ha="left", va="center")
        ax.text(15.5, yc - 2.6, f"Risk: {r.sample_flag}", fontsize=8.0, color=GOLD if "Low" in r.sample_flag or "SMAT" in r.sample_flag else TEAL,
                fontweight="bold", ha="left", va="center")

        ax.text(34.5, yc + 2.2, f"+{r.marginal_upgrade:.2f} RAA", fontsize=9.8, fontweight="bold", color=TEAL, ha="center", va="center")
        ax.text(34.5, yc - 2.6, f"vs {r.incumbent.split(' (')[0]}", fontsize=7.8, color="#64748B", ha="center", va="center")

        ax.text(43.5, yc + 2.2, f"Rs {r.eff_price_cr:.2f} Cr", fontsize=9.5, fontweight="bold", color=CHARCOAL, ha="center", va="center")
        ax.text(43.5, yc - 2.6, f"{r.upgrade_per_cr:.2f} RAA/Cr", fontsize=7.8, color="#64748B", ha="center", va="center")

        # P_max pill
        good_value = r.p_max_cr >= r.eff_price_cr
        pill_col = "#DCFCE7" if good_value else "#FEE2E2"
        pill_txt = "#166534" if good_value else "#991B1B"
        pill = FancyBboxPatch((48.2, yc - 3.6), 9.6, 7.2, boxstyle="round,pad=0.2,rounding_size=1.0",
                              facecolor=pill_col, edgecolor="none")
        ax.add_patch(pill)
        ax.text(53.0, yc, f"Rs {r.p_max_cr:.2f} Cr", fontsize=9.5, fontweight="bold", color=pill_txt, ha="center", va="center")

        sig_txt = "BID TO P_max" if good_value else "PASS > P_max"
        sig_col = TEAL if good_value else CRIMSON
        ax.text(65.0, yc + 2.0, sig_txt, fontsize=8.8, fontweight="bold", color=sig_col, ha="center", va="center")
        ax.text(65.0, yc - 2.4, "Value surplus" if good_value else "Below hurdle", fontsize=7.6, color="#64748B", ha="center", va="center")

        ax.text(74.5, yc + 1.8, r.pivot_player.split(" (")[0], fontsize=9.0, fontweight="bold", color=CHARCOAL, ha="left", va="center")
        piv_sub = "(" + r.pivot_player.split(" (")[1] if " (" in r.pivot_player else ""
        ax.text(74.5, yc - 2.4, piv_sub, fontsize=7.8, color="#64748B", ha="left", va="center")

        ax.text(93.5, yc + 1.8, f"Rs {r.left_if_paid_max:.2f} Cr", fontsize=9.5, fontweight="bold", color=CHARCOAL, ha="center", va="center")
        ax.text(93.5, yc - 2.4, "remaining", fontsize=7.6, color="#64748B", ha="center", va="center")

    # Footer box: Plan B + auction room discipline note
    fbox = FancyBboxPatch((1.0, fy), 98.0, 12.5, boxstyle="round,pad=0.4,rounding_size=1.2",
                          facecolor="#FEF3C7", edgecolor="#F59E0B", linewidth=0.9)
    ax.add_patch(fbox)
    plan_b_txt = "No rated Plan B clears >=0.50 RAA & walk-away hurdle (check Shivam Shukla / unrated scouts)"
    if not plan_b.empty:
        plan_b_txt = " | ".join(
            f"{r.name} ({r.slot}, {r.style}: Rs {r.eff_price_cr:.2f}Cr, +{r.marginal_upgrade:.2f} RAA, P_max Rs {r.p_max_cr:.2f}Cr)"
            for r in plan_b.itertuples()
        )
    ax.text(3.0, fy + 8.3, f"PLAN B (If Plan A Lost):  {plan_b_txt}",
            fontsize=8.6, fontweight="bold", color="#92400E", va="center")
    ax.text(3.0, fy + 3.6,
            "Auction-Room Rule: 3x cap on thin samples & >=0.50 RAA hurdle applied. Empty slots mean no rated player passed — unrated/scouted players could still fill them.",
            fontsize=7.9, color="#78350F", va="center")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
