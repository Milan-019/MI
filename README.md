# MI auction model (v2)
pip install pandas numpy scipy matplotlib, then: `python model.py` (or `--purse 32.6`, `--no-charts`).

**What it does:** rates players in runs above average per match across IPL (2023-2026) and Syed Mushtaq Ali Trophy domestic T20 (2022/23-2026/27, empirically translated to IPL equivalents), weights Step 4 targets by MI's 2026 phase bowling gaps, quantifies the Playing-XI overseas WK opportunity cost, computes walk-away bid ceilings (`p_max_cr`) and rival contention prices, and adds home/away splits plus 80% Empirical-Bayes credible intervals.

**Read before quoting it**
- Backtest correlation on IPL is weak (about 0.20 batting, 0.12 bowling). Treat output as a shortlist with 80% credible intervals, not a verdict.
- Uses IPL (2023-2026) + SMAT (2022/23-2026/27) balls; overseas-league-only players still show as unrated.
- Prices are rough guesses. Put your own in data/my_prices.csv (columns: name,price_cr).
- Player roles, pool and last prices come from a third-party repo; check them against the official list.
- Ignores fitness, availability, live auction set order and fielding.

**Sources:** IPL ball-by-ball from Cricsheet (ODC-BY) via github.com/AryanRanebit/ipl-data-analysis;
SMAT ball-by-ball (`smat_deliveries.csv`) from cricsheet.org (`sma_male_csv2.zip`, ODC-BY);
auction pool, squads, name map and prices from github.com/SiddharthaMadhav/ipl-2027-mock-auction (MIT).
