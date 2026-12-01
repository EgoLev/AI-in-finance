# AI in Finance · Weekly industry allocation

**Research question.** Can a model using past industry returns improve on a weekly equal-weight allocation across the same 49 U.S. industries after transaction costs?

## Design

The data are daily value-weighted returns for all 49 Kenneth French U.S. industry portfolios. Daily data let us specify signal and execution dates. Weekly decisions yield roughly 1,560 observations over 30 years before applying the split rules. Value weighting describes the stocks within each industry. Equal weighting describes our allocation across the 49 industries.

| Split | Dates | Use |
| --- | --- | --- |
| Training | January 1996–December 2015 | Fit the planned model |
| Validation | January 2016–December 2020 | Compare planned settings |
| Final evaluation | January 2021–December 2025 | Reserved for later |

Earlier project work examined overlapping history, including years in the reserved period. See `origin/course/foundation:docs/study2/PROTOCOL.md`.

A signal uses the last observed trading close of each week. The portfolio rebalances to 1/49 per industry at the next trading close and starts earning returns the following trading day. Daily returns compound through the next execution close. Both execution closes must fall within the same split. Data from June 19, 1995 through the end of 1995 supply the feature warm-up.

Turnover is the sum of absolute weight trades from drifted pre-trade weights. At an illustrative 5 bp per dollar bought or sold, the cost fraction is `0.0005 × turnover`, applied to wealth before earning the new holding period's return. Each split starts fully invested with the initial purchase cost waived and ends with holdings marked to market.

**Planned first model.** Apply one shared scoring rule to all industries, using one input per industry, its trailing 12-week compounded return through the signal close. Later compare lookbacks of 4, 12 and 26 weeks with the other settings fixed.

## Frozen source and replay

- Kenneth French Data Library download **49 Industry Portfolios [Daily]**, table **Average Value Weighted Returns -- Daily**. [Official library listing](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
- Original retrieval on 2026-11-22 at 17:13 UTC, from the URL recorded in the earlier manifest. [Recorded retrieval URL](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip)
- SHA-256 `b9d36d571e968d71f7b03207e7fed6398554f953719b8c1bf3ee3ad8d00e7520`. The ZIP uses the September 2026 CRSP vintage and covers July 1, 1926 through September 30, 2026.
- Open [project.ipynb](project.ipynb) from the repository root and run all cells with a Python 3 kernel that has pandas and NumPy. The notebook verifies and reads the [local frozen ZIP](data/49_Industry_Portfolios_Daily_CSV.zip).

If the ZIP is missing, the matching snapshot is available at `origin/course/foundation:data/study2/french/49_Industry_Portfolios_Daily_CSV.zip`. For a manual download, save the [official daily CSV ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip) as `data/49_Industry_Portfolios_Daily_CSV.zip`. The live download can change as the library revises its history. The notebook accepts the recorded hash.

## Decision log

| Choice or change | Why | Observed result |
| --- | --- | --- |
| Reuse the original ZIP and manifest on `origin/course/foundation` | The direct download attempt failed at DNS resolution. The earlier download has recorded provenance. | The SHA-256 matched. There were zero missing returns across 6,295 development dates and 136 warm-up dates. |
| Adapt the drift, turnover and net-return calculation and the worked-week format from `origin/course/foundation:01_foundation.ipynb` (commit `0764a3f`) | The foundation walkthrough already illustrates rebalancing with drift. This project uses industry returns and close-to-close execution. | The calendar kept 1,043 training and 260 validation periods. Mean turnover was 1.71% and 1.56%, respectively. |
| Use Codex for the implementation, documentation and verification | Turn the restart design into a reproducible notebook. | Codex verified the ZIP, ran the notebook and checked weights, execution timing, split boundaries, zero costs and the worked example. |
