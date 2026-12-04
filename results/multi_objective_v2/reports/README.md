# Multi-objective campaign reports

The production suite exports transparent PNGs at 300 dpi. Source CSVs and metadata accompany each figure.

- [A — measured viability and mechanical trade-off through Round 20](../rounds/ROUND_020/reports/plots/observed_tradeoff.png)
- [B — campaign timeline](prospective/plots/campaign_timeline.png)
- [C — frozen-prediction trust](prospective/plots/surrogate_trust.png)
- [D — frozen Round 21 decisions](../rounds/ROUND_021/proposal/plots/candidate_decisions.png)
- [Diagnostics 1 — model validation through Round 20](../rounds/ROUND_020/reports/plots/diagnostics_1.png)
- [Diagnostics 2 — paired-objective evaluation through Round 20](../rounds/ROUND_020/reports/plots/diagnostics_2.png)
- [E — optional publication summary](prospective/plots/publication_summary.png)

The [working lab summary](../next_round/next_round_summary.txt) gives the issued slate and its next-batch viability intervals. The [campaign evaluation](prospective/prospective_evaluation_summary.txt) gives point and interval denominators. Earlier Round 8 plots and the Round 9 proposal view are listed in the [plot archive](plots/README.md).

Historical single-round plots are under each round's `reports/plots/`. The [backfill manifest](plot_backfill_manifest.json) and [migration verification](plot_migration_verification.json) record the original Round 8 plot migration.

[Plot definitions, scientific references and regeneration commands](../../../src/08_multi_objective/04_report_campaign/PLOTTING.md)
