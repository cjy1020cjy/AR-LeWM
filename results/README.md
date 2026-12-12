# Recorded AR-LeWM experiments

Run the [bootstrap analysis](../reproduction/README.md) from the repository root. No GPU or simulator is required to analyze the recorded success counts.

- `episodes.csv` indexes the matched panel by environment, source episode and start step. Add goal_offset to start for the goal step. These are source validation episodes, distinct from the previously evaluated test panel. Each task has four methods, two budgets and three nested runs. The repeat identifies the planner seed and, for learned decoders, the corresponding trained actor. Policy time sums policy calls and excludes simulator time.
- `matched-task-success.csv` aggregates the 28,800 episodes into 9,600 counts. Resample tasks, keeping the paired methods and budgets together.
- `b1-statistics-20261106` contains matched estimates and timing summaries. The dimension and lambda folders report separate development experiments. Do not join these panels by task number.
- `training-records-20261105` and `action-geometry-20261105` summarize training and local decoder geometry.
- `b1-complete-coordinates-20261106` contains 24 NumPy archives. Use numpy.load with allow_pickle=False. Each file covers ten iterations of 100 candidates for a fixed HDF image pair. Search coordinates, scored actions, costs, elite indices and distribution updates are recorded. These diagnostics use separate engineering episodes and do not measure native control latency.
- Internal identifiers am, ao, pca and raw denote AR8, AO8, PCA8 and Raw-CEM respectively. B100 and B300 use 100/10/10 and 300/30/30 candidates/elites/iterations.
- `traces/` contains 12 gzip JSON Lines shards of 2,400 paired [filename, trace] records each. The internal asset_reference field is omitted. For integrity, run `sha256sum -c SHA256SUMS` from this directory.
- [Matched actor and PCA weights](weights/README.md) are provided as numeric NumPy archives.
