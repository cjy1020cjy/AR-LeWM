# Matched benchmark success analysis

With Python 3.10+ and NumPy 1.26.4 installed, run from the repository root:

    python reproduction/matched_success.py --input results/matched-task-success.csv --output reproduced-success

The repository includes a CSV with columns environment, method, budget, task, successes_of3.
The input contains recorded success counts for 300 tasks per environment,
four methods and two planning budgets. Each count summarizes three nested
runs. Task indices provide pairing across methods and budgets. In the files,
am denotes AR8, ao denotes AO8, pca denotes PCA8, and raw denotes Raw-CEM.

The script generates success rates and paired task bootstrap intervals with
100,000 draws. It reports nominal 95% pointwise intervals and Bonferroni
intervals for the 24 method comparisons and 16 budget comparisons.

This analysis starts from recorded task-level outcomes. Running new
simulator episodes and reproducing latency measurements require additional
benchmark code and assets.
