"""pass@1, pass@k, pass^k and the Wilson interval."""

from math import comb, sqrt

Z95 = 1.959964


def wilson(passes, n, z=Z95):
    """95% Wilson score interval for a pass rate."""
    if n == 0:
        return 0.0, 1.0
    p = passes / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def fisher_worse(base_pass, base_n, run_pass, run_n):
    """One-sided Fisher exact p-value that the run fails more often than the baseline."""
    fb, fr = base_n - base_pass, run_n - run_pass
    f, n = fb + fr, base_n + run_n
    return sum(comb(run_n, i) * comb(base_n, f - i) for i in range(fr, min(f, run_n) + 1)) / comb(n, f)


def pass_at_k(c, n, k):
    """Chance that at least one of k trials passes, unbiased from c passes in n trials (Chen et al. 2021)."""
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(c, n, k):
    """Chance that all k trials pass, unbiased from c passes in n trials."""
    return comb(c, k) / comb(n, k)


def summarize(per_task, k):
    """per_task: {task_id: [bool, ...]}. Task-averaged metrics plus a Wilson interval on all trials."""
    tasks = {t: (sum(v), len(v)) for t, v in per_task.items()}
    passes = sum(c for c, _ in tasks.values())
    n = sum(m for _, m in tasks.values())
    lo, hi = wilson(passes, n)
    full = [(c, m) for c, m in tasks.values() if m >= k]  # pass@k and pass^k need at least k runs of a task
    return {
        "trials": n,
        "passes": passes,
        "pass@1": round(sum(c / m for c, m in tasks.values()) / len(tasks), 4),
        f"pass@{k}": round(sum(pass_at_k(c, m, k) for c, m in full) / len(full), 4) if full else None,
        f"pass^{k}": round(sum(pass_hat_k(c, m, k) for c, m in full) / len(full), 4) if full else None,
        f"tasks_with_{k}_runs": len(full),
        "wilson95": [round(lo, 4), round(hi, 4)],
        "per_task": {t: [c, m] for t, (c, m) in tasks.items()},
    }
