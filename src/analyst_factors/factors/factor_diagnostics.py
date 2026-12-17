"""Input-only coverage, selection and same-month factor diagnostics."""

import sqlite3

import numpy as np

from .registry import ALL, ANALYST, CONTROLS
from .sample_definition import jaccard


def _numbers(conn: sqlite3.Connection, columns: tuple[str, ...]) -> np.ndarray:
    query = "SELECT " + ",".join(columns) + " FROM feature_library WHERE universe_eligible=1 AND research_date_eligible=1 ORDER BY stock_code,research_month"
    cursor = conn.execute(query)
    width = len(columns)
    values = np.fromiter((float("nan") if v is None else float(v) for row in cursor for v in row),
                         dtype=np.float64)
    return values.reshape(-1, width)


def _summary(x: np.ndarray) -> dict:
    valid = x[np.isfinite(x)]
    if not valid.size:
        return {"n": 0}
    q = np.quantile(valid, [.01, .25, .5, .75, .99])
    median = q[2]
    unique, counts = np.unique(valid, return_counts=True)
    return {"n": int(valid.size), "zero": int(np.count_nonzero(valid == 0)),
            "positive": int(np.count_nonzero(valid > 0)), "negative": int(np.count_nonzero(valid < 0)),
            "mean": float(np.mean(valid)), "sd": float(np.std(valid, ddof=1)) if valid.size > 1 else None,
            "min": float(valid.min()), "p01": float(q[0]), "p25": float(q[1]),
            "median": float(median), "p75": float(q[3]), "p99": float(q[4]), "max": float(valid.max()),
            "mad": float(np.median(np.abs(valid-median))), "iqr": float(q[3]-q[1]),
            "distinct_values": int(unique.size), "tied_observation_fraction": float(counts[counts > 1].sum()/valid.size)}


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks for exact ties, matching the project's earlier diagnostics."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts
    return ((2 * starts + counts - 1) / 2)[inverse]


def _corr(x: np.ndarray, y: np.ndarray, *, rank: bool) -> float | None:
    if len(x) < 3:
        return None
    if rank:
        x, y = _rank(x), _rank(y)
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize(conn: sqlite3.Connection, config: dict) -> dict:
    """Diagnose same-date features only; never open outcome or execution partitions."""
    rows = conn.execute("SELECT count(*),sum(universe_eligible),sum(universe_eligible*research_date_eligible) FROM feature_library").fetchone()
    months = conn.execute("SELECT research_month,count(*) FROM feature_library WHERE universe_eligible=1 AND research_date_eligible=1 GROUP BY research_month ORDER BY research_month").fetchall()
    arrays = _numbers(conn, ("CAST(replace(research_month,'-','') AS INTEGER)", *ALL))
    month_codes = arrays[:, 0].astype(int)
    data = arrays[:, 1:]
    n = len(data)
    finite = np.isfinite(data)
    unique_months = np.unique(month_codes)
    coverage, distributions, monthly = {}, {}, {}
    for i, factor in enumerate(ALL):
        x = data[:, i]
        s = _summary(x)
        coverage[factor] = {"n": s["n"], "of_study_eligible": s["n"]/n, "missing": n-s["n"]}
        distributions[factor] = s
        stats = {"zero_variance": 0, "zero_mad": 0, "zero_iqr": 0, "few_observations": 0,
                 "majority_zero": 0, "repeated_quantile_bounds": 0}
        for month in unique_months:
            subset = x[month_codes == month]
            subset = subset[np.isfinite(subset)]
            if len(subset) < config["minimum_monthly_observations"]:
                stats["few_observations"] += 1
            if not len(subset):
                continue
            q25, med, q75 = np.quantile(subset, [.25, .5, .75])
            stats["zero_variance"] += int(subset.min() == subset.max())
            stats["zero_mad"] += int(np.median(np.abs(subset-med)) == 0)
            stats["zero_iqr"] += int(q25 == q75)
            stats["majority_zero"] += int(np.mean(subset == 0) >= config["zero_concentration_threshold"])
            stats["repeated_quantile_bounds"] += int(q25 == med or med == q75)
        monthly[factor] = stats
    overlap = {}
    correlations = {}
    for i, left in enumerate(ALL):
        for j in range(i+1, len(ALL)):
            right = ALL[j]
            both = finite[:, i] & finite[:, j]
            intersection = int(both.sum())
            overlap[f"{left}:{right}"] = {"intersection": intersection,
                "of_study_eligible": intersection/n, "given_left": intersection/coverage[left]["n"] if coverage[left]["n"] else None,
                "given_right": intersection/coverage[right]["n"] if coverage[right]["n"] else None,
                "jaccard": jaccard(intersection, coverage[left]["n"], coverage[right]["n"])}
            if intersection < 3:
                continue
            pooled_pearson = _corr(data[both, i], data[both, j], rank=False)
            pooled_spearman = _corr(data[both, i], data[both, j], rank=True)
            monthly_pearson, monthly_spearman = [], []
            for month in unique_months:
                mask = both & (month_codes == month)
                if mask.sum() < config["minimum_monthly_observations"]:
                    continue
                a, b = data[mask, i], data[mask, j]
                p, s = _corr(a, b, rank=False), _corr(a, b, rank=True)
                if p is not None:
                    monthly_pearson.append(p)
                if s is not None:
                    monthly_spearman.append(s)
            correlations[f"{left}:{right}"] = {"common_rows": intersection,
                "pooled_pearson": pooled_pearson, "pooled_spearman": pooled_spearman,
                "monthly_pearson_mean": float(np.mean(monthly_pearson)) if monthly_pearson else None,
                "monthly_spearman_mean": float(np.mean(monthly_spearman)) if monthly_spearman else None,
                "valid_months_pearson": len(monthly_pearson), "valid_months_spearman": len(monthly_spearman),
                "zero_or_few_months": len(unique_months)-len(monthly_pearson)}
    flags = ["S0", "S0_study", "S2", "S3", "S4", "S5", "S6", "S7_default", "S8"]
    samples = {name: conn.execute(f"SELECT sum({name}) FROM sample_flags").fetchone()[0] for name in flags}
    sample_years = {name: dict(conn.execute(f"SELECT substr(research_month,1,4),sum({name}) FROM sample_flags GROUP BY 1")) for name in flags}
    sample_months = {name: dict(conn.execute(f"SELECT research_month,sum({name}) FROM sample_flags GROUP BY 1")) for name in flags}
    splits = {name: dict(conn.execute(f"SELECT sample_split_main,sum({name}) FROM sample_flags GROUP BY 1")) for name in flags}
    # Same-date selection diagnostics, deliberately independent of outcome partitions.
    metrics = ("u.BF01", "u.float_market_cap", "u.listing_age", "u.BF11", "u.BF08", "u.BF12", "u.AF15")
    selected = ("S0_study", "S2", "S3", "S4", "S5", "S6", "S7_default", "S8")
    cursor = conn.execute("SELECT " + ",".join((*metrics, *(f"s.{name}" for name in selected))) +
                          " FROM feature_library u JOIN sample_flags s USING(stock_code,research_month)"
                          " WHERE u.universe_eligible=1 AND u.research_date_eligible=1 ORDER BY u.stock_code,u.research_month")
    selection = np.fromiter((float("nan") if v is None else float(v) for row in cursor for v in row),
                            dtype=float).reshape(-1, len(metrics)+len(selected))
    metric_names = ("BF01_log_cap", "float_market_cap", "listing_age_sessions", "BF11_amihud",
                    "BF08_volatility", "BF12_beta", "AF15_brokers")
    reference = selection[:, :len(metrics)]
    reference_sd = np.nanstd(reference, axis=0, ddof=1)
    selection_bias = {}
    for i, name in enumerate(selected):
        mask = selection[:, len(metrics)+i] == 1
        sample = reference[mask]
        selection_bias[name] = {factor: {
            "n": int(np.isfinite(sample[:, j]).sum()),
            "mean": float(np.nanmean(sample[:, j])) if np.isfinite(sample[:, j]).any() else None,
            "median": float(np.nanmedian(sample[:, j])) if np.isfinite(sample[:, j]).any() else None,
            "p25": float(np.nanquantile(sample[:, j], .25)) if np.isfinite(sample[:, j]).any() else None,
            "p75": float(np.nanquantile(sample[:, j], .75)) if np.isfinite(sample[:, j]).any() else None,
            "standardized_mean_difference_vs_S0": float((np.nanmean(sample[:, j])-np.nanmean(reference[:, j]))/reference_sd[j])
                if np.isfinite(sample[:, j]).any() and reference_sd[j] > 0 else None}
            for j, factor in enumerate(metric_names)}
    # Fixed within-month quintiles from the baseline study population.
    quintiles = {}
    for j, factor in ((0, "BF01_log_cap"), (3, "BF11_amihud")):
        group = np.zeros(n, dtype=np.int8)
        for month in unique_months:
            positions = np.flatnonzero((month_codes == month) & np.isfinite(data[:, ALL.index("BF01" if j == 0 else "BF11")]))
            values = data[positions, ALL.index("BF01" if j == 0 else "BF11")]
            order = np.argsort(values, kind="mergesort")
            group[positions[order]] = np.minimum(5, (np.arange(len(order))*5//len(order))+1)
        quintiles[factor] = {name: {str(q): int(np.count_nonzero((group == q) & (selection[:, len(metrics)+i] == 1)))
                                    for q in range(1, 6)} for i, name in enumerate(selected)}
    industries = {}
    for name in selected:
        industries[name] = [{"industry_code": code, "n": count} for code, count in conn.execute(
            f"""SELECT coalesce(u.industry_code,'UNKNOWN'),count(*) FROM feature_library u
            JOIN sample_flags s USING(stock_code,research_month) WHERE s.{name}=1
            GROUP BY 1 ORDER BY count(*) DESC""")]
    paths = {}
    for name, order in (("core_registered", config["core_analyst"]),
                        ("core_reverse", list(reversed(config["core_analyst"]))),
                        ("controls_registered", config["controls"])):
        current = np.ones(n, dtype=bool)
        steps = []
        for factor in order:
            earlier = int(current.sum())
            current &= finite[:, ALL.index(factor)]
            steps.append({"added": factor, "remaining": int(current.sum()), "lost_at_step": earlier-int(current.sum())})
        paths[name] = steps
    core_control = int(np.count_nonzero(np.all(finite[:, [ALL.index(f) for f in config["core_analyst"]+config["controls"]]], axis=1)))
    if conn.execute("SELECT count(*) FROM feature_library WHERE AF09 IS NOT NULL AND abs(AF09-(AF07-AF08))>1e-10").fetchone()[0]:
        raise ValueError("AF09方向分解恒等式不成立")
    identity = {"AF09_minus_AF07_minus_AF08_max_abs": conn.execute("SELECT max(abs(AF09-(AF07-AF08))) FROM feature_library WHERE AF09 IS NOT NULL").fetchone()[0],
                "AF15_raw_log_max_abs": conn.execute("SELECT max(abs(AF15_log-ln(1+AF15))) FROM feature_library WHERE AF15 IS NOT NULL").fetchone()[0],
                "AF17_raw_log_max_abs": conn.execute("SELECT max(abs(AF17_log-ln(1+AF17))) FROM feature_library WHERE AF17 IS NOT NULL").fetchone()[0]}
    return {"all_rows": rows[0], "eligible_rows": rows[1], "study_eligible_rows": rows[2],
            "study_months": len(months), "monthly_base": dict(months), "coverage": coverage,
            "distributions": distributions, "monthly_distribution_risks": monthly,
            "pairwise_overlap": overlap, "same_month_correlations": correlations,
            "sample_counts": samples, "sample_by_year": sample_years, "sample_by_month": sample_months,
            "sample_by_main_split": splits, "selection_bias": selection_bias,
            "selection_quintiles": quintiles, "industry_composition": industries,
            "marginal_sample_loss_by_order": paths, "core_analyst_and_all_controls": core_control,
            "identities": identity}
