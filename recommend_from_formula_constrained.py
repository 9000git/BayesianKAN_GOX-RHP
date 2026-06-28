# -*- coding: utf-8 -*-
"""
Constrained variable recommendation from a symbolic formula.

Typical usage:
python recommend_from_formula_constrained.py ^
  --formula-pickle ./kan.pickle ^
  --data-file ./副本工作簿1.xlsx ^
  --sum-indices 1,2,3,4 ^
  --sum-target 1
"""

import argparse
import json
import os
import pickle
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp
from sklearn.preprocessing import QuantileTransformer

try:
    import pandas as pd  # type: ignore

    _HAVE_PANDAS = True
except Exception:
    pd = None
    _HAVE_PANDAS = False

try:
    from scipy.optimize import minimize  # type: ignore

    _HAVE_SCIPY = True
except Exception:
    minimize = None
    _HAVE_SCIPY = False

try:
    from bayes_opt import BayesianOptimization  # type: ignore

    _HAVE_BAYES_OPT = True
except Exception:
    BayesianOptimization = None
    _HAVE_BAYES_OPT = False


def compute_buffer_values(data: np.ndarray, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute max/min buffer values used by QuantileTransformer extension."""
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    n_features = data.shape[1]
    buffer_max = np.zeros(n_features, dtype=float)
    buffer_min = np.zeros(n_features, dtype=float)

    for i in range(n_features):
        col = data[:, i]
        col_max = np.max(col)
        col_min = np.min(col)
        data_range = col_max - col_min

        if col_max > 0:
            buffer_max[i] = col_max * 1.1
        elif col_max < 0:
            buffer_max[i] = col_max * 0.9
        else:
            buffer_max[i] = data_range / n_samples if n_samples > 0 else 0.0

        if col_min > 0:
            buffer_min[i] = col_min * 0.9
        elif col_min < 0:
            buffer_min[i] = col_min * 1.1
        else:
            buffer_min[i] = -data_range / n_samples if n_samples > 0 else 0.0

    return buffer_max, buffer_min


def create_buffer_rows(buffer_max: np.ndarray, buffer_min: np.ndarray) -> np.ndarray:
    return np.vstack([buffer_max.reshape(1, -1), buffer_min.reshape(1, -1)])


def _normalize_formula_text(formula_text: str) -> str:
    text = formula_text.strip()
    # Accept common equation forms like "y = ...".
    if "=" in text:
        left, right = text.split("=", 1)
        if left.strip().lower() in {"y", "f", "target"}:
            text = right.strip()
    # Accept power operator from spreadsheet-style expressions.
    text = text.replace("^", "**")
    return text


def load_formula(
    formula_pickle: Optional[str],
    formula_expr: Optional[str],
    formula_file: Optional[str],
) -> sp.Expr:
    if formula_file:
        with open(formula_file, "r", encoding="utf-8") as f:
            formula_expr = f.read()
    if formula_expr:
        normalized = _normalize_formula_text(formula_expr)
        return sp.sympify(normalized)
    if formula_pickle:
        with open(formula_pickle, "rb") as fs:
            formula = pickle.load(fs)
        if not isinstance(formula, sp.Expr):
            formula = sp.sympify(formula)
        return formula
    raise ValueError("Please provide --formula-pickle, --formula-expr, or --formula-file.")


def infer_n_vars_from_formula(formula: sp.Expr) -> int:
    max_idx = 0
    for s in formula.free_symbols:
        m = re.fullmatch(r"x_(\d+)", str(s))
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    if max_idx == 0:
        raise ValueError("No symbol like x_1, x_2... found in formula.")
    return max_idx


def parse_indices(indices_text: str, n_vars: int) -> List[int]:
    idx = []
    for x in indices_text.split(","):
        x = x.strip()
        if not x:
            continue
        value = int(x)
        if value < 1 or value > n_vars:
            raise ValueError(f"Index {value} is out of [1, {n_vars}].")
        idx.append(value - 1)
    if not idx:
        raise ValueError("--sum-indices is empty.")
    return sorted(set(idx))


def parse_bounds(
    bounds_text: Optional[str],
    n_vars: int,
    x_data: Optional[np.ndarray],
) -> List[Tuple[float, float]]:
    if bounds_text:
        items = [p.strip() for p in bounds_text.split(";") if p.strip()]
        if len(items) != n_vars:
            raise ValueError(f"--bounds should provide {n_vars} intervals, got {len(items)}.")
        bounds = []
        for item in items:
            lo_str, hi_str = [q.strip() for q in item.split(",")]
            lo = float(lo_str)
            hi = float(hi_str)
            if lo > hi:
                raise ValueError(f"Invalid bound {item}: lower > upper.")
            bounds.append((lo, hi))
        return bounds

    # Default bounds:
    # - If training/data X is provided, follow bayesiankan_0.py behavior in original space:
    #   restrict search to the observed feature range (min/max per column).
    # - Otherwise fall back to [0, 1] per variable.
    if x_data is not None:
        lo = np.min(x_data, axis=0)
        hi = np.max(x_data, axis=0)
        return [(float(lo[i]), float(hi[i])) for i in range(n_vars)]

    return [(0.0, 1.0) for _ in range(n_vars)]


def read_xy_from_file(
    file_path: str,
    sheet: Optional[str],
    y_col: Optional[str],
    x_cols: Optional[Sequence[str]],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    ext = os.path.splitext(file_path)[1].lower()

    if ext in {".txt", ".dat"}:
        arr = np.loadtxt(file_path)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        x = arr[:, 1:]
        y = arr[:, :1]
        feature_names = [f"x{i+1}" for i in range(x.shape[1])]
        return x, y, feature_names

    if ext in {".csv"}:
        if not _HAVE_PANDAS:
            raise ImportError("pandas is required to read .csv. Install pandas or use a .txt file.")
        df = pd.read_csv(file_path)
    elif ext in {".xls", ".xlsx"}:
        if not _HAVE_PANDAS:
            raise ImportError("pandas is required to read .xlsx. Install pandas or use a .txt file.")
        df = pd.read_excel(file_path, sheet_name=sheet if sheet is not None else 0)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if y_col is None:
        y_col = str(df.columns[0])

    if x_cols is None or len(x_cols) == 0:
        x_cols = [c for c in df.columns if str(c) != y_col]
    else:
        for c in x_cols:
            if c not in df.columns:
                raise ValueError(f"Column '{c}' not found in data.")

    if y_col not in df.columns:
        raise ValueError(f"Column '{y_col}' not found in data.")

    x = df[list(x_cols)].to_numpy(dtype=float)
    y = df[[y_col]].to_numpy(dtype=float)
    return x, y, list(x_cols)


def fit_transformers(
    x_data: np.ndarray,
    y_data: np.ndarray,
    use_feature_transform: bool,
    use_label_transform: bool,
) -> Tuple[Optional[QuantileTransformer], Optional[QuantileTransformer]]:
    qt_x = None
    qt_y = None

    if use_feature_transform:
        n_samples = len(x_data)
        x_buffer_max, x_buffer_min = compute_buffer_values(x_data, n_samples)
        x_buffer_rows = create_buffer_rows(x_buffer_max, x_buffer_min)
        x_with_buffer = np.vstack([x_data, x_buffer_rows])
        qt_x = QuantileTransformer(
            output_distribution="uniform",
            random_state=42,
            n_quantiles=min(1000, len(x_with_buffer)),
        )
        qt_x.fit(x_with_buffer)

    if use_label_transform:
        n_samples = len(y_data)
        y_buffer_max, y_buffer_min = compute_buffer_values(y_data, n_samples)
        y_buffer_rows = create_buffer_rows(y_buffer_max, y_buffer_min)
        y_with_buffer = np.vstack([y_data, y_buffer_rows])
        qt_y = QuantileTransformer(
            output_distribution="uniform",
            random_state=42,
            n_quantiles=min(1000, len(y_with_buffer)),
        )
        qt_y.fit(y_with_buffer)

    return qt_x, qt_y


def build_predictor(
    formula: sp.Expr,
    n_vars: int,
    feature_transformer: Optional[QuantileTransformer],
    label_transformer: Optional[QuantileTransformer],
):
    used_symbols = []
    used_indices = []
    for i in range(n_vars):
        s = sp.Symbol(f"x_{i+1}")
        if s in formula.free_symbols:
            used_symbols.append(s)
            used_indices.append(i)

    def _predict(x_original: np.ndarray) -> float:
        x_original = np.asarray(x_original, dtype=float).reshape(1, -1)
        if x_original.shape[1] != n_vars:
            raise ValueError(f"x length mismatch: expected {n_vars}, got {x_original.shape[1]}.")

        if feature_transformer is not None:
            x_formula = feature_transformer.transform(x_original)
        else:
            x_formula = x_original

        subs = {}
        for sym, idx in zip(used_symbols, used_indices):
            subs[sym] = float(x_formula[0, idx])

        try:
            y_formula = formula.evalf(subs=subs)
            y = float(sp.N(y_formula))
        except Exception:
            return np.nan

        if label_transformer is not None:
            y = float(label_transformer.inverse_transform(np.array([[y]], dtype=float))[0, 0])
        return y

    return _predict


def project_to_box_with_sum(
    v: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    target_sum: float,
    max_iter: int = 200,
) -> np.ndarray:
    """Project vector to {x | lo<=x<=hi, sum(x)=target_sum} via bisection."""
    if target_sum < float(np.sum(lo)) - 1e-12 or target_sum > float(np.sum(hi)) + 1e-12:
        raise ValueError("No feasible solution: target sum conflicts with bounds.")

    left = np.min(v - hi) - 1.0
    right = np.max(v - lo) + 1.0

    for _ in range(max_iter):
        mid = 0.5 * (left + right)
        x = np.clip(v - mid, lo, hi)
        gap = float(np.sum(x) - target_sum)
        if abs(gap) <= 1e-12:
            return x
        if gap > 0:
            left = mid
        else:
            right = mid
    return np.clip(v - 0.5 * (left + right), lo, hi)


def constrained_optimize(
    predict_fn,
    bounds: Sequence[Tuple[float, float]],
    sum_indices: Sequence[int],
    sum_target: float,
    goal: str,
    n_starts: int,
    seed: int,
    maxiter: int,
) -> Tuple[np.ndarray, float]:
    if not _HAVE_SCIPY:
        raise ImportError("scipy is required for --optimizer slsqp. Please install scipy or use --optimizer bo.")

    bounds = list(bounds)
    n_vars = len(bounds)
    rng = np.random.default_rng(seed)
    idx = np.array(sum_indices, dtype=int)
    lo = np.array([bounds[i][0] for i in idx], dtype=float)
    hi = np.array([bounds[i][1] for i in idx], dtype=float)

    if sum_target < float(np.sum(lo)) - 1e-12 or sum_target > float(np.sum(hi)) + 1e-12:
        raise ValueError(
            f"Constraint infeasible: target={sum_target}, feasible range=[{np.sum(lo)}, {np.sum(hi)}]."
        )

    def score(x: np.ndarray) -> float:
        try:
            y = predict_fn(x)
        except Exception:
            y = np.nan
        if not np.isfinite(y):
            return -np.inf if goal == "max" else np.inf
        return y

    def objective(x: np.ndarray) -> float:
        y = score(x)
        if not np.isfinite(y):
            return 1e20
        return -y if goal == "max" else y

    constraints = [{"type": "eq", "fun": lambda x: float(np.sum(x[idx]) - sum_target)}]

    best_x = None
    best_score = -np.inf if goal == "max" else np.inf

    def update_best(candidate_x: np.ndarray):
        nonlocal best_x, best_score
        candidate_score = score(candidate_x)
        if goal == "max":
            better = candidate_score > best_score
        else:
            better = candidate_score < best_score
        if better:
            best_score = candidate_score
            best_x = candidate_x.copy()

    # Deterministic start: midpoint + projection on constrained variables
    x0_mid = np.array([0.5 * (lo_ + hi_) for lo_, hi_ in bounds], dtype=float)
    x0_mid[idx] = project_to_box_with_sum(x0_mid[idx], lo, hi, sum_target)
    starts = [x0_mid]

    for _ in range(max(n_starts - 1, 0)):
        x0 = np.array([rng.uniform(b0, b1) for b0, b1 in bounds], dtype=float)
        x0[idx] = project_to_box_with_sum(x0[idx], lo, hi, sum_target)
        starts.append(x0)

    for x0 in starts:
        res = minimize(
            objective,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": maxiter, "ftol": 1e-12, "disp": False},
        )

        x_candidate = np.asarray(res.x, dtype=float) if res.x is not None else x0
        # Final projection to reduce numerical drift.
        x_candidate[idx] = project_to_box_with_sum(x_candidate[idx], lo, hi, sum_target)
        update_best(x_candidate)

    if best_x is None or not np.isfinite(best_score):
        raise RuntimeError("Optimization failed: no finite candidate found.")

    return best_x, float(best_score)


def _stick_breaking_simplex(u: Sequence[float]) -> np.ndarray:
    """Map u in [0,1]^(m-1) to a simplex vector w in R^m with w>=0, sum(w)=1."""
    remaining = 1.0
    weights = []
    for ui in u:
        ui = float(np.clip(ui, 0.0, 1.0))
        wi = ui * remaining
        weights.append(wi)
        remaining -= wi
    weights.append(remaining)
    w = np.asarray(weights, dtype=float)
    # Numerical guard: renormalize if needed.
    s = float(np.sum(w))
    if s > 0:
        w = w / s
    return w


def constrained_optimize_bayes(
    predict_fn,
    bounds: Sequence[Tuple[float, float]],
    sum_indices: Sequence[int],
    sum_target: float,
    goal: str,
    seed: int,
    init_points: int,
    n_iter: int,
) -> Tuple[np.ndarray, float]:
    if not _HAVE_BAYES_OPT:
        raise ImportError("bayes_opt is required for --optimizer bo. Please install bayes_opt.")

    bounds = list(bounds)
    n_vars = len(bounds)
    idx = sorted(set(int(i) for i in sum_indices))
    if not idx:
        raise ValueError("--sum-indices is empty.")
    if min(idx) < 0 or max(idx) >= n_vars:
        raise ValueError("--sum-indices out of range.")

    other = [i for i in range(n_vars) if i not in idx]
    m = len(idx)

    lo = np.array([bounds[i][0] for i in idx], dtype=float)
    hi = np.array([bounds[i][1] for i in idx], dtype=float)

    if sum_target < float(np.sum(lo)) - 1e-12 or sum_target > float(np.sum(hi)) + 1e-12:
        raise ValueError(
            f"Constraint infeasible: target={sum_target}, feasible range=[{np.sum(lo)}, {np.sum(hi)}]."
        )

    if m == 1:
        if sum_target < float(lo[0]) - 1e-12 or sum_target > float(hi[0]) + 1e-12:
            raise ValueError(f"Constraint infeasible: x{idx[0]+1}={sum_target} not in [{lo[0]}, {hi[0]}].")

    pbounds = {}
    if m >= 2:
        for i in range(m - 1):
            pbounds[f"u{i + 1}"] = (0.0, 1.0)
    for j in other:
        pbounds[f"x{j + 1}"] = (float(bounds[j][0]), float(bounds[j][1]))

    def params_to_x(params: dict) -> np.ndarray:
        x = np.zeros(n_vars, dtype=float)
        for j in other:
            x[j] = float(params[f"x{j + 1}"])

        if m == 1:
            x[idx[0]] = float(sum_target)
            return x

        u = [float(params[f"u{i + 1}"]) for i in range(m - 1)]
        w = _stick_breaking_simplex(u)
        v = w * float(sum_target)
        # Project to satisfy both bounds and equality in the original X space.
        v = project_to_box_with_sum(v, lo, hi, sum_target)
        x[np.asarray(idx, dtype=int)] = v
        return x

    def f(**params):
        x = params_to_x(params)
        try:
            y = float(predict_fn(x))
        except Exception:
            y = float("nan")
        if not np.isfinite(y):
            return -1e50
        return y if goal == "max" else -y

    if len(pbounds) == 0:
        x = params_to_x({})
        y = float(predict_fn(x))
        return x, y

    optimizer = BayesianOptimization(
        f=f,
        pbounds=pbounds,
        random_state=int(seed),
        verbose=0,
        allow_duplicate_points=True,
    )
    optimizer.maximize(init_points=int(init_points), n_iter=int(n_iter))

    best_params = optimizer.max["params"]
    best_x = params_to_x(best_params)
    best_y = float(predict_fn(best_x))
    return best_x, best_y


def main():
    parser = argparse.ArgumentParser(description="Recommend variables from formula with equality constraint.")
    parser.add_argument("--formula-pickle", default="./kan.pickle", help="Path to formula pickle.")
    parser.add_argument("--formula-expr", default=None, help="Formula expression string (optional).")
    parser.add_argument("--formula-file", default=None, help="Read formula text from a file.")
    parser.add_argument("--data-file", default=None, help="Data file used for bounds/transformer fit.")
    parser.add_argument("--sheet", default=None, help="Excel sheet name or index string.")
    parser.add_argument("--y-col", default=None, help="Label column name in csv/xlsx.")
    parser.add_argument("--x-cols", nargs="*", default=None, help="Feature column names in csv/xlsx.")
    parser.add_argument("--n-vars", type=int, default=None, help="Number of variables.")
    parser.add_argument(
        "--bounds",
        default=None,
        help="Bounds format: 'lo1,hi1;lo2,hi2;...'. If omitted, use data min/max when --data-file is given; "
        "otherwise default is [0,1] for every x.",
    )
    parser.add_argument("--sum-indices", default="1,2,3,4", help="1-based indices in equality sum.")
    parser.add_argument("--sum-target", type=float, default=1.0, help="Equality target value.")
    parser.add_argument("--goal", choices=["max", "min"], default="max", help="Optimization goal.")
    parser.add_argument("--transform-features", action="store_true", help="Apply Quantile feature transform.")
    parser.add_argument("--transform-label", action="store_true", help="Apply Quantile label inverse transform.")

    parser.add_argument(
        "--optimizer",
        choices=["bo", "slsqp"],
        default="bo",
        help="Optimizer: bo (BayesianOptimization) or slsqp (SciPy SLSQP).",
    )
    parser.add_argument("--bo-init-points", type=int, default=20, help="BO random init points.")
    parser.add_argument("--bo-n-iter", type=int, default=20, help="BO iteration count.")

    parser.add_argument("--n-starts", type=int, default=40, help="Number of multi-start runs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--maxiter", type=int, default=600, help="Max iteration per start.")
    parser.add_argument("--output-json", default=None, help="Optional json output path.")
    args = parser.parse_args()

    formula = load_formula(args.formula_pickle, args.formula_expr, args.formula_file)

    x_data = None
    y_data = None
    feature_names = None

    sheet = args.sheet
    if isinstance(sheet, str) and sheet.isdigit():
        sheet = int(sheet)

    if args.data_file:
        x_data, y_data, feature_names = read_xy_from_file(
            file_path=args.data_file,
            sheet=sheet,
            y_col=args.y_col,
            x_cols=args.x_cols,
        )

    if args.n_vars is not None:
        n_vars = args.n_vars
    elif x_data is not None:
        n_vars = x_data.shape[1]
    else:
        n_vars = infer_n_vars_from_formula(formula)

    if x_data is not None and x_data.shape[1] != n_vars:
        raise ValueError(f"n_vars={n_vars} mismatches data feature count={x_data.shape[1]}.")

    if (args.transform_features or args.transform_label) and (x_data is None or y_data is None):
        raise ValueError("--transform-features/--transform-label requires --data-file.")

    bounds = parse_bounds(args.bounds, n_vars, x_data)
    sum_indices = parse_indices(args.sum_indices, n_vars)

    qt_x = None
    qt_y = None
    if args.transform_features or args.transform_label:
        qt_x, qt_y = fit_transformers(
            x_data=x_data,
            y_data=y_data,
            use_feature_transform=args.transform_features,
            use_label_transform=args.transform_label,
        )

    predict_fn = build_predictor(
        formula=formula,
        n_vars=n_vars,
        feature_transformer=qt_x,
        label_transformer=qt_y,
    )

    if args.optimizer == "slsqp":
        best_x, best_y = constrained_optimize(
            predict_fn=predict_fn,
            bounds=bounds,
            sum_indices=sum_indices,
            sum_target=args.sum_target,
            goal=args.goal,
            n_starts=args.n_starts,
            seed=args.seed,
            maxiter=args.maxiter,
        )
    else:
        best_x, best_y = constrained_optimize_bayes(
            predict_fn=predict_fn,
            bounds=bounds,
            sum_indices=sum_indices,
            sum_target=args.sum_target,
            goal=args.goal,
            seed=args.seed,
            init_points=args.bo_init_points,
            n_iter=args.bo_n_iter,
        )

    print("Optimization finished.")
    print(f"goal: {args.goal}")
    print(f"best_pred: {best_y:.10f}")
    for i, x_val in enumerate(best_x, start=1):
        if feature_names and i - 1 < len(feature_names):
            print(f"x{i} ({feature_names[i - 1]}): {x_val:.10f}")
        else:
            print(f"x{i}: {x_val:.10f}")
    print(f"sum(indices={args.sum_indices}) = {np.sum(best_x[sum_indices]):.10f}")

    if args.output_json:
        payload = {
            "goal": args.goal,
            "best_pred": best_y,
            "x": [float(v) for v in best_x],
            "sum_indices": [int(i + 1) for i in sum_indices],
            "sum_target": float(args.sum_target),
            "sum_value": float(np.sum(best_x[sum_indices])),
            "bounds": [(float(a), float(b)) for a, b in bounds],
            "formula": str(formula),
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"Saved: {args.output_json}")


if __name__ == "__main__":
    main()