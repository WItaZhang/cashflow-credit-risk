"""Fixed-five-fold, equal-task metrics and conditional paired OOF bootstrap.

Prediction arrays are positional: row i corresponds to row i of ``c``. This
module never fits or transforms a model. It permits small synthetic frames for
verification; the experiment engine must additionally enforce the development
package's 7,186-consumer contract when running real experiments.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc, average_precision_score, brier_score_loss, log_loss,
    precision_recall_curve, roc_auc_score,
)

TASKS = ('C01', 'C02', 'C03')
FOLDS = (0, 1, 2, 3, 4)
REQUIRED_COLUMNS = ('masked_consumer_id', 'task', 'FPF_TARGET', 'cv_fold')
CELL_METRICS = ('auc', 'ap', 'pr_auc', 'log_loss', 'brier')


def _probabilities(p, n):
    values = np.asarray(p, dtype=np.float64)
    if values.ndim != 1 or len(values) != n:
        raise ValueError('Predictions must be a one-dimensional array aligned to every consumer')
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Predictions must be finite probabilities in [0, 1]')
    return values


def _validate(c, p):
    if not isinstance(c, pd.DataFrame) or not set(REQUIRED_COLUMNS).issubset(c.columns):
        raise ValueError('Consumer frame lacks required fixed-fold evaluation columns')
    ids = c.masked_consumer_id
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError('Each non-null complete consumer ID must occur exactly once')
    if not ids.map(lambda value: isinstance(value, str)).all():
        raise ValueError('Consumer IDs must be strings')
    tasks = c.task.to_numpy()
    folds = c.cv_fold.to_numpy()
    y = c.FPF_TARGET.to_numpy(dtype=np.float64)
    if set(tasks) != set(TASKS) or set(folds) != set(FOLDS):
        raise ValueError('Primary evaluation requires all three tasks and the five fixed folds')
    if not np.isfinite(y).all() or not np.isin(y, [0., 1.]).all():
        raise ValueError('Targets must be observed binary labels')
    prediction = _probabilities(p, len(c))
    cells = []
    for fold in FOLDS:
        for task in TASKS:
            mask = (folds == fold) & (tasks == task)
            negative = np.flatnonzero(mask & (y == 0))
            positive = np.flatnonzero(mask & (y == 1))
            if not len(negative) or not len(positive):
                raise ValueError(f'Both classes are required in fold {fold}, task {task}')
            cells.append((fold, task, np.flatnonzero(mask), negative, positive))
    return y, prediction, cells


def metrics(c, p):
    """Return JSON-compatible metrics for the complete fixed 15-cell contract.

    ``primary_macro_auc`` is mean_fold(mean_task(ROC-AUC)). Every auxiliary
    macro metric is likewise the equally weighted mean of its 15 cell values.
    ``pr_auc`` is trapezoidal ``auc(recall, precision)``; it is distinct from AP.
    Per-task means/minima/maxima/ranges refer to that task's five original folds,
    never to pooled OOF rows. Log loss explicitly clips to [1e-15, 1-1e-15].
    """
    y, prediction, cells = _validate(c, p)
    rows = []
    for fold, task, indices, negative, positive in cells:
        label, score = y[indices], prediction[indices]
        precision, recall, _ = precision_recall_curve(label, score)
        rows.append({
            'fold': fold, 'task': task, 'n': len(indices),
            'positives': len(positive), 'negatives': len(negative),
            'auc': float(roc_auc_score(label, score)),
            'ap': float(average_precision_score(label, score)),
            'pr_auc': float(auc(recall, precision)),
            'log_loss': float(log_loss(label, np.clip(score, 1e-15, 1-1e-15), labels=[0, 1])),
            'brier': float(brier_score_loss(label, score)),
        })
    per_task = {}
    for task in TASKS:
        task_rows = [row for row in rows if row['task'] == task]
        result = {key: int(sum(row[key] for row in task_rows)) for key in ['n', 'positives', 'negatives']}
        for name in CELL_METRICS:
            values = np.array([row[name] for row in task_rows], dtype=float)
            result.update({
                name+'_mean': float(values.mean()), name+'_min': float(values.min()),
                name+'_max': float(values.max()), name+'_range': float(np.ptp(values)),
            })
        per_task[task] = result
    fold_macro = [float(np.mean([row['auc'] for row in rows if row['fold'] == fold])) for fold in FOLDS]
    return {
        'n_consumers': len(c), 'primary_macro_auc': float(np.mean(fold_macro)),
        'fold_macro_auc': fold_macro, 'fold_macro_std': float(np.std(fold_macro, ddof=1)),
        'per_task': per_task, 'fold_task_metrics': rows,
        **{'macro_'+name: float(np.mean([row[name] for row in rows]))
           for name in CELL_METRICS if name != 'auc'},
        'metric_contract': 'mean of five fold-specific equally weighted three-task ROC-AUC means',
        'pr_auc_definition': 'trapezoidal sklearn.metrics.auc(recall, precision) from precision_recall_curve; not average precision',
        'auxiliary_macro_contract': 'equal mean of the 15 task-by-fold cell values',
        'log_loss_probability_clip': [1e-15, 1-1e-15],
    }


@dataclass(frozen=True)
class _AUCOrder:
    negative_order: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    n_positive: int
    n_negative: int


def _prepare_auc(positive_scores, negative_scores):
    """Sort each fixed score vector once, including exact tie boundaries."""
    positive = np.asarray(positive_scores, dtype=float)
    negative = np.asarray(negative_scores, dtype=float)
    if positive.ndim != 1 or negative.ndim != 1 or not len(positive) or not len(negative):
        raise ValueError('AUC ordering requires nonempty one-dimensional class scores')
    if not np.isfinite(positive).all() or not np.isfinite(negative).all():
        raise ValueError('AUC ordering requires finite scores')
    order = np.argsort(negative, kind='stable')
    sorted_negative = negative[order]
    return _AUCOrder(order,
        np.searchsorted(sorted_negative, positive, side='left'),
        np.searchsorted(sorted_negative, positive, side='right'),
        len(positive), len(negative))


def _weighted_auc(prepared, positive_weights, negative_weights):
    """Exact tie-aware weighted AUC for all replicate rows without re-sorting.

    The class-weight totals form the denominator, so this helper also supports
    general nonnegative sample weights used by the sklearn comparison tests.
    """
    pw = np.asarray(positive_weights)
    nw = np.asarray(negative_weights)
    if pw.ndim != 2 or nw.ndim != 2 or pw.shape[0] != nw.shape[0]:
        raise ValueError('Weights need aligned two-dimensional replicate arrays')
    if pw.shape[1] != prepared.n_positive or nw.shape[1] != prepared.n_negative:
        raise ValueError('Weight columns do not match fixed class-score rows')
    if not np.isfinite(pw).all() or not np.isfinite(nw).all() or (pw < 0).any() or (nw < 0).any():
        raise ValueError('Sample weights must be finite and nonnegative')
    denominator = pw.sum(axis=1) * nw.sum(axis=1)
    if (denominator <= 0).any():
        raise ValueError('Every replicate must retain both classes with positive weight')
    cumulative = np.column_stack([np.zeros(len(nw)), np.cumsum(nw[:, prepared.negative_order], axis=1)])
    concordant_negative_mass = .5 * (cumulative[:, prepared.lower] + cumulative[:, prepared.upper])
    return np.sum(pw * concordant_negative_mass, axis=1) / denominator


def _point_auc(prepared):
    return float(np.mean((prepared.lower + prepared.upper) / (2. * prepared.n_negative)))


def paired(c, p, baseline, bootstrap=1000, seed=20261210):
    """Conditional paired bootstrap of candidate-minus-baseline ROC-AUC.

    Within each task x fixed fold x label stratum, multinomial counts preserve
    its exact size. Candidate and baseline use identical consumer weights. The
    two fixed score vectors are sorted only once per cell, not per replicate.
    Returned percentile intervals condition on saved OOF predictions; no models
    are refitted and model-selection/feature-selection uncertainty is not covered.
    """
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, (int, np.integer)) or bootstrap < 1:
        raise ValueError('bootstrap must be a positive integer')
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    _, candidate, cells = _validate(c, p)
    reference = _probabilities(baseline, len(c))
    rng = np.random.default_rng(int(seed))
    candidate_cells = np.empty((int(bootstrap), len(cells)))
    baseline_cells = np.empty_like(candidate_cells)
    candidate_points = np.empty(len(cells)); baseline_points = np.empty(len(cells))
    for index, (_, _, _, negative, positive) in enumerate(cells):
        # Each column corresponds to the same complete consumer in both models.
        pw = rng.multinomial(len(positive), np.full(len(positive), 1./len(positive)), size=int(bootstrap))
        nw = rng.multinomial(len(negative), np.full(len(negative), 1./len(negative)), size=int(bootstrap))
        candidate_order = _prepare_auc(candidate[positive], candidate[negative])
        baseline_order = _prepare_auc(reference[positive], reference[negative])
        candidate_points[index] = _point_auc(candidate_order)
        baseline_points[index] = _point_auc(baseline_order)
        candidate_cells[:, index] = _weighted_auc(candidate_order, pw, nw)
        baseline_cells[:, index] = _weighted_auc(baseline_order, pw, nw)
    delta_cells = candidate_cells - baseline_cells
    point_candidate = candidate_points.reshape(5, 3)
    point_baseline = baseline_points.reshape(5, 3)
    def result(a, b, differences):
        return {'candidate': float(a), 'baseline': float(b), 'delta': float(a-b),
                'ci95': np.quantile(differences, [.025, .975]).tolist()}
    return {
        'macro_auc': result(point_candidate.mean(axis=1).mean(), point_baseline.mean(axis=1).mean(), delta_cells.mean(axis=1)),
        'per_task': {task: result(point_candidate[:, j].mean(), point_baseline[:, j].mean(), delta_cells[:, j::3].mean(axis=1))
                     for j, task in enumerate(TASKS)},
        'fold_macro_deltas': (point_candidate.mean(axis=1)-point_baseline.mean(axis=1)).tolist(),
        'cell_auc_deltas': [
            {'fold': fold, 'task': task, 'delta': float(candidate_points[i]-baseline_points[i])}
            for i, (fold, task, _, _, _) in enumerate(cells)],
        'bootstrap': {'replicates': int(bootstrap), 'seed': int(seed),
                      'strata': 'task x fixed_fold x binary_label; exact stratum sizes',
                      'paired': True, 'conditional_fixed_oof': True,
                      'interval_method': '2.5 and 97.5 percentile of paired candidate-minus-baseline AUC',
                      'implementation': 'fixed negative-score ordering plus weighted tie-aware rank counts'},
        'interpretation': [
            'Conditional on the fixed existing OOF scores; no retraining or external generalization evaluation.',
            'Repeated feature/model selection bias and correlated fitted training sets are not removed.',
            'An interval containing zero does not establish equivalence or non-inferiority; no non-inferiority margin/test is provided.',
        ],
    }
