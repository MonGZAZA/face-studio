"""Hierarchical target-domain adaptation for the five-view endpoint head.

The AST model supplies the feature slopes.  With very few labeled target
subjects, only a scalar log-ratio intercept is adapted; once enough target
subjects are available, a full ridge head is refit on AST plus target labels.
"""
from __future__ import annotations

import numpy as np

from score_learned_multiview_correction import ridge_fit, ridge_predict


class HierarchicalEndpointAdapter:
    """Low-shot intercept adaptation followed by full residual-head adaptation."""

    def __init__(self, lambda_: float = 10.0, full_head_min_subjects: int = 4):
        self.lambda_ = float(lambda_)
        self.full_head_min_subjects = int(full_head_min_subjects)
        self.base_model = None
        self.model = None
        self.intercept = 0.0
        self.mode = None

    def fit(self, ast_x, ast_y, target_x=None, target_y=None):
        ast_x = np.asarray(ast_x, dtype=float)
        ast_y = np.asarray(ast_y, dtype=float)
        self.base_model = ridge_fit(ast_x, ast_y, self.lambda_)
        target_x = np.asarray([] if target_x is None else target_x, dtype=float)
        target_y = np.asarray([] if target_y is None else target_y, dtype=float)
        if len(target_x) == 0:
            self.model = self.base_model
            self.intercept = 0.0
            self.mode = 'ast_only'
        elif len(target_x) < self.full_head_min_subjects:
            base_target = ridge_predict(self.base_model, target_x)
            self.model = self.base_model
            self.intercept = float(np.mean(target_y - base_target))
            self.mode = 'target_intercept'
        else:
            self.model = ridge_fit(np.vstack([ast_x, target_x]),
                                   np.concatenate([ast_y, target_y]), self.lambda_)
            self.intercept = 0.0
            self.mode = 'full_mixed_head'
        return self

    def predict_log_correction(self, x):
        if self.model is None:
            raise RuntimeError('fit must be called before predict')
        return ridge_predict(self.model, np.asarray(x, dtype=float)) + self.intercept

    def predict_ratio(self, raw_ratio, x):
        return np.asarray(raw_ratio, dtype=float) * np.exp(self.predict_log_correction(x))
