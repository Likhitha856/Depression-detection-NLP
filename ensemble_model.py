import numpy as np

class EnsembleModel:
    """Wraps XGBoost + LightGBM + RandomForest with weighted soft voting."""

    def __init__(self, xgb_m, lgb_m, rf_m, feat_names, n_tfidf):
        self.xgb_model = xgb_m
        self.lgb_model = lgb_m
        self.rf_model = rf_m
        self.feature_names_ = feat_names
        self.n_tfidf_feats_ = n_tfidf

    def predict_proba(self, X):
        p_xgb = self.xgb_model.predict_proba(X)[:, 1]
        p_lgb = self.lgb_model.predict_proba(X)[:, 1]
        p_rf = self.rf_model.predict_proba(X)[:, 1]

        score = 0.40 * p_xgb + 0.40 * p_lgb + 0.20 * p_rf
        return np.column_stack([1 - score, score])

    def predict(self, X, threshold=0.3):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)