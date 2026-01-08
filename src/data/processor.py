"""数据预处理器"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from scipy import stats
from scipy.signal import butter, filtfilt, detrend


class Preprocessor:
    """时间序列预处理器"""
    
    def __init__(self, config):
        self.config = config
        self.scalers = {}

    def process(self, data, method='standard'):
        cfg = self.config.get(method, {})
        df = data.copy()
        steps = []

        # 缺失值处理
        if cfg.get('handle_missing'):
            df, info = self._fillMissing(df, cfg)
            steps.append(info)

        # 异常值处理
        if cfg.get('handle_outliers'):
            df, info = self._handleOutliers(df, cfg)
            steps.append(info)

        # 标准化
        if cfg.get('normalize'):
            df, info = self._normalize(df, cfg)
            steps.append(info)

        return df, {'method': method, 'steps': steps}

    def _fillMissing(self, df, cfg):
        cnt = df.isnull().sum().sum()
        if cnt == 0:
            return df, "no missing"
        method = cfg.get('missing_method', 'interpolate')
        if method == 'interpolate':
            df = df.interpolate(method='linear', limit_direction='both')
        elif method == 'ffill':
            df = df.ffill()
        elif method == 'mean':
            df = df.fillna(df.mean())
        return df, f"filled {cnt} ({method})"

    def _handleOutliers(self, df, cfg):
        method = cfg.get('outlier_method', 'iqr')
        thresh = cfg.get('outlier_threshold', 3.0)
        cnt = 0
        for col in df.columns:
            if method == 'iqr':
                q1, q3 = df[col].quantile([0.25, 0.75])
                iqr = q3 - q1
                mask = (df[col] < q1 - thresh * iqr) | (df[col] > q3 + thresh * iqr)
            else:  # zscore
                mask = np.abs(stats.zscore(df[col])) > thresh
            cnt += mask.sum()
            df.loc[mask, col] = float(df[col].median())

        if cfg.get('clip_outliers'):
            pct = cfg.get('clip_percentiles', [1, 99])
            for col in df.columns:
                lo, hi = np.percentile(df[col], pct)
                df[col] = df[col].clip(lo, hi)
        return df, f"fixed {cnt} outliers ({method})"

    def _normalize(self, df, cfg):
        method = cfg.get('normalization_method', 'zscore')
        for col in df.columns:
            scaler = {'zscore': StandardScaler, 'minmax': MinMaxScaler, 'robust': RobustScaler}.get(method, StandardScaler)()
            df[col] = scaler.fit_transform(df[[col]]).flatten()
            self.scalers[col] = scaler
        return df, f"normalized ({method})"

    def inverse(self, data, cols=None):
        if not self.scalers:
            return data
        out = data.copy()
        cols = cols or (data.columns if hasattr(data, 'columns') else range(data.shape[1]))
        for i, col in enumerate(cols):
            if col in self.scalers:
                arr = data.iloc[:, i].values.reshape(-1, 1) if hasattr(data, 'iloc') else data[:, i:i+1]
                inv = self.scalers[col].inverse_transform(arr).flatten()
                if hasattr(out, 'iloc'):
                    out.iloc[:, i] = inv
                else:
                    out[:, i] = inv
        return out


def preprocess(data, config):
    """预处理便捷函数"""
    method = config.get('method', 'standard')
    proc = Preprocessor(config)
    processed, info = proc.process(data, method)
    return processed, proc, info


PRESETS = {
    'minimal': {'handle_missing': True, 'missing_method': 'interpolate', 'handle_outliers': True, 'outlier_method': 'iqr', 'outlier_threshold': 3.0, 'normalize': False},
    'standard': {'handle_missing': True, 'missing_method': 'interpolate', 'handle_outliers': True, 'outlier_method': 'iqr', 'outlier_threshold': 3.0, 'normalize': True, 'normalization_method': 'zscore', 'clip_outliers': True, 'clip_percentiles': [1, 99]},
}

