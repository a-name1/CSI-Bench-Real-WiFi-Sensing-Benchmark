import numpy as np
from scipy import signal
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA
from ablation_base import BasePreprocessOp
from typing import Dict, Tuple

# ====================== 全局常量配置（与业务逻辑解耦） ======================
FREQ_TABLES = {
    "INTEL_14": np.array([-28, -26, -24, -22, -20, -18, -16, 16, 18, 20, 22, 24, 26, 28]),
    "BROADCOM_58": np.arange(-28, 30)
}

# ====================== 每个预处理步骤拆分为独立算子 ======================
class HampelFilterOp(BasePreprocessOp):
    def __init__(self, k=7, t0=3):
        self.k = k
        self.t0 = t0

    @property
    def op_name(self) -> str:
        return "denoise"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        # 无参数拟合，空实现
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """data: [K, T] 复数CSI"""
        x_out = data.copy()
        for i in range(data.shape[0]):
            series = np.abs(data[i, :])
            med = signal.medfilt(series, kernel_size=self.k)
            mad = np.median(np.abs(series - med))
            sigma = mad / 1.4826 if mad != 0 else 1e-6
            outliers = np.abs(series - med) > self.t0 * sigma
            x_out[i, outliers] = med[outliers] * np.exp(1j * np.angle(data[i, outliers]))
        return x_out

class SavitzkyGolayOp(BasePreprocessOp):
    def __init__(self, window_length=11, polyorder=3):
        self.window_length = window_length
        self.polyorder = polyorder

    @property
    def op_name(self) -> str:
        return "denoise"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        return signal.savgol_filter(data, window_length=self.window_length, polyorder=self.polyorder, axis=1)

class AGCOp(BasePreprocessOp):
    @property
    def op_name(self) -> str:
        return "agc"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """data: [K, T] 幅度"""
        ref = np.median(data, axis=1, keepdims=True)
        return data / (ref + 1e-8)

class WLSPhaseSanitizeOp(BasePreprocessOp):
    @property
    def op_name(self) -> str:
        return "wls"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: Tuple[np.ndarray, np.ndarray], **kwargs) -> np.ndarray:
        """data: (phase [K, T], amp [K, T])"""
        phase, amp = data
        device_type = kwargs.get("device_type", "INTEL_14")
        k = FREQ_TABLES.get(device_type, np.arange(phase.shape[0]))
        sanitized = np.zeros_like(phase)
        A = np.vstack([k, np.ones(len(k))]).T

        for t in range(phase.shape[1]):
            y = np.unwrap(phase[:, t])
            w = amp[:, t]
            sol = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
            sanitized[:, t] = y - (sol[0] * k + sol[1])
        return sanitized

class KaiserResampleOp(BasePreprocessOp):
    def __init__(self, target_len=360, target_fs=100):
        self.target_len = target_len
        self.target_fs = target_fs
        # 预计算Kaiser窗系数
        nyq = 0.5 * target_fs
        self.kaiser_taps = signal.firwin(31, cutoff=0.8*nyq, fs=target_fs, window=('kaiser', 5.0))

    @property
    def op_name(self) -> str:
        return "resample"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """data: [T, K]"""
        t_raw = kwargs.get("t_sec", np.linspace(0, 3.6, data.shape[0]))
        t_target = np.linspace(t_raw[0], t_raw[-1], self.target_len)
        f = interp1d(t_raw, data, axis=0, kind='cubic', fill_value="extrapolate")
        data_interp = f(t_target)
        return signal.lfilter(self.kaiser_taps, 1.0, data_interp, axis=0)

class SimpleTimeResizeOp(BasePreprocessOp):
    def __init__(self, target_len=360):
        self.target_len = target_len

    @property
    def op_name(self) -> str:
        return "resample"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """消融替代算子：简单线性缩放时间轴"""
        T_in, K_in = data.shape
        x_old = np.linspace(0, 1, T_in)
        x_new = np.linspace(0, 1, self.target_len)
        f = interp1d(x_old, data, axis=0, kind='linear', fill_value="extrapolate")
        return f(x_new)

class SplineFreqAlignOp(BasePreprocessOp):
    def __init__(self, target_k=30):
        self.target_k = target_k
        self.target_freq_grid = np.linspace(-28, 28, target_k)

    @property
    def op_name(self) -> str:
        return "spline"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """data: [T, K]"""
        raw_freq = kwargs.get("raw_freq", np.linspace(-28, 28, data.shape[1]))
        f = interp1d(raw_freq, data, axis=1, kind='cubic', fill_value="extrapolate")
        return f(self.target_freq_grid)

class LinearFreqResizeOp(BasePreprocessOp):
    def __init__(self, target_k=30):
        self.target_k = target_k

    @property
    def op_name(self) -> str:
        return "spline"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """消融替代算子：简单线性缩放子载波轴"""
        T_in, K_in = data.shape
        x_old = np.linspace(0, 1, K_in)
        x_new = np.linspace(0, 1, self.target_k)
        f = interp1d(x_old, data, axis=1, kind='linear', fill_value="extrapolate")
        return f(x_new)

class PCAOp(BasePreprocessOp):
    def __init__(self, n_components=3):
        self.n_components = n_components
        self.pca_model = None

    @property
    def op_name(self) -> str:
        return "pca"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        """data: [N, T, 2K] 批量特征"""
        if self.n_components <= 0:
            return
        all_data = np.vstack(data)
        self.pca_model = PCA(n_components=self.n_components)
        self.pca_model.fit(all_data)

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """data: [T, 2K]"""
        if self.n_components <= 0 or self.pca_model is None:
            # 消融替代：截断/补零对齐维度
            T_in, K_in = data.shape
            if K_in >= self.n_components:
                return data[:, :self.n_components]
            else:
                return np.pad(data, ((0, 0), (0, self.n_components - K_in)), mode='constant')
        return self.pca_model.transform(data)

class STFTOp(BasePreprocessOp):
    def __init__(self, target_fs=100, nperseg=32, noverlap=24):
        self.target_fs = target_fs
        self.nperseg = nperseg
        self.noverlap = noverlap

    @property
    def op_name(self) -> str:
        return "stft"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """data: [T, D] PCA输出"""
        f, t_s, spec = signal.stft(
            data[:, 0], fs=self.target_fs,
            nperseg=self.nperseg, noverlap=self.noverlap,
            boundary='zeros', padded=True
        )
        return np.abs(spec).T

class ZScoreNormOp(BasePreprocessOp):
    @property
    def op_name(self) -> str:
        return "zscore"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        return (data - np.mean(data)) / (np.std(data) + 1e-8)

class DimAlignOp(BasePreprocessOp):
    def __init__(self, model_input_T=64, model_input_F=32):
        self.model_input_T = model_input_T
        self.model_input_F = model_input_F

    @property
    def op_name(self) -> str:
        return "dim_align"

    def fit(self, data: np.ndarray, **kwargs) -> None:
        pass

    def transform(self, data: np.ndarray, **kwargs) -> np.ndarray:
        """强制对齐到模型输入固定维度"""
        T_in, F_in = data.shape
        # 对齐时间维度
        x_time = np.linspace(0, 1, T_in)
        x_time_new = np.linspace(0, 1, self.model_input_T)
        f_time = interp1d(x_time, data, axis=0, kind='linear', fill_value="extrapolate")
        feat_time_fixed = f_time(x_time_new)

        # 对齐频率维度
        x_freq = np.linspace(0, 1, F_in)
        x_freq_new = np.linspace(0, 1, self.model_input_F)
        f_freq = interp1d(x_freq, feat_time_fixed, axis=1, kind='linear', fill_value="extrapolate")
        feat_final = f_freq(x_freq_new)

        return np.expand_dims(feat_final, axis=0)