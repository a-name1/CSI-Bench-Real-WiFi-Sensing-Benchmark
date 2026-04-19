import numpy as np
from typing import List, Dict, Tuple
from ablation_base import BasePreprocessOp
from preprocess_ops import *
from config_manager import AblationConfig
from preprocess_ops import FREQ_TABLES

class PreprocessPipeline:
    def __init__(
        self,
        target_len=360,
        target_k=30,
        target_fs=100,
        n_components=3,
        model_input_T=64,
        model_input_F=32
    ):
        """
        预处理流水线执行器，仅负责按配置调度算子
        """
        # 初始化所有算子（可插拔，新增算子只需在这里注册）
        self.ops: Dict[str, List[BasePreprocessOp]] = {
            "denoise": [HampelFilterOp(), SavitzkyGolayOp()],
            "agc": [AGCOp()],
            "wls": [WLSPhaseSanitizeOp()],
            "resample": [KaiserResampleOp(target_len, target_fs)],
            "resample_ablation": [SimpleTimeResizeOp(target_len)],
            "spline": [SplineFreqAlignOp(target_k)],
            "spline_ablation": [LinearFreqResizeOp(target_k)],
            "pca": [PCAOp(n_components)],
            "stft": [STFTOp(target_fs)],
            "zscore": [ZScoreNormOp()],
            "dim_align": [DimAlignOp(model_input_T, model_input_F)]
        }

    def process_batch(
        self,
        csi_list: List[np.ndarray],
        time_list: List[np.ndarray],
        device_type: str,
        config: AblationConfig,
        is_training: bool = False
    ) -> np.ndarray:
        """批量执行预处理流水线"""
        op_switches = config.op_switches
        raw_freq = FREQ_TABLES.get(device_type, np.linspace(-28, 28, 30))

        # --------------------------
        # Step 0: 空间合并
        # --------------------------
        H_list = [np.mean(csi[0, :, :, :], axis=0) for csi in csi_list]

        # --------------------------
        # Step 1+2: 去噪
        # --------------------------
        if op_switches.get("denoise", True):
            for op in self.ops["denoise"]:
                H_list = [op.transform(h) for h in H_list]

        # 拆分幅度相位
        amp_list = [np.abs(h) for h in H_list]
        phase_list = [np.angle(h) for h in H_list]

        # --------------------------
        # Step 3: AGC幅度校准
        # --------------------------
        if op_switches.get("agc", True):
            agc_op = self.ops["agc"][0]
            amp_list = [agc_op.transform(amp) for amp in amp_list]

        # --------------------------
        # Step 4: WLS相位净化
        # --------------------------
        if op_switches.get("wls", True):
            wls_op = self.ops["wls"][0]
            phase_list = [
                wls_op.transform((phase, amp), device_type=device_type)
                for phase, amp in zip(phase_list, amp_list)
            ]

        # --------------------------
        # Step 5: 时间重采样
        # --------------------------
        t_sec_list = [(t - t[0]) / 1e6 for t in time_list]
        if op_switches.get("resample", True):
            resample_op = self.ops["resample"][0]
        else:
            resample_op = self.ops["resample_ablation"][0]
        
        amp_res_list = [
            resample_op.transform(amp.T, t_sec=t_sec)
            for amp, t_sec in zip(amp_list, t_sec_list)
        ]
        phase_res_list = [
            resample_op.transform(phase.T, t_sec=t_sec)
            for phase, t_sec in zip(phase_list, t_sec_list)
        ]

        # --------------------------
        # Step 6: 频率对齐
        # --------------------------
        if op_switches.get("spline", True):
            align_op = self.ops["spline"][0]
        else:
            align_op = self.ops["spline_ablation"][0]
        
        amp_aligned_list = [align_op.transform(amp, raw_freq=raw_freq) for amp in amp_res_list]
        phase_aligned_list = [align_op.transform(phase, raw_freq=raw_freq) for phase in phase_res_list]

        # 拼接特征
        joint_feat_list = [
            np.concatenate([amp, phase], axis=1)
            for amp, phase in zip(amp_aligned_list, phase_aligned_list)
        ]

        # --------------------------
        # Step 7: PCA降维
        # --------------------------
        pca_op = self.ops["pca"][0]
        if op_switches.get("pca", True) and is_training:
            pca_op.fit(joint_feat_list)
        
        pca_out_list = [pca_op.transform(jf) for jf in joint_feat_list]

        # --------------------------
        # Step 8+9: STFT + 归一化 + 维度对齐
        # --------------------------
        stft_op = self.ops["stft"][0]
        norm_op = self.ops["zscore"][0]
        dim_align_op = self.ops["dim_align"][0]

        final_features = []
        for pca_out in pca_out_list:
            spec = stft_op.transform(pca_out)
            spec_norm = norm_op.transform(spec)
            final_feat = dim_align_op.transform(spec_norm)
            final_features.append(final_feat)

        return np.vstack(final_features)