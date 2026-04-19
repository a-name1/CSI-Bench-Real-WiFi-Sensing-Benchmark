import json
import os
from typing import List, Dict, Any
from dataclasses import dataclass

@dataclass
class AblationConfig:
    """消融实验配置数据类"""
    name: str
    op_switches: Dict[str, bool]  # 算子开关，对应op_name

class ConfigManager:
    def __init__(self, config_file: str = None):
        """
        配置管理器
        :param config_file: 外部JSON配置文件路径，不传则用默认配置
        """
        self.configs: List[AblationConfig] = []
        if config_file and os.path.exists(config_file):
            self._load_from_file(config_file)
        else:
            self._load_default_config()

    def _load_default_config(self):
        """默认消融配置，与代码解耦"""
        default_configs = [
            {
                "name": "Full_Pipeline",
                "op_switches": {"denoise": True, "agc": True, "wls": True, "resample": True, "spline": True, "pca": True}
            },
            {
                "name": "No_Denoise",
                "op_switches": {"denoise": False, "agc": True, "wls": True, "resample": True, "spline": True, "pca": True}
            },
            {
                "name": "No_AGC",
                "op_switches": {"denoise": True, "agc": False, "wls": True, "resample": True, "spline": True, "pca": True}
            },
            {
                "name": "No_WLS",
                "op_switches": {"denoise": True, "agc": True, "wls": False, "resample": True, "spline": True, "pca": True}
            },
            {
                "name": "No_Spline",
                "op_switches": {"denoise": True, "agc": True, "wls": True, "resample": True, "spline": False, "pca": True}
            },
            {
                "name": "No_PCA",
                "op_switches": {"denoise": True, "agc": True, "wls": True, "resample": True, "spline": True, "pca": False}
            }
        ]
        self.configs = [AblationConfig(**cfg) for cfg in default_configs]

    def _load_from_file(self, config_file: str):
        """从外部JSON文件加载配置"""
        with open(config_file, 'r', encoding='utf-8') as f:
            raw_configs = json.load(f)
        self.configs = [AblationConfig(**cfg) for cfg in raw_configs]

    def get_all_configs(self) -> List[AblationConfig]:
        """获取所有消融配置"""
        return self.configs

    def get_config_by_name(self, name: str) -> AblationConfig:
        """按名称获取配置"""
        for cfg in self.configs:
            if cfg.name == name:
                return cfg
        raise ValueError(f"未找到名称为{name}的消融配置")