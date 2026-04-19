from typing import List
from config_manager import ConfigManager
from pipeline_executor import PreprocessPipeline
from data_manager import LocalFileCacheManager, StandardDatasetSplitter
import numpy as np

class AblationExperimentRunner:
    def __init__(
        self,
        config_file: str = None,
        cache_dir: str = "./ablation_cache",
        dataset_dir: str = "./ablation_datasets",
        random_seed: int = 42
    ):
        # 依赖注入，各模块完全解耦，可单独替换
        self.config_manager = ConfigManager(config_file)
        self.cache_manager = LocalFileCacheManager(cache_dir)
        self.splitter = StandardDatasetSplitter(dataset_dir, random_seed)
        self.pipeline = PreprocessPipeline()

    def run_all_experiments(
        self,
        csi_list: List[np.ndarray],
        time_list: List[np.ndarray],
        labels: List[int],
        device_type: str = "INTEL_14",
        force_reprocess: bool = False
    ):
        """一键运行所有消融实验"""
        labels = np.array(labels)
        all_configs = self.config_manager.get_all_configs()

        for config in all_configs:
            print(f"\n========== 运行消融实验: {config.name} ==========")
            cache_key = f"{config.name}_features"

            # 1. 检查缓存
            if self.cache_manager.exists(cache_key) and not force_reprocess:
                print(f"  缓存已存在，直接加载")
                features = self.cache_manager.load(cache_key)
            else:
                # 2. 执行预处理流水线
                print(f"  开始执行预处理流水线")
                features = self.pipeline.process_batch(
                    csi_list, time_list, device_type, config, is_training=True
                )
                # 3. 保存缓存
                self.cache_manager.save(cache_key, features)
                print(f"  预处理完成，缓存已保存")

            # 4. 划分数据集
            print(f"  开始划分数据集")
            X_train, y_train, X_val, y_val, X_test, y_test = self.splitter.split(features, labels)
            # 5. 保存数据集
            self.splitter.save(
                self.splitter.save_dir, config.name,
                X_train=X_train, y_train=y_train,
                X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test
            )
            print(f"  数据集划分完成并保存")

    def load_experiment_dataset(self, config_name: str):
        """加载指定实验的数据集"""
        return self.splitter.load(self.splitter.save_dir, config_name)