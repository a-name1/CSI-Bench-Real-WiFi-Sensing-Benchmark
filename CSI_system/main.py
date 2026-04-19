import numpy as np
from experiment_runner import AblationExperimentRunner

if __name__ == "__main__":
    # --------------------------
    # 1. 加载你的真实数据（替换这部分即可）
    # --------------------------
    print("正在加载数据...")
    num_samples = 100  # 你的真实样本数量
    csi_data = [np.random.randn(1, 2, 14, 360) + 1j * np.random.randn(1, 2, 14, 360) for _ in range(num_samples)]
    time_data = [np.linspace(0, 3.6, 360) * 1e6 for _ in range(num_samples)]
    labels = [np.random.randint(0, 6) for _ in range(num_samples)]  # 你的真实标签

    # --------------------------
    # 2. 一键运行所有消融实验
    # --------------------------
    runner = AblationExperimentRunner(
        config_file="./ablation_configs.json",  # 不传则用默认配置
        cache_dir="./my_ablation_cache",
        dataset_dir="./my_ablation_datasets"
    )
    runner.run_all_experiments(
        csi_data, time_data, labels,
        device_type="INTEL_14",
        force_reprocess=False  # 设为True强制重新预处理
    )

    # --------------------------
    # 3. 加载实验数据集进行训练
    # --------------------------
    print("\n\n加载 Full_Pipeline 数据集:")
    X_train, y_train, X_val, y_val, X_test, y_test = runner.load_experiment_dataset("Full_Pipeline")
    print(f"训练集: {X_train.shape}, {y_train.shape}")
    print(f"验证集: {X_val.shape}, {y_val.shape}")
    print(f"测试集: {X_test.shape}, {y_test.shape}")