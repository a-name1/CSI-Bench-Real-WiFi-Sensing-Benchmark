import os
import numpy as np
import pandas as pd
import scipy.io as sio
from tqdm import tqdm
from datetime import datetime, timedelta

# ======================
# 【核心】导入项目原生所有工具模块（复用你已有的文件）
# ======================
from config_manager import ConfigManager
from ablation_base import AblationBase
from data_manager import DataManager
from pipeline_executor import PipelineExecutor
from preprocess_ops import (
    antenna_averaging,       # 复用天线融合
    time_normalization,      # 复用时间处理
    linear_interpolation,     # 复用插值
    pca_reduction             # 复用PCA降维
)

# ======================
# 全局配置（对接项目框架）
# ======================
# 初始化配置管理器（加载ablation_configs.json）
config = ConfigManager()
# 初始化消融基类
ablation_base = AblationBase(config)
# 初始化数据管理器
data_manager = DataManager(config)
# 初始化流水线执行器
pipeline_exec = PipelineExecutor(config)

# 路径配置（从项目配置读取）
DATA_ROOT = config.get("data_root")
RAW_DIR = os.path.join(DATA_ROOT, "RawContinuousRecording")
GT_PATH = os.path.join(RAW_DIR, "Groundtruth.xlsx")
CACHE_ROOT = config.get("ablation_cache_root")
os.makedirs(CACHE_ROOT, exist_ok=True)

# 标签映射（项目固定）
LABEL_MAP = config.get("label_map")

# ======================
# 【复用】官方CSI提取逻辑（你提供的标准代码）
# ======================
def extract_csi_payload(file_path):
    """复用项目标准MAT读取函数"""
    try:
        data = sio.loadmat(file_path)
        trace = data['csi_trace']
        csi_raw = trace['csi'][0, 0]
        timer_raw = trace['mactimer'][0, 0].flatten().astype(np.float64)
        return csi_raw, timer_raw
    except Exception:
        return None, None

# ======================
# 【修复】标注解析（修复Pandas警告）
# ======================
def parse_groundtruth():
    """复用项目标注解析逻辑，修复SettingWithCopyWarning"""
    print(f"🔍 解析标注文件: {GT_PATH}")
    gt_sheets = pd.read_excel(GT_PATH, sheet_name=None)
    valid_dfs = []

    for sheet_name, df in gt_sheets.items():
        if df.empty or "Sheet" in sheet_name:
            continue
        
        # ✅ 修复警告：强制创建副本
        df = df.copy()
        uid = sheet_name.split("_")[0]
        df.columns = [c.strip() for c in df.columns]

        # 列名适配
        required_cols = ['Event', 'Date', 'Start Time (UTC)', 'End Time (UTC)']
        if not all(col in df.columns for col in required_cols):
            continue

        # 数据清洗
        df["label_str"] = df["Event"].astype(str).str.strip().str.lower()
        df = df[df["label_str"].isin(LABEL_MAP.keys())]

        # 时间解析
        def parse_dt(row):
            try:
                date_str = str(row['Date']).split(' ')[0]
                start_str = str(row['Start Time (UTC)']).strip()
                end_str = str(row['End Time (UTC)']).strip()
                return pd.to_datetime(f"{date_str} {start_str}"), pd.to_datetime(f"{date_str} {end_str}")
            except:
                return pd.NaT, pd.NaT

        # ✅ 修复警告：批量赋值
        df[['t_start', 't_end']] = df.apply(parse_dt, axis=1, result_type='expand')
        df["user"] = uid
        df = df.dropna(subset=["t_start", "t_end"])
        
        if not df.empty:
            valid_dfs.append(df)
            print(f"✅ {sheet_name}: {len(df)} 条标注")

    return pd.concat(valid_dfs, ignore_index=True) if valid_dfs else pd.DataFrame()

# ======================
# 【核心】样本提取 + 消融缓存生成（复用项目流水线）
# ======================
def run_ablation_cache_generation():
    """主流程：提取样本 → 执行消融预处理 → 保存缓存"""
    gt = parse_groundtruth()
    if gt.empty:
        print("❌ 无有效标注！")
        return

    # 扫描数据文件
    user_dirs = [d for d in os.listdir(RAW_DIR) if d.startswith("U02") and "_" in d]
    all_samples = []

    # 遍历所有数据文件
    for udir in user_dirs:
        user = udir.split("_")[0]
        dev_root = os.path.join(RAW_DIR, udir)
        devices = [d for d in os.listdir(dev_root) if os.path.isdir(os.path.join(dev_root, d))]

        for dev in devices:
            dev_dir = os.path.join(dev_root, dev)
            mat_files = [f for f in os.listdir(dev_dir) if f.endswith(".mat")]

            for mat in tqdm(mat_files, desc=f"{user}-{dev}", leave=False):
                file_path = os.path.join(dev_dir, mat)
                csi_raw, timer_raw = extract_csi_payload(file_path)
                if csi_raw is None:
                    continue

                # 时间处理（复用项目函数）
                duration, fs = time_normalization(timer_raw)
                if duration < 0.5:
                    continue

                # 文件名时间解析
                try:
                    ts_str = mat.split("-")[1].split("_")[0]
                    file_end = datetime.strptime(ts_str, "%Y%m%d%H%M%S")
                    file_start = file_end - timedelta(seconds=duration)
                except:
                    continue

                # 匹配标注
                matches = gt[(gt["user"] == user) & 
                             (gt["t_start"] < file_end) & 
                             (gt["t_end"] > file_start)]

                for _, row in matches.iterrows():
                    # 计算切片索引
                    start_off = max(0, (row["t_start"] - file_start).total_seconds())
                    end_off = min(duration, (row["t_end"] - file_start).total_seconds())
                    idx_s, idx_e = int(start_off * fs), int(end_off * fs)
                    if idx_e - idx_s < 50:
                        continue

                    # 🔥 复用项目原生：天线融合
                    csi_seg = csi_raw[:, :, :, idx_s:idx_e]
                    csi_amp = np.abs(antenna_averaging(csi_seg))

                    # 保存原始特征（所有消融共用）
                    all_samples.append({
                        "device": dev,
                        "raw_feature": csi_amp,
                        "label": LABEL_MAP[row["label_str"]]
                    })

    # ======================
    # 🔥 执行所有消融实验流水线（复用项目模块）
    # ======================
    ablation_configs = config.get("ablation_configs")
    for abl_name, abl_cfg in ablation_configs.items():
        print(f"\n=====================================")
        print(f"🔥 生成消融缓存: {abl_name}")
        print(f"=====================================")
        
        # 创建消融缓存目录
        abl_cache_dir = os.path.join(CACHE_ROOT, abl_name)
        os.makedirs(abl_cache_dir, exist_ok=True)

        # 按设备处理
        for dev, group in pd.DataFrame(all_samples).groupby("device"):
            features = []
            labels = group["label"].values

            # 遍历样本，执行流水线
            for raw_feat in group["raw_feature"].values:
                # 🔥 复用项目流水线执行器
                feat = pipeline_exec.execute_pipeline(raw_feat, abl_cfg)
                features.append(feat)

            # 保存缓存（复用数据管理器）
            X = np.stack(features)
            data_manager.save_device_cache(abl_cache_dir, dev, X, labels)
            print(f"💾 {dev}: {len(labels)} 个样本")

    print(f"\n🎉 所有消融实验缓存生成完成！")
    print(f"📂 缓存路径: {CACHE_ROOT}")

# ======================
# 程序入口
# ======================
if __name__ == "__main__":
    # 启动流程
    run_ablation_cache_generation()