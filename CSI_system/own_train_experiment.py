import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report

# 导入你定义的模型和注意力模块
from dataset import CachedCSIBenchDataset, ThesisCSIBenchDataset
from cnn_bigru_attention import ThesisHARModel

# --- 1. 结果保存与绘图工具 ---
def save_performance_metrics(all_labels, all_preds, class_names, save_dir):
    """生成混淆矩阵和分类报告 (支撑论文 4.4 & 4.5)"""
    # 1. 文本报告
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    with open(save_dir / "classification_report.txt", "w") as f:
        f.write(report)
    print("\n✅ 分类报告已保存。")

    # 2. 混淆矩阵绘图
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Heterogeneous Hardware Test')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_dir / "confusion_matrix.png", dpi=300)
    plt.close()

def export_attention_samples(model, loader, device, save_dir, num_samples=5):
    """导出注意力权重用于论文可视化 (支撑论文 4.4)"""
    model.eval()
    samples_found = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            if x.dim() == 3: x = x.unsqueeze(1)
            
            logits, attn_weights = model(x)
            
            # 保存前几个样本的权重和原始数据
            for i in range(min(x.size(0), num_samples - samples_found)):
                sample_data = {
                    "input": x[i].cpu().numpy(),
                    "attention": attn_weights[i].cpu().numpy(),
                    "label": y[i].item()
                }
                np.save(save_dir / f"attn_sample_{samples_found}.npy", sample_data)
                samples_found += 1
            if samples_found >= num_samples: break
    print(f"✅ 已导出 {samples_found} 组注意力权重样本。")

# --- 2. 训练与验证核心逻辑 ---
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for x, y in tqdm(loader, desc=" 正在训练", leave=False):
        x, y = x.to(device), y.to(device)
        if x.dim() == 3: x = x.unsqueeze(1) # 适配 (B, C, T, d)

        optimizer.zero_grad()
        logits, _ = model(x) # 忽略训练时的 attn_weights
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate_full(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            if x.dim() == 3: x = x.unsqueeze(1)
            logits, _ = model(x)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(y.numpy())
    
    acc = (np.array(all_preds) == np.array(all_labels)).mean()
    return acc, all_labels, all_preds

# --- 3. 实验运行主函数 ---
def run_experiment(config_path, ablation_name="full"):
    # 加载配置
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_root = Path(config["training_dir"])
    
    # 动态匹配消融路径
    train_path = cache_root / f"{config['task']}_train_id_{ablation_name}_cache"
    test_path = cache_root / f"{config['task']}_test_id_{ablation_name}_cache"
    
    # 加载数据集 (使用之前定义的 CachedCSIBenchDataset)
    train_loader = DataLoader(CachedCSIBenchDataset(train_path), batch_size=config["batch_size"], shuffle=True)
    test_ds = CachedCSIBenchDataset(test_path)
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

    # 初始化模型
    # 注意：no_phase 模式下 in_channels 应为 1
    in_channels = 1 if ablation_name == "no_phase" else 2
    model = ThesisHARModel(num_classes=test_ds.num_classes, in_channels=in_channels).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    # 结果目录
    output_dir = Path(config["output_dir"]) / f"{ablation_name}_{datetime.now().strftime('%m%d_%H%M')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0
    for epoch in range(1, config["epochs"] + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()
        acc, _, _ = evaluate_full(model, test_loader, device)
        
        print(f"[{ablation_name}] Epoch {epoch}/{config['epochs']} | Loss: {loss:.4f} | Acc: {acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), output_dir / "best_model.pth")

    # --- 训练结束：深度评估 ---
    print(f"\n🏁 训练完成，正在生成论文素材...")
    model.load_state_dict(torch.load(output_dir / "best_model.pth"))
    
    # 1. 混淆矩阵与 F1
    _, final_labels, final_preds = evaluate_full(model, test_loader, device)
    class_names = config.get("class_names", ["Walking", "Running", "Jumping", "Breathing", "Waving"])
    save_performance_metrics(final_labels, final_preds, class_names, output_dir)
    
    # 2. 注意力权重导出
    export_attention_samples(model, test_loader, device, output_dir)

if __name__ == "__main__":
    # 使用示例
    run_experiment(config_path="/root/CSI-Bench-Real-WiFi-Sensing-Benchmark/configs/my_config.json", ablation_name="full")