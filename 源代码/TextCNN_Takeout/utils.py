"""
工具函数：随机种子、文本清洗、可视化
"""
import os
import re
import random
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def set_seed(seed: int = 42):
    """设置随机种子，保证结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def clean_text(text: str) -> str:
    """文本清洗：去 HTML、URL、邮箱、特殊字符"""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^\u4e00-\u9fffA-Za-z0-9，。！？、；：""''《》（）——……\s]',
                  ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def plot_training_curves(history: dict, save_path: str):
    """绘制训练损失 + 验证准确率曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history['train_loss'], label='Train Loss', marker='o',
             color='#2E86AB', linewidth=2)
    ax1.plot(history['val_loss'], label='Validation Loss', marker='s',
             color='#A23B72', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('训练损失与验证损失曲线')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history['val_acc'], label='Validation Accuracy', marker='o',
             color='#F18F01', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('验证准确率曲线')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[INFO] 训练曲线已保存: {save_path}')


def plot_confusion_matrix(cm: np.ndarray, save_path: str,
                          classes=['负向', '正向']):
    """绘制混淆矩阵热力图"""
    import itertools
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('混淆矩阵')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[INFO] 混淆矩阵已保存: {save_path}')
