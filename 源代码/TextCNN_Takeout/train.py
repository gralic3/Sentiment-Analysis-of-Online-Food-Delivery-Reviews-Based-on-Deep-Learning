"""
训练与评估模块
"""
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix

import config
from utils import plot_training_curves, plot_confusion_matrix


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, n_samples = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        n_samples += x.size(0)
    return total_loss / n_samples


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n_samples = 0.0, 0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = criterion(pred, y)
        total_loss += loss.item() * x.size(0)
        n_samples += x.size(0)
        all_preds.extend(pred.argmax(1).cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    avg_loss = total_loss / n_samples
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, all_preds, all_labels


def train(model, train_loader, val_loader, model_name='textcnn',
          epochs=None, lr=None, patience=None, device=None,
          return_epoch_time=False):
    epochs = epochs or config.NUM_EPOCHS
    lr = lr or config.LEARNING_RATE
    patience = patience or config.PATIENCE
    device = device or config.DEVICE

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    history = {
        'train_loss': [], 'val_loss': [], 'val_acc': [],
        'epoch_time': []
    }

    print(f'\n[INFO] 开始训练: {model_name}')
    print(f'[INFO] 设备: {device} | 轮次: {epochs} | LR: {lr} | '
          f'Batch: {config.BATCH_SIZE}')
    print('-' * 70)

    for epoch in range(epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion,
                                     optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['epoch_time'].append(dt)

        print(f'Epoch {epoch+1:02d}/{epochs} | '
              f'Train Loss: {train_loss:.4f} | '
              f'Val Loss: {val_loss:.4f} | '
              f'Val Acc: {val_acc:.4f} | '
              f'Time: {dt:.1f}s')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'[INFO] 早停触发 (epoch {epoch+1})')
                break

    if best_state:
        model.load_state_dict(best_state)

    save_path = os.path.join(config.MODEL_DIR, f'{model_name}.pth')
    torch.save(best_state, save_path)
    print(f'[INFO] 最优模型已保存: {save_path}')

    curves_path = os.path.join(config.RESULT_DIR, f'{model_name}_curves.png')
    plot_training_curves(history, curves_path)

    with open(os.path.join(config.RESULT_DIR, f'{model_name}_history.json'),
              'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    return history


def test_model(model, test_loader, model_name='textcnn', device=None):
    """测试集评估 + 混淆矩阵"""
    device = device or config.DEVICE
    model = model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    _, acc, preds, labels = evaluate(model, test_loader, criterion, device)

    p = precision_score(labels, preds, average='binary')
    r = recall_score(labels, preds, average='binary')
    f1 = f1_score(labels, preds, average='binary')
    cm = confusion_matrix(labels, preds)

    metrics = {
        'model': model_name,
        'accuracy': round(acc * 100, 2),
        'precision': round(p * 100, 2),
        'recall': round(r * 100, 2),
        'f1_score': round(f1 * 100, 2),
        'confusion_matrix': cm.tolist(),
    }

    print(f'\n[RESULT] {model_name} 测试集结果:')
    print(f'  准确率: {metrics["accuracy"]}%')
    print(f'  精确率: {metrics["precision"]}%')
    print(f'  召回率: {metrics["recall"]}%')
    print(f'  F1 值:  {metrics["f1_score"]}%')
    print(f'  混淆矩阵:\n{cm}')

    cm_path = os.path.join(config.RESULT_DIR, f'{model_name}_cm.png')
    plot_confusion_matrix(cm, cm_path)

    return metrics
