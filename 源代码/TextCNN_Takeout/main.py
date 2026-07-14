"""
主入口：训练、对比实验、参数调优实验
用法：
    python main.py                    # 训练 TextCNN 主模型
    python main.py --mode compare     # 3 个模型对比实验
    python main.py --mode tune        # 参数调优实验
    python main.py --mode all         # 全部实验
"""
import argparse
import json
import os
import time
import torch

import config
from utils import set_seed
from dataset import load_data, create_dataloaders
from model import build_model
from train import train, test_model


def main():
    parser = argparse.ArgumentParser(description='TextCNN 外卖评论情感分析')
    parser.add_argument('--mode', type=str, default='default',
                        choices=['default', 'compare', 'tune', 'all'])
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS)
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    set_seed(config.SEED)
    print('=' * 70)
    print(' TextCNN 外卖评论情感分析系统')
    print(' 作者: 杨明宇 (2023103010099) | 班级: 23软工本2班')
    print('=' * 70)

    print('\n[STEP 1] 加载数据...')
    train_df, val_df, test_df, vocab = load_data()
    print(f'训练集: {len(train_df)} | 验证集: {len(val_df)} | '
          f'测试集: {len(test_df)} | 词表: {len(vocab)}')

    train_loader, val_loader, test_loader = create_dataloaders(
        train_df, val_df, test_df, vocab
    )

    if args.mode == 'default':
        run_default(train_loader, val_loader, test_loader, vocab, args.epochs)
    elif args.mode == 'compare':
        run_comparison(train_loader, val_loader, test_loader, vocab, args.epochs)
    elif args.mode == 'tune':
        run_tuning(train_loader, val_loader, test_loader, vocab)
    elif args.mode == 'all':
        run_default(train_loader, val_loader, test_loader, vocab, args.epochs)
        run_comparison(train_loader, val_loader, test_loader, vocab, args.epochs)
        run_tuning(train_loader, val_loader, test_loader, vocab)


def run_default(train_loader, val_loader, test_loader, vocab, epochs):
    """默认：训练 TextCNN 主模型 + 测试"""
    print('\n[STEP 2] 训练 TextCNN 主模型...')
    model = build_model('textcnn', vocab_size=len(vocab))
    history = train(model, train_loader, val_loader,
                    model_name='textcnn', epochs=epochs)
    metrics = test_model(model, test_loader, model_name='textcnn')

    with open(os.path.join(config.RESULT_DIR, 'final_metrics.json'),
              'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def run_comparison(train_loader, val_loader, test_loader, vocab, epochs):
    """3 个模型对比实验"""
    print('\n[STEP 3] 对比实验：3 个模型...')
    model_names = ['bilstm', 'textcnn_bilstm', 'textcnn']
    all_metrics = []

    for name in model_names:
        print(f'\n>>> 训练 {name} <<<')
        model = build_model(name, vocab_size=len(vocab))
        history = train(model, train_loader, val_loader,
                        model_name=name, epochs=epochs)
        metrics = test_model(model, test_loader, model_name=name)
        # 加上平均单轮时间
        if history.get('epoch_time'):
            metrics['avg_epoch_time'] = round(
                sum(history['epoch_time']) / len(history['epoch_time']), 2)
        all_metrics.append(metrics)

    print('\n' + '=' * 70)
    print(' 对比实验结果汇总')
    print('=' * 70)
    print(f'{"模型":<22}{"准确率":<8}{"精确率":<8}{"召回率":<8}'
          f'{"F1":<8}{"单轮时":<8}')
    print('-' * 70)
    for m in all_metrics:
        t = m.get('avg_epoch_time', '-')
        print(f'{m["model"]:<22}{m["accuracy"]:<8}{m["precision"]:<8}'
              f'{m["recall"]:<8}{m["f1_score"]:<8}{t}')

    with open(os.path.join(config.RESULT_DIR, 'comparison_results.json'),
              'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)


def run_tuning(train_loader, val_loader, test_loader, vocab):
    """参数调优实验：卷积核尺寸 + Dropout"""
    print('\n[STEP 4] 参数调优实验...')

    # 实验 1：不同卷积核尺寸
    print('\n>>> 实验 1: 不同卷积核尺寸 <<<')
    filter_settings = [
        ('filters_2_3', [2, 3]),
        ('filters_3_4', [3, 4]),
        ('filters_2_3_4', [2, 3, 4]),
        ('filters_2_3_4_5', [2, 3, 4, 5]),
    ]
    filter_results = []
    for name, sizes in filter_settings:
        print(f'\n卷积核: {sizes}')
        model = build_model('textcnn', vocab_size=len(vocab),
                            filter_sizes=sizes)
        train(model, train_loader, val_loader, model_name=name, epochs=15)
        m = test_model(model, test_loader, model_name=name)
        filter_results.append({'config': name, 'sizes': sizes, **m})

    # 实验 2：不同 Dropout
    print('\n>>> 实验 2: 不同 Dropout 失活率 <<<')
    dropout_settings = [
        ('dropout_0.3', 0.3),
        ('dropout_0.5', 0.5),
        ('dropout_0.7', 0.7),
    ]
    dropout_results = []
    for name, rate in dropout_settings:
        print(f'\nDropout: {rate}')
        model = build_model('textcnn', vocab_size=len(vocab),
                            dropout_rate=rate)
        train(model, train_loader, val_loader, model_name=name, epochs=15)
        m = test_model(model, test_loader, model_name=name)
        dropout_results.append({'config': name, 'rate': rate, **m})

    with open(os.path.join(config.RESULT_DIR, 'tuning_results.json'),
              'w', encoding='utf-8') as f:
        json.dump({'filter': filter_results, 'dropout': dropout_results},
                  f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
