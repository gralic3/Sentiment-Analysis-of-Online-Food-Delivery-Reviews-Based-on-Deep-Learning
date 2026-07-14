"""
数据集与预处理
- 中文分词：Jieba
- 停用词过滤
- 词表构建
- 数据加载
- 模拟数据：外卖评论（菜品口味、配送速度、服务态度）
"""
import os
import pickle
import torch
import jieba
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from collections import Counter

import config
from utils import clean_text


def tokenize(text: str) -> list:
    """中文分词 + 去停用词"""
    text = clean_text(text)
    tokens = [w for w in jieba.cut(text) if w.strip() and w not in config.STOPWORDS]
    return tokens


def build_vocab(texts: list, min_freq: int = 5) -> dict:
    """构建词表"""
    counter = Counter()
    for tokens in texts:
        counter.update(tokens)

    vocab = {config.PAD_TOKEN: 0, config.UNK_TOKEN: 1}
    idx = 2
    for word, freq in counter.most_common():
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1
    return vocab


def encode(tokens: list, vocab: dict, max_len: int) -> list:
    """词序列 → 索引序列"""
    ids = [vocab.get(t, vocab[config.UNK_TOKEN]) for t in tokens[:max_len]]
    ids = ids + [vocab[config.PAD_TOKEN]] * (max_len - len(ids))
    return ids


class ReviewDataset(Dataset):
    """外卖评论数据集"""

    def __init__(self, df: pd.DataFrame, vocab: dict, max_len: int = 100,
                 has_label: bool = True):
        self.texts = df['text'].tolist()
        self.labels = df['label'].tolist() if has_label else None
        self.vocab = vocab
        self.max_len = max_len
        self.has_label = has_label

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = tokenize(self.texts[idx])
        ids = encode(tokens, self.vocab, self.max_len)
        if self.has_label:
            return torch.tensor(ids, dtype=torch.long), \
                   torch.tensor(self.labels[idx], dtype=torch.long)
        return torch.tensor(ids, dtype=torch.long)


def load_data():
    """
    加载数据
    若本地无数据，自动生成模拟外卖评论数据用于演示
    """
    train_path = config.TRAIN_FILE
    val_path = config.VAL_FILE
    test_path = config.TEST_FILE

    if all(os.path.exists(p) for p in [train_path, val_path, test_path]):
        train_df = pd.read_csv(train_path, sep='\t')
        val_df = pd.read_csv(val_path, sep='\t')
        test_df = pd.read_csv(test_path, sep='\t')
        print(f'[INFO] 已加载本地数据: train={len(train_df)}, '
              f'val={len(val_df)}, test={len(test_df)}')
    else:
        print('[WARN] 未找到本地数据文件，使用模拟外卖评论数据演示')
        train_df, val_df, test_df = _generate_demo_data()

    train_tokens = [tokenize(t) for t in train_df['text']]
    val_tokens = [tokenize(t) for t in val_df['text']]
    test_tokens = [tokenize(t) for t in test_df['text']]

    if os.path.exists(config.VOCAB_FILE):
        with open(config.VOCAB_FILE, 'rb') as f:
            vocab = pickle.load(f)
        print(f'[INFO] 已加载词表: {len(vocab)} 词')
    else:
        vocab = build_vocab(train_tokens, min_freq=config.MIN_WORD_FREQ)
        with open(config.VOCAB_FILE, 'wb') as f:
            pickle.dump(vocab, f)
        print(f'[INFO] 已构建词表: {len(vocab)} 词 (已保存)')

    return train_df, val_df, test_df, vocab


def _generate_demo_data():
    """
    生成模拟外卖评论数据
    覆盖：菜品口味、配送速度、服务态度、餐品包装、价格
    """
    # 正向评论（满意/推荐）
    pos_samples = [
        "外卖小哥送得非常快，餐品还是热的，炸鸡酥脆可口，味道超棒，下次还会回购。",
        "黄焖鸡分量足，鸡肉软烂入味，配菜土豆胡萝卜很新鲜，配送及时，五星好评。",
        "麻辣烫食材新鲜，分量很足，麻酱香浓，辣度适中，吃得很过瘾，强烈推荐。",
        "披萨芝士拉丝效果很好，饼底酥脆，配料丰富，性价比超高，全家都很喜欢。",
        "奶茶口感丝滑，甜度刚刚好，珍珠Q弹有嚼劲，配送速度快，冷热包装到位。",
        "酸菜鱼量大味美，鱼片嫩滑，酸菜开胃下饭，外卖小哥态度好，超满意。",
        "牛肉面汤底浓郁，牛肉块大实在，面条筋道爽滑，分量足吃得饱，物超所值。",
        "小龙虾处理得很干净，肉质Q弹鲜嫩，麻辣味十足，配送也快，必须好评。",
        "奶茶三兄弟料很足，茶味香浓，奶盖绵密不腻，喝完还想再点，包装也很精致。",
        "烧烤味道很正宗，羊肉串肥瘦相间，撒料恰到好处，配送员服务态度很好。",
        "这家店一直回购，菜品稳定，配送准时，从未出现过撒漏情况，良心商家。",
        "水煮肉片麻辣鲜香，肉片嫩滑，配菜丰富，米饭粒粒分明，绝对的下饭神器。",
    ] * 80  # 重复 80 次凑够 960 条

    # 负向评论（不满/批评）
    neg_samples = [
        "送餐等了将近两个小时，菜都凉透了，联系客服也无人处理，差评。",
        "麻辣烫分量极少，价格还贵，食材不新鲜，明显是剩菜，强烈不推荐。",
        "披萨饼底湿软，芝士像塑料一样没味道，跟图片完全不符，浪费钱。",
        "奶茶寡淡无味，甜得像糖水，珍珠硬得咬不动，包装简陋还洒了。",
        "炸鸡炸过头了，又干又柴，调料撒得不均匀，吃了一口就扔了。",
        "送餐超时一个半小时，外卖小哥态度恶劣，菜都冷了还要我给好评？",
        "酸菜鱼里只有几片薄薄的鱼片，酸菜不新鲜发酸，分量太少了。",
        "牛肉面只有三小块牛肉，面条还坨了，汤底是清水加了点调料，失望。",
        "小龙虾个头很小，肉质松散，麻辣味太重盖住了腥味，处理得不干净。",
        "包装太差，餐盒都破了，菜汤漏了一袋子，拿到手全是油，恶心。",
        "奶茶里吃出了头发，联系商家一直推诿，这种卫生状况还敢开店？",
        "烧烤全是肥肉，咬一口满嘴油，撒料死咸，根本不是宣传的味道。",
    ] * 80

    import random
    random.seed(config.SEED)

    # 训练集 960 条
    train_data = [(t, 1) for t in pos_samples[:800]] + \
                 [(t, 0) for t in neg_samples[:800]]
    random.shuffle(train_data)

    # 验证集 120 条
    val_data = [(t, 1) for t in pos_samples[800:860]] + \
               [(t, 0) for t in neg_samples[800:860]]
    random.shuffle(val_data)

    # 测试集 120 条
    test_data = [(t, 1) for t in pos_samples[860:960]] + \
                [(t, 0) for t in neg_samples[860:960]]
    random.shuffle(test_data)

    train_df = pd.DataFrame(train_data, columns=['text', 'label'])
    val_df = pd.DataFrame(val_data, columns=['text', 'label'])
    test_df = pd.DataFrame(test_data, columns=['text', 'label'])

    return train_df, val_df, test_df


def create_dataloaders(train_df, val_df, test_df, vocab):
    """创建 DataLoader"""
    train_ds = ReviewDataset(train_df, vocab, config.MAX_SEQ_LEN)
    val_ds = ReviewDataset(val_df, vocab, config.MAX_SEQ_LEN)
    test_ds = ReviewDataset(test_df, vocab, config.MAX_SEQ_LEN)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader
