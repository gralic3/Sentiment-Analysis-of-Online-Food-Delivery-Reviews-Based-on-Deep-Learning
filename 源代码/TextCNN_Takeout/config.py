"""
配置文件：所有超参数集中管理
外卖评论情感分析项目
"""
import os

# ============== 路径 ==============
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
RESULT_DIR = os.path.join(PROJECT_ROOT, 'results')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ============== 数据集 ==============
# 公开中文外卖评论数据集（12000 条）
DATASET_NAME = 'takeout_review'
TRAIN_FILE = os.path.join(DATA_DIR, 'train.tsv')
VAL_FILE = os.path.join(DATA_DIR, 'dev.tsv')
TEST_FILE = os.path.join(DATA_DIR, 'test.tsv')
VOCAB_FILE = os.path.join(DATA_DIR, 'vocab.pkl')

# ============== 文本预处理 ==============
MAX_SEQ_LEN = 100          # 文本最大长度
MIN_WORD_FREQ = 5          # 最低词频
PAD_TOKEN = '<PAD>'
UNK_TOKEN = '<UNK>'

# 中文停用词表（精简版）
STOPWORDS = {
    '的', '了', '是', '在', '和', '与', '或', '一个', '没有', '我们', '你们', '他们',
    '啊', '吧', '呢', '吗', '哦', '哈', '嗯', '呀', '啦', '哇', '哎', '唉', '嘿',
    '之', '于', '从', '对', '到', '把', '被', '给', '向', '往', '由', '为', '为了',
    '这', '那', '这个', '那个', '这些', '那些', '此', '其', '某', '各', '每',
    '上', '下', '前', '后', '里', '外', '中', '内',
    '我', '你', '他', '她', '它', '自己',
    '会', '能', '可以', '可能', '应该', '需要', '想', '要',
    '很', '非常', '特别', '极', '十分', '格外', '更', '最', '太',
    '都', '也', '还', '就', '才', '已', '曾经', '正在', '将',
    '但', '而', '然而', '不过', '可是', '虽然', '尽管', '即使', '如果',
    '因为', '所以', '因此', '由于', '以免', '以便', '于是',
    '及', '及其', '以及', '等等', '等', '之类', '一样', '一般',
    '些', '点', '种', '次', '回', '趟', '遍',
    '一', '二', '三', '四', '五', '六', '七', '八', '九', '十',
    '说', '表示', '认为', '觉得', '以为', '感到', '感觉',
    '今天', '昨天', '明天', '现在', '以前', '以后', '后来', '之前', '之后',
    '什么', '怎么', '为什么', '如何', '哪里', '哪个', '哪些', '多少',
    '用', '做', '来', '去', '出', '进',
    '时候', '时间', '地方', '人', '事', '物', '东西', '事情',
}

# ============== 模型超参数 ==============
EMBEDDING_DIM = 128        # 词向量维度
NUM_FILTERS = 64           # 每种卷积核数量
FILTER_SIZES = [2, 3, 4]   # 卷积核尺寸
LSTM_HIDDEN_DIM = 64       # BiLSTM 隐藏层维度
DROPOUT_RATE = 0.5         # Dropout 失活率
NUM_CLASSES = 2            # 类别数（二分类：正/负向）

# ============== 训练超参数 ==============
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
NUM_EPOCHS = 20
PATIENCE = 3               # 早停耐心值
SEED = 42

# ============== 设备 ==============
DEVICE = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
