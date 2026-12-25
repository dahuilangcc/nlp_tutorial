from pathlib import Path
#1.目录
# 项目根目录
ROOT_DIR = Path(__file__).parent.parent
#数据目录
DATA_DIR = ROOT_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
#模型目录
MODELS_DIR = ROOT_DIR / 'models'
#日志目录
LOGS_DIR = ROOT_DIR / 'logs'

#2. 文件名
RAW_DATA_FILE = 'cmn.txt'
TRAIN_DATA_FILE = 'train.jsonl'
TEST_DATA_FILE = 'test.jsonl'
#模型文件
BEST_MODEL = 'best_model.pt'
EN_VOCAB_FILE = 'en_vocab.txt'
ZH_VOCAB_FILE = 'zh_vocab.txt'

#3.特殊token
UNK_TOKEN = '<UNK>'
PAD_TOKEN = '<PAD>'
START_TOKEN = '<SOS>'
END_TOKEN = '<EOS>'

#4.超参数
TEST_RATE = 0.2

SEQ_LEN =  128
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3

EMBEDDING_DIM = 128
HIDDEN_SIZE = 256