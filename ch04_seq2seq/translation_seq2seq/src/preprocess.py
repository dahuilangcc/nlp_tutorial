# 目标：读取原始数据，转换为真正的训练数据和测试数据，并保存成jsonl文件
import pkgutil

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from config import *
from tokenizer import ENTokenizer,ZHTokenizer

#预处理函数
def preprocess():
    print("开始数据预处理...")
    # 1.读取数据文件
    df = pd.read_csv(RAW_DATA_DIR/RAW_DATA_FILE,sep='\t',header=None,usecols=[0,1],names=['en','zh'],encoding='utf-8')
    # print(df.head())
    # #print(df)
    # #2. 数据提取和清洗
    df = df.dropna()

    # 3.划分数据集（测试和测试的语料）
    train_df, test_df = train_test_split(df, test_size=TEST_RATE)
    #
    # #4.根据训练集构建词表,并保存文件

    ZHTokenizer.build_vocab(MODELS_DIR/ZH_VOCAB_FILE,sentences=train_df['zh'].tolist())
    ENTokenizer.build_vocab(MODELS_DIR/EN_VOCAB_FILE,sentences=train_df['en'].tolist())

    #5. 创建分词器
    zh_tokenizer = ZHTokenizer.from_vocab(MODELS_DIR/ZH_VOCAB_FILE)
    en_tokenizer = ENTokenizer.from_vocab(MODELS_DIR/EN_VOCAB_FILE)

    # 6.构建数据集
    zh_encode_fn = lambda text: zh_tokenizer.encode(text,mark=False)
    en_encode_fn = lambda text: en_tokenizer.encode(text,mark=True)
    train_df['zh'] = train_df['zh'].apply(zh_encode_fn)
    train_df['en'] = train_df['en'].apply(en_encode_fn)
    test_df['zh'] = test_df['zh'].apply(zh_encode_fn)
    test_df['en'] = test_df['en'].apply(en_encode_fn)


    # 7.保存数据集到文件
    train_df.to_json(PROCESSED_DATA_DIR/TRAIN_DATA_FILE,orient='records',lines=True)
    test_df.to_json(PROCESSED_DATA_DIR/TEST_DATA_FILE,orient='records',lines=True)
    print("数据预处理完成！")

if __name__ == '__main__':
    preprocess()