import jieba
from nltk import TreebankWordTokenizer, TreebankWordDetokenizer
from tqdm import tqdm
from config import *
#自定义分词器
class BaseTokenizer(object):
    #定义类属性
    unk_token = UNK_TOKEN
    pad_token = PAD_TOKEN
    start_token = START_TOKEN
    end_token = END_TOKEN
    #初始化，基于词表构建分词器对象
    def __init__(self, vocab_list):
        self.vocab_size = len(vocab_list)
        self.id2word = vocab_list
        self.word2id = {word:id for id, word in enumerate(vocab_list)}
        #定义特殊token及其id
        #self.unk_token = UNK_TOKEN
        self.unk_id = self.word2id[self.unk_token]
        self.pad_id = self.word2id[self.pad_token]
        self.start_id = self.word2id[self.start_token]
        self.end_id = self.word2id[self.end_token]
    #定义工厂方法，从文件中加载词表，创建一个分词器对象
    @classmethod
    def from_vocab(cls,vocab_file_path):
        #打开文件，获取词表
        with open(vocab_file_path,'r',encoding='utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]
        return cls(vocab_list)
    @classmethod
    def build_vocab(cls, vocab_file_path,sentences):
        vocab_set = set()
        for sentence in tqdm(sentences,desc="构建词表"):
            vocab_set.update(cls.tokenize(sentence))

        #增加特殊token：填充词、未登陆词
        id2word = [cls.pad_token,cls.unk_token,cls.start_token,cls.end_token] + list(vocab_set)
        #word2id = {word:id for id, word in enumerate(id2word)}

        print(f"词表大小：{len(id2word)}")

        #保存词表
        with open(vocab_file_path,'w',encoding='utf-8') as f:
            f.write('\n'.join(id2word))

    # 分词方法(静态方法)
    @classmethod
    def tokenize(cls,text):
        pass

    #编码方法（id化）,传入是否添加开始结束标记的判断
    def encode(self,text,mark=False):
        tokens = self.tokenize(text)
        #如果是目标序列文本，就加入<sos>和<eos>特殊标记
        if mark:
            tokens = [self.start_token] + tokens + [self.end_token]

        ids = [self.word2id.get(token,self.unk_id) for token in tokens]
        return ids
# 中文分词器
class ZHTokenizer(BaseTokenizer):
    @classmethod
    def tokenize(cls, text):
       return list(text)

class ENTokenizer(BaseTokenizer):
    tokenizer = TreebankWordTokenizer()
    detokenizer = TreebankWordDetokenizer()

    @classmethod
    def tokenize(cls, text):
        return cls.tokenizer.tokenize(text)

    #解码方法：传入id列表，得到完整的英文句子
    def decode(self, ids):
        tokens = [self.id2word[id] for id in ids]
        return self.detokenizer.detokenize(tokens)
if __name__ == '__main__':
    zh_tokenizer = ZHTokenizer.from_vocab(MODELS_DIR/ZH_VOCAB_FILE)
    en_tokenizer = ENTokenizer.from_vocab(MODELS_DIR/EN_VOCAB_FILE)

    print("中文词表大小",zh_tokenizer.vocab_size)
    print("英文词表大小",en_tokenizer.vocab_size)

    print(f"特殊token:{zh_tokenizer.start_token,zh_tokenizer.end_token},{zh_tokenizer.unk_token,zh_tokenizer.pad_token}")
    print(f"特殊token:{en_tokenizer.start_token,en_tokenizer.end_token},{en_tokenizer.unk_token, en_tokenizer.pad_token}")

    zh_text = '自然语言处理'
    print(zh_tokenizer.encode(zh_text))

    en_text = 'Hello Word'
    print(en_tokenizer.encode(en_text,mark=True))