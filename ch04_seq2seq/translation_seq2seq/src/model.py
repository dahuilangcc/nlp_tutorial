import torch
import torch.nn as nn

from config import*

# 自定义编码器
class TranslationEncoder(nn.Module):
    def __init__(self,vocab_size,padding_idx):
        super(TranslationEncoder,self).__init__()
        #词嵌入层
        self.embed = nn.Embedding(num_embeddings=vocab_size,embedding_dim=EMBEDDING_DIM,padding_idx=padding_idx)
        #GRU层
        self.gru = nn.GRU(input_size=EMBEDDING_DIM,hidden_size=HIDDEN_SIZE,batch_first=True,bidirectional=True)
    #前向传播，输入形状（N,L）
    def forward(self,x):
        #词嵌入，输出形状（N,L，embedding_dim）
        embeded = self.embed(x)

        #GRU层，输出output形状（N,L,hideen_size）
        output, _ = self.gru(embeded)

        #从 output 中提取最后一个时间步的输出状态，作为最终特征，形状（N，hidden_size）
        #所有的索引号构成列表
        indices = torch.arange(output.shape[0])
        #所有样本的真实长度构成列表
        lengths = (x != self.embed.padding_idx).sum(dim=1)
        # 列表索引，取出每个样本的真实最后一个时间步的特征
        last_hidden_state = output[indices, lengths-1]

        return last_hidden_state #返回上下文向量

#解码器
class TranslationDecoder(nn.Module):
    def __init__(self,vocab_size,padding_idx):
        super(TranslationDecoder,self).__init__()

        # 词嵌入层
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=EMBEDDING_DIM, padding_idx=padding_idx)
        # GRU层
        self.gru = nn.GRU(input_size=EMBEDDING_DIM, hidden_size=2*HIDDEN_SIZE, batch_first=True)
        # 全连接层
        self.fc = nn.Linear(in_features=2*HIDDEN_SIZE, out_features=vocab_size)

    #前向传播，需要另外传入上下文向量
    def forward(self,x,context_vector):
        #词嵌入
        embeded = self.embedding(x)
        # 根据上下文向量，和输入，得到输出特征 output（N,L,hidden_size）
        output,hn = self.gru(embeded, context_vector)
        # 整合特征，输出
        output = self.fc(output)
        return output,hn
#总模型
class TranslationModel(nn.Module):
    def __init__(self,input_vocab_size,target_vocab_size,input_padding_idx,target_padding_idx):
        super(TranslationModel,self).__init__()
        self.encoder = TranslationEncoder(input_vocab_size,input_padding_idx)
        self.decoder = TranslationDecoder(target_vocab_size,target_padding_idx)


if __name__ == '__main__':
    model = TranslationModel(1000,1024,0,0)

    input = torch.randint(1000,(64,20))

    context_vector = model.encoder(input)
    print(context_vector.shape)

    input_dec = torch.randint(1024,(64,16))
    output,hn= model.decoder(input_dec,context_vector.unsqueeze(0))
    print(output.shape)
    print(hn.shape)



