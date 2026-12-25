import time

import torch
from torch import nn, optim
from tqdm import tqdm

from dataset import get_dataloader
from model import TranslationModel
from config import *
from tokenizer import ENTokenizer,ZHTokenizer
from torch.utils.tensorboard import SummaryWriter

# 定义函数：训练一个epoch，返回平均损失
def train_one_epoch(model, device, dataloader, loss_fn, optimizer):
    model.train()
    total_loss = 0
    # 按批次迭代训练集数据
    for inputs, targets in tqdm(dataloader, desc="训练"):
        inputs, targets = inputs.to(device), targets.to(device)
        # 1.前向传播
        #1.1编码，得到上下文向量
        context_vector = model.encoder(inputs)
        #1.2解码
        #从target中分离解码器真正的input和target
        decoder_input = targets[:, :-1]     #去掉<eos>
        decoder_target = targets[:, 1:]     #去掉<sos>
        #解码器前向传播
        decoder_outputs,hn = model.decoder(decoder_input, context_vector.unsqueeze(0))

        # 2.计算损失
        loss = loss_fn(decoder_outputs.transpose(1,2), decoder_target)
        # 3.反向传播，计算梯度
        loss.backward()
        # 4.更新参数
        optimizer.step()
        # 5.梯度清零
        optimizer.zero_grad()

        # 累加损失
        total_loss += loss.item()
    return total_loss / len(dataloader)

# 训练流程
def train():
    # 1. 定义设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 构建数据集加载器
    train_loader = get_dataloader()

    # 3. 创建分词器
    zh_tokenizer = ZHTokenizer.from_vocab(MODELS_DIR/ZH_VOCAB_FILE)
    en_tokenizer = ENTokenizer.from_vocab(MODELS_DIR/EN_VOCAB_FILE)


    # 4. 定义模型
    model = TranslationModel(input_vocab_size=zh_tokenizer.vocab_size,target_vocab_size=en_tokenizer.vocab_size,
                             input_padding_idx=zh_tokenizer.pad_id,target_padding_idx=en_tokenizer.pad_id)
    model.to(device)

    # 5. 定义损失函数
    loss_fn = nn.CrossEntropyLoss(ignore_index=en_tokenizer.pad_id)

    # 6. 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 定义一个写入器
    writer = SummaryWriter(log_dir=LOGS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S"))

    # 7. 开始训练
    min_loss = float('inf')
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}: ")
        train_loss = train_one_epoch(model=model, device=device, dataloader=train_loader, loss_fn=loss_fn, optimizer=optimizer)
        print(f"Train Loss: {train_loss}")

        writer.add_scalar('Loss/train', train_loss, epoch)

        # 判断是否需要保存模型
        if train_loss < min_loss:
            state_dict = model.state_dict()
            torch.save(state_dict, MODELS_DIR/BEST_MODEL)
            min_loss = train_loss
            print("模型保存成功！")

    writer.close()

if __name__ == '__main__':
    train()