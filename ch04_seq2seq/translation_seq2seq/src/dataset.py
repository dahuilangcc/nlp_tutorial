import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from torch.nn.utils.rnn import pad_sequence

from config import *
#自定义数据集
class TranlationDataset(Dataset):
    def __init__(self,file_path):
        self.dataset = pd.read_json(file_path,lines = True).to_dict(orient="records")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        input = torch.tensor(self.dataset[idx]['zh'])
        target = torch.tensor(self.dataset[idx]['en'])
        return input, target
#自定义一个函数，构造一批数据，传入参数是一个列表，元素为（input_tensor,target_tensor）
def collate_fn(data_list):
    #1. 拆分input和target
    input_list = [item[0] for item in data_list]
    target_list = [item[1] for item in data_list]

    #2. 对input和target分别进行填充
    input_tensor = pad_sequence(input_list, batch_first=True, padding_value=0)
    target_tensor = pad_sequence(target_list, batch_first=True, padding_value=0)


    #3. 返回input和target元组
    return input_tensor,target_tensor

#定义函数：获取数据集加载器对象（DataLoader）通用方法
def get_dataloader(train=True):
    file_path = PROCESSED_DATA_DIR / (TRAIN_DATA_FILE if train else TEST_DATA_FILE)
    dataset = TranlationDataset(file_path)

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,drop_last=True,collate_fn=collate_fn)
    return dataloader
if __name__ == '__main__':
    train_dataloader = get_dataloader()
    test_dataloader = get_dataloader(train = False)
    print(len(train_dataloader))
    print(len(test_dataloader))


    for input, target in train_dataloader:
        print(input.size(), target.size())
        break

    test_iter = iter(test_dataloader)
    input, target = next(test_iter)
    print(input.shape, target.shape)
    print(input)
    print(target)