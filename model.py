import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import numpy as np

import math
import torch
from torch import nn
from torch.nn import functional as F

plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ========== 数据加载与预处理 ==========
dataset = pd.read_csv('data.csv', index_col=0)

dataset = dataset.fillna("pad")


dataset = np.array(dataset)

a = []
for item in dataset:
    for i in item:
        a.append(i)
dataset = pd.DataFrame(a)



train = dataset.iloc[0:int(0.8 * len(a)), [0]]
val = dataset.iloc[int(0.8 * len(a)):int(0.9 * len(a)), [0]]

# 数据归一化
scaler = MinMaxScaler(feature_range=(0, 1))
train = scaler.fit_transform(train)
val = scaler.transform(val)




x_train=[]
y_train=[]
for i in np.arange(96,len(train)):
    x_train.append(train[i-96:i,:])
    y_train.append(train[i])

x_train = np.array(x_train)
y_train = np.array(y_train)

x_val=[]
y_val=[]
for i in np.arange(96,len(val)):
    x_val.append(val[i-96:i,:])
    y_val.append(val[i])

x_val = np.array(x_val)
y_val = np.array(y_val)

# 转为 PyTorch tensor
x_train = torch.tensor(x_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
x_val = torch.tensor(x_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)


# ========== 搭建神经网络 ==========
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(1, 10, batch_first=True)
        self.lstm2 = nn.LSTM(10, 15, batch_first=True)
        self.dense1 = nn.Linear(15, 10)
        self.dense2 = nn.Linear(10, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)              # return_sequences=True
        out = F.relu(out)
        out, _ = self.lstm2(out)            # return_sequences=False
        out = F.relu(out[:, -1, :])         # 取最后时间步
        out = F.relu(self.dense1(out))
        out = self.dense2(out)
        return out


model = LSTMModel()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 训练
model.train()
for epoch in range(30):
    idx = torch.randperm(x_train.size(0))
    for i in range(0, x_train.size(0), 512):
        batch_idx = idx[i:i + 512]
        bx, by = x_train[batch_idx], y_train[batch_idx]

        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(x_val), y_val)
    model.train()
    print(f'Epoch {epoch + 1}/30, Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}')

# 模型保存
torch.save(model.state_dict(), 'model.pth')


# ========== 可视化 ==========
model.eval()
with torch.no_grad():
    val_pred = model(x_val)

plt.figure(figsize=(12, 6))
plt.plot(y_val.numpy(), label='真实值')
plt.plot(val_pred.numpy(), label='预测值')
plt.legend()
plt.title('LSTM 预测结果对比')
plt.show()
