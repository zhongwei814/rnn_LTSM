import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import numpy as np

import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import r2_score, mean_absolute_error

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ========== 模型定义（与 model.py 保持一致）==========
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(1, 10, batch_first=True)
        self.lstm2 = nn.LSTM(10, 15, batch_first=True)
        self.dense1 = nn.Linear(15, 10)
        self.dense2 = nn.Linear(10, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = F.relu(out)
        out, _ = self.lstm2(out)
        out = F.relu(out[:, -1, :])
        out = F.relu(self.dense1(out))
        out = self.dense2(out)
        return out


# ========== 加载模型 ==========
model = LSTMModel()
model.load_state_dict(torch.load('model.pth'))
model.eval()
print('模型已加载\n')


# ========== 数据加载与预处理（同 model.py）==========
dataset = pd.read_csv('data.csv', index_col=0)
dataset = dataset.fillna("pad")
dataset = np.array(dataset)

a = []
for item in dataset:
    for i in item:
        a.append(i)
dataset = pd.DataFrame(a)

# 取最后 10% 作为测试集
test = dataset.iloc[int(0.9 * len(a)):, [0]]

scaler = MinMaxScaler(feature_range=(0, 1))
# 注意：实际项目中应保存 scaler 并用 transform；这里仅演示，重新 fit
test_scaled = scaler.fit_transform(test)

# 构造时间序列样本
x_test = []
y_test = []
for i in np.arange(96, len(test_scaled)):
    x_test.append(test_scaled[i - 96:i, :])
    y_test.append(test_scaled[i])

x_test = np.array(x_test)
y_test = np.array(y_test)

x_test = torch.tensor(x_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

print(f'测试集样本数: {len(x_test)}')


# ========== 测试 ==========
criterion = nn.MSELoss()
with torch.no_grad():
    test_pred = model(x_test)
    mse = criterion(test_pred, y_test).item()

# 转回 numpy 方便计算指标
y_true = y_test.numpy()
y_pred = test_pred.numpy()

r2 = r2_score(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mse)
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

print(f'R²   : {r2:.6f}')
print(f'MAE  : {mae:.6f}')
print(f'RMSE : {rmse:.6f}')
print(f'MAPE : {mape:.4f}%')


# ========== 可视化 ==========
plt.figure(figsize=(12, 6))
plt.plot(y_test.numpy(), label='真实值')
plt.plot(test_pred.numpy(), label='预测值')
plt.legend()
plt.title('测试集（最后 10% 数据）预测结果对比')
plt.show()