import matplotlib.pyplot as plt

import pandas as pd
import numpy as np
dataset = pd.read_csv('data.csv', index_col=0)
dataset=dataset.fillna(0)

# print(dataset.head())
# print(dataset.tail())

dataset=np.array(dataset)

#print(dataset.shape)

a=[]
for item in dataset:
    for i in item:
        a.append(i)


#print(a)
dataset=pd.DataFrame(a)

#print(dataset)


#绘制预测和真实值的对比图
plt.figure(figsize=(20,8))

