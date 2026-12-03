import torch
# a= torch.tensor(0.57)
# b=torch.tensor(0.7)
# c=torch.clamp(a*b,min=1e-7)
# print((1-a)/c)
import statistics


dict={'a':1}
t=torch.rand(3,32,32)
t1=torch.rand(3,32,32)
one=torch.ones(3,32,32)
a=torch.clamp(t/t1,min=0.2,max=1.2)
dict.update({'a':a})
print('a',a,'dianc',one*a,dict['a'])
# a=statistics.sigmoid(9.0)
# print(a)
# a=[]
# # b=0.1
# # c=0.2
# # d=0.3
# b=torch.as_tensor(0.57).requires_grad_(True)
# c=torch.as_tensor(0.7).requires_grad_(True)
# d=torch.tensor(0.5)
# a.append(b)
# a.append(c)
# a.append(d)
# e=torch.stack([b,c],dim=0)
# print(e)
# e=0.2-torch.log(torch.mean(a))-1.0
# print(e)
# a=torch.tensor(a)
# # 
# print((0.3-statistics.mean(a))/statistics.variance(a))
# # # e=0.2-torch.log(torch.mean(a))-1.0
# # # print(e)
# # print(0.25*1.2)
# a=torch.tensor(1.0)
# b=torch.tensor(0.5)
# c=torch.stack([a,b])
# print(c)
# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import matplotlib.pyplot as plt

# # 设置随机种子以确保结果可重现
# torch.manual_seed(42)
# np.random.seed(42)

# # 生成简单的二分类数据集
# def generate_data(n_samples=100):
#     # 生成两个类别的数据
#     X1 = torch.randn(n_samples, 2) + torch.tensor([2.0, 2.0])
#     X2 = torch.randn(n_samples, 2) + torch.tensor([-2.0, -2.0])
#     X = torch.cat([X1, X2], dim=0)
    
#     # 生成标签
#     y1 = torch.zeros(n_samples, 1)
#     y2 = torch.ones(n_samples, 1)
#     y = torch.cat([y1, y2], dim=0)
    
#     return X, y

# # 定义双层神经网络
# class SimpleNet(nn.Module):
#     def __init__(self, input_size, hidden_size, output_size):
#         super(SimpleNet, self).__init__()
#         self.fc1 = nn.Linear(input_size, hidden_size)  # 第一层（隐藏层）
#         self.relu = nn.ReLU()                          # 激活函数
#         self.fc2 = nn.Linear(hidden_size, output_size) # 第二层（输出层）
#         self.sigmoid = nn.Sigmoid()                    # 输出激活函数
    
#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.relu(x)
#         x = self.fc2(x)
#         x = self.sigmoid(x)
#         return x
# class AA(nn.Module):
#      def __init__(self):
#         super(AA, self).__init__()
#         self.critic = SimpleNet(2,4,1)
#      def forward(self, x):
#          return x
# class A(nn.Module):
#      def __init__(self):
#         super(A, self).__init__()
#         self.model = AA()
#         self.critic = self.model.critic
#      def forward(self, x):
#          return self.critic(x)

# # 生成数据
# X, y = generate_data(100)

# # # 创建模型实例
# # input_size = 2    # 输入特征维度
# # hidden_size = 4   # 隐藏层神经元数量
# # output_size = 1   # 输出维度（二分类问题）
# # model = SimpleNet(input_size, hidden_size, output_size)
# model = A()
# # 定义损失函数和优化器
# criterion = nn.BCELoss()  # 二分类交叉熵损失
# optimizer = optim.SGD(model.critic.parameters(), lr=0.1)  # 随机梯度下降

# # 训练模型
# losses = []
# for epoch in range(1000):
#     # 前向传播
#     outputs = model(X)
#     loss = criterion(outputs, y)
    
#     # 反向传播和优化
#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()
    
#     losses.append(loss.item())
    
#     if (epoch+1) % 100 == 0:
#         print(f'Epoch [{epoch+1}/1000], Loss: {loss.item():.4f}')

# # 绘制损失曲线
# plt.plot(losses)
# plt.title('Training Loss')
# plt.xlabel('Epoch')
# plt.ylabel('Loss')
# plt.show()

# # 测试模型
# with torch.no_grad():
#     predicted = model(X)
#     predicted = (predicted > 0.5).float()  # 将概率转换为0或1
#     accuracy = (predicted == y).float().mean()
#     print(f'Accuracy: {accuracy.item()*100:.2f}%')

# # 可视化决策边界
# def plot_decision_boundary(model, X, y):
#     # 创建网格
#     x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
#     y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
#     xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
#                          np.arange(y_min, y_max, 0.1))
    
#     # 预测网格上的点
#     grid_tensor = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
#     with torch.no_grad():
#         Z = model(grid_tensor)
#         Z = (Z > 0.5).numpy().reshape(xx.shape)
    
#     # 绘制决策边界和数据点
#     plt.contourf(xx, yy, Z, alpha=0.3)
#     plt.scatter(X[:, 0], X[:, 1], c=y.squeeze(), s=20, edgecolor='k')
#     plt.title('Decision Boundary')
#     plt.show()

# plot_decision_boundary(model, X, y)