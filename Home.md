# 机器学习算法简介
机器学习是人工智能的一个重要分支，它使计算机能够从数据中自动学习并改进。以下是几种常见的机器学习算法及其特点。
## 1. 监督学习算法
监督学习是机器学习中最常见的类型，它使用标记的训练数据来学习模型。
### 1.1 线性回归
线性回归用于预测连续值输出的问题。其目标是找到最佳拟合直线，以最小化预测值与实际值之间的误差。

**代码示例**：
```python
from sklearn.linear_model import LinearRegression
import numpy as np

# 示例数据
x = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 5, 4, 5])

# 创建模型并训练
model = LinearRegression()
model.fit(X, y)

# 预测
print("预测值：", model.predict([[6]]))
```
### 1.2 决策树
决策树是一种基于树结构的算法，通过一系列规则对数据进行分类或回归。

优点：
- 易于理解和解释。
- 不需要数据归一化。

**代码示例**
```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris

# 加载数据
iris = load_iris()
x = iris.data
y = iris.target

# 创建模型并训练
clf = DecisionTreeClassifier()
clf.fit(X, y)

# 预测
print("预测结果：", clf.predict([[5.1, 3.5, 1.4, 0.2]]))
```

## 2. 无监督学习算法
无监督学习用于处理未标记的数据，目标是发现数据中的结构和模式。
### 2.1 K-Means 聚类
K-Means 是一种常用的聚类算法，用于将数据划分为 K 个簇。

算法步骤：
1. 随机选择 K 个点作为初始簇中心。
2. 将每个数据点分配到最近的簇中心。
3. 更新簇中心为簇内所有点的均值。
4. 重复步骤2和3，直到收敛。

**代码示例**
```python
from sklearn.cluster import KMeans
import numpy as np

# 示例数据
x = np.array([[1, 2], [1, 4], [1, 0],
              [4, 2], [4, 4], [4, 0]])

# 创建模型并训练
kmeans = KMeans(n_clusters=2, random_state=0).fit(X)

# 预测
print("聚类结果：", kmeans.labels_)
```

## 3. 强化学习算法
强化学习是一种通过与环境交互来学习最优策略的算法。
###3.1 Q-Learning
Q-Learning 是一种无模型的强化学习算法，通过学习状态-动作对的价值来选择最优动作。

**代码示例**
```python
import numpy as np

# 初始化 Q 表
Q = np.zeros((6, 6))

# 参数
alpha = 0.1  # 学习率
gamma = 0.9  # 折扣因子

# 示例状态和动作
state = 0
action = 1
reward = 1
next_state = 2

# 更新 Q 表
Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])

print("更新后的 Q 表：\n", Q)
```