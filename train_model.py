import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# 构造示例训练数据（需替换为真实数据）
data = pd.DataFrame({
    "性别": [0, 1, 0, 1, 0],  # 0=男，1=女
    "专业": [0, 1, 2, 3, 4],  # 对应专业编码
    "每周学习时长": [23.6, 21.2, 22.8, 20.5, 19.8],
    "出勤率": [0.986, 0.923, 0.951, 0.908, 0.935],
    "期中分数": [82.5, 78.3, 80.1, 76.9, 79.2],
    "作业完成率": [0.95, 0.85, 0.9, 0.8, 0.88],
    "期末分数": [86.8, 81.5, 83.2, 79.8, 82.1]
})

# 训练模型
X = data[["性别", "专业", "每周学习时长", "出勤率", "期中分数", "作业完成率"]]
y = data["期末分数"]
model = LinearRegression()
model.fit(X, y)

# 保存模型
joblib.dump(model, "score_model.pkl")
