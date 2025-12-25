import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from PIL import Image
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 用SimHei字体显示中文
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# ---------------------- 页面配置 ----------------------
st.set_page_config(
    page_title="学生成绩分析与预测系统",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------- 侧边栏导航 ----------------------
st.sidebar.title("导航菜单")
page = st.sidebar.radio(
    "选择界面",
    ["项目概述", "专业数据分析", "成绩预测"]
)

# ---------------------- 加载数据与模型 ----------------------
# 加载专业数据（示例数据，需替换为真实数据）
@st.cache_data
def load_data():
    data = pd.DataFrame({
        "专业": ["大数据管理", "计算机科学", "人工智能", "软件工程", "信息管理"],
        "每周平均学时": [23.6, 21.2, 22.8, 20.5, 19.8],
        "期中考试平均分": [82.5, 78.3, 80.1, 76.9, 79.2],
        "期末考试平均分": [86.8, 81.5, 83.2, 79.8, 82.1],
        "男生比例": [0.6, 0.7, 0.65, 0.55, 0.5],
        "女生比例": [0.4, 0.3, 0.35, 0.45, 0.5],
        "平均出勤率": [0.986, 0.923, 0.951, 0.908, 0.935]
    })
    return data

# 加载预测模型
model = joblib.load("score_model.pkl")  # 提前训练好的模型（例如线性回归）


# ---------------------- 界面1：项目概述 ----------------------
if page == "项目概述":
    st.title("学生成绩分析与预测系统")
    
    st.subheader("项目概述")
    st.write("""
    本项目是一个基于Streamlit的学生成绩分析平台，通过数据可视化展示学习数据，帮助教育工作者和学生深入了解学业表现，并预测期末考试成绩。
    """)
    
    st.subheader("主要特点")
    st.markdown("""
    - 📊 **数据可视化**：多维度展示学生学业数据
    - 🎯 **专业分析**：基于专业的学习情况对比分析
    - 📈 **智能预测**：基于学习数据构建成绩预测模型
    - 💡 **学习建议**：根据预测结果提供个性化建议
    """)
    
    st.subheader("项目目标")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 目标一：分析影响因素")
        st.write("- 识别关键学习指标\n- 探索成绩相关因素\n- 解读数据相关性")
    with col2:
        st.markdown("#### 目标二：可视化展示")
        st.write("- 专业对比分析\n- 成绩趋势研究\n- 学习模式识别")
    with col3:
        st.markdown("#### 目标三：成绩预测")
        st.write("- 机器学习模型\n- 个性化预测\n- 及时干预预警")
    
    st.subheader("技术架构")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("**前端框架**")
        st.write("Streamlit")
    with col2:
        st.markdown("**数据处理**")
        st.write("Pandas\nNumpy")
    with col3:
        st.markdown("**可视化**")
        st.write("Matplotlib\nSeaborn")
    with col4:
        st.markdown("**机器学习**")
        st.write("Scikit-learn")
    

 # 展示项目界面截图
    st.subheader("界面展示")
    project_img = Image.open("Image/project_ui1.png")
    st.image(project_img, caption="项目界面示例")


# ---------------------- 界面2：专业数据分析 ----------------------
elif page == "专业数据分析":
    st.title("专业数据分析")
    data = load_data()
    
    # 1. 专业核心数据表格（全屏展示，基础数据模型）
    st.subheader("1. 各专业核心数据总览")
    st.dataframe(
        data[["专业", "每周平均学时", "期中考试平均分", "期末考试平均分", "平均出勤率"]],
        use_container_width=True
    )
    
    # 2. 各专业男女性别比例（左：数据模型，右：双层柱状图）
    st.subheader("2. 各专业男女性别比例")
    col_table1, col_chart1 = st.columns([1, 2])  # 左1份，右2份
    with col_table1:
        st.markdown("**性别比例数据模型**")
        gender_data = data[["专业", "男生比例", "女生比例"]].copy()
        # 数据优化：比例转百分比，更易读
        gender_data["男生比例(%)"] = (gender_data["男生比例"] * 100).round(1)
        gender_data["女生比例(%)"] = (gender_data["女生比例"] * 100).round(1)
        gender_data = gender_data.drop(["男生比例", "女生比例"], axis=1)
        st.dataframe(gender_data, use_container_width=True)
    with col_chart1:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = data["专业"]
        width = 0.35
        ax.bar(x, data["男生比例"], width, label="男生比例", color="#1f77b4")
        ax.bar([i + width for i in range(len(x))], data["女生比例"], width, label="女生比例", color="#ff7f0e")
        ax.set_xlabel("专业")
        ax.set_ylabel("比例")
        ax.set_title("各专业性别比例分布")
        ax.legend()
        plt.xticks([i + width/2 for i in range(len(x))], x, rotation=45)
        st.pyplot(fig)
    
    # 3. 期中/期末分数对比（左：数据模型，右：折线图）
    st.subheader("3. 各专业期中/期末考试分数")
    col_table2, col_chart2 = st.columns([1, 2])
    with col_table2:
        st.markdown("**考试分数数据模型**")
        score_data = data[["专业", "期中考试平均分", "期末考试平均分"]].copy()
        # 新增：分数差值，体现进步/退步
        score_data["分数差值（期末-期中）"] = (score_data["期末考试平均分"] - score_data["期中考试平均分"]).round(1)
        st.dataframe(score_data, use_container_width=True)
    with col_chart2:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(data["专业"], data["期中考试平均分"], marker="o", label="期中考试", linewidth=2)
        ax.plot(data["专业"], data["期末考试平均分"], marker="s", label="期末考试", linewidth=2)
        ax.set_xlabel("专业")
        ax.set_ylabel("平均分")
        ax.set_title("各专业考试分数趋势")
        ax.legend()
        ax.grid(alpha=0.3)  # 加网格，更易读
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    # 4. 专业平均出勤率（左：数据模型，右：单层柱状图）
    st.subheader("4. 各专业平均上课出勤率")
    col_table3, col_chart3 = st.columns([1, 2])
    with col_table3:
        st.markdown("**出勤率数据模型**")
        attendance_data = data[["专业", "平均出勤率"]].copy()
        # 数据优化：转百分比
        attendance_data["平均出勤率(%)"] = (attendance_data["平均出勤率"] * 100).round(2)
        attendance_data = attendance_data.drop("平均出勤率", axis=1)
        st.dataframe(attendance_data, use_container_width=True)
    with col_chart3:
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(data["专业"], data["平均出勤率"], color="skyblue", edgecolor="black")
        # 给柱子加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f"{height*100:.1f}%", ha="center", va="bottom")
        ax.set_xlabel("专业")
        ax.set_ylabel("出勤率")
        ax.set_title("各专业平均出勤率")
        ax.set_ylim(0.85, 1.0)  # 缩小y轴范围，更直观
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    # 5. 大数据管理专业专项分析（左：数据模型，右：双指标卡片/图表）
    st.subheader("5. 大数据管理专业专项分析")
    col_table4, col_chart4 = st.columns([1, 2])
    with col_table4:
        st.markdown("**大数据管理专业核心数据**")
        bigdata_data = data[data["专业"] == "大数据管理"].iloc[0]
        bigdata_table = pd.DataFrame({
            "指标": ["每周平均学时", "期中考试平均分", "期末考试平均分", "平均出勤率(%)"],
            "数值": [
                bigdata_data["每周平均学时"],
                bigdata_data["期中考试平均分"],
                bigdata_data["期末考试平均分"],
                round(bigdata_data["平均出勤率"] * 100, 2)
            ]
        })
        st.dataframe(bigdata_table, use_container_width=True)
    with col_chart4:
        # 用双柱状图展示出勤率和期末分数（标准化后对比）
        fig, ax = plt.subplots(figsize=(8, 5))
        # 数据标准化（出勤率转百分比，分数/100，统一刻度）
        attendance = bigdata_data["平均出勤率"] * 100
        final_score = bigdata_data["期末考试平均分"]
        # 绘制对比柱状图
        ax.bar(["平均出勤率(%)", "期末考试分数"], [attendance, final_score], 
               color=["#2ca02c", "#d62728"])
        # 加数值标签
        ax.text(0, attendance + 0.5, f"{attendance:.1f}%", ha="center")
        ax.text(1, final_score + 1, f"{final_score:.1f}", ha="center")
        ax.set_ylabel("数值")
        ax.set_title("大数据管理专业：出勤率 vs 期末分数")
        ax.set_ylim(0, 100)
        st.pyplot(fig)
# ---------------------- 界面3：成绩预测 ----------------------
elif page == "成绩预测":
    st.title("期末成绩预测")
    
    # 用户输入
    st.subheader("请输入个人信息")
    col1, col2 = st.columns(2)
    with col1:
        student_id = st.text_input("学号")
        gender = st.selectbox("性别", ["男", "女"])
        major = st.selectbox("专业", ["大数据管理", "计算机科学", "人工智能", "软件工程", "信息管理"])
    with col2:
        study_hours = st.number_input("每周学习时长（小时）", min_value=0.0, step=0.5)
        attendance = st.slider("上课出勤率（%）", 0, 100, 80) / 100  # 转成小数
        midterm_score = st.number_input("期中考试分数", min_value=0, max_value=100)
        homework_rate = st.slider("作业完成率（%）", 0, 100, 80) / 100  # 转成小数
    
    # 预测按钮
    if st.button("预测期末考试成绩"):
        # 特征处理（需与模型训练时的特征一致）
        # 示例：将专业转为编码（需与训练时一致）
        major_map = {
            "大数据管理": 0,
            "计算机科学": 1,
            "人工智能": 2,
            "软件工程": 3,
            "信息管理": 4
        }
        gender_map = {"男": 0, "女": 1}
        features = [
            gender_map[gender],
            major_map[major],
            study_hours,
            attendance,
            midterm_score,
            homework_rate
        ]
        
        # 模型预测
        final_score = model.predict([features])[0]
        final_score = round(final_score, 1)  # 保留1位小数
        
        # 展示结果
        st.subheader(f"预测期末考试分数：{final_score}分")
        if final_score >= 60:
            st.success("恭喜你，预测成绩及格！")
            congrats_img = Image.open("Image/congrats.png")
            st.image(congrats_img, caption="祝贺你！")
        else:
            st.warning("别灰心，继续努力！")
            encourage_img = Image.open("Image/encourage.png")
            st.image(encourage_img, caption="加油！")
