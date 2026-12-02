"""Titanic 生存預測 Streamlit 應用程式。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "titanic_clean.csv"
FEATURE_COLUMNS = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "alone"]


@st.cache_resource
def load_model(csv_path: str, modified_time: float) -> RandomForestClassifier:
    """讀取清理後 CSV，並訓練隨機森林模型。"""
    data = pd.read_csv(csv_path)
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(data[FEATURE_COLUMNS], data["survived"])
    return model


st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢", layout="centered")
st.title("🚢 Titanic 生存預測")
st.write("輸入乘客資料後，使用隨機森林模型估計生存機率。")

if not DATA_CSV.exists():
    st.error("找不到清理後的資料檔 titanic_clean.csv。請先在專案資料夾執行：")
    st.code("python prepare_data.py", language="bash")
    st.stop()

model = load_model(str(DATA_CSV), DATA_CSV.stat().st_mtime)

with st.form("passenger_form"):
    st.subheader("乘客資料")
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=lambda value: f"{value} 等艙")
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)

    with col2:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked_label = st.selectbox("登船港口", ["南安普敦（S）", "瑟堡（C）", "昆士敦（Q）"])
        alone_label = st.selectbox("是否獨自旅行", ["否", "是"])

    submitted = st.form_submit_button("預測生存機率", type="primary", use_container_width=True)

if submitted:
    # 將頁面上的中文選項轉回前處理時使用的數字編碼。
    sex_code = 0 if sex_label == "女性" else 1
    embarked_code = {"瑟堡（C）": 0, "昆士敦（Q）": 1, "南安普敦（S）": 2}[embarked_label]
    alone_code = 1 if alone_label == "是" else 0

    passenger = pd.DataFrame(
        [[pclass, sex_code, age, sibsp, parch, fare, embarked_code, alone_code]],
        columns=FEATURE_COLUMNS,
    )
    prediction = int(model.predict(passenger)[0])
    survival_probability = float(model.predict_proba(passenger)[0][1])

    if prediction == 1:
        st.success(f"模型預測：較可能生還（生還機率 {survival_probability:.1%}）")
    else:
        st.warning(f"模型預測：較可能未生還（生還機率 {survival_probability:.1%}）")

    st.caption("此結果是依訓練資料估計的機率，僅供示範與學習使用。")
