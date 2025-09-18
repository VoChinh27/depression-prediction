import streamlit as st
import numpy as np
import joblib
import pickle

# -------------------------------
# Class Logistic Regression (NumPy)
# -------------------------------
class LogisticRegressionNumpy:
    def __init__(self, learning_rate=0.01, num_iterations=1000, fit_intercept=True, verbose=False):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.theta = None

    def _add_intercept(self, X):
        intercept = np.ones((X.shape[0], 1))
        return np.concatenate((intercept, X), axis=1)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def compute_loss(self, h, y):
        epsilon = 1e-15
        h = np.clip(h, epsilon, 1 - epsilon)
        return (-y * np.log(h) - (1 - y) * np.log(1 - h)).mean()

    def fit(self, X, y):
        if self.fit_intercept:
            X = self._add_intercept(X)
        self.theta = np.zeros(X.shape[1])
        for i in range(self.num_iterations):
            z = np.dot(X, self.theta)
            h = self.sigmoid(z)
            gradient = np.dot(X.T, (h - y)) / y.size
            self.theta -= self.learning_rate * gradient

    def predict_proba(self, X):
        if self.fit_intercept:
            X = self._add_intercept(X)
        return self.sigmoid(np.dot(X, self.theta))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# -------------------------------
# Load models & scaler
# -------------------------------
with open("logistic_model.pkl", "rb") as f:
    logistic_model = pickle.load(f)

rf_model = joblib.load("randomforest_model.pkl")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
scaler_mean = np.array(scaler["mean"])
scaler_std = np.array(scaler["std"])


# -------------------------------
# Streamlit UI
# -------------------------------
st.title("💡 Hệ thống dự đoán nguy cơ trầm cảm")
st.markdown("Điền thông tin bên dưới để hệ thống dự đoán.")

# Input form
age = st.number_input("Age (Tuổi)", min_value=10, max_value=100, value=20)
gender = st.selectbox("Gender (Giới Tính)", ["Male", "Female"])
academic_pressure = st.slider("Academic Pressure (Áp Lực Học Tập)", 1, 5, 3)
work_pressure = st.slider("Work Pressure (Áp Lực Làm Việc)", 1, 5, 3)
cgpa = st.number_input("CGPA (0.0 - 4.0) (Điểm Số)", min_value=0.0, max_value=4.0, value=3.0, step=0.01)
study_satisfaction = st.slider("Study Satisfaction (Sự Hài Lòng Về Việc Học)", 1, 5, 3)
job_satisfaction = st.slider("Job Satisfaction (Sự Hài Lòng Về Công Việc)", 1, 5, 3)
sleep_duration = st.slider("Sleep Duration (hours) (Thời Gian Ngủ)", 0, 12, 7)
dietary = st.selectbox("Dietary Habits (Thói Quen Ăn Uống)", ["Healthy", "Unhealthy"])
degree = st.selectbox("Degree (Bằng Cấp)", ["Bachelor", "Master", "PhD"])

# Encode categorical
gender_val = 1 if gender == "Male" else 0
dietary_val = 1 if dietary == "Healthy" else 0
degree_map = {"Bachelor": 0, "Master": 1, "PhD": 2}
degree_val = degree_map[degree]

# Tạo vector input (1, n_features)
X_new = np.array([[age, gender_val, academic_pressure, work_pressure,
                   cgpa, study_satisfaction, job_satisfaction,
                   sleep_duration, dietary_val, degree_val]])

# Chuẩn hóa cho Logistic Regression
X_new_scaled = (X_new - scaler_mean) / scaler_std


# -------------------------------
# Model selection
# -------------------------------
model_choice = st.radio("Chọn mô hình:", ["Logistic Regression", "Random Forest"])

if st.button("🔍 Dự đoán"):
    if model_choice == "Logistic Regression":
        proba = float(logistic_model.predict_proba(X_new_scaled))  # số thực
        pred = int(logistic_model.predict(X_new_scaled)[0])

    else:
        proba = rf_model.predict_proba(X_new)[0][1]  # lấy xác suất class 1
        pred = int(rf_model.predict(X_new)[0])

    # -------------------------------
    # Hiển thị kết quả với màu sắc theo nguy cơ
    # -------------------------------
    st.subheader("Kết quả dự đoán:")

    if proba > 0.7:
        st.error(f"🔴 Nguy cơ RẤT CAO ({proba*100:.2f}%)")
    elif proba > 0.4:
        st.warning(f"🟡 Nguy cơ TRUNG BÌNH ({proba*100:.2f}%)")
    else:
        st.success(f"🟢 Nguy cơ THẤP ({proba*100:.2f}%)")

    st.write(f"👉 **{'Có nguy cơ trầm cảm' if pred==1 else 'Không có nguy cơ'}**")
