import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

def create_sample_data():
    """Tạo dữ liệu mẫu để huấn luyện"""
    np.random.seed(42)
    n_samples = 500
    
    print("🎲 Tạo dữ liệu mẫu...")
    
    data = {
        'age': np.random.randint(20, 80, n_samples),
        'blood_pressure': np.random.randint(90, 180, n_samples),
        'blood_glucose': np.random.randint(70, 200, n_samples),
        'serum_creatinine': np.round(np.random.uniform(0.5, 3.0, n_samples), 2),
        'egfr': np.random.randint(15, 120, n_samples),
        'albumin_urine': np.random.randint(0, 300, n_samples),
        'hemoglobin': np.round(np.random.uniform(8.0, 16.0, n_samples), 1),
        'bmi': np.round(np.random.uniform(18.0, 35.0, n_samples), 1),
        'sodium': np.round(np.random.uniform(135, 145, n_samples), 1),
        'potassium': np.round(np.random.uniform(3.5, 5.5, n_samples), 2),
        'cholesterol': np.random.randint(150, 300, n_samples),
        'smoking': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
    }
    
    # Tạo target dựa trên các feature
    df = pd.DataFrame(data)
    
    # Tính điểm rủi ro (đơn giản)
    conditions = [
        (df['serum_creatinine'] < 1.2) & (df['egfr'] > 90),
        (df['serum_creatinine'] < 1.5) & (df['egfr'] > 60),
        (df['serum_creatinine'] < 2.0) & (df['egfr'] > 30),
        (df['serum_creatinine'] >= 2.0) | (df['egfr'] <= 30)
    ]
    choices = [0, 1, 2, 3]  # 0: Thấp, 1: Trung bình, 2: Cao, 3: Rất cao
    
    df['risk_level'] = np.select(conditions, choices, default=1)
    
    # Thêm một chút randomness
    df['risk_level'] = df['risk_level'] + np.random.choice([-1, 0, 1], n_samples, p=[0.1, 0.8, 0.1])
    df['risk_level'] = df['risk_level'].clip(0, 3).astype(int)
    
    return df

def train_kidney_model():
    """Huấn luyện mô hình Random Forest cho dự đoán suy thận"""
    
    print("🚀 Bắt đầu huấn luyện mô hình...")
    
    # Tạo hoặc tải dữ liệu
    data_path = 'data/processed/kidney_data.csv'
    
    if os.path.exists(data_path):
        print(f"📁 Đang tải dữ liệu từ {data_path}...")
        data = pd.read_csv(data_path)
    else:
        print("📊 Tạo dữ liệu mẫu...")
        os.makedirs('data/processed', exist_ok=True)
        data = create_sample_data()
        data.to_csv(data_path, index=False)
        print(f"✅ Đã lưu dữ liệu vào {data_path}")
    
    print(f"📈 Số lượng mẫu: {len(data)}")
    print(f"📊 Phân bố rủi ro:\n{data['risk_level'].value_counts().sort_index()}")
    
    # Chuẩn bị features và labels
    X = data.drop('risk_level', axis=1)
    y = data['risk_level']
    
    # Chia dữ liệu
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"🎯 Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    # Chuẩn hóa dữ liệu
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Huấn luyện mô hình
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced'
    )
    
    print("🤖 Đang huấn luyện Random Forest...")
    model.fit(X_train_scaled, y_train)
    
    # Đánh giá mô hình
    y_pred = model.predict(X_test_scaled)
    y_pred_train = model.predict(X_train_scaled)
    
    print("\n📊 ĐÁNH GIÁ MÔ HÌNH")
    print("=" * 50)
    print(f"🎯 Accuracy (Train): {accuracy_score(y_train, y_pred_train):.4f}")
    print(f"🎯 Accuracy (Test): {accuracy_score(y_test, y_pred):.4f}")
    
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, 
                                target_names=['Thấp', 'Trung bình', 'Cao', 'Rất cao']))
    
    # Lưu mô hình và scaler
    os.makedirs('model', exist_ok=True)
    
    with open('model/random_forest_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('model/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Lưu tên features
    with open('model/feature_names.txt', 'w', encoding='utf-8') as f:
        for name in X.columns:
            f.write(f"{name}\n")
    
    print("\n✅ Model training completed and saved!")
    
    # Tính feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n📊 FEATURE IMPORTANCE:")
    print("=" * 50)
    print(feature_importance.to_string(index=False))
    
    return model, scaler, X.columns.tolist()

if __name__ == '__main__':
    train_kidney_model()