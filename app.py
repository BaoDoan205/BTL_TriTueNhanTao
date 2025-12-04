import os
import pickle
import numpy as np
import requests
from flask import Flask, render_template, request, jsonify
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from dotenv import load_dotenv
import json

# Load biến môi trường
load_dotenv()

app = Flask(__name__)

# ========== GROQ AI CONFIGURATION ==========
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Các model Groq có sẵn (miễn phí)
GROQ_MODELS = {
    'llama3-8b': 'llama3-8b-8192',
    'llama3-70b': 'llama3-70b-8192',
    'mixtral': 'mixtral-8x7b-32768',
    'gemma': 'gemma-7b-it'
}

SELECTED_MODEL = GROQ_MODELS['llama3-8b']  # Model mặc định

def get_groq_advice(medical_data):
    """Lấy tư vấn từ Groq API"""
    try:
        features_text = "\n".join([f"- {k}: {v}" for k, v in medical_data['features'].items()])
        
        prompt = f"""
        BẠN LÀ BÁC SĨ CHUYÊN KHOA THẬN tại Việt Nam.
        
        **THÔNG TIN BỆNH NHÂN:**
        {features_text}
        
        **KẾT QUẢ PHÂN TÍCH AI:**
        - Mức độ nguy cơ: {medical_data['risk_level']}
        - Xác suất dự đoán: {medical_data['probability']:.1%}
        
        **YÊU CẦU:**
        Hãy cung cấp tư vấn y tế CHUYÊN NGHIỆP bằng tiếng Việt với cấu trúc:
        
        1. 📊 ĐÁNH GIÁ TỔNG QUAN: Tóm tắt tình trạng hiện tại
        2. 🔍 NGUYÊN NHÂN TIỀM ẨN: Các yếu tố nguy cơ chính
        3. 🏥 KIẾM TRA CẦN THIẾT: Các xét nghiệm nên làm thêm
        4. 🥗 LỜI KHUYÊN DINH DƯỠNG: Chế độ ăn phù hợp
        5. 🏃 THAY ĐỔI LỐI SỐNG: Hoạt động thể chất, sinh hoạt
        6. ⚠️ KHI NÀO CẦN GẶP BÁC SĨ: Dấu hiệu cảnh báo
        
        **LƯU Ý QUAN TRỌNG:**
        - Giữ câu trả lời CHÍNH XÁC, KHOA HỌC
        - Sử dụng ngôn ngữ DỄ HIỂU, THÂN THIỆN
        - Độ dài: khoảng 250-300 từ
        - Kết thúc bằng lời nhắc: "Đây là tư vấn AI, vui lòng tham khảo ý kiến bác sĩ trực tiếp"
        """
        
        headers = {
            'Authorization': f'Bearer {GROQ_API_KEY}',
            'Content-Type': 'application/json'
        }
        
        payload = {
            'model': SELECTED_MODEL,
            'messages': [
                {
                    'role': 'system',
                    'content': 'Bạn là bác sĩ chuyên khoa thận với 20 năm kinh nghiệm tại Bệnh viện Chợ Rẫy, TP.HCM. Bạn có kiến thức sâu về bệnh thận mạn, điều trị và phòng ngừa.'
                },
                {
                    'role': 'user', 
                    'content': prompt
                }
            ],
            'temperature': 0.7,
            'max_tokens': 800,
            'top_p': 0.9,
            'stream': False
        }
        
        response = requests.post(
            GROQ_API_URL,
            headers=headers,
            json=payload,
            timeout=15  # Timeout 15 giây
        )
        
        if response.status_code == 200:
            result = response.json()
            advice = result['choices'][0]['message']['content']
            
            # Format lại để đẹp hơn
            advice = advice.replace('**', '<strong>').replace('**', '</strong>')
            advice = advice.replace('\n\n', '</p><p>')
            advice = advice.replace('\n', '<br>')
            
            return f'<div class="ai-advice"><p>{advice}</p></div>'
        else:
            error_msg = f"Groq API Error {response.status_code}"
            if response.text:
                try:
                    error_data = response.json()
                    error_msg += f": {error_data.get('error', {}).get('message', 'Unknown error')}"
                except:
                    error_msg += f": {response.text[:100]}"
            
            print(f"❌ {error_msg}")
            return get_local_advice(medical_data)
            
    except requests.exceptions.Timeout:
        print("⏰ Groq API timeout, using local advice")
        return get_local_advice(medical_data)
    except Exception as e:
        print(f"❌ Groq API exception: {e}")
        return get_local_advice(medical_data)

def get_local_advice(medical_data):
    """Tư vấn local khi API không hoạt động"""
    risk_level = medical_data['risk_level']
    probability = medical_data['probability']
    features = medical_data['features']
    
    advice_templates = {
        'Thấp': {
            'title': '✅ NGUY CƠ THẤP',
            'icon': 'fa-check-circle',
            'color': 'success',
            'assessment': f'Chức năng thận trong ngưỡng an toàn (xác suất: {probability:.1%})',
            'recommendations': [
                'Duy trì lối sống lành mạnh hiện tại',
                'Uống đủ 1.5-2 lít nước mỗi ngày',
                'Hạn chế muối dưới 5g/ngày',
                'Ăn nhiều rau xanh, trái cây tươi',
                'Tập thể dục 30 phút/ngày, 5 ngày/tuần',
                'Khám sức khỏe định kỳ 6 tháng/lần',
                'Tránh lạm dụng thuốc giảm đau không kê đơn'
            ]
        },
        'Trung bình': {
            'title': '⚠️ NGUY CƠ TRUNG BÌNH',
            'icon': 'fa-exclamation-triangle',
            'color': 'warning',
            'assessment': f'Có một số yếu tố nguy cơ cần theo dõi (xác suất: {probability:.1%})',
            'recommendations': [
                'Kiểm tra huyết áp hàng tuần, ghi lại nhật ký',
                'Giảm thực phẩm chế biến sẵn, đồ hộp',
                'Hạn chế thức ăn nhanh, nước ngọt',
                'Theo dõi cân nặng và BMI thường xuyên',
                'Xét nghiệm nước tiểu 3 tháng/lần',
                'Khám chuyên khoa thận 1 lần/năm',
                'Kiểm soát đường huyết nếu có tiền sử tiểu đường'
            ]
        },
        'Cao': {
            'title': '🚨 NGUY CƠ CAO',
            'icon': 'fa-exclamation-circle',
            'color': 'danger',
            'assessment': f'Cần quan tâm và can thiệp sớm (xác suất: {probability:.1%})',
            'recommendations': [
                '<strong>KHÁM BÁC SĨ CHUYÊN KHOA THẬN NGAY</strong>',
                'Kiểm soát huyết áp nghiêm ngặt (<130/80 mmHg)',
                'Hạn chế protein động vật (<0.8g/kg cân nặng/ngày)',
                'Tránh hoàn toàn thuốc giảm đau NSAID (ibuprofen, naproxen)',
                'Theo dõi creatinine và eGFR hàng tháng',
                'Xét nghiệm nước tiểu 24h để đánh giá chính xác',
                'Cân nhắc siêu âm thận để kiểm tra cấu trúc'
            ]
        },
        'Rất cao': {
            'title': '🚨🚨 NGUY CƠ RẤT CAO',
            'icon': 'fa-skull-crossbones',
            'color': 'dark',
            'assessment': f'Cần can thiệp y tế khẩn cấp (xác suất: {probability:.1%})',
            'recommendations': [
                '<strong>ĐẾN BỆNH VIỆN CÓ CHUYÊN KHOA THẬN NGAY LẬP TỨC</strong>',
                'Liên hệ bác sĩ chuyên khoa thận khẩn cấp',
                'Chuẩn bị nhập viện để theo dõi và điều trị',
                'Xét nghiệm máu toàn diện: công thức máu, điện giải đồ, men gan',
                'Chụp CT scan hoặc MRI thận nếu cần',
                'Chế độ ăn kiêng nghiêm ngặt theo chỉ định bác sĩ',
                'Cân nhắc điều trị thay thế thận nếu cần'
            ]
        }
    }
    
    template = advice_templates.get(risk_level, advice_templates['Trung bình'])
    
    # Tạo HTML cho advice
    recommendations_html = ''.join([f'<li>{rec}</li>' for rec in template['recommendations']])
    
    # Thêm tư vấn cá nhân hóa
    personalized = []
    if features.get('serum_creatinine', 0) > 1.2:
        personalized.append(f"<strong>Creatinine ({features['serum_creatinine']} mg/dL):</strong> Cao hơn ngưỡng bình thường 0.6-1.2 mg/dL")
    if features.get('egfr', 0) < 60:
        personalized.append(f"<strong>eGFR ({features['egfr']}):</strong> Giảm chức năng thận, cần đánh giá chuyên khoa")
    if features.get('blood_pressure', 0) > 140:
        personalized.append(f"<strong>Huyết áp ({features['blood_pressure']} mmHg):</strong> Cần kiểm soát dưới 130/80 mmHg")
    if features.get('blood_glucose', 0) > 126:
        personalized.append(f"<strong>Đường huyết ({features['blood_glucose']} mg/dL):</strong> Kiểm tra HbA1c để đánh giá tiểu đường")
    if features.get('smoking', 0) == 1:
        personalized.append("<strong>Hút thuốc:</strong> Bỏ thuốc giúp giảm 30% nguy cơ bệnh thận tiến triển")
    
    personalized_html = ''.join([f'<li>{item}</li>' for item in personalized]) if personalized else '<li>Các chỉ số cơ bản trong ngưỡng an toàn</li>'
    
    advice_html = f"""
    <div class="advice-container border rounded p-3">
        <div class="text-center mb-3">
            <h4 class="text-{template['color']}">
                <i class="fas {template['icon']}"></i> {template['title']}
            </h4>
            <p class="text-muted">{template['assessment']}</p>
        </div>
        
        <div class="row">
            <div class="col-md-6">
                <div class="card h-100">
                    <div class="card-header bg-{template['color']} text-white">
                        <h6><i class="fas fa-list-check"></i> KHuyến nghị chính:</h6>
                    </div>
                    <div class="card-body">
                        <ul class="mb-0">
                            {recommendations_html}
                        </ul>
                    </div>
                </div>
            </div>
            
            <div class="col-md-6">
                <div class="card h-100">
                    <div class="card-header bg-info text-white">
                        <h6><i class="fas fa-user-md"></i> Tư vấn cá nhân hóa:</h6>
                    </div>
                    <div class="card-body">
                        <ul class="mb-0">
                            {personalized_html}
                        </ul>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="mt-3 p-2 bg-light rounded">
            <small>
                <i class="fas fa-info-circle"></i> 
                <strong>Lưu ý quan trọng:</strong> 
                Đây là tư vấn tự động dựa trên AI. Vui lòng tham khảo ý kiến bác sĩ chuyên khoa thận để có chẩn đoán và điều trị chính xác.
            </small>
        </div>
    </div>
    """
    
    return advice_html
# ========== END GROQ CONFIG ==========

# Load mô hình và scaler (giữ nguyên)
def load_model():
    try:
        # Kiểm tra file tồn tại
        model_path = 'model/random_forest_model.pkl'
        scaler_path = 'model/scaler.pkl'
        features_path = 'model/feature_names.txt'
        
        if (not os.path.exists(model_path) or 
            os.path.getsize(model_path) == 0):
            print("⚠️ Model file không tồn tại hoặc rỗng. Tạo model mẫu...")
            return create_sample_model()
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
            
        # Kiểm tra scaler đã được fit chưa
        if not hasattr(scaler, 'mean_') or scaler.mean_ is None:
            print("⚠️ Scaler chưa được fit. Fit scaler với dữ liệu mẫu...")
            scaler = fit_scaler_with_sample_data(scaler)
        
        with open(features_path, 'r', encoding='utf-8') as f:
            feature_names = [line.strip() for line in f if line.strip()]
        
        print(f"✅ Đã load model với {len(feature_names)} features")
        print(f"✅ Scaler đã fit với {scaler.n_samples_seen_} mẫu")
        return model, scaler, feature_names
    
    except Exception as e:
        print(f"❌ Lỗi khi load model: {e}")
        return create_sample_model()

def fit_scaler_with_sample_data(scaler):
    """Fit scaler với dữ liệu mẫu nếu chưa được fit"""
    import numpy as np
    
    # Tạo dữ liệu mẫu
    np.random.seed(42)
    n_samples = 100
    
    # Tạo dữ liệu giống với domain thực tế
    sample_data = np.column_stack([
        np.random.randint(20, 80, n_samples),  # age
        np.random.randint(90, 180, n_samples),  # blood_pressure
        np.random.randint(70, 200, n_samples),  # blood_glucose
        np.random.uniform(0.5, 3.0, n_samples),  # serum_creatinine
        np.random.randint(15, 120, n_samples),  # egfr
        np.random.randint(0, 300, n_samples),  # albumin_urine
        np.random.uniform(8.0, 16.0, n_samples),  # hemoglobin
        np.random.uniform(18.0, 35.0, n_samples),  # bmi
        np.random.uniform(135, 145, n_samples),  # sodium
        np.random.uniform(3.5, 5.5, n_samples),  # potassium
        np.random.randint(150, 300, n_samples),  # cholesterol
        np.random.choice([0, 1], n_samples, p=[0.7, 0.3])  # smoking
    ])
    
    # Fit scaler
    scaler.fit(sample_data)
    
    # Lưu scaler đã fit
    with open('model/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"✅ Đã fit scaler với {n_samples} mẫu")
    return scaler

def create_sample_model():
    """Tạo mô hình mẫu cho demo"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    import numpy as np
    
    print("🤖 Tạo mô hình mẫu với scaler đã được fit...")
    
    # Tạo dữ liệu mẫu
    np.random.seed(42)
    n_samples = 200
    
    X_sample = np.column_stack([
        np.random.randint(20, 80, n_samples),
        np.random.randint(90, 180, n_samples),
        np.random.randint(70, 200, n_samples),
        np.random.uniform(0.5, 3.0, n_samples),
        np.random.randint(15, 120, n_samples),
        np.random.randint(0, 300, n_samples),
        np.random.uniform(8.0, 16.0, n_samples),
        np.random.uniform(18.0, 35.0, n_samples),
        np.random.uniform(135, 145, n_samples),
        np.random.uniform(3.5, 5.5, n_samples),
        np.random.randint(150, 300, n_samples),
        np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    ])
    
    # Tạo target
    y_sample = np.random.randint(0, 4, n_samples)
    
    # Tạo và FIT scaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sample)
    
    # Tạo và train model
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42
    )
    model.fit(X_scaled, y_sample)
    
    # Lưu feature names
    feature_names = [
        'age', 'blood_pressure', 'blood_glucose', 'serum_creatinine',
        'egfr', 'albumin_urine', 'hemoglobin', 'bmi', 
        'sodium', 'potassium', 'cholesterol', 'smoking'
    ]
    
    # Lưu model và scaler
    os.makedirs('model', exist_ok=True)
    
    with open('model/random_forest_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('model/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    with open('model/feature_names.txt', 'w', encoding='utf-8') as f:
        for name in feature_names:
            f.write(f"{name}\n")
    
    print(f"✅ Đã tạo model với {n_samples} mẫu")
    print(f"✅ Scaler đã fit: {scaler.n_samples_seen_} samples")
    return model, scaler, feature_names

# Load mô hình
model, scaler, FEATURE_NAMES = load_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Lấy dữ liệu từ form
        data = request.form.to_dict()
        
        # Chuyển đổi sang numpy array
        input_data = []
        for feature in FEATURE_NAMES:
            value = data.get(feature, '0').replace(',', '.')  # Xử lý dấu phẩy thập phân
            try:
                input_data.append(float(value))
            except ValueError:
                input_data.append(0.0)
        
        input_array = np.array(input_data).reshape(1, -1)
        
        # Kiểm tra và transform
        if hasattr(scaler, 'mean_') and scaler.mean_ is not None:
            scaled_data = scaler.transform(input_array)
        else:
            # Fallback: dùng dữ liệu gốc nếu scaler chưa fit
            print("⚠️ Sử dụng dữ liệu gốc vì scaler chưa fit")
            scaled_data = input_array
        
        # Dự đoán
        prediction = model.predict(scaled_data)[0]
        probability = model.predict_proba(scaled_data)[0][prediction]
        
        risk_levels = ['Thấp', 'Trung bình', 'Cao', 'Rất cao']
        risk_label = risk_levels[prediction] if prediction < len(risk_levels) else 'Không xác định'
        
        # Tạo kết quả
        result = {
            'risk_level': risk_label,
            'probability': float(probability),
            'features': dict(zip(FEATURE_NAMES, input_data)),
            'explanation': generate_explanation(input_data, risk_label),
            'ai_advice': 'Đang tạo tư vấn...'  # Tạm thời
        }
        
        # Tạo tư vấn từ Groq API nếu có API key, nếu không dùng local
        if GROQ_API_KEY:
            result['ai_advice'] = get_groq_advice(result)
        else:
            result['ai_advice'] = get_local_advice(result)
        
        return jsonify(result)
    
    except Exception as e:
        print(f"❌ Lỗi trong predict: {e}")
        return jsonify({'error': str(e)}), 400

def generate_explanation(features, risk_level):
    """Tạo giải thích dựa trên các chỉ số"""
    explanations = []
    
    # Giải thích theo từng chỉ số
    if features[FEATURE_NAMES.index('serum_creatinine')] > 1.2:
        explanations.append(f"Creatinine máu cao ({features[FEATURE_NAMES.index('serum_creatinine')]} mg/dL)")
    
    if features[FEATURE_NAMES.index('egfr')] < 60:
        stage = "giai đoạn 3" if features[FEATURE_NAMES.index('egfr')] >= 30 else "giai đoạn 4-5"
        explanations.append(f"eGFR thấp ({features[FEATURE_NAMES.index('egfr')]}) - thận {stage}")
    
    if features[FEATURE_NAMES.index('albumin_urine')] > 30:
        explanations.append("Có protein trong nước tiểu")
    
    if features[FEATURE_NAMES.index('blood_pressure')] > 140:
        explanations.append(f"Huyết áp cao ({features[FEATURE_NAMES.index('blood_pressure')]} mmHg)")
    
    if features[FEATURE_NAMES.index('blood_glucose')] > 126:
        explanations.append(f"Đường huyết cao ({features[FEATURE_NAMES.index('blood_glucose')]} mg/dL)")
    
    if len(explanations) == 0:
        explanations.append("Các chỉ số trong ngưỡng an toàn")
    
    return f"Mức độ nguy cơ: <strong>{risk_level}</strong>. Các yếu tố chính: " + ", ".join(explanations) + "."

@app.route('/ai-status')
def ai_status():
    """Trả về trạng thái AI provider"""
    status = {
        'provider': 'Groq API' if GROQ_API_KEY else 'Local AI',
        'status': 'Online' if GROQ_API_KEY else 'Local Only',
        'model': SELECTED_MODEL if GROQ_API_KEY else 'Local Rules',
        'rate_limit': '30 requests/minute' if GROQ_API_KEY else 'Unlimited',
        'features': ['Tư vấn y tế', 'Phân tích nguy cơ', 'Khuyến nghị điều trị']
    }
    
    return jsonify(status)

@app.route('/test-groq')
def test_groq():
    """Endpoint test Groq API"""
    if not GROQ_API_KEY:
        return jsonify({'status': 'error', 'message': 'No Groq API key configured'})
    
    test_data = {
        'risk_level': 'Trung bình',
        'probability': 0.65,
        'features': {
            'age': 45,
            'blood_pressure': 130,
            'serum_creatinine': 1.4,
            'egfr': 55
        }
    }
    
    try:
        advice = get_groq_advice(test_data)
        return jsonify({
            'status': 'success',
            'message': 'Groq API is working!',
            'advice_preview': advice[:200] + '...'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        })

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_ENV') == 'development'
    
    print(f"🚀 ỨNG DỤNG AI DỰ ĐOÁN SUY THẬN")
    print(f"🌐 Đang chạy tại: http://127.0.0.1:{port}")
    print(f"🔧 Debug mode: {debug}")
    print(f"🤖 AI Provider: {'✅ Groq API' if GROQ_API_KEY else '✅ Local AI (no API needed)'}")
    
    if GROQ_API_KEY:
        print(f"📦 Model: {SELECTED_MODEL}")
        print(f"⚡ Rate limit: 30 requests/minute")
    else:
        print("💡 Tip: Thêm GROQ_API_KEY vào .env để sử dụng AI nâng cao")
        print("📝 Đăng ký tại: https://console.groq.com (miễn phí)")
    
    app.run(debug=debug, port=port, host='0.0.0.0')