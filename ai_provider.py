# ai_provider.py
import os
import requests
import google.generativeai as genai
from typing import Optional, Dict, Any
from dotenv import load_dotenv

load_dotenv()

class AIProvider:
    """Lớp quản lý các nhà cung cấp AI khác nhau"""
    
    def __init__(self):
        self.provider = os.getenv('USE_AI_PROVIDER', 'local').lower()
        self.groq_api_key = os.getenv('GROQ_API_KEY')
        self.gemini_api_key = os.getenv('GEMINI_API_KEY')
        
    def get_advice(self, medical_data: Dict[str, Any]) -> str:
        """Lấy tư vấn từ provider được chọn"""
        
        if self.provider == 'groq' and self.groq_api_key:
            return self._get_groq_advice(medical_data)
        elif self.provider == 'gemini' and self.gemini_api_key:
            return self._get_gemini_advice(medical_data)
        else:
            return self._get_local_advice(medical_data)
    
    def _get_groq_advice(self, medical_data: Dict[str, Any]) -> str:
        """Sử dụng Groq API"""
        try:
            features_text = "\n".join([f"{k}: {v}" for k, v in medical_data['features'].items()])
            
            prompt = f"""
            Bạn là bác sĩ chuyên khoa thận tại Việt Nam.
            
            **THÔNG TIN BỆNH NHÂN:**
            {features_text}
            
            **KẾT QUẢ DỰ ĐOÁN:**
            - Mức độ nguy cơ: {medical_data['risk_level']}
            - Xác suất: {medical_data['probability']:.1%}
            
            **YÊU CẦU:**
            Hãy cung cấp tư vấn y tế bằng tiếng Việt với cấu trúc:
            1. Đánh giá tổng quan
            2. Nguyên nhân tiềm ẩn
            3. Khuyến nghị kiểm tra thêm
            4. Thay đổi lối sống
            5. Khi nào cần gặp bác sĩ
            
            Giữ câu trả lời chuyên nghiệp, dễ hiểu, dưới 250 từ.
            """
            
            response = requests.post(
                'https://api.groq.com/openai/v1/chat/completions',
                headers={
                    'Authorization': f'Bearer {self.groq_api_key}',
                    'Content-Type': 'application/json'
                },
                json={
                    'model': 'llama3-8b-8192',
                    'messages': [
                        {'role': 'system', 'content': 'Bạn là bác sĩ chuyên khoa thận giàu kinh nghiệm.'},
                        {'role': 'user', 'content': prompt}
                    ],
                    'temperature': 0.7,
                    'max_tokens': 500,
                    'top_p': 0.9
                },
                timeout=10  # Timeout 10 giây
            )
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            else:
                error_msg = f"Groq API error: {response.status_code}"
                if response.text:
                    error_msg += f" - {response.text[:100]}"
                print(error_msg)
                return self._get_local_advice(medical_data)
                
        except Exception as e:
            print(f"Groq API exception: {e}")
            return self._get_local_advice(medical_data)
    
    def _get_gemini_advice(self, medical_data: Dict[str, Any]) -> str:
        """Sử dụng Google Gemini API"""
        try:
            # Cấu hình Gemini
            genai.configure(api_key=self.gemini_api_key)
            
            model = genai.GenerativeModel('gemini-pro')
            
            features_text = "\n".join([f"{k}: {v}" for k, v in medical_data['features'].items()])
            
            prompt = f"""
            Bạn là bác sĩ chuyên khoa thận. 
            
            Bệnh nhân có chỉ số:
            {features_text}
            
            Mức độ nguy cơ: {medical_data['risk_level']}
            Xác suất: {medical_data['probability']:.1%}
            
            Hãy đưa ra tư vấn y tế bằng tiếng Việt, ngắn gọn, dễ hiểu.
            Bao gồm: đánh giá, khuyến nghị, và hướng dẫn theo dõi.
            """
            
            response = model.generate_content(prompt)
            return response.text
            
        except Exception as e:
            print(f"Gemini API exception: {e}")
            return self._get_local_advice(medical_data)
    
    def _get_local_advice(self, medical_data: Dict[str, Any]) -> str:
        """Tư vấn local fallback"""
        # Sử dụng code local advice từ trước
        risk_level = medical_data['risk_level']
        
        advice_templates = {
            'Thấp': "✅ **NGUY CƠ THẤP:** Chức năng thận trong ngưỡng an toàn. Duy trì lối sống lành mạnh, uống đủ nước, hạn chế muối, khám định kỳ 6 tháng/lần.",
            'Trung bình': "⚠️ **NGUY CƠ TRUNG BÌNH:** Có một số yếu tố cần theo dõi. Kiểm soát huyết áp, giảm muối, hạn chế thực phẩm chế biến sẵn, khám chuyên khoa thận 1 lần/năm.",
            'Cao': "🚨 **NGUY CƠ CAO:** Cần quan tâm sớm. Khám bác sĩ chuyên khoa thận ngay, kiểm soát huyết áp <130/80, hạn chế protein, tránh thuốc giảm đau NSAID.",
            'Rất cao': "🚨🚨 **NGUY CƠ RẤT CAO:** Cần can thiệp y tế khẩn cấp. Đến bệnh viện ngay, liên hệ bác sĩ chuyên khoa khẩn, có thể cần nhập viện theo dõi."
        }
        
        base_advice = advice_templates.get(risk_level, advice_templates['Trung bình'])
        
        # Thêm thông tin cá nhân hóa
        personalized = []
        features = medical_data['features']
        
        if features.get('serum_creatinine', 0) > 1.2:
            personalized.append(f"• Creatinine cao ({features['serum_creatinine']} mg/dL): Cần theo dõi chức năng thận")
        
        if features.get('egfr', 0) < 60:
            personalized.append(f"• eGFR thấp ({features['egfr']}): Cần đánh giá chuyên khoa")
        
        if features.get('blood_pressure', 0) > 140:
            personalized.append(f"• Huyết áp cao ({features['blood_pressure']} mmHg): Cần kiểm soát ngay")
        
        if personalized:
            return f"{base_advice}\n\n**LƯU Ý CÁ NHÂN:**\n" + "\n".join(personalized)
        else:
            return base_advice