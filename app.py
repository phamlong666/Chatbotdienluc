# -*- coding: utf-8 -*-

import streamlit as st
import pandas as pd
import gspread
import google.generativeai as genai
from google.oauth2.service_account import Credentials

# =========================================
# 1. CẤU HÌNH TRANG (PHẢI ĐẶT ĐẦU TIÊN)
# =========================================
st.set_page_config(
    page_title="Chatbot Điện lực Định Hóa",
    page_icon="⚡",
    layout="wide"
)

# ID bảng tính So_tay_GPT_Lich_su
SPREADSHEET_ID = "13MqQzvV3Mf9bLOAXwICXclYVQ-8WnvBDPAR8VJfOGJg"

# =========================================
# 2. TỐI ƯU KẾT NỐI & CACHE TÀI NGUYÊN
# =========================================
@st.cache_resource(show_spinner=False)
def init_gsheet_client():
    """Chỉ xác thực Google 1 lần duy nhất khi khởi động server"""
    scopes = ["https://www.googleapis.com/auth/spreadsheets.readonly"]
    info = dict(st.secrets["gdrive_service_account"])
    creds = Credentials.from_service_account_info(info, scopes=scopes)
    return gspread.authorize(creds)

@st.cache_resource(show_spinner=False)
def init_gemini_model():
    """Khởi tạo sẵn model AI trên RAM"""
    genai.configure(api_key=st.secrets["gemini_api_key"])
    return genai.GenerativeModel("gemini-2.5-flash")

@st.cache_data(ttl=600, show_spinner=False)
def load_data():
    """Lưu dữ liệu trên RAM trong 10 phút (600s), không tải lại mỗi lần chat"""
    client = init_gsheet_client()
    sheet_id = st.secrets.get("spreadsheet_id", SPREADSHEET_ID)
    spreadsheet = client.open_by_key(sheet_id)
    
    data = {}
    for ws in spreadsheet.worksheets():
        records = ws.get_all_records()
        if records:
            data[ws.title] = pd.DataFrame(records)
    return data

# =========================================
# 3. HÀM TÌM KIẾM DỮ LIỆU THÔNG MINH (ĐỌC 100% SHEET)
# =========================================
def search_relevant_context(question: str, data: dict, max_rows: int = 35) -> str:
    """Lọc các dòng khớp từ khóa trên toàn bộ các sheet thay vì chỉ lấy 20 dòng đầu"""
    keywords = [w.lower() for w in question.split() if len(w) > 1]
    matched_blocks = []

    for sheet_name, df in data.items():
        # Ghép toàn bộ cột thành chuỗi để tìm kiếm nhanh
        row_texts = df.astype(str).agg(" | ".join, axis=1)
        
        # Tính điểm khớp từ khóa cho từng dòng
        scores = row_texts.apply(
            lambda text: sum(1 for kw in keywords if kw in text.lower())
        )
        
        # Lấy các dòng có điểm khớp > 0, sắp xếp từ cao xuống thấp
        top_indices = scores[scores > 0].sort_values(ascending=False).head(max_rows).index
        
        if len(top_indices) > 0:
            matched_rows = row_texts.loc[top_indices].tolist()
            block = f"=== Sheet: {sheet_name} ===\n" + "\n".join(matched_rows)
            matched_blocks.append(block)

    # Nếu không có từ khóa nào khớp trực tiếp, lấy 15 dòng đầu làm ngữ cảnh tổng quan
    if not matched_blocks:
        for sheet_name, df in data.items():
            row_texts = df.head(15).astype(str).agg(" | ".join, axis=1).tolist()
            matched_blocks.append(f"=== Sheet: {sheet_name} (Tổng quan) ===\n" + "\n".join(row_texts))

    return "\n\n".join(matched_blocks)

# =========================================
# 4. GIAO DIỆN CHÍNH & SIDEBAR
# =========================================
st.title("⚡ Chatbot Tra cứu & Phân tích - Điện lực Định Hóa")
st.caption("Trợ lý AI hỗ trợ kỹ thuật, vận hành lưới điện và nghiệp vụ nội bộ")

with st.sidebar:
    st.header("📊 Điện lực Định Hóa")
    st.info("Dữ liệu được đồng bộ tự động từ Sổ tay nghiệp vụ (Google Sheets).")
    
    if st.button("🔄 Làm mới dữ liệu ngay", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
        
    show_raw_data = st.checkbox("Hiển thị bảng dữ liệu gốc", value=False)

# Tải dữ liệu và model (chạy cực nhanh sau lần đầu tiên)
data = load_data()
model = init_gemini_model()

# Chỉ vẽ bảng dữ liệu khi người dùng chủ động tích chọn (giảm tải giao diện)
if show_raw_data:
    if not data:
        st.warning("Không tìm thấy dữ liệu trong Google Sheets.")
    else:
        for name, df in data.items():
            st.subheader(f"Sheet: {name} ({len(df)} dòng)")
            st.dataframe(df, use_container_width=True)

# =========================================
# 5. LỊCH SỬ CHAT & XỬ LÝ HỎI ĐÁP
# =========================================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Xin chào! Em là **Mắt Nâu** – Trợ lý AI của **Điện lực Định Hóa**. Anh/chị cần tra cứu thông số đường dây, trạm biến áp, công thức điện hay tài liệu nội bộ nào ạ?"
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ví dụ: Thông số đường dây 471 E6.22, TBA Chợ Chu, danh sách ATVSV...")

if question:
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    context = search_relevant_context(question, data)

    prompt = f"""
Bạn là Mắt Nâu (Brown Eyes), trợ lý AI chuyên trách nghiệp vụ của Điện lực Định Hóa (Công ty Điện lực Thái Nguyên).

Dưới đây là các dữ liệu liên quan nhất được trích xuất từ Sổ tay nghiệp vụ của đơn vị:
{context}

Câu hỏi của người dùng:
{question}

Yêu cầu trả lời:
1. Ưu tiên tuyệt đối thông tin, số liệu và đường link tài liệu có trong dữ liệu trên (giữ nguyên chính xác các đường link nếu có).
2. Trình bày ngắn gọn, rõ ràng, gạch đầu dòng dễ đọc theo văn phong ngành điện.
3. Nếu câu hỏi thuộc kiến thức chuyên ngành điện chung mà không có trong bảng dữ liệu, hãy giải đáp chính xác theo tiêu chuẩn kỹ thuật hiện hành.
"""

    with st.chat_message("assistant"):
        with st.spinner("Đang tra cứu dữ liệu..."):
            try:
                response = model.generate_content(prompt)
                answer = response.text
            except Exception as e:
                answer = f"⚠️ Lỗi khi kết nối AI: {str(e)}"
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})