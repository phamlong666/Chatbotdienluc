# -*- coding: utf-8 -*-

import re
import unicodedata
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

# Từ điển mở rộng từ viết tắt & đồng nghĩa đặc thù ngành điện
SYNONYM_MAP = {
    "tba": "tram bien ap",
    "tram bien ap": "tba",
    "dz": "duong day",
    "ddk": "duong day",
    "duong day": "dz ddk",
    "mc": "may cat",
    "may cat": "mc",
    "dcl": "dao cach ly",
    "dao cach ly": "dcl",
    "tt": "ton that",
    "ton that": "tt",
    "atvsld": "an toan ve sinh lao dong",
    "atvsv": "an toan ve sinh vien",
    "vhdn": "van hoa doanh nghiep",
    "gvnb": "giang vien noi bo",
    "khsd": "khach hang su dung dien",
    "cbnv": "can bo cong nhan vien",
}

OVERVIEW_HINTS = {
    "lich su", "thanh lap", "doi ten", "quy mo", "tong chieu dai",
    "bao nhieu tba", "bao nhieu tram", "cong to", "khach hang",
    "thuong pham", "ton that", "nhan su", "can bo", "cong nhan", "110kv"
}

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
            df = pd.DataFrame(records)
            # Chuẩn hóa tên cột bị dính khoảng trắng hoặc ký tự lạ
            df.columns = [str(c).strip() for c in df.columns]
            data[ws.title] = df
    return data

# =========================================
# 3. HÀM CHUẨN HÓA & TÌM KIẾM TẦNG 1 (GOOGLE SHEET)
# =========================================
def normalize_text(text: str) -> str:
    """Chuyển chữ thường, bỏ dấu, tách chữ-số để khớp cả 'qd1515' lẫn '1515/QĐ-NPC'"""
    text = str(text).lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d")
    # Tách ranh giới giữa chữ cái và chữ số (vd: qd1515 -> qd 1515, 110kv -> 110 kv)
    text = re.sub(r"([a-z])([0-9])", r"\1 \2", text)
    text = re.sub(r"([0-9])([a-z])", r"\1 \2", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def compact_alnum(text: str) -> str:
    """Nén toàn bộ chữ và số thành chuỗi liền nhau để khớp từ khóa viết liền như 'qd1515'"""
    return re.sub(r"[^a-z0-9]+", "", normalize_text(text))

def expand_query_tokens(question: str) -> list[str]:
    """Tách từ khóa câu hỏi và mở rộng theo từ điển viết tắt ngành điện"""
    norm_q = normalize_text(question)
    base_tokens = [tok for tok in norm_q.split() if len(tok) > 1 or tok.isdigit()]
    expanded = set(base_tokens)

    for key, val in SYNONYM_MAP.items():
        norm_key = normalize_text(key)
        if re.search(rf"\b{re.escape(norm_key)}\b", norm_q):
            expanded.update(normalize_text(val).split())

    for tok in base_tokens:
        if tok in SYNONYM_MAP:
            expanded.update(normalize_text(SYNONYM_MAP[tok]).split())

    return list(expanded)

def extract_long_unit_blocks(df: pd.DataFrame) -> list[str]:
    """Lấy các đoạn dữ liệu dài/tổng quan (như lịch sử, số liệu vận hành đơn vị) nếu có"""
    blocks = []
    for _, row in df.iterrows():
        row_str = " | ".join(str(v).strip() for v in row.values if str(v).strip())
        if len(row_str) > 300:
            blocks.append(row_str)
    return blocks

def search_relevant_context(question: str, data: dict, max_rows: int = 40) -> tuple[str, bool]:
    """
    Trả về (context_text, has_direct_sheet_match)
    Ưu tiên tuyệt đối tìm dữ liệu khớp từ Google Sheet trước.
    """
    keywords = expand_query_tokens(question)
    norm_q = normalize_text(question)
    compact_q = compact_alnum(question)
    matched_blocks = []
    has_direct_match = False

    for sheet_name, df in data.items():
        raw_rows = df.astype(str).agg(" | ".join, axis=1)
        norm_rows = raw_rows.apply(normalize_text)
        compact_rows = raw_rows.apply(compact_alnum)

        def score_row(idx: int) -> int:
            norm_txt = norm_rows.iloc[idx]
            comp_txt = compact_rows.iloc[idx]
            score = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", norm_txt))
            if len(compact_q) >= 3 and compact_q in comp_txt:
                score += 6
            if len(norm_q) >= 4 and norm_q in norm_txt:
                score += 5
            return score

        scores = pd.Series([score_row(i) for i in range(len(raw_rows))], index=raw_rows.index)
        top_indices = scores[scores > 0].sort_values(ascending=False).head(max_rows).index

        if len(top_indices) > 0:
            has_direct_match = True
            matched_rows = raw_rows.loc[top_indices].tolist()
            block = f"=== [TẦNG 1 - SHEET: {sheet_name}] ===\n" + "\n".join(matched_rows)
            matched_blocks.append(block)

    # Luôn đính kèm khối dữ liệu tổng quan/lịch sử/số liệu đơn vị khi câu hỏi có gợi ý liên quan
    if any(hint in norm_q for hint in OVERVIEW_HINTS):
        for sheet_name, df in data.items():
            long_blocks = extract_long_unit_blocks(df)
            if long_blocks:
                has_direct_match = True
                matched_blocks.append(
                    f"=== [TẦNG 1 - TỔNG QUAN & SỐ LIỆU ĐƠN VỊ ({sheet_name})] ===\n"
                    + "\n---\n".join(long_blocks[:3])
                )

    # Nếu không khớp từ khóa nào, vẫn cung cấp 15 dòng đầu để AI đối chiếu chắc chắn là không có trong Sheet
    if not matched_blocks:
        for sheet_name, df in data.items():
            preview_rows = df.head(15).astype(str).agg(" | ".join, axis=1).tolist()
            matched_blocks.append(
                f"=== [THAM KHẢO NHANH SHEET: {sheet_name}] ===\n" + "\n".join(preview_rows)
            )

    return "\n\n".join(matched_blocks), has_direct_match

def build_chat_history_text(messages: list[dict], max_turns: int = 6) -> str:
    """Lấy tối đa 6 tin nhắn gần nhất làm ngữ cảnh hội thoại"""
    recent = messages[-(max_turns + 1):-1] if len(messages) > 1 else []
    if not recent:
        return "(Chưa có lịch sử hội thoại trước đó)"

    lines = []
    for m in recent:
        role_label = "Người dùng" if m["role"] == "user" else "Mắt Nâu"
        content = m["content"]
        if len(content) > 600:
            content = content[:600] + "..."
        lines.append(f"{role_label}: {content}")
    return "\n".join(lines)

def stream_gemini_answer(model, prompt: str):
    """Generator trả lời từng phần (streaming) cho Streamlit"""
    response = model.generate_content(prompt, stream=True)
    for chunk in response:
        if getattr(chunk, "text", None):
            yield chunk.text

# =========================================
# 4. GIAO DIỆN CHÍNH & SIDEBAR
# =========================================
st.title("⚡ Chatbot Tra cứu & Phân tích - Điện lực Định Hóa")
st.caption("Trợ lý AI Mắt Nâu — Ưu tiên Tầng 1 từ Sổ tay Google Sheets, mở rộng hỗ trợ chuyên môn khi cần")

with st.sidebar:
    st.header("📊 Điện lực Định Hóa")
    st.info(
        "**Nguyên tắc trả lời:**\n"
        "- **Tầng 1 (Ưu tiên cao nhất):** Lấy trực tiếp từ Google Sheet nội bộ.\n"
        "- **Tầng 2:** Nếu không có trong Sheet, hỗ trợ giải đáp theo kiến thức chuyên ngành điện hiện hành."
    )

    if st.button("🔄 Làm mới dữ liệu ngay", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    show_raw_data = st.checkbox("Hiển thị bảng dữ liệu gốc", value=False)

data = load_data()
model = init_gemini_model()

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
            "content": (
                "Xin chào! Em là **Mắt Nâu (Brown Eyes)** – Trợ lý AI của **Điện lực Định Hóa**.\n\n"
                "Em sẽ **ưu tiên lấy thông tin từ Sổ tay Google Sheets của đơn vị (Tầng 1)** trước; "
                "nếu câu hỏi nằm ngoài dữ liệu Sheet, em sẽ hỗ trợ thêm theo kiến thức chuyên ngành điện hiện hành. "
                "Anh/chị cần tra cứu đường dây, trạm biến áp, sự cố, tài liệu/link hay nghiệp vụ nào ạ?"
            )
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ví dụ: Thông số đường dây 471 E6.22, TBA Chợ Chu, danh sách ATVSV, sự cố quá áp...")

if question:
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    context, has_direct_match = search_relevant_context(question, data)
    history_text = build_chat_history_text(st.session_state.messages)

    tier_instruction = (
        "Câu hỏi có khả năng liên quan trực tiếp đến dữ liệu nội bộ của đơn vị. "
        "Hãy ưu tiên trích xuất và trả lời chính xác theo dữ liệu Tầng 1 ở trên. "
        "Nếu có phần nào chưa nêu trong Tầng 1, hãy bổ sung thêm ở mục riêng ghi rõ là kiến thức chuyên ngành điện ngoài Sổ tay."
        if has_direct_match
        else
        "Thông tin này chưa thấy có trực tiếp trong dữ liệu Tầng 1 của Google Sheet. "
        "Hãy trả lời đầy đủ, chính xác theo kiến thức chuyên ngành kỹ thuật điện / tiêu chuẩn hiện hành (Tầng 2), "
        "và ghi chú rõ ở cuối hoặc đầu câu rằng đây là thông tin tham khảo ngoài Sổ tay Google Sheets của Điện lực Định Hóa."
    )

    prompt = f"""
Bạn là Mắt Nâu (Brown Eyes), trợ lý AI chuyên trách nghiệp vụ của Điện lực Định Hóa (Công ty Điện lực Thái Nguyên).

QUY TẮC BẮT BUỘC:
1. TẦNG 1 LÀ ƯU TIÊN SỐ 1: Mọi số liệu lưới điện, tên đường dây/TBA, máy cắt, phân tích sự cố, lịch sử/nhân sự/số liệu đơn vị và đường link có trong [DỮ LIỆU TẦNG 1] phải được ưu tiên sử dụng trung thực, không tự ý sửa đổi số liệu nội bộ.
2. Nếu trong dữ liệu có đường link (TeraBox, Google Drive, Google Sheets...), hãy trình bày rõ ràng, giữ nguyên URL chính xác; nếu một ô chứa 2 đường link dính nhau thì tách riêng từng link để dễ bấm.
3. {tier_instruction}
4. Trình bày mạch lạc, ngắn gọn, dùng gạch đầu dòng hoặc bảng khi phù hợp theo văn phong ngành điện.

Lịch sử hội thoại gần đây:
{history_text}

Dữ liệu trích xuất từ Google Sheet (Tầng 1):
{context}

Câu hỏi hiện tại:
{question}
"""

    with st.chat_message("assistant"):
        try:
            with st.spinner("Đang tra cứu dữ liệu Tầng 1..."):
                answer = st.write_stream(stream_gemini_answer(model, prompt))
        except Exception as e:
            answer = f"⚠️ Lỗi khi kết nối AI: {str(e)}"
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})