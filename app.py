import streamlit as st
from openai import OpenAI
import sys

# 1. 페이지 초기 설정 및 모듈 체크
if hasattr(st, "set_page_config"):
    st.set_page_config(page_title="SK shielders talk", page_icon="💬", layout="centered")
else:
    sys.exit("⚠️ 시스템 오류: Streamlit 참조 오염")

# OpenAI API 키 설정
OPENAI_API_KEY = "REMOVED_OPENAI_API_KEY" 

# 2. 세션 상태 관리
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "반가워요! 오늘 하루는 어떠셨나요? 같이 일상 이야기를 나누어 봐요!"}
    ]

# 3. 카카오톡 테마 CSS 주입
st.markdown("""
<style>
    .stChatMessage { background-color: transparent !important; border: none !important; padding: 0 !important; }
    .stChatMessage [data-testid="stChatMessageAvatar"] { display: none !important; }
    
    .chat-bubble {
        padding: 10px 14px;
        border-radius: 15px;
        max-width: 70%;
        margin-bottom: 12px;
        font-size: 15px;
        line-height: 1.4;
        word-break: break-word;
        display: inline-block;
        box-shadow: 0px 1px 2px rgba(0, 0, 0, 0.1);
    }
    
    .user-container { display: flex; justify-content: flex-end; width: 100%; }
    .user-bubble { background-color: #FEE500; color: #191919; border-top-right-radius: 2px; text-align: left; }
    
    .assistant-container { display: flex; justify-content: flex-start; width: 100%; }
    .assistant-bubble { background-color: #FFFFFF; color: #191919; border: 1px solid #E2E2E2; border-top-left-radius: 2px; text-align: left; }
</style>
""", unsafe_allow_html=True)

# 4. 사용자 인증 및 화면 분기
if not st.session_state.logged_in:
    # --- 로그인 화면 ---
    st.title("🔒 사내 민감정보 방지 시스템")
    st.subheader("Team 2 개발 전용 인증 페이지")
    
    with st.form("login_form"):
        user_id = st.text_input("사용자 ID", placeholder="아이디를 입력하세요")
        user_pw = st.text_input("비밀번호", type="password", placeholder="비밀번호를 입력하세요")
        login_button = st.form_submit_button("로그인")
        
        if login_button:
            if user_id == "rookies33" and user_pw == "shielders33":
                st.session_state.logged_in = True
                st.success("인증 성공!")
                st.rerun()
            else:
                st.error("ID 또는 비밀번호가 일치하지 않습니다.")

else:
    # --- 메인 대화 화면 ---
    col1, col2 = st.columns([8, 2])
    with col1:
        st.title("💬 SK shielders talk")
        st.caption("Authenticated Manager: Team 2")
    with col2:
        st.write("") 
        if st.button("로그아웃"):
            st.session_state.logged_in = False
            st.session_state.messages = [
                {"role": "assistant", "content": "반가워요! 오늘 하루는 어떠셨나요? 같이 일상 이야기를 나누어 봐요!"}
            ]
            st.rerun()
            
    st.write("---")
    
    # 카카오톡 스크롤 박스 생성 및 대화 내용 데이터 바인딩
    chat_html = '<div style="background-color: #BACEE0; padding: 20px; border-radius: 12px; height: 500px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; margin-bottom: 20px;">'
    
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            chat_html += f'<div class="user-container"><div class="chat-bubble user-bubble">{msg["content"]}</div></div>'
        else:
            chat_html += f'<div class="assistant-container"><div class="chat-bubble assistant-bubble">{msg["content"]}</div></div>'
            
    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)

    # 5. 사용자 채팅 입력 및 OpenAI API 연동
    if prompt := st.chat_input("메시지를 입력하세요..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        if OPENAI_API_KEY == "YOUR_OPENAI_API_KEY_HERE" or not OPENAI_API_KEY:
            gpt_response = "⚠️ 코드를 실행하기 전에 코드 내 'OPENAI_API_KEY' 변수에 실제 OpenAI API 키를 입력해 주세요!"
        else:
            try:
                client = OpenAI(api_key=OPENAI_API_KEY)
                
                # GPT-4o 기반 답변 및 응답 제약 조건 설정
                response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {
                            "role": "system", 
                            "content": (
                                "너는 다정하고 친근한 직장 동료야. 유저와 유연하게 일상 대화를 나누어줘. "
                                "단, 답변은 무조건 문맥이 통하는 완성된 문장이어야 하며, "
                                "공백 포함 최소 10자 이상, 최대 100자 이내로 짧고 간결하게 답해야 해. 이 규칙을 절대로 어기지 마."
                            )
                        },
                        *st.session_state.messages
                    ],
                    max_tokens=150,
                    temperature=0.7
                )
                gpt_response = response.choices[0].message.content
            except Exception as e:
                gpt_response = f"💡 OpenAI API 연동 실패: {str(e)}"

        st.session_state.messages.append({"role": "assistant", "content": gpt_response})
        st.rerun()