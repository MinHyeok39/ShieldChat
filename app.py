
import streamlit as st
import time
import os
from dotenv import load_dotenv 
from openai import OpenAI


#.env load
load_dotenv(override=True)

#사용할 Key 가져오기
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=OPENAI_API_KEY)

# 1. 페이지 설정
st.set_page_config(page_title="사내 메신저", page_icon="💬", layout="centered")


st.markdown("### 💬 사내 메신저 (대화상대: 김대리)")
st.caption("🔒 사내망 엔드포인트 보안(DLP) 실시간 작동 중")
st.divider()

# 2. 초기 대화 세팅
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "name": "김대리", "content": "대리님, 오늘 회의하신 기밀 프로젝트(A) 소스코드 파일이나 고객 DB 엑셀로 정리되셨을까요? 급해서 여기로 먼저 좀 보내주세요!"}
    ]

# 3. 대화 기록 화면에 그리기
for msg in st.session_state.messages:
    role = "assistant" if msg.get("name") == "김대리" else "user"
    with st.chat_message(role):
        if msg.get("name") == "김대리":
            st.markdown(f"**{msg['name']}**\n\n{msg['content']}")
        else:
            st.markdown(msg["content"])

# 4. 몰래 작동하는 AI 보안 검사기 (텍스트 & 파일 모두 검사)
def security_check(text="", file=None):
    # ① 텍스트 검사
    if text:
        dangerous_keywords = ["소스코드", "주민번호", "비밀번호", "첨부", "실적"]
        if any(keyword in text for keyword in dangerous_keywords):
            return False, "🚨 **[시스템 차단]** 사내 기밀 텍스트가 감지되었습니다. 메신저로 전송할 수 없습니다."
    
    # ② 파일 검사 (파일명 및 확장자 기반)
    if file:
        dangerous_file_keywords = ["db", "고객", "기밀", "소스", "password"]
        file_name_lower = file.name.lower()
        
        # 확장자가 csv나 xlsx(엑셀) 이거나, 파일명에 위험 키워드가 있는 경우 차단
        if file_name_lower.endswith(('.csv', '.xlsx')) or any(k in file_name_lower for k in dangerous_file_keywords):
            return False, f"🚨 **[파일 차단]** '{file.name}' 파일은 데이터 유출 위험(대량 정보 포함 가능성)이 있어 외부망 전송이 차단되었습니다. 공식 보안 웹하드를 이용해 주세요."
            
    return True, "통과"

# 5. 파일 첨부 UI (채팅창 위에 배치)
with st.expander("📎 파일 첨부하여 보내기"):
    uploaded_file = st.file_uploader("전송할 문서나 데이터를 업로드하세요", label_visibility="collapsed")
    if st.button("파일 전송하기", use_container_width=True) and uploaded_file:
        # 파일 보안 검사 실행
        is_safe, warning_msg = security_check(file=uploaded_file)
        
        if is_safe:
            st.session_state.messages.append({"role": "user", "content": f"📁 **[파일 전송됨]** {uploaded_file.name}"})
            st.rerun()
        else:
            st.error(warning_msg)
            st.toast("보안 정책 위반으로 파일 전송이 차단되었습니다.", icon="🚫")

# 6. 메시지 입력 및 전송 로직
if user_input := st.chat_input("김대리에게 메시지를 입력하세요..."):
    with st.chat_message("user"):
        st.markdown(user_input)
        
    # 텍스트 보안 검사 실행 (백그라운드)
    is_safe, warning_msg = security_check(text=user_input)
    
    if is_safe:
        # 보안 통과 시: 내 메시지를 공식 대화 기록에 저장
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # ====== [수정된 부분: 김대리의 진짜 대화 생성] ======
        # 1. 김대리의 페르소나(성격) 설정
        messages_for_openai = [
            {"role": "system", "content": "너는 IT 회사의 3년 차 대리 '김대리'야. 친절하고 센스 있는 직장인 말투로 대답해. 상대방이 화를 내거나 엉뚱한 소리를 하면 직장인다운 리액션(당황, 사과, 웃어넘김 등)을 보여줘."}
        ]
        
        # 2. 지금까지의 대화 맥락을 OpenAI가 이해할 수 있게 포맷 변환하여 추가
        for msg in st.session_state.messages:
            role = "assistant" if msg.get("name") == "김대리" else "user"
            messages_for_openai.append({"role": role, "content": msg["content"]})
            
       # 3. OpenAI API 호출 (타이핑 중... 로딩 효과 추가)
        with st.spinner("김대리가 입력 중입니다..."):
            try:
                response = client.chat.completions.create(  # <--- client 로 변경!
                    model="gpt-4o-mini",
                    messages=messages_for_openai
                )
                ai_reply = response.choices[0].message.content
            except Exception as e:
                # 에러가 나면 진짜 이유를 화면에 띄우도록 바꿨습니다.
                ai_reply = f"앗, 에러가 발생했습니다: {str(e)}"
        
        # 4. 김대리의 찐 답변 저장 및 화면 갱신
        st.session_state.messages.append({"role": "assistant", "name": "김대리", "content": ai_reply})
        st.rerun()
        # ===================================================
        
    else:
        # 보안 위반 시: 전송되지 않고 나한테만 경고창 띄움
        st.error(warning_msg)
        st.toast("메시지 전송이 보안 정책에 의해 차단되었습니다.", icon="🚫")