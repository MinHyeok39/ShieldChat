from openai import OpenAI

# 1. 여기에 새로 받은 키를 직접 넣으세요! (따옴표 필수)
TEST_API_KEY ="REMOVED_OPENAI_API_KEY"

print("🔄 OpenAI 서버에 연결을 시도합니다...")

try:
    # 2. 클라이언트 세팅
    client = OpenAI(api_key=TEST_API_KEY)
    
    # 3. AI에게 아주 짧은 인사 건네기
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "안녕? 연결 잘 되니?"}],
        max_tokens=20
    )
    
    # 4. 성공 시 출력
    print("\n✅ [테스트 성공] API 키가 완벽하게 정상 작동합니다!")
    print(f"🤖 AI의 답변: {response.choices[0].message.content}")

except Exception as e:
    # 5. 실패 시 원인 출력
    print("\n🚨 [테스트 실패] 아래 에러 메시지를 확인해주세요.")
    print(str(e))