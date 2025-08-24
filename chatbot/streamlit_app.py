"""
배달의민족 AI Agent Streamlit 웹 인터페이스
"""

import streamlit as st
import uuid
from datetime import datetime
from baemin_agent import BaeminAIAgent

# 페이지 설정
st.set_page_config(page_title="배달의민족 AI 어시스턴트", page_icon="🍔", layout="wide")

# CSS 스타일링
st.markdown(
    """
<style>
    .main-header {
        background: linear-gradient(90deg, #ff6b6b, #feca57);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .chat-container {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        max-height: 500px;
        overflow-y: auto;
    }
    
    .user-message {
        background-color: #007bff;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        margin-left: 20%;
        text-align: right;
    }
    
    .ai-message {
        background-color: #e9ecef;
        color: #333;
        padding: 0.5rem 1rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        margin-right: 20%;
    }
    
    .status-indicator {
        display: flex;
        align-items: center;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    
    .status-ai { background-color: #d4edda; color: #155724; }
    .status-human { background-color: #f8d7da; color: #721c24; }
    .status-processing { background-color: #d1ecf1; color: #0c5460; }
</style>
""",
    unsafe_allow_html=True,
)

# 제목
st.markdown(
    """
<div class="main-header">
    <h1>🍔 배달의민족 AI 어시스턴트</h1>
    <p>주문, 배송, 결제 등 모든 문의사항을 도와드립니다!</p>
</div>
""",
    unsafe_allow_html=True,
)

# 세션 상태 초기화
if "agent" not in st.session_state:
    st.session_state.agent = BaeminAIAgent()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "current_status" not in st.session_state:
    st.session_state.current_status = "AI 대응 중"

# 사이드바 - 상태 정보
with st.sidebar:
    st.header("📊 상담 현황")

    # 현재 상태 표시
    status_color = {
        "AI 대응 중": "status-ai",
        "상담원 연결 필요": "status-human",
        "처리 중": "status-processing",
    }

    current_color = status_color.get(
        st.session_state.current_status, "status-processing"
    )
    st.markdown(
        f"""
    <div class="status-indicator {current_color}">
        <strong>현재 상태:</strong> {st.session_state.current_status}
    </div>
    """,
        unsafe_allow_html=True,
    )

    # 대화 통계
    total_messages = len(st.session_state.chat_history)
    user_messages = len(
        [msg for msg in st.session_state.chat_history if msg["role"] == "user"]
    )

    st.metric("총 메시지", total_messages)
    st.metric("고객 메시지", user_messages)

    # 새 대화 시작 버튼
    if st.button("🆕 새 대화 시작", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat_history = []
        st.session_state.current_status = "AI 대응 중"
        st.rerun()

    # 빠른 질문 버튼들
    st.header("🚀 빠른 질문")
    quick_questions = [
        "주문을 취소하고 싶어요",
        "배송이 너무 늦어요",
        "결제가 안 되네요",
        "환불 받고 싶어요",
        "메뉴 추천해주세요",
    ]

    for question in quick_questions:
        if st.button(question, key=f"quick_{question}", use_container_width=True):
            # 빠른 질문 처리
            with st.spinner("답변 생성 중..."):
                response = st.session_state.agent.chat(
                    question, st.session_state.thread_id
                )

                # 채팅 기록에 추가
                st.session_state.chat_history.append(
                    {
                        "role": "user",
                        "content": question,
                        "timestamp": datetime.now().strftime("%H:%M"),
                    }
                )

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": response,
                        "timestamp": datetime.now().strftime("%H:%M"),
                    }
                )

            st.rerun()

# 메인 채팅 영역
col1, col2 = st.columns([3, 1])

with col1:
    st.header("💬 대화창")

    # 채팅 기록 표시
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            st.info(
                "👋 안녕하세요! 배달의민족 AI 어시스턴트입니다. 무엇을 도와드릴까요?"
            )

        for message in st.session_state.chat_history:
            timestamp = message.get("timestamp", "")

            if message["role"] == "user":
                st.markdown(
                    f"""
                <div class="user-message">
                    <small>{timestamp}</small><br>
                    {message['content']}
                </div>
                """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                <div class="ai-message">
                    <small>{timestamp}</small><br>
                    {message['content']}
                </div>
                """,
                    unsafe_allow_html=True,
                )

    # 메시지 입력
    with st.form("chat_form", clear_on_submit=True):
        col_input, col_send = st.columns([4, 1])

        with col_input:
            user_message = st.text_input(
                "메시지를 입력하세요...",
                placeholder="예: 주문을 취소하고 싶어요",
                key="user_input",
            )

        with col_send:
            send_button = st.form_submit_button("전송 📤", use_container_width=True)

    # 메시지 처리
    if send_button and user_message:
        # 사용자 메시지 추가
        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": user_message,
                "timestamp": datetime.now().strftime("%H:%M"),
            }
        )

        # AI 응답 생성
        with st.spinner("AI가 답변을 생성하고 있습니다..."):
            try:
                response = st.session_state.agent.chat(
                    user_message, st.session_state.thread_id
                )

                # 상담원 연결 여부 확인
                if "상담원과 연결" in response:
                    st.session_state.current_status = "상담원 연결 필요"

                # AI 응답 추가
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": response,
                        "timestamp": datetime.now().strftime("%H:%M"),
                    }
                )

            except Exception as e:
                st.error(f"오류가 발생했습니다: {str(e)}")

        st.rerun()

with col2:
    st.header("📈 실시간 분석")

    # 감정 분석 (모의)
    if st.session_state.chat_history:
        last_user_msg = None
        for msg in reversed(st.session_state.chat_history):
            if msg["role"] == "user":
                last_user_msg = msg["content"]
                break

        if last_user_msg:
            # 간단한 감정 분석 (실제로는 더 정교한 분석 사용)
            negative_keywords = ["화나", "짜증", "불만", "최악", "싫어"]
            positive_keywords = ["감사", "좋아", "만족", "고마워"]

            if any(keyword in last_user_msg for keyword in negative_keywords):
                sentiment = "😤 부정적"
                st.error("고객 감정이 부정적입니다. 신중한 응답이 필요합니다.")
            elif any(keyword in last_user_msg for keyword in positive_keywords):
                sentiment = "😊 긍정적"
                st.success("고객이 만족하고 있습니다!")
            else:
                sentiment = "😐 중립적"
                st.info("일반적인 문의입니다.")

    # 대화 요약
    st.subheader("🔍 대화 요약")
    if len(st.session_state.chat_history) >= 2:
        user_messages = [
            msg["content"]
            for msg in st.session_state.chat_history
            if msg["role"] == "user"
        ]

        if user_messages:
            # 최근 사용자 메시지들에서 키워드 추출
            recent_topics = []
            keywords = ["주문", "취소", "배송", "결제", "환불", "메뉴", "시간"]

            for keyword in keywords:
                if any(keyword in msg for msg in user_messages):
                    recent_topics.append(keyword)

            if recent_topics:
                st.write("**주요 주제:**", ", ".join(recent_topics))
            else:
                st.write("일반 문의")

# 푸터
st.markdown("---")
st.markdown(
    """
<div style="text-align: center; color: #6c757d;">
    <p>🍔 배달의민족 AI 어시스턴트 | 24시간 언제든지 도움을 드립니다</p>
    <p><small>복잡한 문제는 자동으로 상담원과 연결됩니다</small></p>
</div>
""",
    unsafe_allow_html=True,
)
