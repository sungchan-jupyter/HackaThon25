"""
간단한 멀티 에이전트 시스템용 Streamlit 앱
"""

import streamlit as st
import uuid
from datetime import datetime
from simple_agents import BaeminMultiAgent

# 페이지 설정
st.set_page_config(page_title="배민 멀티 AI 에이전트", page_icon="🍔", layout="wide")

# CSS 스타일링
st.markdown(
    """
<style>
    .main-header {
        background: linear-gradient(90deg, #ff6b6b, #feca57);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .agent-info {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #007bff;
        margin: 1rem 0;
    }
    
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        word-wrap: break-word;
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: 20%;
    }
    
    .ai-message {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        margin-right: 20%;
    }
    
    .agent-tag {
        display: inline-block;
        padding: 0.2rem 0.5rem;
        border-radius: 15px;
        font-size: 0.8rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    
    .supervisor { background: #e3f2fd; color: #1976d2; }
    .delivery { background: #e8f5e8; color: #388e3c; }
    .order { background: #fff3e0; color: #f57c00; }
    .general { background: #f3e5f5; color: #7b1fa2; }
</style>
""",
    unsafe_allow_html=True,
)

# 헤더
st.markdown(
    """
<div class="main-header">
    <h1>🍔 배민 멀티 AI 에이전트</h1>
    <p>🧠 Supervisor + 📦 Delivery + 🛒 Order + 💬 General</p>
    <p><small>스마트 라우팅으로 전문가가 직접 답변드립니다!</small></p>
</div>
""",
    unsafe_allow_html=True,
)

# 세션 상태 초기화
if "agent" not in st.session_state:
    st.session_state.agent = BaeminMultiAgent()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "routing_history" not in st.session_state:
    st.session_state.routing_history = []

# 사이드바
with st.sidebar:
    st.header("🤖 AI 에이전트 정보")

    # 에이전트 설명
    st.markdown(
        """
    <div class="agent-info">
        <h4>🧠 Supervisor Agent</h4>
        <p>질문을 분석하여 적절한 전문 에이전트로 라우팅</p>
    </div>
    
    <div class="agent-info">
        <h4>📦 Delivery Agent</h4>
        <p>배달 현황, 배송 시간, 배달원 연락처 등</p>
    </div>
    
    <div class="agent-info">
        <h4>🛒 Order Agent</h4>
        <p>주문 취소, 환불, 주문 변경 등</p>
    </div>
    
    <div class="agent-info">
        <h4>💬 General Agent</h4>
        <p>메뉴 추천, 기술 문제, 기타 문의</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # 통계
    st.header("📊 대화 통계")
    total_messages = len(st.session_state.chat_history)
    routing_stats = {}
    for route in st.session_state.routing_history:
        routing_stats[route] = routing_stats.get(route, 0) + 1

    st.metric("총 대화 수", total_messages // 2)  # 사용자 메시지 기준

    if routing_stats:
        st.write("**에이전트 사용 빈도:**")
        for agent, count in routing_stats.items():
            emoji = {"delivery": "📦", "order": "🛒", "general": "💬"}.get(agent, "🤖")
            st.write(f"{emoji} {agent}: {count}회")

    # 새 대화 시작
    if st.button("🆕 새 대화 시작", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat_history = []
        st.session_state.routing_history = []
        st.rerun()

# 메인 영역
col1, col2 = st.columns([3, 1])

with col1:
    st.header("💬 대화창")

    # 채팅 기록 표시
    if not st.session_state.chat_history:
        st.info("👋 안녕하세요! 배민 멀티 AI 에이전트입니다. 무엇을 도와드릴까요?")

    for i, message in enumerate(st.session_state.chat_history):
        timestamp = message.get("timestamp", "")

        if message["role"] == "user":
            st.markdown(
                f"""
            <div class="chat-message user-message">
                <small>👤 {timestamp}</small><br>
                {message["content"]}
            </div>
            """,
                unsafe_allow_html=True,
            )
        else:
            # AI 응답에 에이전트 태그 추가
            agent_type = message.get("agent", "unknown")
            agent_info = {
                "delivery": ("📦", "Delivery Agent", "delivery"),
                "order": ("🛒", "Order Agent", "order"),
                "general": ("💬", "General Agent", "general"),
            }.get(agent_type, ("🤖", "AI Agent", "general"))

            st.markdown(
                f"""
            <div class="chat-message ai-message">
                <div class="agent-tag {agent_info[2]}">{agent_info[0]} {agent_info[1]}</div>
                <small>{timestamp}</small><br>
                {message["content"]}
            </div>
            """,
                unsafe_allow_html=True,
            )

# 빠른 질문 버튼들
with col2:
    st.header("🚀 빠른 질문")

    quick_questions = {
        "📦 배달 관련": [
            "배송이 너무 늦어요",
            "배달 현황이 궁금해요",
            "배달원 연락처 알려주세요",
        ],
        "🛒 주문 관련": [
            "주문을 취소하고 싶어요",
            "환불 받고 싶어요",
            "주문 내역을 확인하고 싶어요",
        ],
        "💬 일반 문의": [
            "메뉴 추천해주세요",
            "앱 사용법을 알려주세요",
            "결제 문제가 있어요",
        ],
    }

    for category, questions in quick_questions.items():
        st.subheader(category)
        for question in questions:
            if st.button(question, key=f"quick_{question}", use_container_width=True):
                # 빠른 질문 처리
                with st.spinner("AI 에이전트가 처리 중..."):
                    response = st.session_state.agent.chat(
                        question, st.session_state.thread_id
                    )

                    # 라우팅 정보 추출 (콘솔 출력에서 파싱)
                    # 실제로는 agent에서 반환하도록 수정 가능
                    if "배송" in question or "배달" in question:
                        agent_type = "delivery"
                    elif "주문" in question or "취소" in question or "환불" in question:
                        agent_type = "order"
                    else:
                        agent_type = "general"

                    # 채팅 기록에 추가
                    st.session_state.chat_history.extend(
                        [
                            {
                                "role": "user",
                                "content": question,
                                "timestamp": datetime.now().strftime("%H:%M"),
                            },
                            {
                                "role": "assistant",
                                "content": response,
                                "agent": agent_type,
                                "timestamp": datetime.now().strftime("%H:%M"),
                            },
                        ]
                    )

                    st.session_state.routing_history.append(agent_type)

                st.rerun()

# 메시지 입력 (페이지 하단)
st.markdown("---")
with st.form("chat_form", clear_on_submit=True):
    col_input, col_send = st.columns([5, 1])

    with col_input:
        user_message = st.text_input(
            "메시지를 입력하세요...",
            placeholder="예: 주문을 취소하고 싶어요",
            key="user_input",
        )

    with col_send:
        send_button = st.form_submit_button("전송 🚀", use_container_width=True)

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
    with st.spinner("🧠 Supervisor가 분석 중... → 전문 에이전트 연결 중..."):
        try:
            response = st.session_state.agent.chat(
                user_message, st.session_state.thread_id
            )

            # 라우팅 정보 추정 (실제로는 agent에서 반환하도록 개선 가능)
            if any(
                word in user_message.lower()
                for word in ["배송", "배달", "늦어", "현황"]
            ):
                agent_type = "delivery"
            elif any(word in user_message.lower() for word in ["취소", "환불", "주문"]):
                agent_type = "order"
            else:
                agent_type = "general"

            # AI 응답 추가
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": response,
                    "agent": agent_type,
                    "timestamp": datetime.now().strftime("%H:%M"),
                }
            )

            st.session_state.routing_history.append(agent_type)

        except Exception as e:
            st.error(f"오류가 발생했습니다: {str(e)}")

    st.rerun()

# 푸터
st.markdown("---")
st.markdown(
    """
<div style="text-align: center; color: #6c757d; padding: 1rem;">
    <p>🍔 <strong>배민 멀티 AI 에이전트</strong> | 스마트 라우팅으로 전문가 수준 서비스</p>
    <p><small>🧠 Supervisor → 📦 Delivery | 🛒 Order | 💬 General</small></p>
</div>
""",
    unsafe_allow_html=True,
)
