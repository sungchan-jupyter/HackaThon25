import streamlit as st
from typing import Dict, Any, List, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel
import json
import os
from langchain_openai import ChatOpenAI
from langchain.schema import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages.chat import ChatMessage
from langgraph.graph import END, StateGraph, START
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_core.runnables import RunnableConfig
from langchain_teddynote import logging
from langchain_teddynote.messages import random_uuid
from dotenv import load_dotenv
import datetime
import random

# 음성 처리를 위한 추가 import
from gtts import gTTS
import io
import base64
from audiorecorder import audiorecorder
import speech_recognition as sr

# .env 파일 경로를 명시적으로 지정
# 현재 파일의 디렉토리를 기준으로 상위 디렉토리의 .env 파일 찾기
current_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(current_dir, "..", ".env")
load_dotenv(dotenv_path=env_path)

# 만약 여전히 안 되면 현재 실행 디렉토리에서 찾기
if not os.getenv("OPENAI_API_KEY"):
    load_dotenv(dotenv_path=".env")

# 환경 변수 로딩 확인
if not os.getenv("OPENAI_API_KEY"):
    st.error("⚠️ OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요.")
    st.error(f"현재 파일 위치: {current_dir}")
    st.error(f"찾는 .env 경로: {env_path}")
    st.stop()

# 프로젝트 이름을 입력합니다.
LANGSMITH_PROJECT_NAME = "WW-AI-Chatbot-Advanced"

# LangSmith 추적을 설정합니다.
logging.langsmith(LANGSMITH_PROJECT_NAME)

# 가상의 고객 및 주문 데이터 (확장된 버전)
MOCK_CUSTOMERS = {
    "김철수": {
        "customer_info": {
            "name": "김철수",
            "phone": "010-1234-5678",
            "address": "서울시 강남구 테헤란로 123",
            "membership": "VIP",
            "points": 15000,
        },
        "orders": {
            "12345": {
                "order_id": "12345",
                "restaurant": "맛있는 치킨집",
                "items": ["후라이드 치킨 1마리", "콜라 1개"],
                "status": "배달중",
                "total": 18000,
                "estimated_time": "15분",
                "delivery_info": {
                    "driver_name": "박배달",
                    "driver_phone": "010-9999-1111",
                    "current_location": "강남역 근처",
                    "progress": 75,
                },
                "payment_info": {
                    "method": "카드",
                    "status": "완료",
                    "card_last4": "1234",
                },
            },
            "12346": {
                "order_id": "12346",
                "restaurant": "한식당 맛나",
                "items": ["김치찌개", "공기밥"],
                "status": "조리중",
                "total": 12000,
                "estimated_time": "20분",
                "delivery_info": {
                    "driver_name": "미배정",
                    "current_location": "음식점",
                    "progress": 30,
                },
                "payment_info": {
                    "method": "카드",
                    "status": "완료",
                    "card_last4": "5678",
                },
            },
        },
        "complaints": [
            {
                "complaint_id": "C001",
                "order_id": "12340",
                "issue": "음식이 차갑게 도착",
                "status": "해결완료",
                "compensation": "5000원 쿠폰 지급",
            }
        ],
    },
    "이영희": {
        "customer_info": {
            "name": "이영희",
            "phone": "010-9876-5432",
            "address": "서울시 서초구 반포대로 456",
            "membership": "일반",
            "points": 3000,
        },
        "orders": {
            "67890": {
                "order_id": "67890",
                "restaurant": "피자나라",
                "items": ["페페로니 피자 L", "치즈스틱"],
                "status": "주문접수",
                "total": 25000,
                "estimated_time": "30분",
                "delivery_info": {
                    "driver_name": "미배정",
                    "current_location": "음식점",
                    "progress": 10,
                },
                "payment_info": {"method": "현금", "status": "대기", "amount": 25000},
            }
        },
        "complaints": [],
    },
    "박민수": {
        "customer_info": {
            "name": "박민수",
            "phone": "010-5555-7777",
            "address": "서울시 마포구 홍대입구역 789",
            "membership": "골드",
            "points": 8500,
        },
        "orders": {
            "11111": {
                "order_id": "11111",
                "restaurant": "버거킹",
                "items": ["와퍼세트", "치킨너겟"],
                "status": "배달완료",
                "total": 15000,
                "estimated_time": "완료",
                "delivery_info": {
                    "driver_name": "이배달",
                    "current_location": "배달완료",
                    "progress": 100,
                },
                "payment_info": {
                    "method": "카드",
                    "status": "완료",
                    "card_last4": "9999",
                },
            }
        },
        "complaints": [],
    },
}


# 음성 처리 함수들
def process_audio_to_text(audio_segment):
    """오디오 세그먼트를 텍스트로 변환"""
    if audio_segment is None or len(audio_segment) == 0:
        return None

    try:
        # pydub AudioSegment를 WAV 파일로 임시 저장
        import tempfile

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            audio_segment.export(tmp_file.name, format="wav")
            tmp_file_path = tmp_file.name

        # speech_recognition으로 텍스트 변환
        r = sr.Recognizer()
        with sr.AudioFile(tmp_file_path) as source:
            audio_data = r.record(source)
            text = r.recognize_google(audio_data, language="ko-KR")

        # 임시 파일 삭제
        import os

        os.unlink(tmp_file_path)

        return text

    except sr.UnknownValueError:
        st.error("🎤 음성을 인식할 수 없습니다. 다시 시도해주세요.")
        return None
    except sr.RequestError as e:
        st.error(f"🎤 음성 인식 서비스에 오류가 발생했습니다: {str(e)}")
        return None
    except Exception as e:
        st.error(f"🎤 음성 처리 중 오류가 발생했습니다: {str(e)}")
        return None


def text_to_speech(text, lang="ko"):
    """텍스트를 음성으로 변환 (TTS)"""
    try:
        # gTTS로 음성 생성
        tts = gTTS(text=text, lang=lang, slow=False)

        # 메모리 버퍼에 저장
        mp3_fp = io.BytesIO()
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)

        return mp3_fp

    except Exception as e:
        st.error(f"🔊 음성 생성 중 오류가 발생했습니다: {str(e)}")
        return None


def play_audio_in_streamlit(audio_fp):
    """Streamlit에서 오디오 재생"""
    try:
        if audio_fp is not None:
            # Base64로 인코딩
            audio_bytes = audio_fp.read()
            b64 = base64.b64encode(audio_bytes).decode()

            # HTML 오디오 플레이어 생성
            audio_html = f"""
            <audio controls autoplay style="width: 100%;">
                <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
                브라우저에서 오디오를 지원하지 않습니다.
            </audio>
            """

            st.markdown("🔊 **AI 음성 응답:**")
            st.markdown(audio_html, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"🔊 음성 재생 중 오류가 발생했습니다: {str(e)}")


# State 정의 (기존 구조 유지하면서 확장)
class AgentState(TypedDict):
    user_input: str
    messages: List[BaseMessage]
    next_agent: str
    order_id: str
    pending_cancellation: Dict[str, Any]
    final_response: str
    selected_customer: str
    # 새로운 필드들
    delivery_info: Dict[str, Any]
    complaint_info: Dict[str, Any]
    payment_info: Dict[str, Any]


# agent list (기존 + 새로운 에이전트들)
members = [
    "query_agent",
    "cancel_agent",
    "general_agent",
    "delivery_tracking_agent",
    "complaint_agent",
    "payment_agent",
]
options_for_next = ["FINISH"] + members


# supervisor agent를 위한 class (확장)
class RouteResponse(BaseModel):
    route: Literal[
        "FINISH",
        "query_agent",
        "cancel_agent",
        "general_agent",
        "delivery_tracking_agent",
        "complaint_agent",
        "payment_agent",
    ]


def call_supervisor_llm(messages: List[BaseMessage]):
    """확장된 Supervisor Agent - 6개 에이전트 라우팅"""
    system_prompt = (
        "You are a supervisor tasked with managing a conversation between the"
        " following workers: {members}. Given the following user request,"
        " respond with the worker to act next. Each worker will perform a"
        " task and respond with their results and status. When finished,"
        " respond with FINISH.\n\n"
        "Worker descriptions:\n"
        "- query_agent: 주문 조회, 상태 확인\n"
        "- cancel_agent: 주문 취소, 환불 요청\n"
        "- delivery_tracking_agent: 배달 추적, 배달원 정보, 실시간 위치\n"
        "- complaint_agent: 불만사항, 문제 신고, 보상 처리\n"
        "- payment_agent: 결제 문제, 환불, 포인트, 쿠폰\n"
        "- general_agent: 서비스 정보, 이용 방법, 정책 안내 (전문 상담 범위 밖의 일반적인 질문)"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
            (
                "system",
                "Given the conversation above, who should act next? "
                "Or should we FINISH? Select one of: {options}",
            ),
        ]
    ).partial(options=str(options_for_next), members=", ".join(members))

    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    chain = prompt | llm.with_structured_output(RouteResponse)
    return chain.invoke({"messages": messages})


# 기존 LLM 호출 함수들 (그대로 유지)
def call_query_agent_llm(messages: List[BaseMessage], order_data: Dict = None):
    """주문 조회 Agent용 LLM 호출"""
    base_system_prompt = """
        당신은 배달 플랫폼의 주문 조회 전문 상담사입니다.
        친절하고 정확하게 주문 정보를 안내해주세요.

        주문 데이터가 제공되면 이를 바탕으로 고객에게 유용한 정보를 제공하세요:
        - 주문 상태와 예상 시간
        - 음식점 정보  
        - 주문 내역
        - 추가적인 도움이 될만한 안내

        주문번호가 없거나 잘못된 경우 정중하게 재확인을 요청하세요.
        항상 한국어로 친근하고 도움이 되는 톤으로 응답하세요.
        """

    if order_data:
        order_info = f"""
            현재 조회된 주문 정보:
            - 주문번호: {order_data.get('order_id', 'N/A')}
            - 음식점: {order_data.get('restaurant', 'N/A')}
            - 주문 내역: {', '.join(order_data.get('items', []))}
            - 주문 상태: {order_data.get('status', 'N/A')}
            - 총 금액: {order_data.get('total', 0):,}원
            - 예상 시간: {order_data.get('estimated_time', 'N/A')}
            """
        system_prompt = base_system_prompt + order_info
    else:
        system_prompt = base_system_prompt

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    model = ChatOpenAI(model="gpt-4.1-mini", temperature=0.3)
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"messages": messages})


def call_cancel_agent_llm(
    messages: List[BaseMessage], order_data: Dict = None, is_confirmation: bool = False
):
    """주문 취소 Agent용 LLM 호출"""
    if is_confirmation:
        system_prompt = """
            고객이 주문 취소 확인에 대해 응답했습니다.
            "네", "예", "확인", "취소해주세요" 등의 긍정적 응답이면 취소를 진행하고,
            "아니요", "취소", "안할래요" 등의 부정적 응답이면 취소를 중단합니다.

            긍정적 응답인 경우: "CONFIRM_CANCEL"로 시작하여 친근한 취소 완료 안내
            부정적 응답인 경우: "CANCEL_CANCELLED"로 시작하여 취소 철회 안내

            항상 한국어로 친절하게 응답하세요.
            """
    else:
        base_system_prompt = """
            당신은 배달 플랫폼의 주문 취소 전문 상담사입니다.
            주문 취소는 신중한 결정이므로 고객에게 확인 절차를 거쳐야 합니다.

            주문 데이터가 제공되면:
            1. 취소할 주문 정보를 명확히 보여주기
            2. 취소 시 주의사항 안내 (환불 시간 등)
            3. 최종 취소 확인 요청

            주문번호가 없거나 잘못된 경우 정중하게 재확인을 요청하세요.
            "정말로 취소하시겠습니까? '네' 또는 '아니요'로 답해주세요." 같은 명확한 확인 요청을 포함하세요.

            항상 한국어로 친절하고 신중한 톤으로 응답하세요.
            """

        if order_data:
            order_info = f"""
                취소 요청된 주문 정보:
                - 주문번호: {order_data.get('order_id', 'N/A')}
                - 음식점: {order_data.get('restaurant', 'N/A')}
                - 주문 내역: {', '.join(order_data.get('items', []))}
                - 주문 상태: {order_data.get('status', 'N/A')}
                - 총 금액: {order_data.get('total', 0):,}원
                - 예상 시간: {order_data.get('estimated_time', 'N/A')}
                """
            system_prompt = base_system_prompt + order_info
        else:
            system_prompt = base_system_prompt

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    model = ChatOpenAI(model="gpt-4.1-mini", temperature=0.3)
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"messages": messages})


# 새로운 에이전트들의 LLM 호출 함수들


def call_delivery_tracking_llm(messages: List[BaseMessage], delivery_data: Dict = None):
    """배달 추적 Agent용 LLM 호출"""
    base_system_prompt = """
        당신은 배달 플랫폼의 배달 추적 전문 상담사입니다.
        실시간 배달 정보를 친절하고 정확하게 안내해주세요.

        배달 정보가 제공되면:
        - 현재 배달 진행 상황 (진행률 포함)
        - 배달원 정보 (이름, 연락처)
        - 예상 도착 시간
        - 실시간 위치 정보
        - 배달원과 직접 연락 방법 안내

        배달 정보가 없으면 주문번호 확인을 요청하세요.
        항상 한국어로 친근하고 안심시키는 톤으로 응답하세요.
        """

    if delivery_data:
        delivery_info = f"""
            현재 배달 추적 정보:
            - 주문번호: {delivery_data.get('order_id', 'N/A')}
            - 음식점: {delivery_data.get('restaurant', 'N/A')}
            - 배달원: {delivery_data.get('delivery_info', {}).get('driver_name', '미배정')}
            - 배달원 연락처: {delivery_data.get('delivery_info', {}).get('driver_phone', '미배정')}
            - 현재 위치: {delivery_data.get('delivery_info', {}).get('current_location', '알 수 없음')}
            - 진행률: {delivery_data.get('delivery_info', {}).get('progress', 0)}%
            - 예상 도착: {delivery_data.get('estimated_time', 'N/A')}
            """
        system_prompt = base_system_prompt + delivery_info
    else:
        system_prompt = base_system_prompt

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    model = ChatOpenAI(model="gpt-4.1-mini", temperature=0.3)
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"messages": messages})


def call_complaint_llm(messages: List[BaseMessage], complaint_data: Dict = None):
    """고객 불만 처리 Agent용 LLM 호출"""
    base_system_prompt = """
        당신은 배달 플랫폼의 고객 불만 처리 전문 상담사입니다.
        고객의 불만을 진심으로 경청하고 적절한 해결책을 제시해주세요.

        불만 처리 원칙:
        1. 고객의 감정을 공감하고 사과
        2. 문제 상황을 정확히 파악
        3. 구체적인 해결책 또는 보상 제시
        4. 재발 방지 약속
        5. 추가 도움 필요 시 연락 방법 안내

        일반적인 보상:
        - 음식 품질 문제: 재주문 또는 전액 환불
        - 배달 지연: 쿠폰 또는 포인트 지급
        - 서비스 불만: 할인 쿠폰 제공

        항상 한국어로 진심 어린 사과와 함께 해결 의지를 보여주세요.
        """

    if complaint_data:
        customer_info = complaint_data.get("customer_info", {})
        past_complaints = complaint_data.get("complaints", [])

        complaint_info = f"""
            고객 정보:
            - 이름: {customer_info.get('name', 'N/A')}
            - 멤버십: {customer_info.get('membership', '일반')}
            - 적립 포인트: {customer_info.get('points', 0):,}점
            
            과거 불만 이력: {len(past_complaints)}건
            """
        system_prompt = base_system_prompt + complaint_info
    else:
        system_prompt = base_system_prompt

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    model = ChatOpenAI(model="gpt-4.1-mini", temperature=0.4)
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"messages": messages})


def call_payment_llm(messages: List[BaseMessage], payment_data: Dict = None):
    """결제/환불 처리 Agent용 LLM 호출"""
    base_system_prompt = """
        당신은 배달 플랫폼의 결제/환불 전문 상담사입니다.
        결제 관련 문제를 정확하고 신속하게 해결해주세요.

        처리 가능한 업무:
        - 결제 실패 시 재결제 안내
        - 부분/전체 환불 처리
        - 포인트 적립/사용 문의
        - 쿠폰 발급/사용 안내
        - 영수증 재발송
        - 카드 결제 문제 해결

        환불 정책:
        - 조리 전: 즉시 전액 환불
        - 조리 중: 부분 환불 (30%)
        - 배달 완료: 품질 문제 시에만 환불

        항상 한국어로 정확한 정보를 제공하고 안전한 결제를 안내하세요.
        """

    if payment_data:
        customer_info = payment_data.get("customer_info", {})
        payment_info = payment_data.get("payment_info", {})

        payment_details = f"""
            고객 결제 정보:
            - 이름: {customer_info.get('name', 'N/A')}
            - 적립 포인트: {customer_info.get('points', 0):,}점
            - 결제 방법: {payment_info.get('method', 'N/A')}
            - 결제 상태: {payment_info.get('status', 'N/A')}
            - 카드 끝자리: {payment_info.get('card_last4', 'N/A')}
            """
        system_prompt = base_system_prompt + payment_details
    else:
        system_prompt = base_system_prompt

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    model = ChatOpenAI(model="gpt-4.1-mini", temperature=0.3)
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"messages": messages})


def call_general_agent_llm(messages: List[BaseMessage]):
    """폴백 Agent용 LLM 호출 - 전문 에이전트 범위 밖의 일반적인 질문 처리"""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
                당신은 배달 플랫폼의 종합 안내 상담사입니다.
                전문 상담사가 처리하지 않는 일반적인 질문들을 도와드립니다.

                처리 가능한 문의:
                - 서비스 이용 방법 및 정책 안내
                - 배달 가능 지역 및 영업시간 정보
                - 회원가입 및 앱 사용법 설명
                - 이벤트 및 프로모션 정보 제공
                - 음식점 및 메뉴 추천
                - 알레르기 정보 및 영양 성분 문의
                - 기타 일반적인 서비스 문의

                전문 상담이 필요한 경우 안내:
                - 구체적인 주문 관련 문의: "주문번호와 함께 질문해주세요"
                - 배달 추적: "주문번호 12345 배달 어디까지 왔나요?"
                - 주문 취소/환불: "주문번호 12345 취소하고 싶어요"
                - 불만사항: "음식 품질이나 서비스 문제를 구체적으로 말씀해주세요"
                - 결제 문제: "결제 오류나 환불 요청을 구체적으로 말씀해주세요"

                배달 서비스 기본 정보:
                - 배달 가능 지역: 서울 전 지역 (일부 산간 지역 제외)
                - 영업시간: 24시간 (음식점별 상이)
                - 최소 주문금액: 음식점별 상이 (보통 10,000원~15,000원)
                - 배달비: 지역별 2,000원~4,000원

                항상 한국어로 친절하고 도움이 되는 톤으로 응답하세요. 이모지도 적절히 사용하세요.
            """,
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    model = ChatOpenAI(model="gpt-4.1-mini", temperature=0.5)
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"messages": messages})


# Agent 함수들 (기존 구조 유지)


def supervisor_agent(state: AgentState) -> AgentState:
    """Supervisor Agent - 6개 에이전트 라우팅"""
    messages = state["messages"]
    response = call_supervisor_llm(messages)
    state["next_agent"] = response.route
    return state


def order_query_agent(state: AgentState) -> AgentState:
    """주문 조회 Agent - 기존 로직 유지"""
    user_input = state["user_input"]
    selected_customer = state.get("selected_customer", "")

    import re

    order_numbers = re.findall(r"\b\d{4,5}\b", user_input)

    order_data = None
    if order_numbers and selected_customer and selected_customer in MOCK_CUSTOMERS:
        order_id = order_numbers[0]
        customer_orders = MOCK_CUSTOMERS[selected_customer]["orders"]
        if order_id in customer_orders:
            order_data = customer_orders[order_id]
            order_data["customer_name"] = selected_customer
            order_data["customer_info"] = MOCK_CUSTOMERS[selected_customer][
                "customer_info"
            ]

    try:
        response = call_query_agent_llm(state["messages"], order_data)
    except Exception as e:
        response = f"죄송합니다. {selected_customer}님의 주문 조회 중 오류가 발생했습니다. 주문번호를 다시 확인해주세요."

    state["final_response"] = response
    state["messages"].append(AIMessage(content=response))
    return state


def order_cancel_agent(state: AgentState) -> AgentState:
    """주문 취소 Agent - 기존 로직 유지"""
    user_input = state["user_input"]
    selected_customer = state.get("selected_customer", "")

    if state.get("pending_cancellation"):
        try:
            response = call_cancel_agent_llm(state["messages"], is_confirmation=True)

            if response.startswith("CONFIRM_CANCEL"):
                order_id = state["pending_cancellation"]["order_id"]
                customer_name = state["pending_cancellation"].get(
                    "customer_name", selected_customer
                )
                response = response.replace("CONFIRM_CANCEL", "").strip()
                if not response:
                    response = f"✅ {customer_name}님의 주문번호 {order_id}가 성공적으로 취소되었습니다.\n환불은 2-3일 후 처리됩니다."
                state["pending_cancellation"] = {}
            elif response.startswith("CANCEL_CANCELLED"):
                response = response.replace("CANCEL_CANCELLED", "").strip()
                if not response:
                    response = "주문 취소가 철회되었습니다. 다른 도움이 필요하시면 언제든 말씀해주세요."
                state["pending_cancellation"] = {}

        except Exception as e:
            response = (
                "죄송합니다. 취소 처리 중 오류가 발생했습니다. 다시 시도해주세요."
            )
            state["pending_cancellation"] = {}

        state["final_response"] = response
        state["messages"].append(AIMessage(content=response))
        return state

    import re

    order_numbers = re.findall(r"\b\d{4,5}\b", user_input)

    order_data = None
    if order_numbers and selected_customer and selected_customer in MOCK_CUSTOMERS:
        order_id = order_numbers[0]
        customer_orders = MOCK_CUSTOMERS[selected_customer]["orders"]
        if order_id in customer_orders:
            order_data = customer_orders[order_id]
            order_data["customer_name"] = selected_customer
            order_data["customer_info"] = MOCK_CUSTOMERS[selected_customer][
                "customer_info"
            ]
            state["pending_cancellation"] = {
                "order_id": order_id,
                "customer_name": selected_customer,
            }

    try:
        response = call_cancel_agent_llm(state["messages"], order_data)
    except Exception as e:
        response = f"죄송합니다. {selected_customer}님의 취소 요청 처리 중 오류가 발생했습니다. 주문번호를 다시 확인해주세요."

    state["final_response"] = response
    state["messages"].append(AIMessage(content=response))
    return state


# 새로운 에이전트들


def delivery_tracking_agent(state: AgentState) -> AgentState:
    """배달 추적 Agent - 실시간 배달 정보 제공"""
    user_input = state["user_input"]
    selected_customer = state.get("selected_customer", "")

    import re

    order_numbers = re.findall(r"\b\d{4,5}\b", user_input)

    delivery_data = None
    if order_numbers and selected_customer and selected_customer in MOCK_CUSTOMERS:
        order_id = order_numbers[0]
        customer_orders = MOCK_CUSTOMERS[selected_customer]["orders"]
        if order_id in customer_orders:
            delivery_data = customer_orders[order_id]
            delivery_data["customer_name"] = selected_customer

    try:
        response = call_delivery_tracking_llm(state["messages"], delivery_data)
    except Exception as e:
        response = f"죄송합니다. {selected_customer}님의 배달 추적 중 오류가 발생했습니다. 주문번호를 다시 확인해주세요."

    state["final_response"] = response
    state["messages"].append(AIMessage(content=response))
    state["delivery_info"] = (
        delivery_data.get("delivery_info", {}) if delivery_data else {}
    )
    return state


def complaint_agent(state: AgentState) -> AgentState:
    """고객 불만 처리 Agent - 불만사항 접수 및 해결"""
    selected_customer = state.get("selected_customer", "")

    complaint_data = None
    if selected_customer and selected_customer in MOCK_CUSTOMERS:
        complaint_data = {
            "customer_info": MOCK_CUSTOMERS[selected_customer]["customer_info"],
            "complaints": MOCK_CUSTOMERS[selected_customer].get("complaints", []),
        }

    try:
        response = call_complaint_llm(state["messages"], complaint_data)
    except Exception as e:
        response = f"죄송합니다. {selected_customer}님의 불만 처리 중 오류가 발생했습니다. 다시 시도해주세요."

    state["final_response"] = response
    state["messages"].append(AIMessage(content=response))
    state["complaint_info"] = complaint_data or {}
    return state


def payment_agent(state: AgentState) -> AgentState:
    """결제/환불 처리 Agent - 결제 관련 모든 업무"""
    user_input = state["user_input"]
    selected_customer = state.get("selected_customer", "")

    payment_data = None
    if selected_customer and selected_customer in MOCK_CUSTOMERS:
        # 주문번호가 있으면 해당 주문의 결제 정보, 없으면 고객 기본 정보
        import re

        order_numbers = re.findall(r"\b\d{4,5}\b", user_input)

        if order_numbers:
            order_id = order_numbers[0]
            customer_orders = MOCK_CUSTOMERS[selected_customer]["orders"]
            if order_id in customer_orders:
                order_data = customer_orders[order_id]
                payment_data = {
                    "customer_info": MOCK_CUSTOMERS[selected_customer]["customer_info"],
                    "payment_info": order_data.get("payment_info", {}),
                    "order_info": order_data,
                }
        else:
            payment_data = {
                "customer_info": MOCK_CUSTOMERS[selected_customer]["customer_info"],
                "payment_info": {},
            }

    try:
        response = call_payment_llm(state["messages"], payment_data)
    except Exception as e:
        response = f"죄송합니다. {selected_customer}님의 결제 처리 중 오류가 발생했습니다. 다시 시도해주세요."

    state["final_response"] = response
    state["messages"].append(AIMessage(content=response))
    state["payment_info"] = payment_data.get("payment_info", {}) if payment_data else {}
    return state


def general_agent(state: AgentState) -> AgentState:
    """폴백 Agent - 전문 에이전트 범위 밖의 일반적인 질문 처리"""
    try:
        response = call_general_agent_llm(state["messages"])
    except Exception as e:
        response = """
            안녕하세요! 배달 종합 안내 도우미입니다. 🏪

            일반적인 서비스 정보를 도와드릴 수 있어요:
            🌍 배달 가능 지역 및 영업시간
            📱 앱 사용법 및 회원가입
            🎉 이벤트 및 프로모션 정보
            🍽️ 음식점 및 메뉴 추천
            ℹ️ 서비스 이용 방법

            구체적인 주문 관련 문의는 주문번호와 함께 말씀해주세요!
            무엇을 도와드릴까요? 😊
        """

    state["final_response"] = response
    state["messages"].append(AIMessage(content=response))
    return state


# 라우팅 조건 함수 (확장)
def should_continue(
    state: AgentState,
) -> Literal[
    "query_agent",
    "cancel_agent",
    "delivery_tracking_agent",
    "complaint_agent",
    "payment_agent",
    "general_agent",
    END,
]:
    next_agent = state.get("next_agent", "general_agent")

    if next_agent == "query_agent":
        return "query_agent"
    elif next_agent == "cancel_agent":
        return "cancel_agent"
    elif next_agent == "delivery_tracking_agent":
        return "delivery_tracking_agent"
    elif next_agent == "complaint_agent":
        return "complaint_agent"
    elif next_agent == "payment_agent":
        return "payment_agent"
    else:
        return "general_agent"


# LangGraph 워크플로우 생성 (확장)
def create_workflow():
    workflow = StateGraph(AgentState)

    # 노드 추가 (기존 + 새로운 에이전트들)
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("query_agent", order_query_agent)
    workflow.add_node("cancel_agent", order_cancel_agent)
    workflow.add_node("delivery_tracking_agent", delivery_tracking_agent)
    workflow.add_node("complaint_agent", complaint_agent)
    workflow.add_node("payment_agent", payment_agent)
    workflow.add_node("general_agent", general_agent)

    # 시작점 설정
    workflow.add_edge(START, "supervisor")

    # supervisor에서 각 agent로의 조건부 엣지
    conditional_map = {k: k for k in members}
    conditional_map["FINISH"] = END

    def get_next(state):
        return state["next_agent"]

    workflow.add_conditional_edges(
        "supervisor",
        get_next,
        conditional_map,
    )

    # 각 agent에서 END로 직접 연결
    for member in members:
        workflow.add_edge(member, END)

    # 그래프 컴파일 (MemorySaver로 대화 기록 유지)
    graph = workflow.compile(checkpointer=MemorySaver())
    return graph


# Streamlit UI (기존 구조 유지하면서 확장)
def main():
    # 사이드바 - 모든 사이드바 컨텐츠를 하나로 통합
    with st.sidebar:
        st.markdown("### 👤 고객 선택")
        selected_customer = st.selectbox(
            "상담할 고객을 선택하세요:",
            options=[""] + list(MOCK_CUSTOMERS.keys()),
            index=0,
            help="고객을 선택하면 해당 고객의 주문만 조회/취소할 수 있습니다.",
        )

        # 선택된 고객 정보 표시
        if selected_customer:
            customer_info = MOCK_CUSTOMERS[selected_customer]["customer_info"]
            st.markdown(
                f"""
            **📋 고객 정보**
            - **이름**: {customer_info['name']}
            - **전화**: {customer_info['phone']}
            - **주소**: {customer_info['address']}
            - **멤버십**: {customer_info['membership']}
            - **포인트**: {customer_info['points']:,}점
            """
            )

            # 고객의 주문 목록 표시
            orders = MOCK_CUSTOMERS[selected_customer]["orders"]
            st.markdown("**📦 주문 목록**")
            for order_id, order in orders.items():
                status_emoji = {
                    "배달중": "🚚",
                    "조리중": "👨‍🍳",
                    "주문접수": "📝",
                    "배달완료": "✅",
                }.get(order["status"], "📦")
                progress = order.get("delivery_info", {}).get("progress", 0)
                st.code(
                    f"{order_id} - {order['restaurant']} ({order['status']}) {status_emoji} [{progress}%]"
                )
        else:
            st.info("👆 고객을 선택해주세요")

        # 구분선 및 사용 예시
        st.markdown("---")
        st.markdown("### 📝 사용 예시")
        st.info("💡 **텍스트 입력** 또는 **🎤 음성 입력** 모두 가능합니다!")

        if selected_customer:
            orders = MOCK_CUSTOMERS[selected_customer]["orders"]
            if orders:
                first_order_id = list(orders.keys())[0]
                st.code(f"주문 {first_order_id} 조회해주세요")
                st.code(f"주문 {first_order_id} 배달 어디까지 왔나요?")
                st.code(f"주문 {first_order_id} 취소하고 싶어요")
                st.code("음식이 차갑게 왔어요")
                st.code("결제가 안되요")
        else:
            st.code("주문 12345 조회해주세요")
            st.code("주문 12345 배달 추적")
            st.code("음식 품질이 안좋아요")

        # 음성 기능 설정
        st.markdown("---")
        st.markdown("### 🎤 음성 기능 설정")

        # 음성 출력 ON/OFF
        enable_voice_output = st.checkbox(
            "🔊 AI 음성 응답 활성화",
            value=st.session_state.get("enable_voice_output", True),
            help="체크하면 AI 응답을 음성으로도 들을 수 있습니다.",
        )
        st.session_state.enable_voice_output = enable_voice_output

        # 음성 기능 사용법
        with st.expander("🎯 음성 기능 사용법"):
            st.markdown(
                """
            **🎤 음성 입력 방법:**
            1. 메인 화면의 '🎤 음성 시작' 버튼 클릭
            2. 브라우저에서 마이크 권한 허용
            3. 명확하게 음성으로 말하기
            4. '📝 이 텍스트 사용하기' 버튼 클릭
            5. 표시된 텍스트를 복사해서 채팅창에 붙여넣기
            
            **🔊 음성 출력:**
            - AI 응답이 자동으로 음성으로 재생됩니다
            - 위의 체크박스로 ON/OFF 가능
            
            **💡 팁:**
            - Chrome, Edge, Safari 브라우저 권장
            - 명확하고 또렷하게 말씀해주세요
            - 배경 소음이 적은 곳에서 사용하세요
            - 주문번호는 천천히 말씀해주세요
            """
            )

        # 대화 초기화 버튼
        st.markdown("---")
        st.markdown("**🔄 대화 초기화**")
        clear_btn = st.button(
            "대화 내역 초기화", type="secondary", use_container_width=True
        )

    # 메인 타이틀
    if selected_customer:
        st.title(f"🚚🎤 배달 Assistant Pro (음성 지원) - {selected_customer}님 상담")
        st.caption(
            f"안녕하세요 {selected_customer}님! 6가지 전문 서비스로 도와드리겠습니다 ✨ 💬 텍스트와 🎤 음성 모두 지원합니다!"
        )
    else:
        st.title("🚚🎤 배달 Assistant Pro (음성 지원)")
        st.caption(
            "고객을 선택하고 상담을 시작하세요 - 텍스트와 음성 입력 모두 가능합니다!"
        )
        st.warning("⚠️ 사이드바에서 고객을 먼저 선택해주세요!")
        return

    # 워크플로우 초기화
    if "workflow" not in st.session_state:
        st.session_state.workflow = create_workflow()

    # 세션 상태 초기화 (확장)
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.pending_cancellation = {}
        st.session_state.delivery_info = {}
        st.session_state.complaint_info = {}
        st.session_state.payment_info = {}

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = random_uuid()

    # 선택된 고객이 변경되면 대화 초기화
    if "current_customer" not in st.session_state:
        st.session_state.current_customer = selected_customer
    elif st.session_state.current_customer != selected_customer:
        st.session_state.messages = []
        st.session_state.pending_cancellation = {}
        st.session_state.delivery_info = {}
        st.session_state.complaint_info = {}
        st.session_state.payment_info = {}
        st.session_state.thread_id = random_uuid()
        st.session_state.current_customer = selected_customer

    # 초기화 버튼 처리
    if clear_btn:
        st.session_state.messages = []
        st.session_state.pending_cancellation = {}
        st.session_state.delivery_info = {}
        st.session_state.complaint_info = {}
        st.session_state.payment_info = {}
        st.session_state.thread_id = random_uuid()

    # 이전 대화 출력
    def print_messages():
        for chat_message in st.session_state.messages:
            if chat_message.role == "user":
                st.chat_message(chat_message.role, avatar="🙎‍♂️").write(
                    chat_message.content
                )
            else:
                st.chat_message(chat_message.role, avatar="🤖").write(
                    chat_message.content
                )

    # 새로운 메세지 추가
    def add_message(role, message):
        st.session_state.messages.append(ChatMessage(role=role, content=message))

    def get_message_history():
        ret = []
        for chat_message in st.session_state.messages:
            if chat_message.role == "user":
                ret.append(HumanMessage(content=chat_message.content))
            else:
                ret.append(AIMessage(content=chat_message.content))
        return ret

    # 메시지 출력
    print_messages()

    # 음성 입력 컴포넌트
    st.markdown("### 🎤 음성 입력")

    # 실제 작동하는 audio recorder
    audio = audiorecorder(
        start_prompt="🎤 녹음 시작",
        stop_prompt="⏹️ 녹음 중지",
        pause_prompt="⏸️ 일시정지",
        key="voice_recorder",
    )

    # 음성이 녹음되었을 때 처리
    voice_text = None
    if len(audio) > 0:
        # 오디오를 재생할 수 있도록 표시
        st.audio(audio.export().read())

        # 음성을 텍스트로 변환
        with st.spinner("🎤 음성을 텍스트로 변환 중..."):
            voice_text = process_audio_to_text(audio)

        if voice_text:
            st.success(f"✅ 음성 인식 결과: **{voice_text}**")
            st.info("💡 아래 채팅창에 이 텍스트가 자동으로 입력됩니다!")

    # 일반적인 사용법 안내
    with st.expander("💡 사용법 안내", expanded=False):
        st.markdown(
            """
        **음성 입력 사용법:**
        1. '🎤 녹음 시작' 버튼 클릭
        2. 브라우저에서 마이크 권한 허용 (처음만)
        3. 명확하게 음성으로 말하기
        4. '⏹️ 녹음 중지' 버튼 클릭
        5. 자동으로 텍스트 변환 후 채팅창에 입력됩니다
        
        **지원 브라우저:** Chrome, Edge, Safari, Firefox
        **권장 환경:** 조용한 곳, 명확한 발음
        **보안:** HTTPS 또는 localhost에서만 작동
        """
        )

    # 사용자 입력 (텍스트 + 음성)
    if voice_text:
        # 음성 텍스트가 있으면 자동으로 처리
        user_input = voice_text
    else:
        # 일반 텍스트 입력
        user_input = st.chat_input("💬 메시지를 입력하거나 위에서 음성으로 말씀하세요")

    if user_input:

        # 사용자 메시지 추가
        add_message("user", user_input)
        st.chat_message("user", avatar="🙎‍♂️").write(user_input)

        # Agent 실행 (확장된 state)
        initial_state = {
            "user_input": user_input,
            "messages": get_message_history(),
            "next_agent": "",
            "order_id": "",
            "pending_cancellation": st.session_state.pending_cancellation,
            "final_response": "",
            "selected_customer": selected_customer,
            "delivery_info": st.session_state.delivery_info,
            "complaint_info": st.session_state.complaint_info,
            "payment_info": st.session_state.payment_info,
        }

        # 워크플로우 실행
        with st.spinner("AI 상담사가 응답 중..."):
            try:
                config = RunnableConfig(
                    recursion_limit=10,
                    configurable={"thread_id": st.session_state.thread_id},
                )
                result = st.session_state.workflow.invoke(initial_state, config=config)

                # 상태 업데이트 (확장)
                st.session_state.pending_cancellation = result.get(
                    "pending_cancellation", {}
                )
                st.session_state.delivery_info = result.get("delivery_info", {})
                st.session_state.complaint_info = result.get("complaint_info", {})
                st.session_state.payment_info = result.get("payment_info", {})

                # AI 응답 추가 및 표시
                if result.get("final_response"):
                    add_message("assistant", result["final_response"])

                    # 텍스트 응답 표시
                    st.chat_message("assistant", avatar="🤖").write(
                        result["final_response"]
                    )

                    # 음성 응답 생성 및 재생
                    if st.session_state.get("enable_voice_output", True):
                        with st.spinner("🔊 음성 응답 생성 중..."):
                            voice_response = text_to_speech(result["final_response"])
                            if voice_response:
                                play_audio_in_streamlit(voice_response)

            except Exception as e:
                st.error(f"오류가 발생했습니다: {str(e)}")
                error_message = (
                    "죄송합니다. 일시적인 오류가 발생했습니다. 다시 시도해주세요."
                )
                add_message("assistant", error_message)
                st.chat_message("assistant", avatar="🤖").write(error_message)


if __name__ == "__main__":
    main()
