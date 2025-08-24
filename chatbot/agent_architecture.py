"""
배달의민족 AI Agent 아키텍처 설계

핵심 기능:
1. 자연어 이해 및 의도 분석
2. 배민 특화 지식베이스 검색
3. 상담원 연결 및 Human-in-the-loop
4. 대화 기록 관리 (Memory)
"""

from typing import TypedDict, Annotated, List, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph.message import add_messages
from enum import Enum


class QueryType(Enum):
    """고객 질문 유형 분류"""

    ORDER_INQUIRY = "주문_문의"  # 주문 관련 (배송, 취소, 변경)
    PAYMENT_ISSUE = "결제_문제"  # 결제 오류, 환불
    RESTAURANT_INFO = "음식점_정보"  # 메뉴, 영업시간, 리뷰
    DELIVERY_ISSUE = "배송_문제"  # 배송 지연, 배송 주소
    TECHNICAL_ISSUE = "기술_문제"  # 앱 오류, 로그인 문제
    GENERAL_INQUIRY = "일반_문의"  # 기타 문의
    COMPLEX_ISSUE = "복합_문제"  # 상담원 연결 필요


class Resolution(Enum):
    """문제 해결 상태"""

    RESOLVED_BY_AI = "AI_해결"
    NEEDS_HUMAN = "상담원_필요"
    IN_PROGRESS = "처리_중"


class BaeminAgentState(TypedDict):
    """배민 AI Agent 상태 관리"""

    messages: Annotated[List[BaseMessage], add_messages]
    query_type: Optional[QueryType]
    resolution_status: Resolution
    customer_satisfaction: Optional[bool]
    agent_assigned: Optional[bool]
    context_summary: Optional[str]  # 상담원에게 전달할 대화 요약


# 배민 특화 지식베이스 (실제로는 Vector DB 등을 사용)
BAEMIN_KNOWLEDGE_BASE = {
    QueryType.ORDER_INQUIRY: {
        "주문_취소": "주문 후 5분 이내에는 직접 취소 가능합니다. 이후에는 음식점 승인이 필요합니다.",
        "배송_시간": "평균 배송시간은 30-40분이며, 날씨나 주문량에 따라 지연될 수 있습니다.",
        "주문_변경": "조리 시작 전까지만 메뉴 변경이 가능합니다.",
    },
    QueryType.PAYMENT_ISSUE: {
        "결제_실패": "카드 한도, 잔액 부족, 보안 인증 실패가 주요 원인입니다.",
        "환불_처리": "취소 후 2-3일 내 환불 처리됩니다. 카드사별로 차이가 있을 수 있습니다.",
    },
    QueryType.DELIVERY_ISSUE: {
        "배송_지연": "주문량 집중, 날씨, 교통상황으로 지연될 수 있습니다.",
        "배송_주소": "배송 전까지 주소 변경이 가능합니다.",
    },
}

# 상담원 연결이 필요한 키워드들
HUMAN_REQUIRED_KEYWORDS = [
    "환불",
    "신고",
    "불만",
    "항의",
    "화가",
    "짜증",
    "법적",
    "소송",
    "손해배상",
    "위생",
    "식중독",
    "복잡한",
    "여러번",
    "해결안됨",
    "이해안됨",
]


def classify_query_type(message: str) -> QueryType:
    """고객 메시지를 분석하여 문의 유형 분류"""
    message_lower = message.lower()

    # 상담원 연결 필요한 복합 문제 우선 체크
    if any(keyword in message_lower for keyword in HUMAN_REQUIRED_KEYWORDS):
        return QueryType.COMPLEX_ISSUE

    # 주문 관련
    if any(word in message_lower for word in ["주문", "취소", "변경", "배송"]):
        return QueryType.ORDER_INQUIRY

    # 결제 관련
    if any(word in message_lower for word in ["결제", "환불", "카드", "계좌"]):
        return QueryType.PAYMENT_ISSUE

    # 음식점 정보
    if any(word in message_lower for word in ["메뉴", "음식점", "리뷰", "영업시간"]):
        return QueryType.RESTAURANT_INFO

    # 배송 문제
    if any(word in message_lower for word in ["늦어", "지연", "도착", "어디"]):
        return QueryType.DELIVERY_ISSUE

    # 기술적 문제
    if any(word in message_lower for word in ["로그인", "앱", "오류", "버그"]):
        return QueryType.TECHNICAL_ISSUE

    return QueryType.GENERAL_INQUIRY


def get_ai_response(query_type: QueryType, message: str) -> str:
    """지식베이스에서 적절한 답변 검색"""
    knowledge = BAEMIN_KNOWLEDGE_BASE.get(query_type, {})

    # 간단한 키워드 매칭 (실제로는 더 정교한 검색 사용)
    for key, answer in knowledge.items():
        if any(word in message.lower() for word in key.split("_")):
            return answer

    return "죄송합니다. 해당 문의에 대한 정보를 찾을 수 없습니다. 상담원과 연결해 드릴까요?"


def should_escalate_to_human(
    query_type: QueryType, message: str, attempt_count: int = 1
) -> bool:
    """상담원 연결 필요성 판단"""
    # 복합 문제는 즉시 상담원 연결
    if query_type == QueryType.COMPLEX_ISSUE:
        return True

    # 2번 시도 후에도 해결되지 않으면 상담원 연결
    if attempt_count >= 2:
        return True

    # 특정 키워드가 포함된 경우
    escalation_keywords = ["상담원", "사람", "직접", "전화"]
    if any(keyword in message.lower() for keyword in escalation_keywords):
        return True

    return False


def create_context_summary(messages: List[BaseMessage]) -> str:
    """상담원에게 전달할 대화 맥락 요약 생성"""
    summary = "=== 고객 문의 요약 ===\n"

    for i, msg in enumerate(messages[-6:], 1):  # 최근 6개 메시지만
        role = "고객" if isinstance(msg, HumanMessage) else "AI"
        summary += f"{i}. {role}: {msg.content[:100]}...\n"

    return summary


# 만족도 확인 문구들
SATISFACTION_CHECK = [
    "도움이 되셨나요? 😊",
    "문제가 해결되셨나요?",
    "추가로 궁금한 점이 있으시면 언제든 말씀해 주세요!",
]
