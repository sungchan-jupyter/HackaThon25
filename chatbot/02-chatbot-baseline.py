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
from langgraph.graph import END, StateGraph, START
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_core.runnables import RunnableConfig
from dotenv import load_dotenv

# .env 파일 경로를 명시적으로 지정 (상위 디렉토리)
load_dotenv(dotenv_path="../.env")

# 환경변수 로딩 확인 (필요시 주석 해제)
# print(f"OPENAI_API_KEY loaded: {'YES' if os.environ.get('OPENAI_API_KEY') else 'NO'}")
# if os.environ.get('OPENAI_API_KEY'):
#     print(f"API Key starts with: {os.environ['OPENAI_API_KEY'][:10]}...")

# 환경 설정
# if "OPENAI_API_KEY" not in os.environ:
#     os.environ["OPENAI_API_KEY"] = st.secrets.get("OPENAI_API_KEY", "your-api-key-here")

# 가상의 주문 데이터 (실제로는 DB에서 가져올 것)
MOCK_ORDERS = {
    "12345": {
        "order_id": "12345",
        "restaurant": "맛있는 치킨집",
        "items": ["후라이드 치킨 1마리", "콜라 1개"],
        "status": "배달중",
        "total": 18000,
        "estimated_time": "15분",
    },
    "67890": {
        "order_id": "67890",
        "restaurant": "피자나라",
        "items": ["페페로니 피자 L", "치즈스틱"],
        "status": "주문접수",
        "total": 25000,
        "estimated_time": "30분",
    },
}


# State 정의
class AgentState(TypedDict):
    user_input: str
    messages: List[BaseMessage]
    next_agent: str
    order_id: str
    pending_cancellation: Dict[str, Any]
    final_response: str


# agent list
members = ["query_agent", "cancel_agent", "general_agent"]
options_for_next = ["FINISH"] + members


# supervisor agent를 위한 class
class RouteResponse(BaseModel):

    route: Literal["FINISH", "query_agent", "cancel_agent", "general_agent"]


def call_supervisor_llm(messages: List[BaseMessage]):
    # 시스템 프롬프트 정의: 작업자 간의 대화를 관리하는 감독자 역할
    system_prompt = (
        "You are a supervisor tasked with managing a conversation between the"
        " following workers:  {members}. Given the following user request,"
        " respond with the worker to act next. Each worker will perform a"
        " task and respond with their results and status. When finished,"
        " respond with FINISH."
    )

    # ChatPromptTemplate 생성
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

    # LLM 초기화
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

    chain = prompt | llm.with_structured_output(RouteResponse)

    return chain.invoke({"messages": messages})


# # LLM 기반 응답 함수들
# def call_supervisor_llm(messages: List[BaseMessage]):
#     """Supervisor Agent용 LLM 호출"""
#     prompt = ChatPromptTemplate.from_messages(
#         [
#             (
#                 "system",
#                 """
# 당신은 배달 플랫폼 고객센터의 라우팅 전문가입니다.
# 고객의 메시지를 분석하여 적절한 담당자에게 연결해야 합니다.

# 다음 중 하나로만 응답하세요:
# - QUERY: 주문 조회, 상태 확인, 배달 시간 문의 등
# - CANCEL: 주문 취소, 환불 요청 등
# - GENERAL: 일반 문의, 인사, 도움 요청 등

# 사용자 메시지를 보고 가장 적절한 카테고리 하나만 답하세요.
# """,
#             ),
#             MessagesPlaceholder(variable_name="messages"),
#         ]
#     )

#     model = ChatOpenAI(model="gpt-4.1-mini", temperature=0.1)
#     chain = prompt | model | StrOutputParser()
#     return chain.invoke({"messages": messages})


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

    # 주문 데이터가 있으면 문자열로 변환하여 추가 (중괄호 이스케이프)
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

        # 주문 데이터가 있으면 문자열로 변환하여 추가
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


def call_general_agent_llm(messages: List[BaseMessage]):
    """일반 상담 Agent용 LLM 호출"""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
                    당신은 배달 플랫폼의 친근한 고객 상담사입니다.
                    고객을 따뜻하게 맞이하고 도움을 제공하세요.

                    주요 기능 안내:
                    - 주문 조회: "주문번호 12345 조회해주세요"
                    - 주문 취소: "주문번호 12345 취소하고 싶어요"

                    테스트용 주문번호: 12345, 67890

                    고객의 궁금증을 해결하고 필요하면 구체적인 질문 방법을 안내해주세요.
                    항상 한국어로 친절하고 도움이 되는 톤으로 응답하세요. 이모지도 적절히 사용하세요.
                """,
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    model = ChatOpenAI(model="gpt-4.1-mini", temperature=0.5)
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"messages": messages})


# # Agent 함수들


# supervisor agent
def supervisor_agent(state: AgentState) -> AgentState:
    """Supervisor Agent - 지능적 라우팅"""

    messages = state["messages"]
    response = call_supervisor_llm(messages)

    state["next_agent"] = response.route

    return state


# def supervisor_agent(state: AgentState) -> AgentState:
#     """Supervisor Agent - 지능적 라우팅"""
#     try:
#         # LLM으로 의도 분류
#         routing_decision = call_supervisor_llm(state["messages"]).strip().upper()

#         if "QUERY" in routing_decision:
#             state["next_agent"] = "query_agent"
#         elif "CANCEL" in routing_decision:
#             state["next_agent"] = "cancel_agent"
#         else:
#             state["next_agent"] = "general_agent"

#     except Exception as e:
#         # print(f"Supervisor Agent Error: {str(e)}")  # 디버깅용
#         # LLM 호출 실패 시 키워드 기반 fallback
#         user_input = state["user_input"].lower()
#         if any(
#             keyword in user_input
#             for keyword in ["조회", "확인", "어디", "상태", "언제"]
#         ):
#             state["next_agent"] = "query_agent"
#         elif any(
#             keyword in user_input for keyword in ["취소", "환불", "안받을래", "취소해"]
#         ):
#             state["next_agent"] = "cancel_agent"
#         else:
#             state["next_agent"] = "general_agent"

#     return state


def order_query_agent(state: AgentState) -> AgentState:
    """주문 조회 Agent - LLM 기반"""
    user_input = state["user_input"]

    # 주문번호 추출
    import re

    order_numbers = re.findall(r"\b\d{5}\b", user_input)

    order_data = None
    if order_numbers:
        order_id = order_numbers[0]
        if order_id in MOCK_ORDERS:
            order_data = MOCK_ORDERS[order_id]

    # LLM으로 응답 생성
    try:
        response = call_query_agent_llm(state["messages"], order_data)
    except Exception as e:
        # print(f"Query Agent Error: {str(e)}")  # 디버깅용
        response = "죄송합니다. 주문 조회 중 오류가 발생했습니다. 주문번호를 다시 확인해주세요."

    state["final_response"] = response
    state["messages"].append(AIMessage(content=response))
    return state


def order_cancel_agent(state: AgentState) -> AgentState:
    """주문 취소 Agent - LLM 기반"""
    user_input = state["user_input"]

    # 이미 취소 확인 단계인 경우
    if state.get("pending_cancellation"):
        try:
            response = call_cancel_agent_llm(state["messages"], is_confirmation=True)

            if response.startswith("CONFIRM_CANCEL"):
                order_id = state["pending_cancellation"]["order_id"]
                # CONFIRM_CANCEL 접두사 제거하고 실제 응답 내용만 사용
                response = response.replace("CONFIRM_CANCEL", "").strip()
                if not response:  # 빈 응답인 경우 기본 메시지
                    response = f"✅ 주문번호 {order_id}가 성공적으로 취소되었습니다.\n환불은 2-3일 후 처리됩니다."
                state["pending_cancellation"] = {}
            elif response.startswith("CANCEL_CANCELLED"):
                response = response.replace("CANCEL_CANCELLED", "").strip()
                if not response:
                    response = "주문 취소가 철회되었습니다. 다른 도움이 필요하시면 언제든 말씀해주세요."
                state["pending_cancellation"] = {}

        except Exception as e:
            # print(f"Cancel Agent Confirmation Error: {str(e)}")  # 디버깅용
            response = (
                "죄송합니다. 취소 처리 중 오류가 발생했습니다. 다시 시도해주세요."
            )
            state["pending_cancellation"] = {}

        state["final_response"] = response
        state["messages"].append(AIMessage(content=response))
        return state

    # 주문번호 추출
    import re

    order_numbers = re.findall(r"\b\d{5}\b", user_input)

    order_data = None
    if order_numbers:
        order_id = order_numbers[0]
        if order_id in MOCK_ORDERS:
            order_data = MOCK_ORDERS[order_id]
            state["pending_cancellation"] = {"order_id": order_id}

    # LLM으로 응답 생성
    try:
        response = call_cancel_agent_llm(state["messages"], order_data)
    except Exception as e:
        # print(f"Cancel Agent Error: {str(e)}")  # 디버깅용
        response = "죄송합니다. 취소 요청 처리 중 오류가 발생했습니다. 주문번호를 다시 확인해주세요."

    state["final_response"] = response
    state["messages"].append(AIMessage(content=response))
    return state


def general_agent(state: AgentState) -> AgentState:
    """일반 상담 Agent - LLM 기반"""
    try:
        response = call_general_agent_llm(state["messages"])
    except Exception as e:
        # print(f"General Agent Error: {str(e)}")  # 디버깅용
        response = f"""
            안녕하세요! 배달 도우미입니다. 🚚

            다음과 같은 도움을 드릴 수 있어요:
            📋 주문 조회: "주문 12345 조회해주세요"  
            ❌ 주문 취소: "주문 12345 취소하고 싶어요"

            무엇을 도와드릴까요?


        """

    state["final_response"] = response
    state["messages"].append(AIMessage(content=response))
    return state


# 라우팅 조건 함수
def should_continue(
    state: AgentState,
) -> Literal["query_agent", "cancel_agent", "general_agent", END]:
    next_agent = state.get("next_agent", "general_agent")

    if next_agent == "query_agent":
        return "query_agent"
    elif next_agent == "cancel_agent":
        return "cancel_agent"
    else:
        return "general_agent"


# LangGraph 워크플로우 생성
def create_workflow():
    workflow = StateGraph(AgentState)

    # 노드 추가
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("query_agent", order_query_agent)
    workflow.add_node("cancel_agent", order_cancel_agent)
    workflow.add_node("general_agent", general_agent)

    # # 시작점 설정
    # workflow.set_entry_point("supervisor")

    # # 라우팅 엣지 추가
    # workflow.add_conditional_edges(
    #     "supervisor",
    #     should_continue,
    #     {
    #         "query_agent": "query_agent",
    #         "cancel_agent": "cancel_agent",
    #         "general_agent": "general_agent",
    #     },
    # )

    # # 종료 엣지 추가
    # workflow.add_edge("query_agent", END)
    # workflow.add_edge("cancel_agent", END)
    # workflow.add_edge("general_agent", END)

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


# Streamlit UI
def main():
    st.title("🚚 배달 스마트 어시스턴트 (LLM 기반)")
    st.caption("AI 상담사가 주문 조회 & 취소를 도와드립니다")

    # API 키 설정 확인
    if (
        not os.environ.get("OPENAI_API_KEY")
        or os.environ["OPENAI_API_KEY"] == "your-api-key-here"
    ):
        st.error("🔑 OpenAI API 키를 설정해주세요!")
        st.info(
            "Streamlit Secrets에 OPENAI_API_KEY를 추가하거나, 환경변수로 설정해주세요."
        )
        return

    # 워크플로우 초기화
    if "workflow" not in st.session_state:
        st.session_state.workflow = create_workflow()

    # 세션 상태 초기화
    if "messages" not in st.session_state:
        st.session_state.messages = [
            AIMessage(
                content="안녕하세요! 배달 플랫폼 AI 상담사입니다. 무엇을 도와드릴까요? 😊"
            )
        ]
        st.session_state.pending_cancellation = {}

    # 채팅 히스토리 표시
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)

    # 사용자 입력
    if user_input := st.chat_input("메시지를 입력하세요..."):
        # 사용자 메시지 추가
        user_message = HumanMessage(content=user_input)
        st.session_state.messages.append(user_message)

        with st.chat_message("user"):
            st.markdown(user_input)

        # Agent 실행
        initial_state = {
            "user_input": user_input,
            "messages": st.session_state.messages.copy(),
            "next_agent": "",
            "order_id": "",
            "pending_cancellation": st.session_state.pending_cancellation,
            "final_response": "",
        }

        # 워크플로우 실행 (thread_id를 포함한 config 설정)
        with st.spinner("AI 상담사가 응답 중..."):
            try:
                # 세션별 고유 thread_id 생성 (세션 상태에 저장)
                if "thread_id" not in st.session_state:
                    import uuid

                    st.session_state.thread_id = str(uuid.uuid4())

                config = RunnableConfig(
                    recursion_limit=10,
                    configurable={"thread_id": st.session_state.thread_id},
                )
                result = st.session_state.workflow.invoke(initial_state, config=config)

                # 상태 업데이트
                st.session_state.messages = result["messages"]
                st.session_state.pending_cancellation = result.get(
                    "pending_cancellation", {}
                )

                # 응답 표시 (이미 messages에 추가됨)
                if result.get("final_response"):
                    with st.chat_message("assistant"):
                        st.markdown(result["final_response"])

            except Exception as e:
                st.error(f"오류가 발생했습니다: {str(e)}")
                error_message = (
                    "죄송합니다. 일시적인 오류가 발생했습니다. 다시 시도해주세요."
                )
                st.session_state.messages.append(AIMessage(content=error_message))
                with st.chat_message("assistant"):
                    st.markdown(error_message)

    # 사이드바에 정보 표시
    with st.sidebar:
        st.markdown("### 🧪 테스트용 주문번호")
        st.code("12345 - 맛있는 치킨집 (배달중)")
        st.code("67890 - 피자나라 (주문접수)")

        st.markdown("### 📝 사용 예시")
        st.code("주문 12345 조회해주세요")
        st.code("주문 67890 취소하고 싶어요")
        st.code("안녕하세요")
        st.code("도움이 필요해요")

        st.markdown("### 🤖 AI Agent 기능")
        st.info(
            """
        - **지능적 라우팅**: 의도 자동 파악
        - **자연어 대화**: 다양한 질문 방식 지원  
        - **컨텍스트 이해**: 대화 맥락 기반 응답
        - **취소 확인 절차**: 2단계 안전 장치
        """
        )


if __name__ == "__main__":
    main()
