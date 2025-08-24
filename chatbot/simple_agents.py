"""
간단한 3-Agent 시스템: Supervisor + Delivery + Order
실제 답변을 생성하는 LangGraph 구현
"""

from typing import TypedDict, Annotated, List, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


# 상태 정의
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    next_agent: str  # 다음에 실행할 에이전트


class BaeminMultiAgent:
    def __init__(self):
        """배민 멀티 에이전트 시스템 초기화"""
        self.llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.1)
        self.memory = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """LangGraph 구성"""
        workflow = StateGraph(AgentState)

        # 노드 추가
        workflow.add_node("supervisor", self._supervisor_node)
        workflow.add_node("delivery_agent", self._delivery_agent_node)
        workflow.add_node("order_agent", self._order_agent_node)
        workflow.add_node("general_agent", self._general_agent_node)

        # 시작점
        workflow.set_entry_point("supervisor")

        # 조건부 엣지: supervisor가 결정한 다음 에이전트로 라우팅
        workflow.add_conditional_edges(
            "supervisor",
            self._route_to_agent,
            {
                "delivery": "delivery_agent",
                "order": "order_agent",
                "general": "general_agent",
            },
        )

        # 모든 전문 에이전트는 작업 완료 후 종료
        workflow.add_edge("delivery_agent", END)
        workflow.add_edge("order_agent", END)
        workflow.add_edge("general_agent", END)

        return workflow.compile(checkpointer=self.memory)

    def _supervisor_node(self, state: AgentState) -> dict:
        """🧠 Supervisor Agent: 질문을 분석하고 적절한 에이전트로 라우팅"""
        last_message = state["messages"][-1]

        system_prompt = """당신은 배달의민족의 Supervisor AI입니다. 
고객의 질문을 분석하여 적절한 전문 에이전트로 라우팅하는 역할입니다.

분류 기준:
1. 배달 관련 (delivery): 배송 현황, 배달 시간, 배달원 연락처, 배송 지연 등
2. 주문 취소 (order): 주문 취소, 환불, 주문 변경 등  
3. 일반 문의 (general): 위 두 가지에 해당하지 않는 모든 질문

다음 중 하나만 응답하세요: delivery, order, general"""

        response = self.llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"고객 질문: {last_message.content}"),
            ]
        )

        # 응답에서 라우팅 결정 추출
        route_decision = response.content.strip().lower()
        if route_decision not in ["delivery", "order", "general"]:
            route_decision = "general"  # 기본값

        print(f"🧠 Supervisor: '{last_message.content}' → {route_decision} 에이전트")

        return {"next_agent": route_decision}

    def _delivery_agent_node(self, state: AgentState) -> dict:
        """📦 Delivery Agent: 배달 현황 전문 처리"""
        last_message = state["messages"][-1]

        system_prompt = """당신은 배달의민족의 배달 현황 전문 AI입니다.
배송 관련 질문에 친절하고 구체적으로 답변해주세요.

전문 분야:
- 배송 현황 조회 및 안내
- 예상 배달 시간 안내  
- 배송 지연 사유 설명
- 배달원 연락처 안내
- 배송 주소 변경

답변 스타일:
- 친근하고 이해하기 쉽게
- 구체적인 정보 제공
- 이모지 적절히 사용
- 고객의 불편함에 공감"""

        response = self.llm.invoke([SystemMessage(content=system_prompt), last_message])

        print(f"📦 Delivery Agent 응답 생성: {response.content[:50]}...")

        return {"messages": [AIMessage(content=response.content)]}

    def _order_agent_node(self, state: AgentState) -> dict:
        """🛒 Order Agent: 주문 취소 전문 처리"""
        last_message = state["messages"][-1]

        system_prompt = """당신은 배달의민족의 주문 관리 전문 AI입니다.
주문 취소 및 변경 관련 질문에 전문적으로 답변해주세요.

전문 분야:
- 주문 취소 절차 안내
- 취소 가능 여부 확인
- 환불 처리 안내
- 주문 내역 조회
- 주문 변경 가능성

주요 정보:
- 주문 후 5분 이내: 직접 취소 가능
- 조리 시작 전: 음식점 승인 필요
- 조리 시작 후: 취소 어려움
- 환불: 2-3일 소요

답변 스타일:
- 정확한 절차 안내
- 단계별 설명
- 대안 제시
- 고객 입장에서 이해하기 쉽게"""

        response = self.llm.invoke([SystemMessage(content=system_prompt), last_message])

        print(f"🛒 Order Agent 응답 생성: {response.content[:50]}...")

        return {"messages": [AIMessage(content=response.content)]}

    def _general_agent_node(self, state: AgentState) -> dict:
        """💬 General Agent: 일반 문의 처리"""
        last_message = state["messages"][-1]

        system_prompt = """당신은 배달의민족의 종합 고객서비스 AI입니다.
배달이나 주문 취소 외의 다양한 질문에 답변해주세요.

처리 분야:
- 앱 사용법 안내
- 메뉴 추천
- 음식점 정보
- 결제 문제
- 기술적 문제
- 기타 일반 문의

답변 원칙:
- 모르는 것은 정확히 모른다고 안내
- 필요시 상담원 연결 제안
- 친근하고 도움이 되는 답변
- 배달의민족 서비스에 대한 긍정적 안내"""

        response = self.llm.invoke([SystemMessage(content=system_prompt), last_message])

        print(f"💬 General Agent 응답 생성: {response.content[:50]}...")

        return {"messages": [AIMessage(content=response.content)]}

    def _route_to_agent(self, state: AgentState) -> str:
        """라우팅 결정 반환"""
        return state.get("next_agent", "general")

    def chat(self, message: str, thread_id: str = "default") -> str:
        """고객과 채팅"""
        try:
            print(f"\n👤 고객: {message}")

            # 초기 상태 생성
            initial_state = {
                "messages": [HumanMessage(content=message)],
                "next_agent": "",
            }

            # 그래프 실행
            result = self.graph.invoke(
                initial_state, config={"configurable": {"thread_id": thread_id}}
            )

            # 마지막 AI 응답 반환
            ai_messages = [
                msg for msg in result["messages"] if isinstance(msg, AIMessage)
            ]
            if ai_messages:
                response = ai_messages[-1].content
                print(f"🤖 AI: {response}")
                return response

            return "죄송합니다. 처리 중 오류가 발생했습니다."

        except Exception as e:
            error_msg = f"오류가 발생했습니다: {str(e)}"
            print(f"❌ {error_msg}")
            return error_msg


# 테스트 함수들
def test_routing():
    """라우팅 테스트"""
    print("=== 🧠 라우팅 테스트 ===")

    agent = BaeminMultiAgent()

    test_cases = [
        "배송이 너무 늦어요",  # delivery
        "주문을 취소하고 싶어요",  # order
        "메뉴 추천해주세요",  # general
        "배달 현황이 궁금해요",  # delivery
        "환불 받고 싶어요",  # order
    ]

    for question in test_cases:
        print(f"\n--- 테스트: {question} ---")
        response = agent.chat(question, f"test_{hash(question)}")
        print(f"✅ 응답 완료\n")


if __name__ == "__main__":
    print("🍔 간단한 배민 멀티 에이전트 시스템!")

    # 테스트 실행
    test_routing()

    # 대화형 테스트
    print("\n" + "=" * 50)
    print("💬 대화형 테스트 (종료: quit)")

    agent = BaeminMultiAgent()

    while True:
        user_input = input("\n👤 질문: ")
        if user_input.lower() in ["quit", "exit", "종료"]:
            break

        response = agent.chat(user_input)
        print()  # 줄바꿈
