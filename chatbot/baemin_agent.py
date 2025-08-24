"""
배달의민족 LangGraph AI Agent 구현
"""

import os
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

from agent_architecture import (
    BaeminAgentState,
    QueryType,
    Resolution,
    classify_query_type,
    get_ai_response,
    should_escalate_to_human,
    create_context_summary,
    SATISFACTION_CHECK,
)

# 환경변수에서 API 키 로드
from dotenv import load_dotenv

load_dotenv()


class BaeminAIAgent:
    def __init__(self):
        """배민 AI Agent 초기화"""
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)

        # 메모리 저장소 (실제 환경에서는 Redis, PostgreSQL 등 사용)
        self.memory = MemorySaver()

        # LangGraph 구성
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """LangGraph StateGraph 구성"""

        # StateGraph 생성
        workflow = StateGraph(BaeminAgentState)

        # 노드 추가
        workflow.add_node("analyze_query", self._analyze_query_node)
        workflow.add_node("ai_response", self._ai_response_node)
        workflow.add_node("human_handoff", self._human_handoff_node)
        workflow.add_node("satisfaction_check", self._satisfaction_check_node)

        # 시작점 설정
        workflow.set_entry_point("analyze_query")

        # 조건부 엣지 추가
        workflow.add_conditional_edges(
            "analyze_query",
            self._should_escalate,
            {"ai_handle": "ai_response", "human_needed": "human_handoff"},
        )

        workflow.add_conditional_edges(
            "ai_response",
            self._check_satisfaction_needed,
            {"check_satisfaction": "satisfaction_check", "end": END},
        )

        workflow.add_edge("satisfaction_check", END)
        workflow.add_edge("human_handoff", END)

        # 그래프 컴파일 (메모리 체크포인터 포함)
        return workflow.compile(checkpointer=self.memory)

    def _analyze_query_node(self, state: BaeminAgentState) -> Dict[str, Any]:
        """1단계: 고객 질문 분석"""
        last_message = state["messages"][-1]

        if isinstance(last_message, HumanMessage):
            query_type = classify_query_type(last_message.content)

            return {
                "query_type": query_type,
                "resolution_status": Resolution.IN_PROGRESS,
            }

        return {"query_type": QueryType.GENERAL_INQUIRY}

    def _ai_response_node(self, state: BaeminAgentState) -> Dict[str, Any]:
        """2단계: AI 자동 응답"""
        last_message = state["messages"][-1]
        query_type = state.get("query_type", QueryType.GENERAL_INQUIRY)

        # 지식베이스에서 답변 검색
        ai_answer = get_ai_response(query_type, last_message.content)

        # LLM으로 더 자연스러운 응답 생성
        system_prompt = """당신은 배달의민족의 친근하고 도움이 되는 AI 어시스턴트입니다.
        
고객의 질문에 정확하고 친절하게 답변해주세요.
- 존댓말을 사용하세요
- 이모지를 적절히 사용해주세요
- 구체적이고 실용적인 정보를 제공하세요
- 고객의 불편함에 공감하세요"""

        response = self.llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"고객 질문: {last_message.content}"),
                HumanMessage(content=f"참고 답변: {ai_answer}"),
            ]
        )

        return {
            "messages": [AIMessage(content=response.content)],
            "resolution_status": Resolution.RESOLVED_BY_AI,
        }

    def _human_handoff_node(self, state: BaeminAgentState) -> Dict[str, Any]:
        """3단계: 상담원 연결"""
        context_summary = create_context_summary(state["messages"])

        handoff_message = """상담원과 연결해 드리겠습니다 🙋‍♂️
        
잠시만 기다려 주시면 전문 상담원이 도움을 드릴게요.
예상 대기시간: 약 30초

지금까지의 대화 내용을 상담원에게 전달하여 
더 빠르고 정확한 도움을 받으실 수 있습니다."""

        return {
            "messages": [AIMessage(content=handoff_message)],
            "resolution_status": Resolution.NEEDS_HUMAN,
            "agent_assigned": True,
            "context_summary": context_summary,
        }

    def _satisfaction_check_node(self, state: BaeminAgentState) -> Dict[str, Any]:
        """4단계: 만족도 확인"""
        import random

        satisfaction_msg = random.choice(SATISFACTION_CHECK)

        return {"messages": [AIMessage(content=satisfaction_msg)]}

    def _should_escalate(self, state: BaeminAgentState) -> str:
        """상담원 연결 필요성 판단"""
        last_message = state["messages"][-1]
        query_type = state.get("query_type", QueryType.GENERAL_INQUIRY)

        # 메시지 수로 시도 횟수 추정
        human_messages = [
            msg for msg in state["messages"] if isinstance(msg, HumanMessage)
        ]
        attempt_count = len(human_messages)

        if should_escalate_to_human(query_type, last_message.content, attempt_count):
            return "human_needed"
        else:
            return "ai_handle"

    def _check_satisfaction_needed(self, state: BaeminAgentState) -> str:
        """만족도 확인 필요성 판단"""
        # AI가 해결한 경우에만 만족도 확인
        if state.get("resolution_status") == Resolution.RESOLVED_BY_AI:
            return "check_satisfaction"
        return "end"

    def chat(self, message: str, thread_id: str = "default") -> str:
        """고객과 채팅"""
        try:
            # 현재 상태에 새 메시지 추가
            initial_state = {"messages": [HumanMessage(content=message)]}

            # 그래프 실행
            result = self.graph.invoke(
                initial_state, config={"configurable": {"thread_id": thread_id}}
            )

            # 마지막 AI 메시지 반환
            ai_messages = [
                msg for msg in result["messages"] if isinstance(msg, AIMessage)
            ]
            if ai_messages:
                return ai_messages[-1].content

            return "죄송합니다. 일시적인 오류가 발생했습니다."

        except Exception as e:
            return f"오류가 발생했습니다: {str(e)}"

    def get_conversation_history(self, thread_id: str = "default") -> list:
        """대화 기록 조회"""
        try:
            # 체크포인터에서 상태 로드
            config = {"configurable": {"thread_id": thread_id}}
            checkpoint = self.memory.get(config)

            if checkpoint and "messages" in checkpoint.data:
                return checkpoint.data["messages"]
            return []
        except:
            return []


# 사용 예시
if __name__ == "__main__":
    agent = BaeminAIAgent()

    # 테스트 대화
    print("🍔 배달의민족 AI 어시스턴트입니다!")
    print("무엇을 도와드릴까요?")

    while True:
        user_input = input("\n👤 ")
        if user_input.lower() in ["quit", "exit", "종료"]:
            break

        response = agent.chat(user_input)
        print(f"🤖 {response}")
