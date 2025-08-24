#!/bin/bash

# 간단한 멀티 에이전트 시스템 실행 스크립트

echo "🍔 배민 멀티 AI 에이전트 시작 중..."
echo "🧠 Supervisor + 📦 Delivery + 🛒 Order + 💬 General"

# 가상환경 활성화
source ../ai/bin/activate

# 환경변수 확인
if [ ! -f ".env" ]; then
    echo "❌ .env 파일이 없습니다."
    echo "💡 OPENAI_API_KEY를 설정해주세요:"
    echo "   echo 'OPENAI_API_KEY=your-api-key' > .env"
    exit 1
fi

# API 키 확인
if ! grep -q "OPENAI_API_KEY=" .env || grep -q "your-openai-api-key" .env; then
    echo "⚠️  .env 파일에 실제 OPENAI_API_KEY를 설정해주세요"
    echo "💡 현재 설정:"
    cat .env | grep OPENAI_API_KEY
    echo ""
    echo "🚀 테스트만 하려면 'python simple_agents.py'를 실행하세요"
    echo "   (콘솔에서 간단한 테스트 가능)"
else
    echo "✅ API 키 설정 완료"
fi

echo ""
echo "🚀 Streamlit 앱을 실행합니다..."
echo "🌐 브라우저에서 http://localhost:8502 를 열어주세요"
echo ""
echo "💡 사용법:"
echo "  - 🧠 Supervisor가 질문을 분석"
echo "  - 📦 배달, 🛒 주문, 💬 일반 전문 에이전트가 답변"
echo "  - 실시간 라우팅 현황 확인 가능"

streamlit run simple_streamlit_app.py --server.port 8502 --server.address localhost
