#!/bin/bash

# 배민 AI Agent 실행 스크립트

echo "🍔 배달의민족 AI Agent 시작 중..."

# 가상환경 활성화
source ../ai/bin/activate

# 환경변수 확인
if [ ! -f ".env" ]; then
    echo "❌ .env 파일이 없습니다. API 키를 설정해주세요."
    exit 1
fi

# Streamlit 앱 실행
echo "🚀 Streamlit 앱을 실행합니다..."
echo "브라우저에서 http://localhost:8501 을 열어주세요"

streamlit run streamlit_app.py --server.port 8501 --server.address localhost
