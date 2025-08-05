#!/bin/bash

# Word Similarity Service 시작 스크립트

echo "Word Similarity Service를 시작합니다..."

# 환경 변수 확인
if [ ! -f ".env" ]; then
    echo "⚠️  .env 파일이 없습니다. .env.example을 참고하여 .env 파일을 생성해주세요."
    echo "cp .env.example .env"
    echo "그리고 Azure OpenAI 설정을 입력해주세요."
    exit 1
fi

# UV 가상환경 활성화 및 서버 시작
echo "🚀 FastAPI 서버를 시작합니다..."
echo "📍 서버 주소: http://localhost:8000"
echo "📍 API 문서: http://localhost:8000/docs"
echo "📍 헬스체크: http://localhost:8000/health"
echo ""

uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
