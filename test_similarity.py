#!/usr/bin/env python3
"""
Word Similarity Service 테스트 스크립트
"""

import asyncio
import sys
import os
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from app.azure_client import AzureOpenAIClient
from dotenv import load_dotenv


async def test_word_similarity():
    """단어 유사도 계산 테스트"""
    
    # 환경 변수 로드
    load_dotenv()
    
    # 필수 환경 변수 확인
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    
    if not endpoint:
        print("❌ AZURE_OPENAI_ENDPOINT 환경 변수가 설정되지 않았습니다.")
        print("💡 .env 파일을 생성하고 Azure OpenAI 설정을 입력해주세요.")
        return
    
    if not api_key:
        print("❌ AZURE_OPENAI_API_KEY 환경 변수가 설정되지 않았습니다.")
        print("💡 .env 파일에 Azure OpenAI API 키를 입력해주세요.")
        return
    
    try:
        print("🚀 Azure OpenAI 클라이언트 초기화 중...")
        client = AzureOpenAIClient()
        await client.initialize()
        print("✅ 클라이언트 초기화 완료")
        
        # 테스트 케이스들 (문맥 정보 제거)
        test_cases = [
            ("사과", "과일"),
            ("자동차", "차량"),
            ("컴퓨터", "노트북"),
            ("강아지", "고양이"),
            ("책", "연필"),
            ("태양", "달"),
            ("행복", "기쁨"),
            ("빨강", "파랑")
        ]
        
        print("\n📊 단어 유사도 테스트 결과:")
        print("-" * 60)
        
        for word1, word2 in test_cases:
            try:
                similarity = await client.calculate_word_similarity(word1, word2)
                print(f"{word1:8} vs {word2:8} = {similarity:.3f}")
            except Exception as e:
                print(f"{word1:8} vs {word2:8} = 오류: {e}")
        
        # 배치 처리 테스트 (문맥 정보 제거)
        print("\n🔄 배치 처리 테스트:")
        print("-" * 60)
        
        batch_pairs = [
            ("사과", "과일"),
            ("자동차", "차량"),
            ("컴퓨터", "노트북")
        ]
        
        try:
            batch_results = await client.calculate_batch_similarities(batch_pairs)
            for (word1, word2), similarity in zip(batch_pairs, batch_results):
                print(f"{word1:8} vs {word2:8} = {similarity:.3f}")
        except Exception as e:
            print(f"배치 처리 오류: {e}")
        
        await client.close()
        print("\n✅ 모든 테스트 완료")
        
    except Exception as e:
        print(f"❌ 테스트 실패: {e}")
        return


if __name__ == "__main__":
    print("🧪 Word Similarity Service 테스트 시작")
    print("=" * 60)
    
    asyncio.run(test_word_similarity())
