"""
Azure AI Foundry와 통합된 Word Similarity 서비스
FastAPI + Azure OpenAI를 사용한 단어 유사도 분석
"""

from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from contextlib import asynccontextmanager
import os
from dotenv import load_dotenv
import logging
from typing import List, Optional

from app.azure_client import AzureOpenAIClient
from app.models import WordSimilarityRequest, WordSimilarityResponse

# 환경 변수 로드
load_dotenv()

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Azure OpenAI 클라이언트 전역 변수
azure_client: Optional[AzureOpenAIClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """애플리케이션 라이프사이클 관리"""
    global azure_client
    
    # 시작 시 Azure OpenAI 클라이언트 초기화
    try:
        azure_client = AzureOpenAIClient()
        await azure_client.initialize()
        logger.info("Azure OpenAI 클라이언트가 초기화되었습니다.")
    except Exception as e:
        logger.error(f"Azure OpenAI 클라이언트 초기화 실패: {e}")
        raise
    
    yield
    
    # 종료 시 정리 작업
    if azure_client:
        await azure_client.close()
        logger.info("Azure OpenAI 클라이언트 연결이 종료되었습니다.")


# FastAPI 앱 생성
app = FastAPI(
    title=os.getenv("APP_TITLE", "Word Similarity Service"),
    version=os.getenv("APP_VERSION", "1.0.0"),
    description="Azure AI Foundry와 통합된 단어 유사도 분석 서비스",
    lifespan=lifespan
)

# 정적 파일 및 템플릿 설정
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """메인 페이지"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health_check():
    """헬스 체크 엔드포인트"""
    return {"status": "healthy", "service": "word-similarity"}


@app.post("/api/similarity", response_model=WordSimilarityResponse)
async def calculate_similarity(request: WordSimilarityRequest):
    """단어 유사도 계산 API"""
    if not azure_client:
        raise HTTPException(status_code=500, detail="Azure OpenAI 클라이언트가 초기화되지 않았습니다.")
    
    try:
        # Azure OpenAI를 사용하여 단어 유사도 계산
        similarity_score = await azure_client.calculate_word_similarity(
            request.word1, 
            request.word2,
            context=request.context
        )
        
        return WordSimilarityResponse(
            word1=request.word1,
            word2=request.word2,
            similarity_score=similarity_score,
            context=request.context
        )
    
    except Exception as e:
        logger.error(f"유사도 계산 중 오류 발생: {e}")
        raise HTTPException(status_code=500, detail=f"유사도 계산 실패: {str(e)}")


@app.post("/api/similarity/batch", response_model=List[WordSimilarityResponse])
async def calculate_batch_similarity(word_pairs: List[WordSimilarityRequest]):
    """배치 단어 유사도 계산 API - 최적화된 임베딩 배치 처리"""
    if not azure_client:
        raise HTTPException(status_code=500, detail="Azure OpenAI 클라이언트가 초기화되지 않았습니다.")
    
    try:
        # 단어 쌍 추출 (문맥 정보는 응답에만 포함)
        pairs = [(req.word1, req.word2) for req in word_pairs]
        
        # 배치로 유사도 계산 (문맥 정보 없이)
        similarity_scores = await azure_client.calculate_batch_similarities(pairs)
        
        # 응답 생성
        results = []
        for i, (request, score) in enumerate(zip(word_pairs, similarity_scores)):
            results.append(WordSimilarityResponse(
                word1=request.word1,
                word2=request.word2,
                similarity_score=score,
                context=request.context
            ))
        
        return results
    
    except Exception as e:
        logger.error(f"배치 처리 중 오류 발생: {e}")
        # 오류 발생 시 개별 처리로 백업
        results = []
        for request in word_pairs:
            try:
                similarity_score = await azure_client.calculate_word_similarity(
                    request.word1, 
                    request.word2,
                    context=request.context
                )
                
                results.append(WordSimilarityResponse(
                    word1=request.word1,
                    word2=request.word2,
                    similarity_score=similarity_score,
                    context=request.context
                ))
            
            except Exception as e:
                logger.error(f"개별 처리 중 오류 발생 ({request.word1}, {request.word2}): {e}")
                results.append(WordSimilarityResponse(
                    word1=request.word1,
                    word2=request.word2,
                    similarity_score=0.0,
                    context=request.context,
                    error=str(e)
                ))
        
        return results


@app.post("/similarity")
async def web_similarity(
    request: Request,
    word1: str = Form(...),
    word2: str = Form(...)
):
    """웹 폼을 통한 단어 유사도 계산"""
    if not azure_client:
        return templates.TemplateResponse(
            "index.html", 
            {
                "request": request, 
                "error": "Azure OpenAI 클라이언트가 초기화되지 않았습니다."
            }
        )
    
    try:
        similarity_score = await azure_client.calculate_word_similarity(
            word1, word2
        )
        
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "word1": word1,
                "word2": word2,
                "similarity_score": similarity_score,
                "result": True
            }
        )
    
    except Exception as e:
        logger.error(f"웹 유사도 계산 중 오류 발생: {e}")
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "word1": word1,
                "word2": word2,
                "error": f"유사도 계산 실패: {str(e)}"
            }
        )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=os.getenv("DEBUG", "false").lower() == "true"
    )
