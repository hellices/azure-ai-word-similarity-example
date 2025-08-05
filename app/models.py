"""
Pydantic 모델 정의
"""

from pydantic import BaseModel, Field
from typing import Optional


class WordSimilarityRequest(BaseModel):
    """단어 유사도 요청 모델"""
    word1: str = Field(..., description="첫 번째 단어", min_length=1, max_length=100)
    word2: str = Field(..., description="두 번째 단어", min_length=1, max_length=100)
    context: Optional[str] = Field(None, description="문맥 정보", max_length=500)
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "word1": "사과",
                "word2": "과일",
                "context": "식품 카테고리"
            }
        }
    }


class WordSimilarityResponse(BaseModel):
    """단어 유사도 응답 모델"""
    word1: str = Field(..., description="첫 번째 단어")
    word2: str = Field(..., description="두 번째 단어")
    similarity_score: float = Field(..., description="유사도 점수 (0.0 ~ 1.0)", ge=0.0, le=1.0)
    context: Optional[str] = Field(None, description="문맥 정보")
    error: Optional[str] = Field(None, description="오류 메시지")
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "word1": "사과",
                "word2": "과일",
                "similarity_score": 0.85,
                "context": "식품 카테고리",
                "error": None
            }
        }
    }
