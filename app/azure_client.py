"""
Azure OpenAI 클라이언트
Azure AI Foundry와의 통합을 담당
"""

import os
import asyncio
import json
import logging
import numpy as np
from typing import Optional, List
from openai import AsyncAzureOpenAI
from azure.identity import DefaultAzureCredential, ClientSecretCredential
from azure.core.exceptions import ClientAuthenticationError

logger = logging.getLogger(__name__)


class AzureOpenAIClient:
    """Azure OpenAI 서비스와의 통신을 담당하는 클라이언트"""
    
    def __init__(self):
        self.client: Optional[AsyncAzureOpenAI] = None
        self.deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4")
        self.embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
        
    async def initialize(self):
        """Azure OpenAI 클라이언트 초기화"""
        try:
            endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
            api_key = os.getenv("AZURE_OPENAI_API_KEY")
            
            if not endpoint:
                raise ValueError("AZURE_OPENAI_ENDPOINT 환경 변수가 설정되지 않았습니다.")
            
            if api_key:
                # API 키 인증 방식
                self.client = AsyncAzureOpenAI(
                    azure_endpoint=endpoint,
                    api_key=api_key,
                    api_version=self.api_version
                )
                logger.info("API 키를 사용한 Azure OpenAI 클라이언트 초기화 완료")
            else:
                # Managed Identity 또는 Service Principal 인증 방식
                try:
                    # 환경 변수에서 인증 정보 확인
                    client_id = os.getenv("AZURE_CLIENT_ID")
                    tenant_id = os.getenv("AZURE_TENANT_ID")
                    client_secret = os.getenv("AZURE_CLIENT_SECRET")
                    
                    if client_id and tenant_id and client_secret:
                        # Service Principal 인증
                        credential = ClientSecretCredential(
                            tenant_id=tenant_id,
                            client_id=client_id,
                            client_secret=client_secret
                        )
                        logger.info("Service Principal 인증 사용")
                    else:
                        # Default Azure Credential (Managed Identity 등)
                        credential = DefaultAzureCredential()
                        logger.info("Default Azure Credential 인증 사용")
                    
                    # 인증 토큰 가져오기 테스트
                    token = await credential.get_token("https://cognitiveservices.azure.com/.default")
                    
                    self.client = AsyncAzureOpenAI(
                        azure_endpoint=endpoint,
                        azure_ad_token_provider=credential,
                        api_version=self.api_version
                    )
                    logger.info("Azure AD 인증을 사용한 Azure OpenAI 클라이언트 초기화 완료")
                    
                except ClientAuthenticationError as e:
                    logger.error(f"Azure AD 인증 실패: {e}")
                    raise ValueError("Azure 인증에 실패했습니다. API 키 또는 적절한 Azure 인증을 설정해주세요.")
            
            # 연결 테스트
            await self._test_connection()
            
        except Exception as e:
            logger.error(f"Azure OpenAI 클라이언트 초기화 실패: {e}")
            raise
    
    async def _test_connection(self):
        """Azure OpenAI 연결 테스트"""
        try:
            response = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10
            )
            logger.info("Azure OpenAI 연결 테스트 성공")
        except Exception as e:
            logger.error(f"Azure OpenAI 연결 테스트 실패: {e}")
            raise
    
    def cosine_similarity(self, query_embedding: List[float], embeddings: List[float], distance_metric: str = 'cosine') -> float:
        """
        두 임베딩 벡터 간의 코사인 유사도를 계산합니다.
        
        Args:
            query_embedding: 첫 번째 임베딩 벡터
            embeddings: 두 번째 임베딩 벡터
            distance_metric: 거리 메트릭 (기본값: 'cosine')
            
        Returns:
            유사도 점수 (0.0 ~ 1.0)
        """
        if distance_metric == 'cosine':
            # numpy 배열로 변환
            query_vec = np.array(query_embedding)
            embed_vec = np.array(embeddings)
            
            # 코사인 유사도 계산
            dot_product = np.dot(query_vec, embed_vec)
            norm_query = np.linalg.norm(query_vec)
            norm_embed = np.linalg.norm(embed_vec)
            
            if norm_query == 0 or norm_embed == 0:
                return 0.0
            
            cosine_sim = dot_product / (norm_query * norm_embed)
            
            # 0과 1 사이의 값으로 정규화 (코사인 유사도는 -1~1 범위)
            similarity_score = (cosine_sim + 1) / 2
            
            return float(similarity_score)
        else:
            raise ValueError("지원되지 않는 거리 메트릭입니다. 'cosine'을 사용해주세요.")
    
    async def get_embedding(self, text: str) -> List[float]:
        """
        텍스트의 임베딩을 가져옵니다.
        
        Args:
            text: 임베딩을 구할 텍스트
            
        Returns:
            임베딩 벡터
        """
        if not self.client:
            raise RuntimeError("Azure OpenAI 클라이언트가 초기화되지 않았습니다.")
        
        try:
            response = await self.client.embeddings.create(
                model=self.embedding_deployment,
                input=text
            )
            
            embedding = response.data[0].embedding
            logger.debug(f"임베딩 생성 완료: {text[:50]}... (차원: {len(embedding)})")
            
            return embedding
            
        except Exception as e:
            logger.error(f"임베딩 생성 중 오류 발생: {e}")
            raise
    
    async def calculate_word_similarity(
        self, 
        word1: str, 
        word2: str, 
        context: Optional[str] = None
    ) -> float:
        """
        두 단어 간의 유사도를 임베딩을 사용하여 계산합니다.
        
        Args:
            word1: 첫 번째 단어
            word2: 두 번째 단어
            context: 선택적 문맥 정보
            
        Returns:
            0.0과 1.0 사이의 유사도 점수
        """
        if not self.client:
            raise RuntimeError("Azure OpenAI 클라이언트가 초기화되지 않았습니다.")
        
        try:
            # 단어만 사용하여 임베딩 생성 (문맥 정보 제외)
            
            # 각 단어의 임베딩 생성
            embedding1 = await self.get_embedding(word1)
            embedding2 = await self.get_embedding(word2)
            
            # 코사인 유사도 계산
            similarity_score = self.cosine_similarity(embedding1, embedding2)
            
            logger.info(f"단어 유사도 계산 완료: {word1} vs {word2} = {similarity_score:.3f}")
            if context:
                logger.debug(f"문맥: {context}")
            
            return similarity_score
            
        except Exception as e:
            logger.error(f"유사도 계산 중 오류 발생: {e}")
            # 오류 발생 시 백업 방법으로 간단한 문자열 유사도 사용
            return self._simple_similarity(word1, word2)
    
    async def calculate_batch_similarities(
        self, 
        word_pairs: List[tuple], 
        contexts: Optional[List[str]] = None
    ) -> List[float]:
        """
        여러 단어 쌍의 유사도를 배치로 계산합니다.
        
        Args:
            word_pairs: (word1, word2) 튜플의 리스트
            contexts: 각 쌍에 대한 선택적 문맥 정보 리스트
            
        Returns:
            유사도 점수 리스트
        """
        if not self.client:
            raise RuntimeError("Azure OpenAI 클라이언트가 초기화되지 않았습니다.")
        
        try:
            # 모든 고유한 단어들을 수집 (문맥 정보 제외)
            words = set()
            for word1, word2 in word_pairs:
                words.add(word1)
                words.add(word2)
            
            # 배치로 임베딩 생성
            word_list = list(words)
            embeddings_dict = {}
            
            # Azure OpenAI API의 배치 크기 제한을 고려하여 청크 단위로 처리
            chunk_size = 100  # API 제한에 따라 조정 가능
            
            for i in range(0, len(word_list), chunk_size):
                chunk = word_list[i:i + chunk_size]
                
                response = await self.client.embeddings.create(
                    model=self.embedding_deployment,
                    input=chunk
                )
                
                for j, word in enumerate(chunk):
                    embeddings_dict[word] = response.data[j].embedding
            
            # 각 쌍에 대해 유사도 계산
            similarities = []
            for word1, word2 in word_pairs:
                embedding1 = embeddings_dict[word1]
                embedding2 = embeddings_dict[word2]
                
                similarity = self.cosine_similarity(embedding1, embedding2)
                similarities.append(similarity)
            
            logger.info(f"배치 유사도 계산 완료: {len(word_pairs)}개 쌍 처리")
            return similarities
            
        except Exception as e:
            logger.error(f"배치 유사도 계산 중 오류 발생: {e}")
            # 오류 발생 시 개별 계산으로 백업
            similarities = []
            for word1, word2 in word_pairs:
                try:
                    similarity = await self.calculate_word_similarity(word1, word2)
                    similarities.append(similarity)
                except Exception:
                    similarities.append(self._simple_similarity(word1, word2))
            
            return similarities
    
    def _simple_similarity(self, word1: str, word2: str) -> float:
        """
        간단한 문자열 유사도 계산 (백업용)
        """
        if word1.lower() == word2.lower():
            return 1.0
        
        # 레벤슈타인 거리 기반 간단한 유사도
        max_len = max(len(word1), len(word2))
        if max_len == 0:
            return 1.0
        
        # 간단한 문자 기반 유사도
        common_chars = set(word1.lower()) & set(word2.lower())
        all_chars = set(word1.lower()) | set(word2.lower())
        
        if len(all_chars) == 0:
            return 1.0
        
        return len(common_chars) / len(all_chars)
    
    async def close(self):
        """클라이언트 연결 종료"""
        if self.client:
            await self.client.close()
            logger.info("Azure OpenAI 클라이언트 연결이 종료되었습니다.")
