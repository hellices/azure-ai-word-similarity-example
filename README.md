# Word Similarity Service

Azure AI Foundry와 통합된 단어 유사도 분석 서비스입니다. FastAPI와 Azure OpenAI를 활용하여 두 단어 간의 의미적 유사도를 계산합니다.

## 🌟 주요 기능

- **AI 임베딩 기반 유사도 계산**: Azure OpenAI text-embedding-3-small 모델과 numpy 코사인 유사도를 활용한 정확한 의미적 유사도 분석
- **배치 처리 최적화**: 여러 단어 쌍의 효율적인 일괄 처리 지원
- **웹 인터페이스**: 사용자 친화적인 웹 UI
- **REST API**: 프로그래밍적 접근을 위한 RESTful API
- **다국어 지원**: 한국어, 영어 등 다양한 언어 지원
- **오류 복구**: API 오류 시 백업 유사도 계산 기능

## 🚀 빠른 시작

### 1. 프로젝트 클론 및 설정

```bash
cd /home/inhwanhwang/python/word-similarity
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
```

`.env` 파일을 편집하여 Azure OpenAI 설정을 입력하세요:

```env
# Azure OpenAI Configuration
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_API_KEY=your_api_key_here
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4
AZURE_OPENAI_API_VERSION=2024-02-15-preview
```

### 3. 의존성 설치 및 실행

UV를 사용한 실행:
```bash
# 의존성이 이미 설치되어 있으므로 바로 실행 가능
./start.sh
```

또는 직접 실행:
```bash
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. 서비스 접속

- **웹 인터페이스**: http://localhost:8000
- **API 문서**: http://localhost:8000/docs
- **헬스체크**: http://localhost:8000/health

## 🔧 Docker 실행

### Docker Compose 사용

```bash
# 환경 변수 설정 후
docker-compose up -d
```

### Docker 직접 실행

```bash
# 이미지 빌드
docker build -t word-similarity .

# 컨테이너 실행
docker run -p 8000:8000 --env-file .env word-similarity
```

## 📚 API 사용법

### 단일 단어 유사도 계산

```bash
curl -X POST "http://localhost:8000/api/similarity" \
  -H "Content-Type: application/json" \
  -d '{
    "word1": "사과",
    "word2": "과일"
  }'
```

### 배치 처리

```bash
curl -X POST "http://localhost:8000/api/similarity/batch" \
  -H "Content-Type: application/json" \
  -d '[
    {"word1": "사과", "word2": "과일"},
    {"word1": "자동차", "word2": "차량"},
    {"word1": "컴퓨터", "word2": "노트북"}
  ]'
```

## 🏗️ 프로젝트 구조

```
word-similarity/
├── app/
│   ├── __init__.py
│   ├── models.py          # Pydantic 모델
│   ├── azure_client.py    # Azure OpenAI 클라이언트
│   ├── templates/
│   │   └── index.html     # 웹 UI 템플릿
│   └── static/
│       └── style.css      # 스타일시트
├── main.py                # FastAPI 애플리케이션
├── pyproject.toml         # 프로젝트 설정
├── uv.lock                # 의존성 락 파일
├── .env.example           # 환경 변수 예시
├── start.sh              # 시작 스크립트
├── Dockerfile            # Docker 설정
├── docker-compose.yml    # Docker Compose 설정
└── README.md             # 프로젝트 문서
```

## ⚙️ 환경 변수

| 변수명 | 설명 | 필수여부 | 기본값 |
|--------|------|----------|--------|
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI 엔드포인트 | ✅ | - |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API 키 | ✅* | - |
| `AZURE_OPENAI_DEPLOYMENT_NAME` | 배포된 GPT 모델 이름 | ❌ | gpt-4 |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | 배포된 임베딩 모델 이름 | ❌ | text-embedding-3-small |
| `AZURE_OPENAI_API_VERSION` | API 버전 | ❌ | 2024-02-15-preview |
| `AZURE_CLIENT_ID` | Azure 클라이언트 ID (Managed Identity 사용시) | ❌ | - |
| `AZURE_TENANT_ID` | Azure 테넌트 ID (Service Principal 사용시) | ❌ | - |
| `AZURE_CLIENT_SECRET` | Azure 클라이언트 시크릿 (Service Principal 사용시) | ❌ | - |
| `APP_TITLE` | 애플리케이션 제목 | ❌ | Word Similarity Service |
| `APP_VERSION` | 애플리케이션 버전 | ❌ | 1.0.0 |
| `DEBUG` | 디버그 모드 | ❌ | false |

*API 키 또는 Azure AD 인증 중 하나는 필수

## 🔐 인증 방식

### 1. API 키 인증 (권장)
```env
AZURE_OPENAI_API_KEY=your_api_key_here
```

### 2. Azure AD 인증 (Managed Identity)
```env
# Managed Identity 사용 (Azure 리소스에서 실행시)
# 추가 설정 불필요
```

### 3. Service Principal 인증
```env
AZURE_CLIENT_ID=your_client_id
AZURE_TENANT_ID=your_tenant_id
AZURE_CLIENT_SECRET=your_client_secret
```

## � 기술적 세부 정보

### 임베딩 기반 유사도 계산

이 서비스는 Azure OpenAI의 `text-embedding-3-small` 모델을 사용하여 단어의 의미를 벡터로 변환하고, numpy를 활용한 코사인 유사도를 계산합니다:

```python
def cosine_similarity(query_embedding, embeddings, distance_metric='cosine'):
    if distance_metric == 'cosine':
        # numpy 배열로 변환
        query_vec = np.array(query_embedding)
        embed_vec = np.array(embeddings)
        
        # 코사인 유사도 계산
        dot_product = np.dot(query_vec, embed_vec)
        norm_query = np.linalg.norm(query_vec)
        norm_embed = np.linalg.norm(embed_vec)
        
        cosine_sim = dot_product / (norm_query * norm_embed)
        
        # 0과 1 사이의 값으로 정규화
        similarity_score = (cosine_sim + 1) / 2
        
        return similarity_score
```

### 배치 처리 최적화

- 여러 단어 쌍을 처리할 때 고유한 텍스트들을 식별하여 중복 임베딩 생성을 방지
- Azure OpenAI API의 배치 크기 제한을 고려한 청크 단위 처리
- 임베딩 캐싱을 통한 성능 최적화

### 오류 복구 메커니즘

- Azure OpenAI API 오류 시 간단한 문자열 기반 유사도로 백업
- 배치 처리 실패 시 개별 처리로 자동 전환
- 로깅을 통한 상세한 오류 추적

## �📊 응답 예시

```json
{
  "word1": "사과",
  "word2": "과일",
  "similarity_score": 0.85,
  "context": null,
  "error": null
}
```

## 🛠️ 개발

### 의존성 추가

```bash
uv add package_name
```

### 개발 서버 실행

```bash
uv run uvicorn main:app --reload
```

### 코드 포맷팅

```bash
uv run black .
uv run isort .
```

## 📝 라이센스

MIT License

## 🤝 기여

1. 포크
2. 기능 브랜치 생성 (`git checkout -b feature/amazing-feature`)
3. 변경사항 커밋 (`git commit -m 'Add amazing feature'`)
4. 브랜치 푸시 (`git push origin feature/amazing-feature`)
5. Pull Request 생성

## ❓ 문제 해결

### 일반적인 문제들

1. **Azure OpenAI 연결 실패**
   - Azure OpenAI 엔드포인트와 API 키가 올바른지 확인
   - 모델 배포 이름이 정확한지 확인

2. **패키지 import 오류**
   - `uv sync`로 의존성 재설치

3. **포트 충돌**
   - 다른 포트 사용: `uvicorn main:app --port 8001`