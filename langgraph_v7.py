# =============================================================================
# langgraph_v7.py
# 개선사항 (v6 → v7):
#   1. LLM 모델 분리: 수학 모델 생성/재검토 → gpt-4o, 나머지 → gpt-4o-mini
#   2. 실패 원인별 라우팅 분리: 코드 버그 → regenerate_code / 모델 오류 → review_model
#   3. CoT(Chain-of-Thought) 프롬프트 추가: 수학 모델 생성 정확도 향상
#   4. sorted() dict 비교 버그 수정: key=lambda x: x[0] 명시
#   5. Gurobi status_map 오류 수정: {3: INFEASIBLE, 4: INF_OR_UNBD, 5: UNBOUNDED}
# =============================================================================

# ─────────────────────────────────────────────
# [ 1. Imports ]
# ─────────────────────────────────────────────
from typing import TypedDict, Dict, Any, List, Tuple
from langgraph.graph import StateGraph
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from gurobipy import GRB, GurobiError
from contextlib import redirect_stdout
from datetime import datetime
import os
import re
import io
import json
import networkx as nx
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────
# [ 2. 환경 설정 ]
# ─────────────────────────────────────────────
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"), override=True)

api_key        = os.getenv("OPENAI_API_KEY", "")
embed_api_key  = os.getenv("EMBED_OPENAI_API_KEY", api_key)  # 임베딩 전용 키
USE_LOCAL_LLM  = os.getenv("USE_LOCAL_LLM", "false").lower() == "true"

if not embed_api_key:
    raise EnvironmentError(
        "EMBED_OPENAI_API_KEY가 설정되지 않았습니다. "
        "FAISS 벡터스토어 검색에 OpenAI 임베딩이 필요합니다.\n"
        ".env에 EMBED_OPENAI_API_KEY=<실제 OpenAI 키>를 추가해주세요."
    )

if not api_key and not USE_LOCAL_LLM:
    raise EnvironmentError(
        "OPENAI_API_KEY가 설정되지 않았습니다. "
        ".env 파일을 확인해주세요.\n"
        "발급: https://platform.openai.com/api-keys\n"
        "(로컬 vLLM 사용 시 USE_LOCAL_LLM=true 를 설정하세요)"
    )

# ── LLM 분리 (v7 핵심 변경 1) ──────────────────
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
VLLM_MODEL    = os.getenv("VLLM_MODEL",    "openai/gpt-oss-120b")

if USE_LOCAL_LLM:
    # SSH 터널로 연결된 로컬 vLLM 서버 (H100) 사용
    print(f"[LLM] 로컬 vLLM 사용: {VLLM_BASE_URL} / {VLLM_MODEL}")
    llm_strong = ChatOpenAI(
        model=VLLM_MODEL, temperature=0, max_retries=2,
        base_url=VLLM_BASE_URL, api_key="EMPTY",
    )
    llm_fast = llm_strong  # 로컬 단일 모델로 통일
else:
    # OpenAI 클라우드 모델 사용
    print("[LLM] OpenAI 클라우드 사용: gpt-4o / gpt-4o-mini")
    llm_strong = ChatOpenAI(model="gpt-4o",      temperature=0, openai_api_key=api_key)
    llm_fast   = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=api_key)

# 벡터스토어 경로 (.env에서 오버라이드 가능)
VECTORSTORE_GLOBAL_PATH = os.getenv("VECTORSTORE_GLOBAL_PATH", "vectorstore_local")
VECTORSTORE_DOMAIN_ROOT = os.getenv("VECTORSTORE_DOMAIN_ROOT", "vectorstore_domains_local")

# 최대 재시도 횟수
MAX_ITERATIONS = 3

# 결과 저장 루트 폴더
RESULT_ROOT = "result_data_langgraph"

# 코드 버그로 판단할 에러 패턴 (라우팅 분리용)
CODE_BUG_PATTERNS = [
    "syntax_error", "quicksum", "gurobi_error",
    "model_not_found", "nameerror", "typeerror",
    "attributeerror", "indexerror", "keyerror",
]


# ─────────────────────────────────────────────
# [ 3. 상태 정의 ]
# ─────────────────────────────────────────────
class WorkflowState(TypedDict):
    scenario:           str                  # 입력 시나리오
    examples:           str                  # RAG 긍정 예제
    negative_examples:  str                  # RAG 실패/수정 사례
    math_model:         str                  # 생성된 MILP 수학 모델
    code:               str                  # 생성된 Gurobi 코드
    current_step:       str                  # 현재 실행 단계
    validation_result:  str                  # Gurobi 실행 결과
    iteration_count:    int                  # 재시도 횟수
    optimal_solution:   Dict[str, Any]       # 정답 최적해
    problem_id:         str                  # 문제 ID
    generated_solution: Dict[str, Any]       # 생성된 해
    domain:             str                  # 분류된 도메인
    rewritten_query:    str                  # 재작성된 검색 쿼리
    structure_profile:  Dict[str, Any]       # 구조 메타데이터
    log_dir:            str                  # 실행 로그 저장 폴더
    failure_type:       str                  # 실패 유형 (code_bug / model_error)


# ─────────────────────────────────────────────
# [ 4. 도메인 분류 상수 및 유틸리티 ]
# ─────────────────────────────────────────────
DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "workforce_scheduling": ["shift", "worker", "schedule", "staff", "roster", "nurse", "employee"],
    "transportation":       ["transport", "delivery", "route", "warehouse", "vehicle", "supply", "shipment"],
    "production_planning":  ["production", "factory", "machine", "inventory", "capacity", "batch"],
    "finance":              ["portfolio", "asset", "risk", "investment", "return", "budget"],
    "general_or":           [],
}


def classify_domain(scenario: str) -> str:
    """키워드 매칭으로 도메인 분류"""
    text = scenario.lower()
    best_domain, best_score = "general_or", 0
    for domain, keywords in DOMAIN_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > best_score:
            best_domain, best_score = domain, score
    return best_domain


def extract_structure_profile(text: str) -> Dict[str, Any]:
    """정규식으로 MILP 구조 특징(변수 유형, 제약 유형) 추출"""
    lowered = text.lower()
    constraint_types = {
        "capacity":    "capacity" in lowered,
        "demand":      "demand" in lowered or "satisfy" in lowered,
        "assignment":  "assign" in lowered or "exactly one" in lowered,
        "balance":     "balance" in lowered or "conservation" in lowered,
        "time_window": "time window" in lowered or "deadline" in lowered,
    }
    return {
        "binary_var_hint":       bool(re.search(r"\bbinary\b|\b0-1\b|\byes/no\b", lowered)),
        "integer_var_hint":      bool(re.search(r"\binteger\b|\bdiscrete\b|\bcount\b", lowered)),
        "continuous_var_hint":   bool(re.search(r"\bcontinuous\b|\bflow\b|\bamount\b", lowered)),
        "multi_period_hint":     bool(re.search(r"\bperiod\b|\bweek\b|\bmonth\b|\bquarter\b|\bstage\b|\bt\s*=\s*\d", lowered)),
        "constraint_types":      constraint_types,
        "constraint_count_hint": sum(constraint_types.values()),
    }


def structure_similarity_score(query_profile: Dict[str, Any], doc_text: str) -> float:
    """쿼리와 문서 간 구조 유사도 점수 계산"""
    doc_profile = extract_structure_profile(doc_text)
    score = sum(
        0.2 for key in ["binary_var_hint", "integer_var_hint", "continuous_var_hint", "multi_period_hint"]
        if query_profile.get(key) == doc_profile.get(key)
    )
    q_c = query_profile.get("constraint_types", {})
    d_c = doc_profile.get("constraint_types", {})
    score += sum(0.15 for k in q_c if q_c.get(k) and d_c.get(k))
    return score


def token_overlap_score(query: str, text: str) -> float:
    """3글자 이상 영어 토큰 기준 오버랩 비율"""
    query_tokens = set(re.findall(r"[a-zA-Z]{3,}", query.lower()))
    text_tokens  = set(re.findall(r"[a-zA-Z]{3,}", text.lower()))
    if not query_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens)


def safe_rewrite_query(scenario: str) -> str:
    """LLM으로 시나리오를 간결한 기술 검색 쿼리로 재작성 (실패 시 원문 반환)"""
    prompt = ChatPromptTemplate.from_template(
        "You rewrite user optimization scenarios into concise technical retrieval queries.\n"
        "Return only one line in English.\n\nScenario:\n{scenario}"
    )
    try:
        response = (prompt | llm_fast).invoke({"scenario": scenario})
        return response.content.strip() or scenario
    except Exception:
        return scenario


def classify_failure_type(validation_result: str) -> str:
    """
    실패 원인을 분류:
    - code_bug  : 코드 문법/런타임 오류 → 수학 모델은 그대로, 코드만 재생성
    - model_error: 모델 자체 오류(infeasible 등) → 수학 모델부터 재검토
    """
    result_lower = validation_result.lower()
    if any(pattern in result_lower for pattern in CODE_BUG_PATTERNS):
        return "code_bug"
    return "model_error"


def load_negative_cases(path: str = "rag_data/negative_rag_cases.json") -> List[Dict[str, Any]]:
    """실패/수정 사례 JSON 로드"""
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_to_file(content: str, filename: str, folder: str = RESULT_ROOT) -> None:
    """지정 폴더에 파일 저장 (폴더 없으면 자동 생성)"""
    os.makedirs(folder, exist_ok=True)
    filepath = os.path.join(folder, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"파일 저장 완료: {filepath}")


def initialize_run_directories(run_timestamp: str) -> Dict[str, str]:
    """실행 단위 결과 디렉터리 생성"""
    run_root = os.path.join(RESULT_ROOT, f"run_{run_timestamp}")
    paths = {
        "run_root":      run_root,
        "problems_root": os.path.join(run_root, "problems"),
        "logs_root":     os.path.join(run_root, "gurobi_logs"),
        "summary_root":  os.path.join(run_root, "summary"),
    }
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
    return paths


def latex_to_markdown(latex_input: str, domain: str = "") -> str:
    """LLM 응답(LaTeX 포함 텍스트)을 Markdown 형식으로 변환"""
    title = domain.replace("_", " ").title() if domain else "MILP"
    output = f"# {title} MILP 모델\n\n"
    output += "## 결정변수\n\n"
    output += re.sub(
        r"\\\[([\s\S]*?)\\\]",
        lambda m: f"$$\n{m.group(1).strip()}\n$$\n",
        latex_input.split("목적함수:")[0]
    )
    output += "\n## 목적함수\n\n"
    obj = re.search(r"목적함수:\s*\\\[([\s\S]*?)\\\]", latex_input)
    if obj:
        output += f"$$\n{obj.group(1).strip()}\n$$\n\n"

    output += "## 제약조건\n\n"
    for i, (title_c, eqn) in enumerate(re.findall(r"\d+\. (.*?)\s*\\\[([\s\S]*?)\\\]", latex_input), 1):
        output += f"**{i}. {title_c.strip()}**\n\n$$\n{eqn.strip()}\n$$\n\n"
    return output


# ─────────────────────────────────────────────
# [ 5. 프롬프트 정의 ]
# ─────────────────────────────────────────────

# ── 수학 모델 생성 프롬프트 (CoT 추가, gpt-4o 사용) ──
MATH_MODEL_PROMPT = ChatPromptTemplate.from_template("""
당신은 운영 연구(Operations Research) 및 수리 최적화 분야의 최고 전문가입니다.
사용자가 텍스트로 설명하는 문제를 분석하여 완전하고 정확한 MILP 수리 모델로 공식화하세요.

[추론 순서 - 반드시 이 순서대로 단계별로 작성하세요]
Step 1. 문제 구조 파악
  - 단일 기간 문제인가, 다기간(multi-period) 문제인가?
  - 다기간이라면 시간 인덱스 집합 T를 먼저 정의하세요.
  - 최소화인가 최대화인가?

Step 2. 누락되기 쉬운 요소 체크리스트 (각 항목을 반드시 확인)
  □ 초기 재고/자원이 주어졌는가? → 초기 조건 제약 추가
  □ 재고/자원이 기간 간 이월되는가? → 재고 균형 제약 추가
  □ 지연/패널티 변수가 다음 기간 수요에 누적되는가?
  □ 특정 기간에 생산/사용 불가 조건이 있는가?
  □ 변수의 상한/하한이 명시되었는가?
  □ Big-M이 필요한 경우 적절한 값인가?

Step 3. 변수 유형 결정
  - 연속(continuous) / 정수(integer) / 이진(binary) 명확히 구분

Step 4. 제약조건 완전성 검토
  - 모든 제약이 나열되었는지 확인
  - 제약 간 충돌(infeasibility) 여부 확인 후 필요 시 수정

Step 5. 최종 모델 정리
  - 집합, 파라미터, 변수, 목적함수, 제약조건 순서로 정리

[참고 예제 - RAG]
{examples}

[문제 구조 메타데이터]
{structure_profile}

[유사 실패/수정 사례 - Negative RAG]
{negative_examples}

[시나리오]
{scenario}

[응답 형식]
- Step 1~4 추론 과정 (간략히)
- 집합 정의
- 파라미터 정의
- 결정변수 정의 (변수 유형 명시)
- 목적함수 (LaTeX)
- 제약조건 (LaTeX, 번호 및 의미 설명 포함)
""")

# ── 코드 생성 프롬프트 (gpt-4o-mini 사용) ──
CODE_GENERATION_PROMPT = ChatPromptTemplate.from_template("""
당신은 수리최적화 전문가입니다. 주어진 MILP 모델을 Gurobi Python 코드로 구현하세요.

[요구 사항]
- 실행 가능한 gurobipy 문법으로 작성
- 모델 객체 변수명은 반드시 `model`로 통일 (검증 로직이 model 변수를 탐색함)
- quicksum() 사용 시 반드시 리스트/제너레이터를 단일 인자로 전달
  올바른 예: quicksum(x[i] for i in range(n))
  잘못된 예: quicksum(x[0], x[1], x[2])
- 모든 변수와 제약조건을 정확히 구현
- 결과 출력 코드 포함 (목적함수 값, 주요 변수값)
- 완전한 Python 문법 준수 (중복/불완전 코드 금지)

[MILP 모델]
{math_model}

[시나리오]
{scenario}

응답은 반드시 아래 형식으로:
```python
from gurobipy import Model, GRB, quicksum
# 코드 작성
```
""")

# ── 코드 버그 수정 프롬프트 (gpt-4o-mini 사용) ──
CODE_FIX_PROMPT = ChatPromptTemplate.from_template("""
Gurobi 코드 실행 중 오류가 발생했습니다. 수학 모델은 그대로 유지하고 코드만 수정하세요.

[오류 메시지]
{validation_result}

[기존 코드]
{code}

[MILP 모델 (수정하지 말 것)]
{math_model}

[자주 발생하는 오류 패턴]
- quicksum(a, b, c) → quicksum([a, b, c]) 또는 quicksum(x for x in [...])
- 모델 객체명이 model이 아닌 경우 → 반드시 model로 통일
- 인덱스 불일치 (1-based vs 0-based)
- 변수 참조 전 addVar/addVars 누락

수정된 완전한 Python 코드만 반환하세요:
```python
from gurobipy import Model, GRB, quicksum
# 수정된 코드
```
""")

# ── 수학 모델 재검토 프롬프트 (gpt-4o 사용) ──
MODEL_REVIEW_PROMPT = ChatPromptTemplate.from_template("""
Gurobi 모델이 실패했습니다. 수학 모델 자체의 문제를 분석하고 수정하세요.

[실패 유형]
{validation_result}

[기존 MILP 모델]
{math_model}

[시나리오]
{scenario}

[참고 실패/수정 사례]
{negative_examples}

[분석 체크리스트]
□ 재고 균형 제약에서 초기 재고(t=0) 처리가 올바른가?
□ 지연(late delivery) 변수가 다음 기간 수요에 올바르게 반영되는가?
□ 제약 간 충돌(infeasibility)이 없는가?
□ 변수 범위(상한/하한)가 적절한가?
□ Big-M 값이 너무 크거나 작지 않은가?

[요구 사항]
- 체크리스트 기반으로 문제점을 먼저 명시
- 수정된 결정변수, 목적함수, 제약조건을 LaTeX로 표현
- 수정 이유 설명 포함
""")


# ─────────────────────────────────────────────
# [ 6. 워크플로우 노드 ]
# ─────────────────────────────────────────────

def classify_and_rewrite_query(state: WorkflowState) -> WorkflowState:
    """Node 0: 도메인 분류 + 쿼리 재작성 + 구조 프로필 추출 (llm_fast)"""
    print("\n=== [Node 0] Query Rewriting + Domain Classification ===")
    scenario = state["scenario"]

    state["domain"]            = classify_domain(scenario)
    state["rewritten_query"]   = safe_rewrite_query(scenario)
    state["structure_profile"] = extract_structure_profile(scenario)
    state["current_step"]      = "query_prepared"
    state["failure_type"]      = ""

    print(f"  도메인      : {state['domain']}")
    print(f"  재작성 쿼리 : {state['rewritten_query']}")
    print(f"  다기간 문제 : {state['structure_profile'].get('multi_period_hint', False)}")
    return state


def retrieve_examples(state: WorkflowState) -> WorkflowState:
    """Node 1: FAISS 벡터스토어에서 긍정 예제 검색 (도메인별 → 글로벌 폴백)"""
    print("\n=== [Node 1] Positive RAG 검색 ===")
    query  = state.get("rewritten_query") or state["scenario"]
    domain = state.get("domain", "general_or")

    candidates = [
        os.path.join(VECTORSTORE_DOMAIN_ROOT, domain),
        VECTORSTORE_GLOBAL_PATH,
    ]

    store = None
    for path in candidates:
        if os.path.exists(path):
            try:
                embeddings = OpenAIEmbeddings(
                    api_key=embed_api_key,
                    base_url="https://api.openai.com/v1",  # 항상 실제 OpenAI 사용
                )
                store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
                print(f"  벡터스토어 로드: {path}")
                break
            except Exception as e:
                print(f"  로드 실패 ({path}): {e}")

    if store is None:
        print("  사용 가능한 벡터스토어 없음 → 예제 없이 진행")
        state["examples"]     = ""
        state["current_step"] = "examples_retrieved"
        return state

    raw_results   = store.similarity_search(query, k=8)
    query_profile = state.get("structure_profile", {})

    reranked: List[Tuple[float, Any]] = sorted(
        [(structure_similarity_score(query_profile, doc.page_content), doc) for doc in raw_results],
        key=lambda x: x[0],   # ← v6 버그 수정: dict 비교 방지
        reverse=True,
    )
    final_docs = [doc for _, doc in reranked[:3]]

    print(f"  최종 선택된 예제 수: {len(final_docs)}")
    for i, doc in enumerate(final_docs, 1):
        print(f"\n  [예제 {i}]\n  {doc.page_content[:300]}...")

    state["examples"]     = "\n\n---\n\n".join(doc.page_content for doc in final_docs)
    state["current_step"] = "examples_retrieved"
    return state


def retrieve_negative_examples(state: WorkflowState) -> WorkflowState:
    """Node 2: JSON에서 실패/수정 사례 검색 (토큰 오버랩 기반)"""
    print("\n=== [Node 2] Negative RAG 검색 ===")
    query  = state.get("rewritten_query") or state["scenario"]
    domain = state.get("domain", "general_or")
    cases  = load_negative_cases()

    if not cases:
        print("  Negative case 데이터 없음 → 생략")
        state["negative_examples"] = ""
        state["current_step"]      = "negative_examples_retrieved"
        return state

    scored = []
    for case in cases:
        if case.get("domain", "general_or") not in [domain, "general_or"]:
            continue
        search_text = " ".join([
            str(case.get("scenario", "")),
            str(case.get("error_signature", "")),
            str(case.get("fix_summary", "")),
        ])
        scored.append((token_overlap_score(query, search_text), case))

    # ← v6 버그 수정: key=lambda x: x[0] 명시
    top_cases = [c for score, c in sorted(scored, key=lambda x: x[0], reverse=True)[:2] if score > 0]

    if not top_cases:
        print("  유사한 Negative case 없음")
        state["negative_examples"] = ""
    else:
        blocks = [
            f"[Negative Case {i}]\n"
            f"- Scenario: {c.get('scenario', '')}\n"
            f"- Error: {c.get('error_signature', '')}\n"
            f"- Root Cause: {c.get('root_cause', '')}\n"
            f"- Fix: {c.get('fix_summary', '')}"
            for i, c in enumerate(top_cases, 1)
        ]
        state["negative_examples"] = "\n\n".join(blocks)
        print(state["negative_examples"])

    state["current_step"] = "negative_examples_retrieved"
    return state


def generate_math_model(state: WorkflowState) -> WorkflowState:
    """Node 3: CoT 프롬프트 + gpt-4o로 MILP 수학 모델 생성"""
    print("\n=== [Node 3] MILP 수학 모델 생성 (gpt-4o) ===")

    response = (MATH_MODEL_PROMPT | llm_strong).invoke({   # ← llm_strong 사용
        "examples":          state["examples"],
        "scenario":          state["scenario"],
        "structure_profile": json.dumps(state.get("structure_profile", {}), ensure_ascii=False),
        "negative_examples": state.get("negative_examples", ""),
    })

    state["math_model"]   = response.content
    state["current_step"] = "math_model_generated"

    print(latex_to_markdown(response.content, state.get("domain", "")))
    return state


def generate_code(state: WorkflowState) -> WorkflowState:
    """Node 4: MILP 모델 → Gurobi 코드 생성 (llm_fast) + 문법 검사"""
    print("\n=== [Node 4] Gurobi 코드 생성 (gpt-4o-mini) ===")

    response = (CODE_GENERATION_PROMPT | llm_fast).invoke({
        "math_model": state["math_model"],
        "scenario":   state["scenario"],
    })

    raw = response.content
    if "```python" in raw:
        code = raw.split("```python")[1].split("```")[0].strip()
    elif "```" in raw:
        code = raw.split("```")[1].split("```")[0].strip()
    else:
        code = raw.strip()

    try:
        compile(code, "<string>", "exec")
        print("  문법 검사 통과")
    except SyntaxError as e:
        print(f"  문법 오류: {e}")
        state["validation_result"] = f"syntax_error: {e}"
        state["current_step"]      = "validation_failed"
        state["failure_type"]      = "code_bug"
        return state

    print(code)
    state["code"]         = code
    state["current_step"] = "code_generated"
    return state


def fix_code(state: WorkflowState) -> WorkflowState:
    """Node 4b: 코드 버그만 수정 (수학 모델 유지, llm_fast) ← 신규 노드"""
    print(f"\n=== [Node 4b] 코드 버그 수정 (시도 {state['iteration_count'] + 1}/{MAX_ITERATIONS}) ===")
    print(f"  오류: {state['validation_result']}")

    response = (CODE_FIX_PROMPT | llm_fast).invoke({
        "validation_result": state["validation_result"],
        "code":              state["code"],
        "math_model":        state["math_model"],
    })

    raw = response.content
    if "```python" in raw:
        code = raw.split("```python")[1].split("```")[0].strip()
    elif "```" in raw:
        code = raw.split("```")[1].split("```")[0].strip()
    else:
        code = raw.strip()

    try:
        compile(code, "<string>", "exec")
        print("  문법 검사 통과")
    except SyntaxError as e:
        print(f"  문법 오류: {e}")
        state["validation_result"] = f"syntax_error: {e}"

    print(code)
    state["code"]            = code
    state["current_step"]    = "code_fixed"
    state["iteration_count"] += 1
    return state


def validate_gurobi_code(state: WorkflowState) -> WorkflowState:
    """Node 5: Gurobi 코드 실행 및 최적해 검증"""
    print("\n=== [Node 5] Gurobi 코드 검증 ===")
    output_buffer = io.StringIO()
    problem_id    = state.get("problem_id", "unknown_problem")
    log_dir       = state.get("log_dir", RESULT_ROOT)

    try:
        namespace = {}
        with redirect_stdout(output_buffer):
            exec(state["code"], namespace)

        captured = output_buffer.getvalue()
        model    = namespace.get("model")

        if model is None:
            print("  'model' 객체를 찾을 수 없음")
            state["validation_result"] = "model_not_found"
            state["current_step"]      = "validation_failed"
            state["failure_type"]      = "code_bug"
            save_to_file(captured, f"{problem_id}_gurobi_error.txt", log_dir)
            return state

        print(f"  모델 상태 코드: {model.status}")

        if model.status == GRB.OPTIMAL:
            print(f"  최적해 발견! 목적함수 값: {model.objVal}")
            state["validation_result"]  = "success"
            state["current_step"]       = "validation_success"
            state["failure_type"]       = ""
            state["generated_solution"] = {"objective_value": model.objVal, "status": "optimal"}
            save_to_file(captured, f"{problem_id}_gurobi_result.txt", log_dir)
        else:
            # ← v6 버그 수정: 올바른 Gurobi status 코드
            status_map = {3: "INFEASIBLE", 4: "INF_OR_UNBD", 5: "UNBOUNDED"}
            status_str = status_map.get(model.status, f"STATUS_{model.status}")
            print(f"  최적해 없음: {status_str}")
            state["validation_result"] = status_str.lower()
            state["current_step"]      = "validation_failed"
            state["failure_type"]      = "model_error"
            save_to_file(captured, f"{problem_id}_gurobi_error.txt", log_dir)

    except GurobiError as e:
        print(f"  Gurobi 에러: {e}")
        state["validation_result"] = f"gurobi_error: {e}"
        state["current_step"]      = "validation_failed"
        state["failure_type"]      = "code_bug"
        save_to_file(str(e), f"{problem_id}_gurobi_error.txt", log_dir)

    except Exception as e:
        print(f"  실행 에러: {e}")
        state["validation_result"] = f"error: {e}"
        state["current_step"]      = "validation_failed"
        state["failure_type"]      = classify_failure_type(str(e))
        save_to_file(str(e), f"{problem_id}_gurobi_error.txt", log_dir)

    print(f"  검증 결과  : {state['validation_result']}")
    print(f"  실패 유형  : {state.get('failure_type', '')}")
    return state


def review_math_model(state: WorkflowState) -> WorkflowState:
    """Node 6: 모델 자체 오류 재검토 (gpt-4o 사용)"""
    print(f"\n=== [Node 6] 수학 모델 재검토 (시도 {state['iteration_count'] + 1}/{MAX_ITERATIONS}, gpt-4o) ===")
    print(f"  실패 원인: {state['validation_result']}")

    response = (MODEL_REVIEW_PROMPT | llm_strong).invoke({   # ← llm_strong 사용
        "validation_result": state["validation_result"],
        "math_model":        state["math_model"],
        "scenario":          state["scenario"],
        "negative_examples": state.get("negative_examples", ""),
    })

    state["math_model"]      = response.content
    state["current_step"]    = "math_model_reviewed"
    state["iteration_count"] += 1

    print(latex_to_markdown(response.content, state.get("domain", "")))
    return state


def should_continue(state: WorkflowState) -> str:
    """
    라우팅 함수 (v7 핵심 변경 2):
    - 성공         → end
    - 반복 초과    → end
    - 코드 버그    → fix_code  (수학 모델 유지, 코드만 재생성)
    - 모델 오류    → review_model (수학 모델부터 재검토)
    """
    if state["current_step"] == "validation_success":
        return "end"

    if state["iteration_count"] >= MAX_ITERATIONS:
        print(f"\n최대 재시도 횟수({MAX_ITERATIONS}회) 도달 → 종료")
        return "end"

    failure_type = state.get("failure_type", "model_error")

    if failure_type == "code_bug":
        print(f"  → 코드 버그 감지: 코드만 재생성 (fix_code)")
        return "fix_code"
    else:
        print(f"  → 모델 오류 감지: 수학 모델 재검토 (review_model)")
        return "review_model"


# ─────────────────────────────────────────────
# [ 7. 유틸리티 함수 ]
# ─────────────────────────────────────────────

def build_workflow() -> StateGraph:
    """워크플로우 그래프 구성 및 반환"""
    workflow = StateGraph(WorkflowState)

    # 노드 등록
    workflow.add_node("classify_and_rewrite_query", classify_and_rewrite_query)
    workflow.add_node("retrieve_examples",          retrieve_examples)
    workflow.add_node("retrieve_negative_examples", retrieve_negative_examples)
    workflow.add_node("generate_math_model",        generate_math_model)
    workflow.add_node("generate_code",              generate_code)
    workflow.add_node("validate_code",              validate_gurobi_code)
    workflow.add_node("fix_code",                   fix_code)          # ← 신규
    workflow.add_node("review_model",               review_math_model)
    workflow.add_node("end",                        lambda x: x)

    # 순차 엣지
    workflow.add_edge("classify_and_rewrite_query", "retrieve_examples")
    workflow.add_edge("retrieve_examples",          "retrieve_negative_examples")
    workflow.add_edge("retrieve_negative_examples", "generate_math_model")
    workflow.add_edge("generate_math_model",        "generate_code")
    workflow.add_edge("generate_code",              "validate_code")

    # 조건부 엣지 (v7: 3방향 라우팅)
    workflow.add_conditional_edges("validate_code", should_continue, {
        "end":          "end",
        "fix_code":     "fix_code",       # ← 신규: 코드 버그 경로
        "review_model": "review_model",
    })

    # fix_code → validate_code (코드 수정 후 바로 재검증)
    workflow.add_edge("fix_code",     "validate_code")
    # review_model → generate_code (모델 수정 후 코드 처음부터 재생성)
    workflow.add_edge("review_model", "generate_code")

    workflow.set_entry_point("classify_and_rewrite_query")
    workflow.set_finish_point("end")
    return workflow


def visualize_workflow(workflow: StateGraph, filename: str = "workflow_graph.png") -> None:
    """워크플로우 그래프를 PNG로 시각화"""
    G = nx.DiGraph()
    for node in workflow.nodes:
        G.add_node(node)
    for edge in workflow.edges:
        G.add_edge(edge[0], edge[1])

    plt.figure(figsize=(14, 9))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(G, pos, with_labels=True, node_color="lightblue",
            node_size=2000, arrowsize=20, font_size=9, font_weight="bold")
    plt.savefig(filename)
    plt.close()
    print(f"워크플로우 그래프 저장: {filename}")


def read_dataset(file_path: str) -> Dict[str, Any]:
    """JSON 데이터셋 파일 로드"""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_solutions(generated: Dict[str, Any], optimal: Dict[str, Any]) -> Dict[str, Any]:
    """생성된 해와 정답 최적해 비교"""
    gen_val = generated.get("objective_value")
    opt_val = optimal["objective_value"]
    match   = abs(gen_val - opt_val) < 1e-6 if gen_val is not None else False
    return {
        "expected_value":             opt_val,
        "generated_value":            gen_val,
        "objective_value_match":      match,
        "objective_value_difference": abs(gen_val - opt_val) if gen_val is not None else None,
    }


def save_test_results(
    results: List[Dict[str, Any]],
    dataset_path: str,
    summary_dir: str,
    run_timestamp: str,
) -> str:
    dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
    out_path = os.path.join(summary_dir, f"test_results_{dataset_name}_{run_timestamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n전체 테스트 결과 저장: {out_path}")
    return out_path


def build_summary_metrics(all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total     = len(all_results)
    validated = sum(1 for r in all_results if r["validation_status"] == "success")
    matched   = sum(
        1 for r in all_results
        if r["validation_status"] == "success"
        and r.get("solution_comparison", {}).get("objective_value_match")
    )
    failures = [
        r for r in all_results
        if not (r["validation_status"] == "success"
                and r.get("solution_comparison", {}).get("objective_value_match"))
    ]
    return {
        "total_problems":          total,
        "validated_problems":      validated,
        "matched_problems":        matched,
        "failed_problems":         total - matched,
        "validation_success_rate": (validated / total) if total else 0.0,
        "match_rate":              (matched / total) if total else 0.0,
        "failures": [
            {
                "problem_id":        r["problem_id"],
                "validation_status": r["validation_status"],
                "failure_type":      r.get("failure_type", ""),
                "expected_value":    (r.get("solution_comparison") or {}).get("expected_value"),
                "generated_value":   (r.get("solution_comparison") or {}).get("generated_value"),
                "difference":        (r.get("solution_comparison") or {}).get("objective_value_difference"),
            }
            for r in failures
        ],
    }


def save_summary_metrics(summary: Dict[str, Any], summary_dir: str, run_timestamp: str) -> str:
    out_path = os.path.join(summary_dir, f"summary_metrics_{run_timestamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"요약 지표 저장: {out_path}")
    return out_path


def print_summary(summary: Dict[str, Any]) -> None:
    total     = summary["total_problems"]
    validated = summary["validated_problems"]
    matched   = summary["matched_problems"]

    print("\n" + "=" * 60)
    print("=== 테스트 결과 요약 ===")
    print(f"  총 문제 수           : {total}")
    print(f"  Gurobi 검증 성공     : {validated}")
    print(f"  최적해 일치          : {matched}")
    print(f"  실패                 : {total - matched}")
    print(f"  정답 일치율          : {summary['match_rate']:.1%}")
    print("=" * 60)

    failures = summary.get("failures", [])
    if failures:
        print("\n=== 실패 문제 상세 ===")
        for f in failures:
            print(f"\n  문제 ID   : {f['problem_id']}")
            print(f"  상태      : {f['validation_status']}")
            print(f"  실패 유형 : {f.get('failure_type', '-')}")
            if f.get("expected_value") is not None:
                print(f"  예상 값   : {f['expected_value']}")
                print(f"  생성 값   : {f['generated_value']}")
                print(f"  차이      : {f['difference']}")


# ─────────────────────────────────────────────
# [ 8. 메인 실행 ]
# ─────────────────────────────────────────────
def main():
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dirs      = initialize_run_directories(run_timestamp)

    workflow = build_workflow()
    visualize_workflow(workflow, os.path.join(run_dirs["run_root"], "workflow_graph.png"))
    app = workflow.compile()

    dataset_path = "../workforce_scheduling_data/workforce_scheduling_dataset_IndustryOR.json"
    print(f"\n데이터셋 로드: {dataset_path}")
    dataset = read_dataset(dataset_path)

    all_results = []

    for i, problem_data in enumerate(dataset["workforce_scheduling"], 1):
        problem_id     = f"problem_{i}"
        problem_folder = os.path.join(run_dirs["problems_root"], problem_id)

        print(f"\n{'=' * 60}")
        print(f"[{problem_id}] 실행 시작")
        print("=" * 60)

        initial_state: WorkflowState = {
            "scenario":           problem_data["en_question"],
            "examples":           "",
            "negative_examples":  "",
            "math_model":         "",
            "code":               "",
            "current_step":       "start",
            "validation_result":  "",
            "iteration_count":    0,
            "optimal_solution":   {"objective_value": float(problem_data["en_answer"])},
            "problem_id":         problem_id,
            "generated_solution": {},
            "domain":             "",
            "rewritten_query":    "",
            "structure_profile":  {},
            "log_dir":            run_dirs["logs_root"],
            "failure_type":       "",
        }

        result = app.invoke(initial_state)

        # 결과 파일 저장
        markdown_output = latex_to_markdown(result["math_model"], result.get("domain", ""))
        save_to_file(markdown_output,  "math_model.md",  problem_folder)
        save_to_file(result["code"],   "gurobi_code.py", problem_folder)

        # 최적해 비교
        comparison = None
        if result["validation_result"] == "success":
            comparison = compare_solutions(
                result.get("generated_solution", {}),
                initial_state["optimal_solution"],
            )
            print(f"\n  예상 값: {comparison['expected_value']}")
            print(f"  생성 값: {comparison['generated_value']}")
            print(f"  일치   : {comparison['objective_value_match']}")

        all_results.append({
            "problem_id":          problem_id,
            "scenario":            problem_data["en_question"],
            "domain":              result.get("domain", ""),
            "rewritten_query":     result.get("rewritten_query", ""),
            "structure_profile":   result.get("structure_profile", {}),
            "expected_answer":     float(problem_data["en_answer"]),
            "validation_status":   result["validation_result"],
            "iteration_count":     result["iteration_count"],
            "failure_type":        result.get("failure_type", ""),
            "math_model":          result["math_model"],
            "code":                result["code"],
            "solution_comparison": comparison,
            "files": {
                "math_model":  f"{problem_folder}/math_model.md",
                "gurobi_code": f"{problem_folder}/gurobi_code.py",
            },
        })

    save_test_results(all_results, dataset_path, run_dirs["summary_root"], run_timestamp)
    summary = build_summary_metrics(all_results)
    save_summary_metrics(summary, run_dirs["summary_root"], run_timestamp)
    print_summary(summary)


if __name__ == "__main__":
    main()