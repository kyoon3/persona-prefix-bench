"""Synthetic persona-evaluation workload (Taleweavers-style).

One SNS post is evaluated by N personas. Two prompt layouts:

  post_first:    [system][post][persona_i][instruction]  -> post is a shared prefix
  persona_first: [system][persona_i][post][instruction]  -> only the system prompt is shared

Each trial uses a different post (seeded), so trials never hit each other's prefix cache.
Post length is trimmed to an exact token count with the served model's tokenizer.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

SYSTEM = (
    "너는 SNS 게시물에 대한 독자 반응을 시뮬레이션하는 평가자다. "
    "주어진 페르소나의 관점에서만 판단하고, 반드시 지정된 형식으로 답한다.\n\n"
)

INSTRUCTION = (
    "\n\n[지시]\n위 페르소나로서 이 게시물을 읽은 반응을 평가하라. "
    "형식: 감정(긍정/중립/부정), 공유 의향(0~10), 불편한 지점 한 줄, 개선 제안 한 줄."
)

_SENTENCES = [
    "오늘 회사 근처에 새로 생긴 카페에 다녀왔다.",
    "솔직히 가격이 좀 비싸다고 느꼈지만 분위기는 괜찮았다.",
    "요즘 물가가 너무 올라서 점심 한 끼에도 고민이 많아진다.",
    "주말에는 오랜만에 친구들과 한강에서 자전거를 탔다.",
    "새로 나온 스마트폰을 써봤는데 배터리가 생각보다 오래 간다.",
    "회사에서 AI 도구를 도입한 뒤로 회의록 정리가 훨씬 빨라졌다.",
    "다만 모든 업무를 자동화하자는 분위기는 조금 부담스럽다.",
    "출근길 지하철이 매일 이렇게 붐비는 건 언제쯤 나아질까.",
    "어제 본 영화는 초반이 지루했지만 결말이 꽤 인상적이었다.",
    "이번 달부터 운동을 다시 시작하기로 마음먹었다.",
    "동네 빵집 사장님이 은퇴하신다는 소식에 아쉬운 마음이 든다.",
    "재택근무와 출근 중에 무엇이 더 생산적인지는 여전히 논쟁거리다.",
    "아이들 교육비 이야기가 나오면 모임 분위기가 금방 무거워진다.",
    "여행 계획을 세우는 순간이 여행 자체보다 더 설레는 것 같다.",
    "브랜드 광고가 너무 노골적이면 오히려 거부감이 생긴다.",
    "이 게시물에 대한 여러분의 솔직한 생각이 궁금하다.",
]

_AGES = ["10대", "20대", "30대", "40대", "50대", "60대 이상"]
_GENDERS = ["남성", "여성"]
_JOBS = ["대학생", "사무직 회사원", "개발자", "자영업자", "교사", "간호사", "프리랜서 디자이너",
         "공무원", "주부", "은퇴자", "스타트업 대표", "영업직"]
_REGIONS = ["서울", "경기", "부산", "대구", "광주", "대전", "제주", "강원"]
_ATTITUDES = ["새로운 것에 호기심이 많다", "가격에 민감하다", "광고에 냉소적이다",
              "정치·사회 이슈에 관심이 많다", "유머를 좋아한다", "감성적인 글에 약하다",
              "논리적 근거를 중시한다", "트렌드에 빠르다"]


def make_personas(n: int, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append(
            f"[페르소나 {i + 1:03d}]\n"
            f"{rng.choice(_AGES)} {rng.choice(_GENDERS)}, {rng.choice(_REGIONS)} 거주, "
            f"직업은 {rng.choice(_JOBS)}. 성향: {rng.choice(_ATTITUDES)}, "
            f"그리고 {rng.choice(_ATTITUDES)}. SNS는 하루 평균 {rng.randint(10, 180)}분 사용."
        )
    return out


def make_post(tokenizer, n_tokens: int, seed: int) -> str:
    """Build a post of exactly n_tokens tokens (by the model tokenizer)."""
    rng = random.Random(seed)
    # A unique header so different trials never share a prefix beyond the system prompt.
    parts = [f"[게시물 #{seed}]\n"]
    ids: list[int] = []
    while len(ids) < n_tokens + 8:
        parts.append(rng.choice(_SENTENCES) + " ")
        ids = tokenizer.encode("".join(parts), add_special_tokens=False)
    ids = ids[:n_tokens]
    return tokenizer.decode(ids)


@dataclass
class Request:
    trial: int
    persona_idx: int
    layout: str
    prompt: str


def build_requests(tokenizer, layout: str, post_tokens: int, n_personas: int, trial: int,
                   seed_base: int = 1000) -> list[Request]:
    post = make_post(tokenizer, post_tokens, seed=seed_base + trial)
    personas = make_personas(n_personas)
    reqs = []
    for i, p in enumerate(personas):
        if layout == "post_first":
            prompt = SYSTEM + post + "\n\n" + p + INSTRUCTION
        elif layout == "persona_first":
            prompt = SYSTEM + p + "\n\n" + post + INSTRUCTION
        else:
            raise ValueError(layout)
        reqs.append(Request(trial=trial, persona_idx=i, layout=layout, prompt=prompt))
    return reqs


def common_prefix_tokens(tokenizer, prompts: list[str]) -> int:
    """Longest common token prefix across prompts (what prefix caching could reuse at most)."""
    toks = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    n = min(len(t) for t in toks)
    k = 0
    while k < n and all(t[k] == toks[0][k] for t in toks):
        k += 1
    return k
