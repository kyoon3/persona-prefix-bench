# SK하이닉스는 왜 지금 "LLM 워크로드 메모리 분석" 인력을 뽑나

2026-11-26 기준. 사실(출처 있음)과 해석(내 판단)을 나눠 적었다.

## 한 줄 결론
하이닉스의 다음 먹거리는 HBM 단품이 아니라 **KV cache를 HBM–DRAM–CXL–HBF–SSD에 어떻게 나눠 담을지 정하는 "메모리 계층" 전체**다. 그 계층의 용량·대역폭·지연 목표를 정하고 고객에게 효과를 증명하려면, LLM 워크로드를 TTFT·TPOT·SLO 단위로 측정·모델링하는 사람이 필요하다. AI Research 직무가 바로 그 자리다.

---

## 1. 사실: 최근 두 달 하이닉스가 한 말과 한 일

| 날짜 (2026) | 자리 | 내용 |
| --- | --- | --- |
| 10/14 | SEDEX 2026 기조연설 (안현 개발총괄 사장) | AI 추론은 작업 복잡도·컨텍스트 길이·요청량이 함께 커지고, KV cache 수요가 늘면서 HBM~SSD 계층 간 데이터 이동이 잦아진다고 진단. 2030년 AI 인프라 성능 규모가 2026년의 약 20배가 된다고 전망. 개별 제품이 아니라 **메모리 계층 전체 최적화**가 필요하다고 강조 |
| 10/14 | 같은 자리 | HBF(낸드 적층 고대역폭 플래시) 목표: 동세대 HBM 대비 대역폭 약 절반, 용량 약 10배 (개발 목표치). HBM으로 다 못 담는 대용량 KV cache를 HBF가 맡는다는 구상. 샌디스크·구글 등과 표준화, 2027년 1월 최종 표준(1.0) 목표 |
| 10/28 | 3분기 실적 컨퍼런스콜 | 에이전틱 AI와 긴 컨텍스트로 KV cache가 빠르게 늘어 HBM·D램에 다 담기엔 용량·비용 한계. 접근 빈도에 따라 HBM·D램·SSD에 나눠 담는 계층 구조가 중요해진다고 설명. **SALT-KV**(KV의 재사용 가치·저장 비용을 따져 계층 배치를 정하는 소프트웨어), **CMM-Hybrid**(전체 KV를 SSD에 두고 필요한 것을 예측해 D램으로 미리 올림) 개발 언급 |
| 10월 | OCP Global Summit | XCENA MX1 기반 **CXL Hybrid Memory**(D램+SSD) 공개. 여러 추론 서버가 CXL 메모리 풀의 KV cache 하나를 공유하는 시연 |
| 11/12 | Intel AI Summit 서울 | GPU·CPU 서버들이 함께 쓰는 **공유 메모리 랙** 제안. 사내 테스트에서 평균 TTFT가 eviction+재계산 80.76초 → 공유 풀의 원격 CXL D램 사용 15.45초(약 81% 감소). 하이닉스 스스로 "내부 결과, 추가 검증 예정"이라고 밝힘 |
| 11/15~20 | Supercomputing 2026 | 메모리 중심 AI 랙 **MARS** 시연: 랙 단위 KV cache 공유 풀, 멀티턴 에이전틱 AI 서빙용 계산형 메모리 풀, CPU 서버 간 토큰 공유. **SK텔레콤과 실제 LLM 추론 환경에서 CXL KV cache offloading 검증 완료**. 배치 기준은 재사용 빈도·최근 사용·크기·복원 비용. 사내 "AI System Infra" 소속 발표 "Enabling Agentic AI Serving with Disaggregated Memory Pools" |
| 11/24 | [11월] 월간 hy-way 경력 공고 | D램개발 7개 직무가 모두 HBM. 솔루션개발에 **HBF 내부 데이터 통로 설계·검증** 인력과 **AI Research**(LLM 학습·추론의 메모리 사용 분석 → 필요한 메모리 성능 연구)를 같이 모집 |

JD 원문 핵심(AI Research, 분당, Expert): 학습·Fine-tuning·추론·긴 컨텍스트·**멀티 에이전트** 시나리오의 메모리 수요와 데이터 이동 분석 / PEFT·양자화 전후 비교 / 실제 시스템 실험·트레이스·시뮬레이션으로 **용량·대역폭·지연 변화가 처리량·TTFT·TPOT·SLO 충족률에 주는 영향** 평가. 우대: Prefix Caching, KV Cache 관리·재사용·Offloading, **공통 Prefix를 쓰는 다중 에이전트 간 추론 최적화**.

---

## 2. 해석: 왜 이 직무가 필요한가 (내 판단)

1. **제품 스펙을 숫자로 정해야 한다.** HBF의 "대역폭 절반, 용량 10배"나 CXL 풀의 지연 수준이 실제 서비스에서 TTFT·TPOT를 얼마나 바꾸는지 모르면 스펙을 못 정한다. JD의 "용량·대역폭·지연 변화 → TTFT·TPOT·SLO" 문장이 정확히 이 역할이다.
2. **고객과 같은 언어로 말해야 한다.** 커스텀 HBM·공유 메모리 랙·HBF는 GPU 회사와 클라우드 사업자가 채택해야 팔린다. 고객은 "GB/s"가 아니라 "토큰당 비용, TTFT, 동시 사용자 수"로 판단한다. 워크로드를 그 단위로 환산하는 사람이 필요하다.
3. **소프트웨어 정책도 직접 만든다.** SALT-KV나 CXL offloading의 배치 기준(재사용 빈도·크기·복원 비용)은 워크로드 특성을 모델링해야 설계할 수 있다. 메모리 회사가 시스템 소프트웨어까지 들어오고 있다.
4. **수요 스토리의 중심이 에이전트로 옮겨 갔다.** 멀티턴·멀티 에이전트는 KV cache가 크고 오래 살아남는 워크로드라 메모리 수요 논리의 핵심이다. 우대 조건에 "공통 prefix 다중 에이전트"가 명시된 이유로 보인다.
5. **내부 수치를 밖에서 믿게 만들어야 한다.** 80.76초 → 15.45초 같은 결과도 아직 "내부"다. 재현 가능한 측정 방법론과 대표 워크로드 정의가 앞으로 더 중요해진다(추정).

---

## 3. 내 실험과의 연결

- 하이닉스의 질문: "KV를 다시 계산하지 않고 어디선가 재사용하면 TTFT와 동시 처리가 얼마나 좋아지나, 그 KV를 어느 계층에 둬야 하나?"
- 내 실험의 질문: "페르소나 100명이 같은 게시물을 볼 때, 게시물 KV를 GPU 메모리 안에서 공유하면 TTFT·처리량·KV 메모리가 얼마나 바뀌나?"
- 즉 **같은 질문의 가장 안쪽 계층(HBM 안) 버전**이다. 하이닉스 테스트의 "eviction+재계산 vs 공유 메모리 재사용"은 내 실험의 "APC off vs on"과 같은 축이다.
- 다음 단계(선택): GPU 메모리를 일부러 작게 잡아 KV가 넘치게 만들고, vLLM의 CPU KV offloading 기능(또는 LMCache)으로 "재계산 vs CPU 메모리에서 다시 올리기"를 비교하면 하이닉스가 말하는 계층 확장의 축소판이 된다. 기능 이름과 플래그는 설치한 vLLM 버전에서 확인할 것.

## 출처
- SEDEX 2026 기조연설: [비즈니스코리아](https://www.businesskorea.co.kr/news/articleView.html?idxno=278769), [프레스나인](http://www.press9.kr/news/articleView.html?idxno=84253), [ZDNet Korea](https://zdnet.co.kr/view/?no=20261014132033), [브릿지경제](https://www.viva100.com/article/20261014501259)
- 3분기 컨퍼런스콜 KV cache 언급: [아이뉴스24](https://m.inews24.com/v/2019795), [디지털투데이](https://www.digitaltoday.co.kr/news/articleView.html?idxno=710727)
- OCP CXL Hybrid Memory·공유 KV: [StorageReview](https://www.storagereview.com/news/xcena-mx1-cxl-computational-memory-kv-cache-sk-hynix-ocp-2026)
- 공유 메모리 랙·TTFT 수치: [TokenPost](https://www.tokenpost.com/news/technology/56440)
- SC26 MARS·SKT 검증: [SK하이닉스 뉴스룸](https://news.skhynix.com/en/sc26-ai-hpc-exhibition/)
- 11월 hy-way 채용 내용: [아이뉴스24](https://m.inews24.com/v/2029980), SK Careers 공고 R262558 JD
