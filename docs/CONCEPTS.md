# LLM 추론과 메모리: 실험 전에 알아야 할 개념

LLM 워크로드의 메모리 요구(KV cache) 분석과 이 실험을 위한 개념 정리.
숫자는 출처가 있는 것과 직접 계산한 것만 적었다. 계산은 `bench/kv_calc.py`로 다시 돌릴 수 있다.

---

## 1. 추론은 두 단계로 나뉜다: Prefill과 Decode

| | Prefill | Decode |
| --- | --- | --- |
| 하는 일 | 프롬프트 전체를 한 번에 처리하고 KV cache를 만든다 | 토큰을 하나씩 생성하고, 매 스텝 KV cache를 읽고 한 칸씩 늘린다 |
| 병렬성 | 프롬프트 토큰을 동시에 계산 (행렬×행렬) | 한 스텝에 요청당 토큰 1개 (행렬×벡터) |
| 병목 | 주로 **연산(FLOPs)** | 주로 **메모리 대역폭** (가중치와 KV를 매 스텝 다 읽어야 함) |
| 지표 | TTFT를 결정 | TPOT를 결정 |

- **TTFT** (Time To First Token): 요청을 보낸 뒤 첫 토큰이 올 때까지. 대기열 시간 + prefill 시간.
- **TPOT** (Time Per Output Token): 첫 토큰 이후 토큰 하나당 걸리는 시간. `(전체 시간 − TTFT) / (출력 토큰 수 − 1)`.
- **ITL** (Inter-Token Latency): 스트리밍 청크 사이 간격. 보통 TPOT와 비슷하다.
- **E2E latency**: 전체 응답 시간 ≈ TTFT + TPOT × (출력 토큰 수 − 1).
- **Throughput**: 초당 처리 토큰 수 또는 요청 수. 배치를 키우면 올라가지만 지연은 나빠질 수 있다.

**Decode가 메모리 대역폭에 묶이는 이유 (직접 계산한 예)**
배치 1이면 토큰 하나를 만들 때마다 가중치 전체를 메모리에서 한 번 읽는다.
- Qwen2.5-7B bf16 가중치: 14.19 GiB ≈ 15.2 GB (HF safetensors index 기준)
- NVIDIA L4 메모리 대역폭: 300 GB/s (NVIDIA 공식 스펙)
- → TPOT 하한 ≈ 15.2 GB ÷ 300 GB/s ≈ **약 51 ms/토큰** (KV 읽기, 커널 오버헤드 제외)

배치를 키우면 가중치를 한 번 읽어 여러 요청에 쓰니까 처리량이 오른다. 그런데 요청마다 KV cache가 따로 필요해서 **메모리 용량**이 배치 크기의 상한을 정한다. 대역폭은 속도, 용량은 동시 처리량. 메모리 회사가 둘 다 신경 쓰는 이유다.

---

## 2. KV cache

Attention은 새 토큰을 만들 때 이전 모든 토큰의 Key·Value 벡터가 필요하다. 매번 다시 계산하지 않으려고 저장해 두는 게 KV cache다.

**토큰당 크기**

```latex
\text{KV bytes/token} = 2 \times L \times H_{kv} \times d_{head} \times \text{bytes per element}
```

- 2: Key와 Value
- L: 레이어 수, H_kv: KV 헤드 수, d_head: 헤드 차원

| 모델 (config.json 기준) | L | H_kv | d_head | 토큰당 KV (bf16) |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 28 | 4 | 128 | 56 KiB |
| Qwen3-8B | 36 | 8 | 128 | 144 KiB |

- **GQA (Grouped-Query Attention)**: Query 헤드 여러 개가 KV 헤드 하나를 공유한다. Qwen2.5-7B는 Query 28개, KV 4개라서 KV cache가 7분의 1로 준다. 같은 7~8B급이어도 KV 크기가 2.5배 차이 나는 이유다.
- 요청 하나의 KV = 토큰당 KV × (프롬프트 + 생성 토큰 수). **긴 컨텍스트와 많은 동시 요청**이 메모리를 잡아먹는다.

---

## 3. PagedAttention (vLLM의 메모리 관리)

- KV cache를 요청별 연속 공간이 아니라 **고정 크기 블록(페이지)** 단위로 나눠 저장한다. OS의 가상 메모리 페이징과 같은 발상이다.
- 효과 1: 미리 최대 길이만큼 잡아두는 낭비(단편화)가 줄어 같은 메모리에 더 많은 요청을 올린다.
- 효과 2: 같은 내용의 블록을 **여러 요청이 공유**할 수 있다. Prefix caching의 기반이다.
- 메모리가 꽉 차면 일부 요청을 **선점(preemption)**한다. 나중에 KV를 다시 계산하거나(recompute) CPU로 내렸다가(swap/offload) 다시 올린다. 이때 지연이 크게 튄다.

---

## 4. Prefix caching (vLLM: Automatic Prefix Caching, APC)

- 앞선 요청과 **앞부분이 같은** 새 요청은, 그 부분의 KV를 다시 계산하지 않고 재사용한다.
- 블록 단위로 해시를 만들고, 각 블록의 해시는 **그 앞의 모든 토큰**을 포함한다. 그래서 중간 토큰 하나만 달라도 그 블록부터 뒤는 전부 캐시가 안 맞는다.
- 재사용되는 건 **프롬프트 맨 앞에서부터 이어지는 꽉 찬 블록들**뿐이다.
- 켜고 끄기: CLI `--enable-prefix-caching` / `--no-enable-prefix-caching`, Python `LLM(enable_prefix_caching=...)`. 기본값이 버전마다 다를 수 있으니 실험에서는 **항상 명시적으로** 지정한다.
- 측정:
  - 전체 적중률 = `vllm:prefix_cache_hits` 증가분 ÷ `vllm:prefix_cache_queries` 증가분 (둘 다 토큰 수)
  - 요청별: 서버를 `--enable-prompt-tokens-details`로 띄우면 응답 `usage.prompt_tokens_details.cached_tokens`에 재사용된 토큰 수가 나온다. 스트리밍이면 `stream_options: {"include_usage": true}` 필요.
- 주의: 같은 서버에 같은 프롬프트로 벤치마크를 반복하면 앞 실행의 캐시가 남아 결과가 부풀려진다. 실행마다 프롬프트를 바꾸거나 서버를 재시작한다.

**프롬프트 순서가 결정적인 이유 (이 실험의 핵심)**
- `[시스템][게시물][페르소나 i][지시]` → 게시물까지가 100명 공통 prefix. 게시물 KV를 한 번만 계산한다.
- `[시스템][페르소나 i][게시물][지시]` → 공통 prefix는 시스템 프롬프트뿐. 게시물이 매번 다른 위치에 와서 100번 다시 계산한다.
- 같은 내용, 같은 모델인데 **순서만으로** prefill 연산량과 KV 메모리가 크게 갈린다.

---

## 5. 멀티 에이전트·페르소나 워크로드에서의 메모리 (직접 계산한 예)

가정: 게시물 1,500 토큰, 페르소나+지시 150 토큰, 페르소나 100명, Qwen2.5-7B bf16 (토큰당 56 KiB)

| | 상주해야 하는 토큰 | KV 메모리 |
| --- | --- | --- |
| 공유 없음 (100 × 1,650) | 165,000 | 약 8.81 GiB |
| prefix 공유 (1,500 + 100 × 150) | 16,500 | 약 0.88 GiB |

- L4(24GB)에 Qwen2.5-7B를 올리면 가중치 약 14.2 GiB를 빼고 KV에 쓸 수 있는 공간은 몇 GiB뿐이다(정확한 값은 vLLM 시작 로그에 찍히는 KV cache 크기로 확인).
- 즉 공유 없이는 100명을 동시에 올리지 못해 선점·재계산이 생기고, 공유하면 넉넉히 들어간다. **같은 GPU에서 동시 처리량이 갈린다.**
- 출력 토큰 KV는 요청마다 따로라서 공유되지 않는다. 출력이 길수록 공유 효과는 줄어든다.

---

## 6. 관련 키워드

- **KV cache offloading**: GPU 메모리가 부족할 때 KV를 CPU 메모리나 SSD로 내렸다가 필요할 때 다시 올린다. PCIe 대역폭(L4는 Gen4 x16, 64 GB/s)이 새 병목이 된다. 메모리 계층(HBM → DRAM → CXL 메모리 → SSD)을 어떻게 설계하느냐가 메모리 회사의 관심사다.
- **양자화 (Quantization)**: 가중치나 KV를 FP8·INT8·INT4로 줄인다. 가중치를 줄이면 decode가 빨라지고 KV 공간이 늘어난다. **KV cache 양자화(FP8 KV)**는 토큰당 KV를 절반으로 줄인다.
- **PEFT (LoRA 등)**: 전체 가중치 대신 작은 어댑터만 학습한다. 학습 메모리(옵티마이저 상태, 그래디언트)가 크게 준다. 추론에서는 여러 LoRA를 한 베이스 모델에 얹어 서빙하는 방식(multi-LoRA)이 메모리 관점의 주제다.
- **Long context**: 컨텍스트가 길수록 KV가 선형으로 커지고, attention 연산은 길이에 따라 늘어난다. TTFT와 KV 용량이 같이 나빠진다.
- **SLO 충족률**: "TTFT 1초 이하, TPOT 100ms 이하" 같은 목표를 만족한 요청 비율. 메모리 용량·대역폭을 바꿨을 때 이 비율이 어떻게 변하는지가 JD에서 말하는 "서비스 목표 충족률"이다.

---

## 출처

- vLLM Automatic Prefix Caching 문서: https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html
- vLLM 벤치마크 CLI (TTFT·TPOT 정의, 캐시 재사용 경고): https://docs.vllm.ai/en/stable/benchmarking/cli/
- NVIDIA L4 스펙 (24GB, 300 GB/s, PCIe Gen4 x16 64 GB/s): https://www.nvidia.com/en-us/data-center/l4/
- 모델 구조: Hugging Face `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen3-8B`의 config.json, model.safetensors.index.json
