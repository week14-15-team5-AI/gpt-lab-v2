# REPORT — mini GPT LLM 구현

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| <!-- 채우기 --> | <!-- 채우기 --> | <!-- 채우기 --> | 교재를 먼저 읽고 빈칸을 직접 구현, 테스트 실패 메시지와 tensor shape를 근거로 수정 |

---

## 1. 전체 흐름

![mini GPT 전체 흐름](overview.png)

```text
text -> BPE token IDs -> (input, target)       (B, T)
-> tok_emb + pos_emb                           (B, T, C)
-> TransformerBlock x N (causal MHA + FFN)     (B, T, C)
-> final_norm -> out_head                      (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치         (B, 2)
```

1. 토큰화: UTF-8 바이트에서 시작하는 BPE라 어떤 문자열도 `<unk>` 없이 표현된다.
2. Dataset: 정답 `y`는 입력 `x`를 한 칸 민 것이다(다음 token 맞히기).
3. Embedding: ID 자체에는 의미가 없어 학습되는 벡터로 바꾸고, 순서 정보로 위치 임베딩을 더한다.
4. Attention: Q·Kᵀ/√D → 미래 위치 −∞ → softmax → V 가중합. token끼리 정보를 섞는 유일한 모듈이다.
5. 출력: 위치마다 V개 점수(logits). 학습은 cross entropy, 생성은 마지막 위치에서 token을 골라 붙이기를 반복한다.
6. 분류: `out_head`를 `C → 2`로 바꾸고, 문장 전체를 본 마지막 non-pad 위치로 판단한다.

---

## 2. 핵심 구현

| 부분 | 판단한 지점 |
|---|---|
| BPE | 쌍 세기는 겹쳐 세고(`aaa` → 2), 치환은 겹치지 않게 한다. merges는 학습 순서대로 적용한다. ID: 0\~3 특수 / 4\~259 바이트 / 260+ merge |
| decode | token 하나가 한글 한 글자의 일부 바이트만 가질 수 있어, 바이트를 모두 이어 붙인 뒤 한 번만 디코드한다 |
| Dataset | `range(0, len - max_length, stride)`: `y`의 마지막 인덱스가 범위 안에 있어야 길이가 같은 샘플만 나온다 |
| 위치 임베딩 | `context_length`가 아니라 실제 길이 T로 `arange(T)` |
| Attention | 4차원 입력이라 `k.transpose(-2, -1)`. 대각선은 가리지 않는다 |
| Multi-head | `view(B,T,H,D)` 후 `transpose`. 바로 `(B,H,T,D)`로 view하면 token과 head가 섞인다. 결합 전 `contiguous()` 필요 |
| LayerNorm | `dim=-1, keepdim=True`, `unbiased=False`, eps는 루트 안 |
| Block | Pre-LN, shortcut은 정규화 전 원본 저장, FFN은 C → 4C → C |
| loss | logits `(B·T, V)`, 정답 `(B·T,)`로 flatten. 초기 loss ≈ ln(V) |
| 분류 | 크기는 `model.out_head.in_features`에서 읽음. 마지막 블록·final_norm만 학습. 위치는 `(non-pad 개수 − 1).clamp(min=0)` |

---

## 3. 검증 결과

- 전체 테스트: 84 passed (Day 2\~8)
- 초기 loss 5.939 vs ln(300) = 5.704
- causal mask: 상삼각 가중치 0, 미래 token을 바꿔도 과거 출력 동일
- LayerNorm: 평균 0, 표준편차 1, `nn.LayerNorm`과 일치. 한 위치를 바꾸면 FFN 출력은 그대로, MHA 출력은 달라짐
- tiny-batch overfit: 5.850 → 0.0030 (200 step). 학습 경로가 연결됨을 확인

---

## 4. 규모별 실행

| 규모 | vocab | context | parameter | 실행 범위 | train loss | val loss |
|---|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 1 epoch | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 5 epochs | 7.094 → 5.458 | 7.063 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 2 epochs | 8.161 → 6.741 | 8.162 → 6.806 |

- 환경: Apple Silicon (mps), torch 2.15.0

![Smoke loss](data/loss_smoke.png) ![Light loss](data/loss_light.png) ![Basic loss](data/loss_basic.png)

- Basic 생성 (greedy): Ep 1 `가고가고…` 반복 → Ep 2 `정말 잘 보고...너무너무너무…` 읽히는 표현이 나오지만 반복
- 감성 분류: Smoke 49.69% (우연 수준), Light 56.56% → 59.69% (train 77.5%, 과적합 경향)

---

## 5. 오류와 해결

| 증상 | 원인 | 수정 |
|---|---|---|
| `dropout(): ... not MultiHeadAttention` | `x = self.norm1`처럼 호출 없이 대입 | `self.norm1(x)`로 호출 |
| `"BASIC_CONFIG" is not defined` | 다른 파일의 이름 사용, 특정 config에 묶임 | `model.out_head.in_features` |
| `'int' object has no attribute 'clamp'` | `len()`이 텐서를 int로 바꿈 | `len` 제거, `input_batch`로 판별 |
| `"(" was not closed` | `-1.clamp`에서 `1.`이 실수로 해석 | `(... - 1).clamp(min=0)` |
| `torch.arange(input_batch)` | 샘플 수 대신 텐서를 넣음 | `input_batch.shape[0]` |
| 오타 (`trf_block`, `dum`, `torch.no.grad`) | 이름 불일치 | `trf_blocks`, `dim`, `no_grad` |

---

## 6. 참고와 AI 사용

| 출처 | 내용 | 검증 |
|---|---|---|
| 교재 1\~6장, 5.3 | 구현 전반, temperature·top-k | 과제 코드와의 차이 비교, `temperature=0`이 greedy와 같은지 확인 |
| AI (Claude) | 개념 질문, 오류 메시지 해석, 8장 실험 설계·지표·top-p 구현 | 작은 예시로 shape 확인, 테스트 재실행, 같은 seed로 결과 재현 |

---

## 7. 회고

- 이해한 것: ID는 주소이고 의미는 임베딩에 담긴다. token끼리 섞는 건 attention뿐이다. 생성과 분류 모두 마지막 위치를 쓰는 이유는 causal mask다.
- 남은 질문: head마다 다른 관계를 배우는지, 분류가 60%에 머문 원인(모델 크기, 동결 범위, 데이터 양)
- 다음에 확인할 것: 부품을 `(x)`로 호출했는지, 이름 오타, `print(type(x), x.shape)`, config 하드코딩, 축 인자, `model.eval()`

---

## 8. 선택 심화: 디코딩 전략이 생성 결과에 미치는 영향

### 8.1 관점과 질문

처음에는 LLM의 성능을 "정답을 얼마나 정확히 예측하느냐"로 생각했다.구현해 보니 모델이 내놓는 것은 정답 하나가 아니라 다음 token 확률 분포였다. 그래서 LLM의 핵심을 "다음 token의 확률 분포를 예측하는 것"으로 보고 그래서 생성을 두 단계로 나눴다.

1. 모델: 확률 분포를 계산한다 (학습으로 바뀜)
2. 디코딩: 분포에서 token을 고른다 (greedy, temperature, top-k)

greedy 생성에서 "가고가고…" 같은 반복이 나왔고, 이것이 학습 부족 때문인지 greedy 때문인지 구분하고 싶었다.

질문: 모델은 고정하고 디코딩만 바꾸면 생성 결과는 어떻게 달라지는가?

### 8.2 실험 조건

- 독립 변수: temperature (0.5 / 1.0 / 2.0), top-k (50 / 5), top-p, 비교 기준 greedy
- 통제 변수: checkpoint, prompt "이 영화는", 생성 30 token, seed 0·1·2
- 종속 변수: 엔트로피, 고유 token 비율(낮을수록 반복), U+FFFD 개수(깨진 글자)

### 8.3 결과

| 설정 | 고유 token 비율 (Light → Basic) | U+FFFD (Light → Basic) |
|---|---|---|
| greedy | 0.77 → 0.53 | 2 → 0 |
| temperature 1.0 | 0.90\~0.97 → 0.97\~1.00 | 1\~4 → 0\~3 |
| temperature 2.0 | 0.90\~1.00 → 0.97\~1.00 | 7\~10 → 3\~5 |
| top-k 5 | 0.77\~0.87 → 0.70\~0.87 | 1\~3 → 0 |

![temperature에 따른 다음 token 분포](data/decoding_temperature.png)

![디코딩 설정별 생성 결과](data/decoding_generation.png)

- Light에서는 문장이 성립하지 않아 원인을 구분할 수 없었다.
- Basic은 문장이 더 읽혔지만 greedy 반복은 더 심했다(0.53). 같은 모델에서 샘플링하면 반복이 사라졌다. 반복의 주 원인은 greedy다.
- temperature를 올리면 깨진 글자가 늘었다.

| 실서비스형 설정 (Basic) | 첫 위치 후보 수 | 고유 token 비율 |
|---|---:|---|
| temperature 0.7, top-p 0.9 | 683 | 0.93\~0.97 |
| temperature 0.7, top-k 40 | 40 | 0.73\~0.97 |

![실서비스형 디코딩 설정 비교](data/decoding_practical.png)

- 분포가 넓게 퍼진 작은 모델에서는 top-p가 후보를 거의 줄이지 못했고, top-k가 더 효과적이었다.

| 검증 30,000자 | Light | Basic |
|---|---:|---:|
| token당 loss | 5.42 | 6.40 |
| 글자당 perplexity | 93.2 | 44.5 |

![검증 데이터 예측 성능](data/decoding_val_ppl.png)

- token당 loss는 Light가 좋아 보이지만 토크나이저가 달라 비교할 수 없다. 글자당으로 보면 Basic이 절반이다.

### 8.4 한계

prompt 1개, seed 3개. Light와 Basic은 크기·사전·데이터가 동시에 달라 원인을 하나로 특정할 수 없다.

### 8.5 결론

| 증상 | 원인 | 대응 |
|---|---|---|
| 문장이 성립하지 않음 | 학습 (분포 품질) | 모델·데이터를 키우고 더 학습 |
| 같은 표현 반복 | greedy decoding | 샘플링 + 후보 제한 |
| 깨진 글자 | 높은 temperature | temperature를 낮추고 top-k 적용 |

다음 token을 잘 예측하는 것은 필요조건이지만 충분조건은 아니다. 디코딩은 반복과 무작위성의 균형만 바꾸고, 문장의 정확도는 학습이 결정한다. 토크나이저가 다른 모델은 글자당 지표로 비교해야 한다.