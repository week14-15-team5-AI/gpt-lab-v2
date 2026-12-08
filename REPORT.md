# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| <!-- 채우기 --> | <!-- 채우기 --> | <!-- 채우기 --> | 교재 해당 장을 먼저 읽고 핵심 개념을 정리한 뒤 빈칸을 직접 구현, 테스트 실패 메시지와 tensor shape를 근거로 수정 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

![mini GPT 전체 흐름](overview.png)

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

1. 토큰화: 텍스트를 UTF-8 바이트(0~255)로 바꾼 뒤, BPE로 자주 붙어 나오는 쌍을 합쳐 token ID 열을 만든다. 바이트에서 출발하므로 어떤 문자열도 `<unk>` 없이 표현할 수 있다.
2. Dataset: 긴 token 열을 슬라이딩 윈도로 잘라 입력 `x`와, 한 칸 밀린 정답 `y`를 만든다. 모델의 과제가 "다음 token 맞히기"이므로 `y[i]`는 `x[i]` 바로 다음 token이다.
3. Embedding: token ID는 의미 없는 사전 번호라서, 학습 가능한 임베딩 표에서 벡터를 꺼낸다. attention은 순서를 모르므로 자리 번호(0~T−1)의 위치 임베딩을 더한다.
4. Attention: 각 token이 다른 token과의 관련도(Q·Kᵀ/√D)를 계산하고, 미래 위치는 −∞로 가린 뒤 softmax로 가중치를 만들어 V를 가중합한다. 결과는 문맥이 반영된 벡터다.
5. TransformerBlock × N: `LayerNorm → Attention → Dropout → +shortcut`, `LayerNorm → FeedForward → Dropout → +shortcut`. 입출력 shape가 같아서 N개를 쌓을 수 있다.
6. 출력: final LayerNorm 후 `out_head`가 위치마다 사전 크기 V개의 점수(logits)를 낸다.
7. 훈련/생성: 훈련은 logits와 정답을 cross entropy로 비교한다. 생성은 마지막 위치 logits에서 token을 하나 선택해 입력 끝에 붙이는 것을 반복한다. 기본 생성은 argmax(greedy decoding)이며, temperature·top-k로 선택 방식을 바꿀 수 있다(8장).
8. 분류: `out_head`를 `C → num_classes`로 교체하고, causal mask 때문에 문장 전체를 본 유일한 위치인 마지막 non-pad token의 logits `(B, num_classes)`로 판단한다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- 반복 1회: ① 이웃한 쌍의 빈도를 센다 → ② 최빈 쌍을 고른다 → ③ 다음 빈 ID를 부여한다 → ④ `merges`와 `vocab`(새 ID → 두 token의 바이트를 이어 붙인 값)에 기록한다 → ⑤ 데이터에서 그 쌍을 새 ID로 치환한다.
- 셀 때와 바꿀 때의 차이: `aaa`에서 `(a, a)`는 겹쳐서 2번으로 세지만, 치환은 왼쪽부터 겹치지 않게 하므로 실제로는 1번만 합쳐진다.
- 멈춤 조건: 목표 사전 크기에 도달하거나, 최고 빈도가 1 이하라 더 합칠 의미가 없을 때.
- merges는 순서가 중요: 나중 규칙이 앞 규칙의 결과를 재료로 쓸 수 있으므로, encode 때 학습한 순서대로 적용해야 한다.
- ID 배치: 0~3 특수 token(`<pad>`, `<unk>`, `<bos>`, `<eos>`) / 4~259 byte token(바이트 값 + 4) / 260 이상 merge token. Smoke 사전 300개 = 특수 4 + 바이트 256 + merge 40.
  - 예: "한글" → UTF-8 `[237, 149, 156, 234, 184, 128]` → byte token `[241, 153, 160, 238, 188, 132]` → BPE `[296, 238, 188, 132]` (round-trip OK)
- decode 함정: merge는 글자 경계와 무관하게 바이트를 묶으므로, token 하나가 한글 한 글자의 일부 바이트만 가질 수 있다(예: 264 = `b'\xed\x95'`). token별로 UTF-8 디코드하면 깨지므로, 모든 token을 바이트로 풀어 이어 붙인 뒤 마지막에 한 번만 디코드한다.
- 한글 완성형은 유니코드 번호가 44032~55203이라 UTF-8에서 3바이트다. byte-level BPE는 자모를 보지 않고 이 바이트만 본다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- 루프 범위 `range(0, len(token_ids) - max_length, stride)`: `y`가 한 칸 밀려 있어서 `y`의 마지막 인덱스 `i + max_length`가 리스트 안에 있어야 한다. 파이썬 슬라이싱은 범위를 넘어도 에러 없이 짧게 잘라 주므로, 범위를 직접 막지 않으면 길이가 다른 샘플이 섞인다.
- `x = ids[i : i+max_length]`, `y = ids[i+1 : i+max_length+1]`. `(x, y)` 한 쌍 안에 예측 문제가 `max_length`개 들어 있다. (selfcheck: `input[1:] == target[:-1]` True)
- 위치 임베딩은 `context_length`가 아니라 실제 입력 길이 T로 `torch.arange(T, device=in_idx.device)`를 만들어야 더하기 shape가 맞는다. 위치가 다른 같은 token의 벡터가 서로 다른 것을 확인했다(False가 정상).

### 2.3 Attention (single-head, causal multi-head)

- 교재 클래스는 Q·K·V projection과 attention 계산을 한 덩어리로 하지만, 과제는 재사용을 위해 score → mask → softmax → 가중합만 `scaled_dot_product_attention`으로 분리했다. 이 함수에는 학습 파라미터가 없다.
- 입력이 `(B, H, T, D)` 4차원이므로 `.T` 대신 `k.transpose(-2, -1)`로 마지막 두 축만 전치한다. 행렬 곱은 앞의 B, H 축을 유지한 채 계산되므로 head마다 반복 호출할 필요가 없다.
- 스케일링은 `D  0.5`로 계산했다. 스케일링이 없으면 D가 클 때 softmax가 한 칸에 쏠려 기울기가 거의 0이 된다.
- mask는 softmax 전에 미래 위치를 `-inf`로 채운다. 대각선(자기 자신)은 가리지 않는다. 가리면 첫 token은 볼 수 있는 위치가 없어 softmax가 깨진다.
- MultiHeadAttention: projection 결과 `(B, T, d_out)`을 `view(B, T, H, D)` 후 `transpose(-3, -2)`로 `(B, H, T, D)`를 만든다. `(B, T, d_out)`을 곧바로 `(B, H, T, D)`로 view하면 shape는 맞아도 token과 head가 섞인다. mask는 `self.mask.bool()[:T, :T]`로 입력 길이에 맞춘다.
- 결합 시 `contiguous()`: `transpose`는 메모리 배치를 바꾸지 않고 stride만 바꾸므로 바로 `view`할 수 없다(selfcheck: `is_contiguous False`, view 오류). `contiguous()`로 메모리를 재배치한 뒤 `view(B, T, d_out)`했다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- LayerNorm: token마다 `mean`, `var`를 `dim=-1, keepdim=True`로 구한다. `keepdim`이 없으면 `(B, T)`가 되어 `x - mean` 브로드캐스팅이 꼬인다. `var(unbiased=False)`, `eps`는 루트 안에 더한다. 마지막에 학습 파라미터 `scale`, `shift`를 적용한다.
- FeedForward: `Linear(C → 4C) → GELU → Linear(4C → C)`. 다시 C로 줄여야 shortcut 덧셈이 가능하다.
- TransformerBlock (Pre-LN): shortcut은 정규화 전 원본을 저장하고, 두 번째 서브블록 전에 다시 저장한다. 드롭아웃은 서브블록 뒤, 덧셈 전에 적용한다.
- GPTModel.forward: `tok_emb + pos_emb → drop_emb → trf_blocks → final_norm → out_head`. 같은 변수 `x`에 단계별 결과를 덮어쓴다. softmax는 하지 않고 logits를 반환한다(cross entropy가 내부에서 처리).
- generation: ① `idx[:, -context_size:]`로 위치 임베딩 범위를 넘지 않게 자른다(원본 `idx`는 유지) ② `torch.no_grad()` ③ `logits[:, -1, :]`로 새 token을 예측하는 마지막 위치만 사용 ④ argmax에 `keepdim=True`를 줘서 `(B, 1)`로 만든 뒤 ⑤ token 축으로 `cat`한다. softmax는 순서를 바꾸지 않으므로 argmax 결과에는 영향이 없다.
- calc_loss_batch: 입력과 정답 모두 `.to(device)`. logits `(B, T, V)`는 `flatten(0, 1)`로 `(B·T, V)`, 정답은 `flatten()`으로 `(B·T,)`로 맞춘다. 확률이 아니라 logits를 넣고, `.item()`하지 않은 텐서를 반환해야 `backward()`가 된다.
- cross entropy는 정답이 원-핫일 때 `−log(정답 확률)`의 평균이 된다. 훈련 전 모델은 정답에 약 1/V를 주므로 초기 loss ≈ `ln(V)`가 기대값이다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- 출력층 교체: emb_dim을 config(`BASIC_CONFIG`)에서 가져오면 다른 규모로 만든 모델에서 shape가 맞지 않는다. 함수가 받은 모델 자신에게서 `model.out_head.in_features`로 꺼냈다. `=`의 오른쪽이 먼저 평가되므로 같은 줄에서 기존 값을 읽고 교체해도 된다.
- 동결/해제: 전체 `requires_grad = False` 후, 마지막 블록(`model.trf_blocks[-1]`)과 `final_norm`만 다시 `True`. 새로 만든 `out_head`는 기본적으로 학습 가능하다. 앞쪽 층의 일반적인 언어 지식은 유지하고 출력 근처만 조정한다.
- 마지막 non-pad 위치: 교재는 `[:, -1, :]`로 맨 끝 위치를 쓰지만, 오른쪽 패딩이면 그 위치는 `<pad>`다. 과제에서는 진짜 token의 마지막 위치를 썼다.
  - 개수: `(input_batch != pad_token_id).sum(dim=1)` → `(B,)` (패딩 판별은 logits가 아니라 입력 ID로)
  - 위치: `(개수 - 1).clamp(min=0)` (전부 패딩인 샘플의 −1 방지)
  - 추출: `logits[torch.arange(B, device=...), last]` → `(B, num_classes)`. 샘플마다 다른 위치를 꺼내기 위해 행 번호와 열 번호를 짝지어 인덱싱한다.
  - 오른쪽 패딩만 있다고 가정한 방식이다. selfcheck에서 마지막 non-pad 위치 결과는 True, 교재 방식 `[:, -1, :]`과는 다른 값(False)이 나왔다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed in 1.70s
  - Day 2 BPE 17 / Day 3 Dataset 6 / Day 4 attention 10 / Day 5 multi-head 12 / Day 6 block 13 / Day 7 GPT 28 / Day 8 분류 11
- 초기 loss와 `ln(vocab_size)` 비교: 5.939 vs 5.704 (Smoke, vocab 300). 학습 전 출력 분포가 균등에 가깝다는 기대와 일치한다.
- causal mask 확인:
  - Day 4 (single-head, T=5): mask 적용 후 attention weight의 상삼각이 모두 0, 각 행의 합 1. 미래 token을 바꿔도 과거 위치(0~2) 출력 동일 = True
  - Day 5 (multi-head, weight shape `(1, 2, 5, 5)`): mask 적용 시 head 0의 상삼각 0, 미적용 시 미래 위치에도 가중치가 생김. 과거 위치(0~4) 출력 동일 = True
- LayerNorm·Block 확인 (Day 6): 정규화 후 token별 평균 0.0, 표준편차 1.0, `nn.LayerNorm`과 일치 = True. 한 위치의 입력을 바꿨을 때 FeedForward의 다른 위치 출력은 동일(True), MHA는 달라졌다(False). token 사이 정보를 섞는 모듈은 attention뿐이다.
- tiny-batch overfit: 초기 loss 5.850 → 최종 loss 0.0030 (200 step), Smoke 모델, 무작위 token batch `(2, 8)`, lr 3e-3. forward → loss → backward → optimizer 경로가 연결되어 있음을 확인했다. 일반화 성능은 이 검증으로 확인할 수 없다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 60 (마지막 평가) | 1 epoch (67 steps/epoch), train 270 / val 55 sample, 7,808 tokens seen | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 700 (마지막 평가) | 5 epochs (160 steps/epoch), train 1,282 / val 128 sample, 358,912 tokens seen, 학습 11초 | 7.094 → 5.458 | 7.063 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 600 (마지막 평가) | 2 epochs (392 steps/epoch), train 6,281 / val 557 sample, BPE 학습 450초, encode 146초 | 8.161 → 6.741 | 8.162 → 6.806 |

- 실행 환경: 로컬 Apple Silicon (device: mps), Python 3.14.10, torch 2.15.0
- loss curve: `data/loss_smoke.png`, `data/loss_light.png`, `data/loss_basic.png`

  ![Smoke loss](data/loss_smoke.png) ![Light loss](data/loss_light.png) ![Basic loss](data/loss_basic.png)

- Smoke는 val sample이 55개뿐이라 마지막 val loss(4.434)가 train loss(4.556)보다 낮게 나왔다. 잡음일 가능성이 크다.
- 완료한 가장 큰 규모(Basic)의 생성 예시 (prompt "이 영화는", greedy decoding):
  - Ep 1: `이 영화는가고가고.가고한이나이 이가고이해가고…` ("가고" 반복)
  - Ep 2: `이 영화는 영화! 아야.. 이러지. 정말.. 정말 잘 보고...너무너무너무너무…`: 읽을 수 있는 표현이 나타났지만 "너무"가 반복됨
  - 참고(Light, Ep 5): `이 영화는건가 있는 ㅇ� 정말 개도 아쉬이 없는거지않는 OOO�이 있는`: 리뷰 조각은 나오지만 문장이 성립하지 않고, 유효하지 않은 UTF-8 바이트 시퀀스(U+FFFD)가 섞임
- 감성 분류 실행 조건 및 결과:

| backbone | 학습 parameter / 전체 | 데이터 | max_length | epoch | val loss | val accuracy |
|---|---|---|---:|---:|---|---|
| Smoke | 50,050 / 121,090 | 미기록 | 32 | 2 | 0.732 → 0.699 | 49.69% |
| Light | 198,402 / 532,482 | train 4,000 / val 800 | 64 | 3 | 0.812 → 0.690 | 56.56% → 59.69% |

  - 공통: 마지막 블록·final_norm·분류 head만 학습, AdamW lr 5e-4, batch 16. 정확도는 학습 중 5 batch 기준 추정값이다.
  - Smoke: loss가 ln 2 ≈ 0.693 근처에 머물러 우연 수준에서 벗어나지 못했다.
  - Light: val accuracy가 약 60%까지 올랐지만, train accuracy(77.5%)와 차이가 커 과적합 경향이 있다.
  - Light 예측 예시: "블랙 코미디가 싫어요." 정답 부정 / 예측 부정, "이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!" 정답 긍정 / 예측 긍정, "개재미없다. 감독의 연출력의 한계" 정답 부정 / 예측 긍정

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `TypeError: dropout(): argument 'input' must be Tensor, not MultiHeadAttention` | `TransformerBlock.forward` | 드롭아웃 직전 `x`가 텐서가 아니라 모듈 객체 | `x = self.norm1`처럼 부품을 호출하지 않고 대입. 이후 줄도 같은 형태여서 마지막에 들어간 attention 객체가 드롭아웃으로 전달됨 | `self.norm1(x)`, `self.att(x)` 등 모든 부품을 `(x)`로 호출. `print(type(x))`로 텐서인지 확인 |
| `"BASIC_CONFIG" is not defined` (Pylance) | `prepare_for_classification` | 다른 파일의 이름을 import 없이 사용 | 설정 파일에만 정의된 이름. 또한 특정 config에 묶으면 다른 규모 모델과 크기가 어긋남 | `model.out_head.in_features`로 모델에서 직접 읽음 |
| `AttributeError: 'GPTModel' object has no attribute 'trf_block'. Did you mean: 'trf_blocks'?` | `test_out_head_replaced` | 모델 속성 이름 불일치 | 오타 (`__init__`의 `self.trf_blocks`와 다름) | `model.trf_blocks[-1]`로 수정 |
| `TypeError: sum() received an invalid combination of arguments - got (dum=int, )` | `test_uses_last_non_pad_position` | 인자 이름 불일치 | `dim` 오타 | `.sum(dim=1)`로 수정 |
| `AttributeError: 'int' object has no attribute 'clamp'` | `last_token_logits` | 위치 변수가 `(B,)` 텐서가 아니라 int | `len(...)`이 텐서를 원소 개수(int)로 바꿈. 패딩 판별도 `logits`로 하고 있었음 | `len` 제거, `input_batch`로 판별, `.clamp(min=0)` |
| `"(" was not closed` (Pylance) | `last_token_logits` | 문법 오류 | `-1.clamp(...)`에서 `1.`이 실수로 해석됨. clamp가 `개수-1` 전체가 아니라 1에 붙는 구조 | `((... ).sum(dim=1) - 1).clamp(min=0)`로 괄호 재배치 |
| (값 오류) `torch.arange(input_batch, ...)` | `last_token_logits` | `arange`에 텐서를 넣음 | 샘플 번호를 만들려면 샘플 수 B(숫자)가 필요 | `torch.arange(input_batch.shape[0], device=...)` |
| `torch.no.grad()` | `generate_text_simple` | 존재하지 않는 속성 | 오타 | `torch.no_grad()` |
| `Import "torch" could not be resolved` (Pylance 경고) | VS Code | 실행과 무관한 편집기 경고 | VS Code가 torch가 없는 인터프리터를 선택 | 테스트는 과제 환경에서 정상 실행(84 passed). 편집기 인터프리터를 과제 환경으로 선택하면 경고가 사라짐 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 1~6장 | 토큰화, 슬라이딩 윈도, 임베딩, attention, 트랜스포머 블록, 생성, 손실, 분류 미세 튜닝 | 해당 절을 먼저 읽음 | 교재 코드와 과제 빈칸의 차이(함수 분리, `(B, H, T, D)` shape, non-pad 위치)를 비교 |
| 교재 5.3 | temperature, top-k, `generate()` 구조 | 과제 제공 `generate()`와 대조 | `temperature=0`이 greedy와 같은지 테스트로 확인 |
| AI (Claude) | 절별 핵심 개념 정리, 개념 질문(BPE byte/merge token, UTF-8 3바이트, `range` 끝값, 슬라이싱, `tril`, `keepdim`, cross entropy, perplexity, 클래스와 객체) | 교재와 과제 주석을 먼저 읽고 막힌 지점을 질문 | 작은 숫자 예시로 shape와 값을 손으로 따라가 확인 |
| AI (Claude) | 테스트 실패 메시지 해석 (5장 표의 오류들) | 직접 구현 후 테스트 실행 | 수정 후 같은 테스트 재실행, `print(type(...))`, `.shape` 확인 |
| AI (Claude) | 선택 심화(8장) 실험 설계, 측정 지표(엔트로피, 고유 token 비율, 글자당 perplexity), top-p 구현, 일반적으로 쓰이는 디코딩 설정 범위, 결과 해석 | 실험 주제와 가설은 직접 정함 | 같은 checkpoint·seed로 재현(greedy 결과가 학습 로그와 일치), top-k 후 확률>0 token 수 = k, top-p 0.95 결과가 top-p 없는 결과와 같은 seed에서 일치하는지 대조 |
| 과제 주석·HINTS | `emb_dim`을 기존 `out_head` 입력 크기에서 얻기, non-pad 마지막 위치 | 처음엔 config 값을 직접 사용 | 다른 규모 config에서도 shape가 맞는지 테스트로 확인 |

---

## 7. 회고

- 이해한 개념:
  - token ID와 임베딩: ID는 주소일 뿐 의미가 없고, 의미는 학습되는 임베딩 벡터에 담긴다.
  - attention: "관련도 점수 → 가중치 → 가중합"으로 token의 표현에 문맥을 반영한다. causal mask는 가중치를 만들기 전에 미래를 가린다.
  - 블록의 역할 분담: token끼리 정보를 섞는 것은 attention뿐이고, LayerNorm과 FeedForward는 token마다 따로 처리한다. shortcut은 원본을 더해 기울기 흐름을 지킨다.
  - 생성과 분류 모두 마지막 위치를 쓰는 이유: causal mask 때문에 마지막 위치만 앞 문맥 전체를 본다.
  - 손실: 정답 token에 준 확률의 −log 평균이며, 훈련 전 ≈ ln(V)이다.
  - 생성 품질은 모델의 예측 분포와 디코딩 전략이 나눠서 결정한다(8장).
- 남은 질문:
  - multi-head attention의 각 head가 실제로 서로 다른 관계를 학습하는지 (attention weight를 head별로 시각화해 보지 못함)
  - Light 감성 분류가 val 약 60%에 머문 원인이 backbone 크기인지, 동결 범위인지, 데이터 양인지 (전체 미세 튜닝과 비교하지 못함)
  - Light와 Basic의 생성 품질 차이 중 모델 크기, 사전 크기, 학습 데이터 양이 각각 얼마나 기여하는지
- 다시 구현할 때 확인할 것:
  - 모듈은 `self.부품(x)`처럼 호출했는지 (점은 속성 접근, 괄호는 호출)
  - 속성·인자 이름이 `__init__`, PyTorch API와 정확히 같은지 (`trf_blocks`, `dim`)
  - 각 줄의 결과가 텐서인지 숫자인지, shape가 기대와 같은지 (`print(type(x), x.shape)`)
  - 특정 config 값을 하드코딩하지 않고 모델이나 입력에서 크기를 읽는지
  - `keepdim`, `dim=-1`, `transpose(-2, -1)`처럼 축을 지정하는 인자가 맞는지
  - 평가와 생성 전에 `model.eval()`로 dropout을 껐는지
  - 토크나이저가 다른 모델을 비교할 때 token당 loss가 아니라 글자당 지표를 쓰는지

---

## 8. 선택 심화: 디코딩 전략이 token 분포와 생성 결과에 미치는 영향

### 8.1 관점과 질문

처음에는 LLM의 성능을 "정답을 얼마나 정확히 예측하느냐"로 생각했다. 그런데 직접 구현해 보니 모델이 내놓는 것은 정답 하나가 아니라, 사전의 모든 token에 대한 다음 token 확률 분포였다. 학습(cross entropy)은 이 분포를 정답 token 쪽으로 모으는 과정이고, 문장은 이 분포에서 token을 하나씩 골라 이어 붙인 결과다. 그래서 LLM의 핵심을 "다음 token의 확률 분포를 예측하는 것"으로 보고, 생성을 두 단계로 나눠 생각했다.

1. 모델: 다음 token의 확률 분포를 계산한다. 학습으로 바뀌는 부분이다.
2. 디코딩: 그 분포에서 token을 고른다. greedy decoding과 temperature·top-k 같은 확률적 샘플링이 여기에 속한다.

두 단계를 나눠 보면, 생성 결과의 문제 가운데 어떤 것이 모델(분포)에서 오고 어떤 것이 고르는 방식에서 오는지 구분할 수 있다고 판단했다.

계기: 학습 초반 greedy decoding 결과에서 "이는이는이는…"(Light), "가고가고…"(Basic)처럼 같은 token이 반복 생성되었다. 이 반복이 학습 부족 때문인지, 매번 1등 token만 고르는 greedy decoding 때문인지 구분하고 싶었다.

질문: 모델 가중치를 고정하고 디코딩 하이퍼파라미터만 바꾸면, 출력 분포와 생성 결과는 어떻게 달라지는가?

### 8.2 실험 조건

- 모델: 학습된 Light·Basic checkpoint, `model.eval()`로 dropout 비활성화
- prompt: "이 영화는" (Light 3 token, Basic 2 token)
- 독립 변수: temperature (0.5 / 1.0 / 2.0), top-k (없음 / 50 / 5, temperature 1.0 고정), 비교 기준 greedy
- 통제 변수: checkpoint, prompt, 생성 길이 30 token, seed (샘플링 빈도 123, 생성 0·1·2)
- 측정 지표
  - 다음 token 분포: top-1 확률, 엔트로피(균등 분포일 때 최댓값 ln V)
  - 생성 결과: 고유 token 비율(서로 다른 token 수 / 생성 token 수, 낮을수록 반복이 많음), U+FFFD 개수(유효하지 않은 UTF-8 바이트 시퀀스)
- 디코딩은 과제 제공 `generate()` 사용 (top-k 마스킹 → logits / temperature → softmax → multinomial)

### 8.3 1차 실험: temperature·top-k (Light)

| 설정 | top-1 확률 | 엔트로피 (최대 6.91) | 고유 token 비율 | U+FFFD |
|---|---:|---:|---|---|
| greedy | 해당 없음 | 해당 없음 | 0.77 | 2 |
| temperature 0.5 | 0.075 | 4.58 | 0.80 ~ 0.90 | 0 ~ 4 |
| temperature 1.0 | 0.017 | 6.10 | 0.90 ~ 0.97 | 1 ~ 4 |
| temperature 2.0 | 0.005 | 6.65 | 0.90 ~ 1.00 | 7 ~ 10 |
| top-k 50 | 0.051 | 3.79 (최대 3.91) | 0.87 ~ 0.97 | 1 ~ 4 |
| top-k 5 | 0.219 | 1.61 (최대 1.61) | 0.77 ~ 0.87 | 1 ~ 3 |

- temperature는 token 순위를 유지하고 확률의 집중도만 바꿨다(상위 5개 순서가 모든 설정에서 동일). 올릴수록 다양성과 U+FFFD가 늘었다.
- top-k는 후보를 정확히 k개로 제한했다(확률>0 token 수와 1,000회 샘플링 token 종류 모두 k와 일치). k가 작을수록 반복이 늘었다.
- 한계: 어떤 설정에서도 문장이 성립하지 않았고, "temperature를 낮추면 greedy처럼 반복이 늘 것"이라는 가설도 맞지 않았다. 디코딩 효과는 확인했지만, 모델 자체의 한계와 디코딩의 효과를 구분할 수 없었다.

### 8.4 2차 실험: 같은 조건으로 Basic 비교

| 설정 | 고유 token 비율 (Light → Basic) | U+FFFD (Light → Basic) |
|---|---|---|
| greedy | 0.77 → 0.53 | 2 → 0 |
| temperature 1.0 | 0.90~0.97 → 0.97~1.00 | 1~4 → 0~3 |
| temperature 2.0 | 0.90~1.00 → 0.97~1.00 | 7~10 → 3~5 |
| top-k 5 | 0.77~0.87 → 0.70~0.87 | 1~3 → 0 |

- Basic은 사전이 커서 `' 영화'`, `' 잘'`처럼 단어 단위 token이 생겼고, 모든 설정에서 U+FFFD가 줄었다. 생성 문장에 "이런 영화가 너무 좋았다", "감동"처럼 읽을 수 있는 표현이 나타났다.
- 그런데 Basic의 greedy는 "너무너무너무…"로 반복이 더 심해졌고(0.53), 같은 모델에서 temperature 1.0 샘플링은 반복이 사라졌다(0.97~1.00). 더 학습된 모델에서도 반복이 나타나므로, 반복은 greedy decoding 자체의 영향이 크다.
- 첫 token 분포의 엔트로피 비율은 두 모델이 비슷했다(88% vs 87%). "이 영화는" 다음은 원래 가능한 표현이 많아, 한 위치의 엔트로피로는 모델 품질을 판단할 수 없었다.

![temperature에 따른 다음 token 분포](data/decoding_temperature.png)

![디코딩 설정별 생성 결과](data/decoding_generation.png)

### 8.5 3차 실험: 실제 서비스에서 일반적으로 쓰는 설정 적용 (Basic)

대화형 LLM 서비스에서 흔히 쓰이는 범위(temperature 0.7~1.0과 top-p 0.9~0.95 또는 top-k 40)를 적용했다. 과제의 `generate()`에는 top-p가 없어 실험 셀에 top-p 마스킹을 포함한 생성 함수를 별도로 작성했다.

| 설정 | 첫 위치 후보 수 | 고유 token 비율 | U+FFFD |
|---|---:|---|---|
| greedy | 1 | 0.53 | 0 |
| temperature 0.7, top-p 0.9 | 683 | 0.93 ~ 0.97 | 0 ~ 1 |
| temperature 0.7, top-k 40 | 40 | 0.73 ~ 0.97 | 0 ~ 1 |
| temperature 1.0, top-p 0.95 | 1015 이상 | 0.97 ~ 1.00 | 0 ~ 3 |

- 세 설정 모두 greedy의 반복을 없앴다. temperature 0.7, top-k 40에서 "정말 좋았었다", "감동을"처럼 읽을 수 있는 표현이 가장 많았다.
- top-p는 이 모델에서 후보를 거의 줄이지 못했다. 누적 확률 기준이라 분포가 넓게 퍼진 위치에서는 수백~천 개의 후보를 남겼고, temperature 1.0, top-p 0.95의 결과는 top-p 없이 temperature 1.0만 쓴 결과와 같은 seed에서 동일했다. top-k는 분포와 무관하게 후보 수를 고정해 저확률 token을 확실히 제거했다.

![실서비스형 디코딩 설정 비교](data/decoding_practical.png)

### 8.6 분포 품질의 정량 비교: 검증 데이터 perplexity

같은 검증 텍스트 30,000자에 대해 두 모델의 예측 성능을 비교했다. 토크나이저가 달라 token 하나가 담는 글자 수가 다르므로, 전체 loss 합을 글자 수로 나눈 글자당 loss로 비교했다.

| 지표 | Light | Basic |
|---|---:|---:|
| token당 글자 수 | 1.20 | 1.69 |
| token당 loss (ln V) | 5.42 (6.91) | 6.40 (8.01) |
| 글자당 loss | 4.54 | 3.80 |
| 글자당 perplexity | 93.2 | 44.5 |

- token당 loss만 보면 Light가 더 좋아 보이지만, Basic은 token 하나가 더 긴 단위이고 후보도 3배라 직접 비교할 수 없다.
- 글자당 perplexity는 Basic이 Light의 약 절반으로, Basic의 예측 분포가 더 정확했다. 이는 8.4에서 관찰한 생성 문장 품질 차이와 일치한다.

![검증 데이터 예측 성능](data/decoding_val_ppl.png)

### 8.7 한계

- prompt 1개, seed 3개로 관찰했고, 고유 token 비율은 반복의 간접 지표다.
- Light와 Basic은 모델 크기, 사전 크기, 학습 데이터 양, context 길이가 동시에 달라 품질 차이의 원인을 하나로 특정할 수 없다.
- 같은 seed를 설정 간에 공유해, 설정별 생성 결과가 서로 독립적인 표본은 아니다.

### 8.8 결론

생성 품질은 모델의 예측 분포와 디코딩 전략이 서로 다른 측면을 담당했다.

| 문제 증상 | 원인 | 이번 실험의 근거 | 대응 |
|---|---|---|---|
| 문장이 성립하지 않음 | 예측 분포의 품질 (학습) | 같은 디코딩에서 Basic이 더 읽히는 문장 생성, 글자당 perplexity 93.2 → 44.5 | 모델·데이터 규모를 키우고 더 학습 |
| 같은 표현의 반복 | greedy decoding | 더 학습된 Basic에서도 greedy 반복(0.53), 샘플링으로 해소(0.93~1.00) | greedy 대신 temperature 샘플링과 후보 제한 사용 |
| 깨진 문자, 저확률 token | 높은 temperature, 넓은 후보 | temperature 2.0에서 U+FFFD 최다, top-k 40·5에서 감소 | temperature를 낮추고 top-k로 분포의 꼬리를 제거 |

1. 품질 문제는 증상으로 원인을 먼저 나눈다. 디코딩 하이퍼파라미터는 "반복할지, 엉뚱한 token을 낼지" 사이의 균형만 바꿀 뿐 문장의 정확도는 높이지 못했다. 생성 품질을 높이려면 디코딩 조정보다 학습(모델·데이터) 개선이 우선이고, 디코딩은 반복과 무작위성을 관리하는 수단으로 쓴다.
2. 디코딩 설정은 용도와 모델의 분포에 맞춘다. 자유 생성에서는 greedy를 피하고 temperature 0.7 전후에 후보 제한을 함께 쓴다. top-p는 분포가 집중된 모델에서 후보를 적응적으로 줄이지만, 분포가 넓게 퍼진 작은 모델에서는 거의 동작하지 않아 고정된 top-k가 더 효과적이었다.
3. 토크나이저가 다른 모델은 글자당 지표로 비교한다. token당 loss로 비교하면 Light가 더 좋다는 반대 결론이 나왔다.
