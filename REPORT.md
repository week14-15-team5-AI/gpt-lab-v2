# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

ext -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.
 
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
 
1. **토큰화**: 텍스트를 UTF-8 바이트(0~255)로 바꾼 뒤, BPE로 자주 붙어 나오는 쌍을 합쳐 토큰 ID 열을 만든다. 바이트에서 출발하므로 어떤 문자열도 `<unk>` 없이 표현할 수 있다.
2. **Dataset**: 긴 토큰 열을 슬라이딩 윈도로 잘라 입력 `x`와, 한 칸 밀린 정답 `y`를 만든다. 모델의 과제가 "다음 토큰 맞히기"이므로 `y[i]`는 `x[i]` 바로 다음 토큰이다.
3. **Embedding**: 토큰 ID는 의미 없는 사전 번호라서, 학습 가능한 임베딩 표에서 벡터를 꺼낸다. 어텐션은 순서를 모르므로 자리 번호(0~T−1)의 위치 임베딩을 더한다.
4. **Attention**: 각 토큰이 다른 토큰과의 관련도(Q·Kᵀ/√D)를 계산하고, 미래 위치는 −∞로 가린 뒤 softmax로 비율을 만들어 V를 가중합한다. 결과는 문맥이 섞인 벡터다.
5. **TransformerBlock × N**: `LayerNorm → Attention → Dropout → +shortcut`, `LayerNorm → FeedForward → Dropout → +shortcut`. 입출력 모양이 같아서 N개를 쌓을 수 있다.
6. **출력**: 최종 LayerNorm 후 `out_head`가 위치마다 사전 크기 V개의 점수(logits)를 낸다.
7. **훈련/생성**: 훈련은 logits와 정답을 cross entropy로 비교한다. 생성은 마지막 위치 logits에서 argmax로 토큰을 골라 입력 끝에 붙이는 것을 반복한다.
8. **분류**: `out_head`를 `C → num_classes`로 교체하고, 코잘 마스크 때문에 문장 전체를 본 유일한 위치인 **마지막 진짜(non-pad) 토큰**의 logits `(B, num_classes)`로 판단한다.
 
--- 
 
## 2. 핵심 구현
 
판단한 지점과 틀리기 쉬운 부분을 씁니다.
 
### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
 
- **반복 1회**: ① 이웃한 쌍의 빈도를 센다 → ② 최빈 쌍을 고른다 → ③ 다음 빈 ID를 부여한다 → ④ `merges[(a, b)] = new_id`, `vocab[new_id] = vocab[a] + vocab[b]`로 기록한다 → ⑤ 데이터에서 그 쌍을 새 ID로 치환한다.
- **셀 때와 바꿀 때의 차이**: `aaa`에서 `(a, a)`는 겹쳐서 2번으로 세지만, 치환은 왼쪽부터 겹치지 않게 하므로 실제로는 1번만 합쳐진다.
- **멈춤 조건**: 목표 사전 크기에 도달하거나, 최고 빈도가 1 이하라 더 합칠 의미가 없을 때.
- **merges는 순서가 중요**: 나중 규칙이 앞 규칙의 결과를 재료로 쓸 수 있으므로, encode 때 학습한 순서대로 적용해야 한다.
- **특수 토큰**: `<pad>`, `<unk>`, `<bos>`, `<eos>`를 ID 0~3에 고정하므로 바이트 토큰과 merge 토큰의 ID가 그 뒤로 밀린다. <!-- 실제 ID 배치(바이트 4~259 등)는 본인 구현 기준으로 확인 후 수정 -->
- **decode 함정**: merge는 글자 경계와 무관하게 바이트를 묶으므로 토큰 하나가 한글 한 글자의 일부 바이트만 가질 수 있다. 토큰별로 UTF-8 디코드하면 깨지므로, **모든 토큰을 바이트로 풀어 이어 붙인 뒤 마지막에 한 번만** 디코드한다.
- 한글 완성형은 유니코드 번호가 44032~55203이라 UTF-8에서 3바이트다. byte-level BPE는 자모를 보지 않고 이 바이트만 본다.
 
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
 
- 루프 범위 `range(0, len(token_ids) - max_length, stride)`: `y`가 한 칸 밀려 있어서 `y`의 마지막 인덱스 `i + max_length`가 리스트 안에 있어야 한다. 파이썬 슬라이싱은 범위를 넘어도 에러 없이 짧게 잘라 주므로, 범위를 직접 막지 않으면 길이가 다른 샘플이 섞인다.
- `x = ids[i : i+max_length]`, `y = ids[i+1 : i+max_length+1]`. `(x, y)` 한 쌍 안에 예측 문제가 `max_length`개 들어 있다.
- 위치 임베딩은 `context_length`가 아니라 **실제 입력 길이 T**로 `torch.arange(T, device=in_idx.device)`를 만들어야 더하기 모양이 맞는다.
 
### 2.3 Attention (single-head, causal multi-head)
 
- 교재 클래스는 Q·K·V projection과 어텐션 계산을 한 덩어리로 하지만, 과제는 재사용을 위해 **score → mask → softmax → 가중합**만 `scaled_dot_product_attention`으로 분리했다. 이 함수에는 학습 파라미터(`nn.Linear`)가 없다.
- 입력이 `(B, H, T, D)` 4차원이므로 `.T` 대신 `k.transpose(-2, -1)`로 **마지막 두 축만** 전치한다.
- 스케일링은 `D ** 0.5`로 계산해 별도 import 없이 처리했다. 스케일링이 없으면 D가 클 때 softmax가 한 칸에 쏠려 기울기가 거의 0이 된다.
- 마스크는 softmax **전에** 미래 위치를 `-inf`로 채운다. `e^(-∞) = 0`이므로 softmax 후 미래 가중치가 0이 되고, 남은 칸끼리 합이 1이 된다.
- 헤드 수는 모양에서 알 수 없고 설정값이며, `emb_dim % n_heads == 0`이어야 한다. <!-- multi-head reshape 구현 여부와 방식은 본인 구현 기준으로 작성 -->
 
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
 
- **LayerNorm**: 토큰마다 `mean`, `var`를 `dim=-1, keepdim=True`로 구한다. `keepdim`이 없으면 `(B, T)`가 되어 `x - mean` 브로드캐스팅이 꼬인다. `var(unbiased=False)`, `eps`는 루트 안에 더한다. 마지막에 학습 파라미터 `scale`, `shift`를 적용한다.
- **FeedForward**: `Linear(C → 4C) → GELU → Linear(4C → C)`. 다시 C로 줄여야 shortcut 덧셈이 가능하다.
- **TransformerBlock (Pre-LN)**: shortcut은 **정규화 전** 원본을 저장하고, 두 번째 서브블록 전에 **다시 저장**한다. 드롭아웃은 서브블록 뒤, 덧셈 전에 적용한다.
- **GPTModel.forward**: `tok_emb + pos_emb → drop_emb → trf_blocks → final_norm → out_head`. 같은 변수 `x`에 단계별 결과를 덮어쓴다. softmax는 하지 않고 logits를 반환한다(cross entropy가 내부에서 처리).
- **generation**: ① `idx[:, -context_size:]`로 위치 임베딩 범위를 넘지 않게 자른다(원본 `idx`는 유지) ② `torch.no_grad()` ③ `logits[:, -1, :]`로 새 토큰을 예측하는 마지막 위치만 사용 ④ argmax에 `keepdim=True`를 줘서 `(B, 1)`로 만든 뒤 ⑤ 토큰 축으로 `cat`한다. softmax는 순서를 바꾸지 않으므로 argmax 결과에는 영향이 없다.
- **calc_loss_batch**: 입력과 정답 모두 `.to(device)`. logits `(B, T, V)`는 `flatten(0, 1)`로 `(B·T, V)`, 정답은 `flatten()`으로 `(B·T,)`로 맞춘다. 확률이 아니라 logits를 넣고, `.item()`하지 않은 텐서를 반환해야 `backward()`가 된다.
- cross entropy는 정답이 원-핫일 때 `−log(정답 확률)`의 평균이 된다. 훈련 전 모델은 정답에 약 1/V를 주므로 초기 loss ≈ `ln(V)`가 기대값이다.
 
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
 
- **출력층 교체**: emb_dim을 config(`BASIC_CONFIG`)에서 가져오면 다른 규모로 만든 모델에서 모양이 맞지 않는다. 함수가 받은 모델 자신에게서 `model.out_head.in_features`로 꺼냈다. `=`의 오른쪽이 먼저 평가되므로 같은 줄에서 기존 값을 읽고 교체해도 된다.
- **동결/해제**: 전체 `requires_grad = False` 후, 마지막 블록(`model.trf_blocks[-1]`)과 `final_norm`만 다시 `True`. 새로 만든 `out_head`는 기본적으로 학습 가능하다. 앞쪽 층의 일반적인 언어 지식은 유지하고 출력 근처만 조정한다.
- **마지막 non-pad 위치**: 교재는 `[:, -1, :]`로 맨 끝 위치를 쓰지만, 오른쪽 패딩이면 그 위치는 `<pad>`다. 과제에서는 진짜 토큰의 마지막 위치를 썼다.
  - 개수: `(input_batch != pad_token_id).sum(dim=1)` → `(B,)` (패딩 판별은 logits가 아니라 **입력 ID**로)
  - 위치: `(개수 - 1).clamp(min=0)` (전부 패딩인 샘플의 −1 방지)
  - 추출: `logits[torch.arange(B, device=...), last]` → `(B, num_classes)`. 샘플마다 다른 위치를 꺼내기 위해 행 번호와 열 번호를 짝지어 인덱싱한다.
  - 오른쪽 패딩만 있다고 가정한 방식이다.
 
---
 
## 3. 검증 결과
 
- 전체 테스트 결과 (`python tools/selfcheck.py --all`): <!-- 실행 후 채우기 -->
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____ <!-- 예: vocab 300이면 ln(300) ≈ 5.70 -->
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): <!-- 대각선 위가 0인지, 미래 토큰을 바꿔도 앞 위치 출력이 그대로인지 -->
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)
 
---
 
## 4. 규모별 실행
 
완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.
 
완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 60 | 1 epoch (67 steps/epoch), 7,808 tokens seen | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 700 | 5 epochs (160 steps/epoch), 358,912 tokens seen, 총 11초 | 7.094 → 5.458 | 7.063 → 5.633 |
| Basic | 3000 | 128 | | | 미실행 (사유: ____) | | |

- 실행 환경: 로컬 Apple Silicon (device: mps), Python 3.14.10, torch 2.15.0
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (Light, greedy decoding, prompt "이 영화는"):
  - Ep 1: `이 영화는이는이는이이는이는이는...` → "이는" 반복
  - Ep 5: `이 영화는건가 있는 ㅇ� 정말 개도 아쉬이 없는거지않는 ...` → "정말", "없는", "ㅋㅋ"처럼 리뷰에 자주 나오는 조각이 등장하지만 문장은 성립하지 않음
- 감성 분류 실행 조건: backbone SMOKE 규모, 학습 파라미터 50,050 / 전체 121,090 (마지막 블록·final_norm·out_head만 학습), 2 epochs
- 감성 분류 결과: loss 0.700 → 0.691 (ln 2 ≈ 0.693 근처), train acc 55.00%, val acc 49.69% → 우연 수준(50%)에서 벗어나지 못함
  - 예측 예시: "개재미없다. 감독의 연출력의 한계" 정답 부정 / 예측 부정, "이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!" 정답 긍정 / 예측 부정
---
 
## 5. 오류와 해결
 
| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `TypeError: dropout(): argument 'input' must be Tensor, not MultiHeadAttention` | `TransformerBlock.forward` | 드롭아웃 직전 `x`가 텐서가 아니라 모듈 객체 | `x = self.norm1`처럼 부품을 호출하지 않고 대입. 이후 줄도 같은 형태여서 마지막에 들어간 어텐션 객체가 드롭아웃으로 전달됨 | `self.norm1(x)`, `self.att(x)` 등 모든 부품을 `(x)`로 호출. `print(type(x))`로 텐서인지 확인 |
| `"BASIC_CONFIG" is not defined` (Pylance) | `prepare_for_classification` | 다른 파일의 이름을 import 없이 사용 | 설정 파일에만 정의된 이름. 또한 특정 config에 묶으면 다른 규모 모델과 크기가 어긋남 | `model.out_head.in_features`로 모델에서 직접 읽음 |
| `AttributeError: 'GPTModel' object has no attribute 'trf_block'. Did you mean: 'trf_blocks'?` | `test_out_head_replaced` | 모델 속성 이름 불일치 | 오타 (`__init__`의 `self.trf_blocks`와 다름) | `model.trf_blocks[-1]`로 수정 |
| `TypeError: sum() received an invalid combination of arguments - got (dum=int, )` | `test_uses_last_non_pad_position` | 인자 이름 불일치 | `dim` 오타 | `.sum(dim=1)`로 수정 |
| `AttributeError: 'int' object has no attribute 'clamp'` | `last_token_logits` | 위치 변수가 `(B,)` 텐서가 아니라 int | `len(...)`이 텐서를 원소 개수(int)로 바꿈. 패딩 판별도 `logits`로 하고 있었음 | `len` 제거, `input_batch`로 판별, `.clamp(min=0)` |
| `"(" was not closed` (Pylance) | `last_token_logits` | 문법 오류 | `-1.clamp(...)`에서 `1.`이 실수로 해석됨. clamp가 `개수-1` 전체가 아니라 1에 붙는 구조 | `((... ).sum(dim=1) - 1).clamp(min=0)`로 괄호 재배치 |
| (값 오류) `torch.arange(input_batch, ...)` | `last_token_logits` | `arange`에 텐서를 넣음 | 샘플 번호를 만들려면 샘플 수 B(숫자)가 필요 | `torch.arange(input_batch.shape[0], device=...)` |
| `torch.no.grad()` | `generate_text_simple` | 존재하지 않는 속성 | 오타 | `torch.no_grad()` |
| `Import "torch" could not be resolved` (Pylance 경고) | VS Code | 실행과 무관한 편집기 경고 | VS Code가 torch 없는 인터프리터(homebrew Python)를 선택 | 과제용 인터프리터 선택. 테스트 실행에는 영향 없음 <!-- 실제 조치 확인 후 수정 --> |
 
---
 
## 6. 참고와 AI 사용
 
AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.
 
| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 2~6장 | 토큰화, 슬라이딩 윈도, 임베딩, 어텐션, 트랜스포머 블록, 생성, 손실, 분류 미세 튜닝 | 해당 절을 먼저 읽음 | 교재 코드와 과제 빈칸의 차이(함수 분리, `(B, H, T, D)` 모양, non-pad 위치)를 비교 |
| AI (Claude) | 절별 핵심 개념 정리, 개념 질문(BPE 바이트/merge 토큰, UTF-8 3바이트, `range` 끝값, 슬라이싱, `tril`, `keepdim`, 크로스 엔트로피, 퍼플렉서티, 클래스와 객체) | 교재와 과제 주석을 먼저 읽고 막힌 지점을 질문 | 작은 숫자 예시로 shape와 값을 손으로 따라가 확인 |
| AI (Claude) | 테스트 실패 메시지 해석 (5장 표의 오류들) | 직접 구현 후 테스트 실행 | 수정 후 같은 테스트 재실행, `print(type(...))`, `.shape` 확인 |
| 과제 주석·HINTS | `emb_dim`을 기존 `out_head` 입력 크기에서 얻기, non-pad 마지막 위치 | 처음엔 config 값을 직접 사용 | 다른 규모 config에서도 모양이 맞는지 테스트로 확인 |
 
---
 
## 7. 회고
 
- 이해한 개념:
  - 토큰 ID → 임베딩: ID는 주소일 뿐 의미가 없고, 의미는 학습되는 임베딩 벡터에 담긴다.
  - 어텐션: "관련도 점수 → 비율 → 가중합"으로, 단어 혼자의 뜻을 문장 속 뜻으로 바꾸는 과정이다. 코잘 마스크는 이 비율을 만들기 전에 미래를 가린다.
  - 블록의 역할 분담: 토큰끼리 섞는 것은 어텐션뿐이고, LayerNorm과 FeedForward는 토큰마다 따로 처리한다. shortcut은 원본을 더해 기울기 흐름을 지킨다.
  - 생성과 분류 모두 마지막 위치를 쓰는 이유: 코잘 마스크 때문에 마지막 위치만 앞 문맥 전체를 본다.
  - 손실: 정답 토큰에 준 확률의 −log 평균이며, 훈련 전 ≈ ln(V)이다.
- 남은 질문: <!-- 본인 기준으로 채우기. 예: multi-head reshape의 view/transpose 순서, weight tying이 성능에 주는 영향 -->
- 다시 구현할 때 확인할 것:
  - 모듈은 `self.부품(x)`처럼 **호출**했는지 (점은 꺼내기, 괄호는 실행)
  - 속성·인자 이름이 `__init__`, PyTorch API와 정확히 같은지 (`trf_blocks`, `dim`)
  - 각 줄의 결과가 텐서인지 숫자인지, shape가 기대와 같은지 (`print(type(x), x.shape)`)
  - 특정 config 값을 하드코딩하지 않고 모델이나 입력에서 크기를 읽는지
  - `keepdim`, `dim=-1`, `transpose(-2, -1)`처럼 축을 지정하는 인자가 맞는지