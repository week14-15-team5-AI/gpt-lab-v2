# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 5 | 장현주, 양수빈, 윤영준 | 	TODO를 직접 작성하고 함수별 pytest와 Day별 selfcheck를 실행했다. 노트북으로 통합 실행을 확인하고, 개념 질문에 내 말로 답한 뒤 코드와 테스트 결과를 대조했다. |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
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

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

| 함수 | 관찰 또는 대조 예제 | 구현 판단 |
|---|---|---|
| `get_pair_counts` | **관찰.** `[5, 5, 5]`에서 초안은 `{(5, 5): 0}`을 반환했다. 시작 위치 `0`, `1`을 각각 세면 결과는 `{(5, 5): 2}`다. | 쌍을 읽을 때마다 기존 빈도에 1을 더해 저장했다. 빈 입력은 `{}`를 반환한다. |
| `merge_pair` | **대조 예제.** `[5, 5, 5]`에서 `(5, 5)`의 빈도는 2지만, `99`로 병합한 결과는 `[99, 5]`다. | 이미 병합한 위치를 건너뛰도록 일치하면 두 칸 이동한다. 일치하지 않으면 원래 토큰을 보존하고 한 칸 이동한다. |
| `BPETokenizer.train` | **관찰.** `abab` 손계산 테스트에서 최빈 쌍을 골라도 `ids`와 어휘 크기가 그대로인 초안은 종료되지 않았다. 첫 병합 후 `[101, 102, 101, 102] → [260, 260]`, 어휘 크기는 `260 → 261`이어야 했다. | 빈도표로 후보를 고르고, 새 ID와 바이트 `b'ab'`를 등록한 뒤 병합 결과로 `ids`를 갱신했다. |

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

| 함수 | 관찰 또는 대조 예제 | 구현 판단 |
|---|---|---|
| `GPTDatasetV1.__init__` | **관찰.** `[10, 20, 30, 40, 50]`, 길이 3, stride 1에서 세 번째 입력 `[30, 40, 50]`의 정답은 `[40, 50]` 두 개뿐이었다. | 정답까지 세 개가 나오는 시작 위치 0, 1만 포함했다. |
| `GPTModel.forward`의 임베딩 단계 | **대조 예제.** `[10, 20, 10]`에서 ID 10은 두 번 모두 `T[10]`을 조회한다. 합산 결과는 각각 `T[10] + P[0]`, `T[10] + P[2]`다. | 위치 벡터 `(T, C)`를 토큰 벡터 `(B, T, C)`에 브로드캐스팅했다. 위치 인덱스는 입력과 같은 장치에 만들었다. |

### 2.3 Attention (single-head, causal multi-head)

| 함수 | 관찰 또는 대조 예제 | 구현 판단 |
|---|---|---|
| `scaled_dot_product_attention` | **대조 예제.** 미래 점수를 0으로 채우면 softmax 분자에 `exp(0)=1`이 남는다. `-inf`로 채운 두 토큰 재현에서는 미래 가중치가 0이었다. | Softmax 전에 미래 위치를 `-inf`로 채우고 Key 축에 softmax를 적용했다. 대각선을 남겨 첫 위치도 참조할 Key가 하나 있도록 했다. |
| `MultiHeadAttention.forward` | **관찰.** `B=1, T=3, H=2, D=2`에서 초안은 Q만 `(1, 2, 3, 2)`로 바꾸고 K·V는 `(1, 3, 4)`로 남겼다. | Q·K·V에 같은 head 분리를 적용했다. 출력은 `transpose` 후 `reshape`해 `(1, 3, 4)`로 합친 뒤 `out_proj`에 전달했다. |

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

| 함수 | 관찰 또는 대조 예제 | 구현 판단 |
|---|---|---|
| `LayerNorm.forward` | **대조 예제.** `[1, 3]`의 평균은 2다. 편차 제곱합을 `N=2`로 나누면 분산이 1, `N−1`로 나누면 2다. | PyTorch LayerNorm과 맞추기 위해 토큰별 마지막 축에서 `N`으로 나눈 분산을 사용했다. |
| `FeedForward.__init__` | **대조 예제.** 입력 `(2, 3, 8)`은 첫 Linear 뒤 `(2, 3, 32)`, GELU 뒤에도 `(2, 3, 32)`, 마지막 Linear 뒤 `(2, 3, 8)`이다. | GELU로 비선형 변환을 적용하고 두 번째 Linear로 표현 크기를 복원해 residual 덧셈이 가능하게 했다. |
| `TransformerBlock.forward` | **대조 예제.** Attention 경로를 더한 뒤의 출력을 `a`라고 하면 FFN의 residual 기준은 `a`다. 두 경로의 변환 결과가 모두 0일 때 블록 출력은 원래 입력과 같다. | 각 경로에 진입할 때 `shortcut`을 새로 저장했다. |
| `GPTModel.forward`의 출력 단계 | **관찰.** Smoke trace에서 `final_norm`은 `(2, 8, 64)`, `out_head`를 통과한 logits는 `(2, 8, 300)`이었다. | 배치와 위치 축을 유지하고 마지막 축만 은닉 표현 크기 64에서 어휘 크기 300으로 바꿨다. |
| `train.calc_loss_batch` | **대조 예제.** `B=2, T=3`이면 logits의 `(2, 3, V)`는 `(6, V)`, 정답의 `(2, 3)`은 `(6,)`이 된다. | 배치와 위치를 같은 순서로 펼쳐 logits의 각 행과 정답 토큰 하나를 대응시켰다. |
| `generate_text_simple` | **관찰.** 입력 길이 4에 새 토큰 5개를 요청한 테스트에서 반복과 반환이 빠진 초안은 `None`을 반환했다. 기대 출력 모양은 `(1, 9)`였다. | 매 반복에서 최근 문맥의 마지막 logits로 토큰 하나를 고르고 전체 시퀀스에 붙였다. 반복 후 전체 시퀀스를 반환했다. |

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

| 함수 | 관찰 또는 대조 예제 | 구현 판단 |
|---|---|---|
| `prepare_for_classification` | **관찰.** 단위 테스트에서 새 헤드의 입·출력 크기는 `(16, 2)`, 입력 `(3, 8)`의 모델 출력은 `(3, 8, 2)`였다. | 전체를 동결한 뒤 새 헤드를 만들고 마지막 TransformerBlock과 `final_norm`의 동결을 풀었다. |
| `last_token_logits` | **대조 예제.** `[11, 12, 13, 0]`, `[21, 22, 0, 0]`, `[0, 0, 0, 0]`에서 선택 위치는 `[2, 1, 0]`이다. `[:, -1, :]`를 적용하면 세 행 모두 위치 3을 읽는다. | 각 행의 PAD를 `-1`로 표시하고 최댓값을 선택했다. 전부 PAD인 행에는 위치 0을 적용했다. |

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

| 검증 | 조건 A | 조건 B 또는 기준 | 관찰 |
|---|---|---|---|
| 테스트 실행 | Day 8 pytest 11/11, 3.81초 | Day 8 selfcheck 11/11, 4.45초. 전체 selfcheck 84/84, 11.56초 | 저장된 노트북 실행 결과다. |
| 초기 next-token loss | 미학습 Smoke 모델 6.012 | 어휘 300개에 균등 확률 `1/300`을 준 경우 `ln(300) = 5.704` | 측정값이 균등 예측 기준보다 0.308 높았다. |
| 미래 Key 변경 · 마스크 없음 | 첫 Query의 가중치 `[0.8044, 0.1956]`, 출력 `[2.4133, 0.5867]` | 미래 Key 변경 후 가중치 `[0.1956, 0.8044]`, 출력 `[0.5867, 2.4133]` | 미래 Key의 변화가 첫 Query 출력까지 전달됐다. |
| 미래 Key 변경 · causal mask 적용 | 첫 Query의 가중치 `[1.0000, 0.0000]`, 출력 `[3.0000, 0.0000]` | 같은 변경 후 가중치 `[1.0000, 0.0000]`, 출력 `[3.0000, 0.0000]` | 미래 가중치와 첫 Query 출력의 변화량은 모두 0이었다. |
| Tiny-batch overfit | 고정 배치 `(2, 8)`, step 0의 loss 5.6743 | 같은 배치로 200회 반복. step 50에서 0.0138, 100에서 0.0064, 150에서 0.0042, 마지막 출력 0.0030 | 마지막 loss는 초기의 약 0.053%였다. 노트북의 기준인 초기 loss의 30% 이하를 충족했다. |
| 마지막 위치의 분류 logits | 같은 리뷰에 PAD 2개와 8개를 붙여 `last_token_logits`로 비교 → `True` | 같은 두 입력을 `[:, -1, :]`로 비교 → `False` | `allclose` 허용 오차는 `atol=1e-5`였다. |

마스크 수치는 같은 두 토큰 입력으로 추가 재현했다. Q와 V를 고정하고 두 번째 Key를 `[1, 1]`에서 `[3, 1]`로 바꿨다. 노트북의 별도 5토큰 실험에서도 미래 입력 3~4를 바꿨을 때 과거 위치 0~2의 출력 일치가 `True`였다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

| 규모 | vocab | context | 파라미터 | 전체 학습 step | 실행 범위 | Train loss | Validation loss |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch, 67 step/epoch | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1,000 | 64 | 660,224 | 800 | 5 epoch, 160 step/epoch | 7.094 → 5.456 | 7.063 → 5.630 |
| Basic | 3,000 | 128 | 2,954,112 | 784 | 2 epoch, 392 step/epoch | 8.161 → 6.744 | 8.162 → 6.809 |

Train loss와 validation loss는 각각 학습용 배치와 별도 검증용 배치에서 계산한 정답 다음 토큰의 교차 엔트로피다. 표는 각 규모의 첫 평가와 마지막으로 출력된 평가를 비교한다. 마지막 평가 시점은 Smoke step 60, Light step 700, Basic step 600이었다.

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

| 항목 | 기록 값 |
|---|---|
| 실행 환경 | Windows 로컬 Jupyter · Python `3.12.10` · PyTorch `2.7.1+cu118` · GTX 1660 Ti · `DEVICE=cuda`. Basic CPU 전처리는 BPE 학습 1,610초, 인코딩 692초, 합계 2,302초(38분 22초)였다. |
| Loss curve | [Smoke](data/loss_smoke.png) · [Light](data/loss_light.png) · [Basic](data/loss_basic.png). 마지막 평가 step은 각각 60 / 700 / 600이다. |
| 가장 큰 규모의 생성 | Basic · 2 epoch · greedy. 프롬프트 `이 영화는`. 출력 일부 `내가 본거를 이것은 이러지요..너무너무너무…`. |
| 감성 분류 실행 조건 | Smoke `smoke_ckpt.pth`, 학습/검증 2,000/500건, 최대 길이 32, 2 epoch, 학습 가능 파라미터 50,050 / 121,090. Light `light_ckpt.pth`, 4,000/800건, 최대 길이 64, 3 epoch, 198,402 / 532,482. |
| 감성 분류 결과 | Smoke train loss 0.700 → 0.691, validation loss 0.732 → 0.699, 마지막 관찰 정확도 55.00% / 49.69%. Light train loss 0.877 → 0.570, validation loss 0.820 → 0.681, 마지막 관찰 정확도 76.25% / 60.00%. Light는 `블랙 코미디가 싫어요.`를 부정으로 맞혔고 `개재미없다. 감독의 연출력의 한계`는 긍정으로 오분류했다. |

분류 정확도는 마지막 epoch에서 각 로더의 최대 5개 배치를 사용해 측정했다. 관찰 정확도의 분모는 학습 80건, 검증 320건이다. Loss 화살표는 첫 평가와 마지막으로 출력된 평가의 비교다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Day 2 — `get_pair_counts`에서 `AttributeError`, 빈 입력에서는 `None`, 이후 모든 빈도가 `0`으로 나옴 | `[]`, `[5, 5, 5]` | 각각 `{}`, `{(5, 5): 2}`를 반환해야 함 | 리스트에 딕셔너리의 `.get()`을 호출함. 이후 빈 딕셔너리로 바꿨지만, 읽은 빈도에 1을 더해 저장하는 과정이 빠져 있었음. | 빈 딕셔너리로 시작해 쌍마다 빈도를 1씩 올리고, 반복문 밖에서 반환함. `TestGetPairCounts` 3개 통과. |
| Day 2 — `merge_pair`에서 `IndexError`가 나고 원본 리스트도 변경됨 | `[1, 2, 3]`, 쌍 `(1, 2)`, 새 ID `99` | 결과는 `[99, 3]`이고 원본은 `[1, 2, 3]` 그대로여야 함 | 마지막 위치에서 오른쪽 원소를 먼저 읽었고, 새 ID를 원본 리스트에 대입함. | 오른쪽 원소가 있을 때만 쌍을 비교하고 새 리스트에 결과를 추가함. 일치하면 두 칸, 그 외에는 한 칸 이동하도록 수정해 `TestMergePair` 4개 통과. |
| Day 2 — `train()`의 손계산 테스트가 실행된 뒤 종료되지 않음 | `abab`, 목표 어휘 크기 `261` | 첫 병합 뒤 어휘는 260개에서 261개로 늘고 `ids`는 `[260, 260]`이 되어야 함 | 쌍을 골라도 새 토큰을 어휘에 추가하거나 병합 결과를 `ids`에 저장하지 않아 같은 상태를 반복함. | 최빈 쌍의 빈도가 2 미만이면 종료하고, 그 외에는 병합을 등록한 뒤 `ids`를 갱신함. 병합 순서 손계산 테스트 통과. |
| Day 2 — 손계산은 통과했지만 `decode()`에서 `TypeError`, 저장 후 불러오기에서 `ValueError` 발생 | `abab`로 학습한 뒤 새 ID `260` 조회 | `merges[0]`은 `(101, 102)`, `id_to_token[260]`은 `b'ab'`이어야 함 | 병합 규칙인 ID 튜플을 `id_to_token`에 저장해 디코딩과 저장 형식이 기대하는 바이트가 빠짐. | 두 ID의 바이트를 이어 붙여 양방향 어휘에 등록하고 규칙은 `merges`에 기록함. 한글 복원과 저장·불러오기를 포함해 BPE 테스트 17개 통과. |
| Day 3 윈도 손계산에서 세 번째 샘플도 만들 수 있다고 판단함. | `[10, 20, 30, 40, 50]`, `max_length=3`, `stride=1` | 세 번째 입력은 `[30, 40, 50]`이지만 정답은 `[40, 50]`뿐이다. 입력과 정답 모두 길이가 3이어야 한다. | 입력을 자를 수 있는지만 확인하고, 마지막 입력 토큰 `50`의 다음 토큰이 있는지 확인하지 않았다. | 반복문의 끝값을 `len(token_ids) - max_length`로 두어 시작 위치 `0`, `1`만 포함했다. 샘플 수와 불완전한 정답 제외를 포함한 Dataset 테스트 6개가 모두 통과했다. |
| Day 4 마스크 적용에서 가려진 점수를 `0`으로 만들면 미래 토큰에 가중치가 남을 수 있음을 손계산으로 확인함. | 점수 행 `[2/√2, 1/√2]`에서 두 번째 Key를 가림. | 미래 Key의 가중치는 `0`이어야 하고, 이 예에서는 남은 가중치의 합이 `1`이어야 한다. | Softmax 전에 점수를 `0`으로 바꾸면 `exp(0) = 1`이라 해당 Key가 가중치를 받는다. Softmax 후 가중치만 `0`으로 바꾸면 남은 가중치가 다시 정규화되지 않는다. | Softmax 전에 가려진 점수를 `-inf`로 채워 가중치 `[1, 0]`, 출력 `[3, 0]`을 손으로 구했다. 미래 가중치가 `0`이고 미래 토큰을 바꿔도 과거 출력이 그대로인지 테스트로 확인했다. |
| Day 5 — `forward` 초안에서 Q만 head로 나눠 K·V와 모양이 맞지 않았다. Attention 출력의 head를 합치는 단계도 빠져 있었다. | `B=1`, `T=3`, `H=2`, `D=2`, `d_out=4` | Attention에 들어가는 Q·K·V는 모두 `(1, 2, 3, 2)`여야 하지만 K·V는 `(1, 3, 4)`였다. `out_proj`에는 head를 합친 `(1, 3, 4)`가 들어가야 한다. | Q에만 head 분리와 축 교환을 적용했고, attention의 결과를 토큰별로 합치기 전에 `out_proj`에 넘겼다. | K·V에도 같은 변환을 적용하고, attention 출력은 `(B, T, H, D)`로 축을 바꾼 뒤 `(B, T, d_out)`으로 합쳤다. 출력 모양과 head 분리를 포함해 Day 5 테스트 12개가 모두 통과했다. |
| Day 7 greedy 생성 테스트 5개에서 반환값이 `None`으로 나와 실패했다. | 토큰 4개인 입력 `(1, 4)`, `max_new_tokens=5`, `context_size=32` | 입력에 새 토큰 5개를 이어 붙인 `(1, 9)` 텐서를 반환해야 한다. | 마지막 위치의 logits에서 토큰 하나를 골라 붙이는 계산만 작성했고, 생성 반복문과 `return idx`가 빠져 있었다. | 최근 문맥을 자르고 마지막 위치에서 `argmax`로 고른 토큰을 붙이는 작업을 요청한 횟수만큼 반복한 뒤, 반복문 밖에서 전체 시퀀스를 반환했다. 토큰 추가, 결정적 생성, 마지막 위치 선택, 문맥 길이 제한과 `temperature=0` 비교를 포함해 모델·학습 테스트 28개가 통과했다. |
| Day 8 — 짧은 리뷰 뒤의 PAD 길이에 따라 마지막 칸의 logits가 달라짐 | 같은 리뷰 뒤에 PAD를 2개 또는 8개 붙여 비교 | 마지막 유효 위치를 읽으면 같은 리뷰의 분류 logits가 같아야 한다. | `[:, -1, :]`가 각 입력에서 서로 다른 PAD 위치의 출력을 선택함. | 마지막 non-pad 위치를 행별로 선택했다. 노트북에서 두 입력의 logits가 같았고, 전부 PAD인 행의 위치 `0` 처리도 테스트로 확인했다. |
| Day 8 (노트북 검증) — Windows의 `selfcheck()`에서 `UnicodeDecodeError: 'cp949' codec can't decode byte 0xe2` | 노트북에서 자식 프로세스의 selfcheck 출력을 캡처 | 한글과 기호가 포함된 출력을 정상적으로 읽어야 한다. | 자식 프로세스 출력과 부모 프로세스가 적용한 디코딩 방식이 달랐음. | 자식 출력은 `PYTHONIOENCODING=utf-8`, 부모 캡처는 `encoding='utf-8'`로 맞췄다. Day 8과 전체 selfcheck 출력이 정상적으로 저장됐다. |
| Day 8 (노트북 환경) — `ModuleNotFoundError: No module named 'torch'` | 선택된 Jupyter 커널에서 `import torch` 실행 | 노트북 커널에서 프로젝트의 PyTorch를 불러올 수 있어야 한다. | 선택한 커널 환경에 PyTorch가 없었음. | 프로젝트 `.venv` 커널을 선택하고 실행 경로와 버전을 확인했다. `torch.cuda.is_available()`가 `True`를 반환했고 노트북에 `device: cuda`가 출력됐다. |
| Day 3 (노트북 통합 재검증) — 잘라낸 BPE 윈도의 디코딩 결과에 `�`가 표시됨 | 입력 윈도 `최고의영화네요 자�`와 한 토큰 이동한 정답 윈도 비교 | 입력의 `input[1:]`과 정답의 `target[:-1]`이 같아야 한다. | 윈도 경계가 한글의 UTF-8 바이트열 중간에 걸려 잘린 조각만으로는 해당 글자를 복원할 수 없었음. | 토큰 ID 비교 결과가 `True`임을 확인했다. 완전한 문자열의 복원은 BPE round-trip 테스트로 확인했다. |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 2.1~2.5 (Day 2) | 지정 범위를 읽고 토큰 ID, 특수 토큰, BPE의 기본 원리를 학습함. | 작은 문자열이 UTF-8 바이트와 기본 토큰 ID로 바뀌는 과정을 손으로 따라감. | `a한`의 기본 토큰 ID와 한글을 복원하는 과정을 확인함. |
| `HINTS.md` 2단계까지 (Day 2) | BPE TODO를 구현하며 힌트를 2단계까지 참고함. | 인접 쌍의 빈도와 병합 결과를 손으로 계산하고 세 TODO를 직접 작성함. | 함수별 테스트를 실행한 뒤 `tests/test_bpe.py` 전체 17개가 통과함을 확인함. |
| AI (Day 2) | byte token과 merge token의 차이, UTF-8 복원 원리, 병합 규칙의 기록 위치와 종료 조건을 내가 이해한 대로 설명하고 맞는지 확인함. 작성한 코드의 오류 메시지와 테스트 결과 해석에도 도움을 받음. | 예제의 토큰 ID와 병합 순서를 먼저 계산하고, TODO를 직접 작성한 뒤 실패 로그를 확인함. | 병합 순서, 한글 복원, 저장·불러오기를 포함한 BPE 테스트 17개와 Day 2 selfcheck를 실행함. |
| 교재 2.6~2.8 (Day 3) | 2.6에서 슬라이딩 윈도로 입력과 정답을 한 토큰씩 어긋나게 만들고, `stride`로 시작 위치를 옮기며, DataLoader로 샘플을 배치로 묶는 방식을 참고했다. 2.7에서는 토큰 ID로 임베딩 행렬의 해당 행을 조회하는 방식을, 2.8에서는 윈도 안의 위치에 해당하는 벡터를 토큰 벡터에 더하는 방식을 확인했다. | 작은 토큰 리스트로 각 윈도의 입력과 정답을 손으로 구하고 슬라이딩 윈도 루프를 직접 작성했다. | Dataset 테스트 6개로 입력과 정답의 이동, 윈도 간격, 샘플 수와 배치 모양을 확인했다. `[10, 20, 10]`에서 같은 ID `10`도 위치에 따라 `T[10] + P[0]`, `T[10] + P[2]`가 됨을 예로 설명했다. |
| AI (Day 3) | 마지막 윈도가 성립하는 조건, `stride`에 따른 샘플 수와 겹침, 토큰·위치 임베딩의 차이를 내가 이해한 대로 설명하고 맞는지 확인했다. Causal mask는 볼 수 있는 범위를 제한하고, 위치 임베딩은 입력에 위치 정보를 더한다는 차이도 점검했다. | 입력·정답 쌍을 손으로 계산하고, `range`의 끝값과 슬라이스 범위를 직접 정했다. | `python -m pytest tests/test_dataset.py -v`에서 6개 테스트가 모두 통과했다. 개념 질문에는 토큰 ID 예시를 들어 내 말로 답했다. |
| 교재 3.1~3.4, 3.5.1 (Day 4 지정 범위) | Self-attention이 토큰 간 관계를 반영하는 방식, Query·Key·Value의 역할, 점수의 스케일링과 softmax, 미래 위치를 가리는 causal mask의 원리를 정리했다. | 두 Key에 대한 내적, 스케일링, softmax, Value의 가중합을 작은 벡터 예제로 따라갔다. | 손계산과 구현 결과가 일치하는지, `√head_dim` 스케일링과 Query별 가중치 합이 올바른지 테스트로 확인했다. |
| AI (Day 4) | 점수 행렬 `(i, j)`의 의미, `√head_dim`으로 나누는 이유, causal mask의 대각선을 남기는 이유를 설명하고 이해가 맞는지 확인했다. 반환할 가중치와 dropout을 적용해 Value를 섞을 가중치의 차이도 점검했다. | 3×3 점수 행렬에서 가릴 칸을 직접 표시하고, 점수 계산부터 Value 가중합까지 단계별로 작성했다. | `test_attention_practice.py`와 `selfcheck.py --day 4`에서 각각 테스트 10개가 통과했다. 코드를 보지 않고 selfcheck 개념 질문 3개에 답했다. |
| 교재 3.5.2~3.5.3, 3.6.1~3.6.2 (Day 5 지정 범위) | Causal attention에서 dropout과 마스크를 다루는 방식, Q·K·V의 성분을 여러 head로 나눠 병렬 계산하고 토큰별로 다시 합치는 원리를 정리했다. | `B=1`, `T=3`, `H=2`, `D=2`인 예에서 각 head가 어떤 성분을 받는지 확인하고, 분리와 결합에 필요한 축 순서를 손으로 따라갔다. | head 분리와 스케일링, 미래 위치 차단, dropout 전달, projection까지의 gradient 전달을 테스트로 확인했다. |
| AI (Day 5) | Day 4 함수를 head별로 반복 호출하지 않아도 되는 이유와, `transpose` 후 `view`와 `reshape`의 차이를 내 말로 설명하고 맞는지 확인했다. 작성한 `forward`에서 빠진 K·V의 head 분리와 출력 결합도 점검했다. | Q·K·V projection부터 출력 projection과 반환 분기까지 직접 작성하고, 각 단계의 텐서 모양을 추적했다. | `python -m pytest tests/test_attention.py -v`와 `python tools/selfcheck.py --day 5`에서 각각 12개가 통과했다. 미래 토큰을 바꿔도 과거 출력이 유지되는 검증의 의미를 포함해 개념 질문 4개에 답했다. |
| 교재 4.1~4.5 (Day 6 지정 범위) | 토큰별 LayerNorm, GELU를 포함한 FeedForward, shortcut을 연결한 TransformerBlock의 구조를 정리했다. FeedForward가 표현 크기를 `C → 4C → C`로 바꿔 입력과 더할 수 있게 만드는 점을 확인했다. | `[1, 3]`과 `[10, 14]`의 평균과 분산을 각각 손으로 계산하고, FeedForward를 통과하는 텐서의 모양을 단계별로 추적했다. | LayerNorm과 PyTorch 기준 구현의 일치, FeedForward의 비선형성과 토큰별 독립 변환, TransformerBlock의 shortcut 동작을 테스트로 확인했다. |
| AI (Day 6) | LayerNorm이 마지막 축에서 `N`으로 나눈 분산을 쓰는 이유, attention과 FeedForward의 역할 차이, 두 번째 shortcut에 attention 경로를 거쳐 갱신된 `x`를 저장해야 하는 이유를 점검했다. | `LayerNorm.forward`, `FeedForward`의 층 구성, `TransformerBlock.forward`를 순서대로 직접 작성했다. | Day 6 범위의 `pytest`와 `selfcheck`에서 각각 13개 테스트가 통과했다. 정규화 축, 토큰 간 정보 mixing, shortcut의 표현 크기에 관한 개념 질문 3개에 내 말로 답했다. |
| 교재 4.6~4.7, 5.1.1~5.1.3, 5.2, 5.4 (Day 7) | 토큰·위치 임베딩부터 TransformerBlock, 마지막 정규화, 어휘별 logits까지 연결하는 구조와 마지막 위치에서 다음 토큰을 고르는 greedy 생성을 참고했다. Cross-entropy로 학습·검증 loss를 계산하는 방식, 역전파와 가중치 갱신, PyTorch 모델 가중치 저장·복원도 확인했다. | `GPTModel.forward`, `calc_loss_batch`, `generate_text_simple`을 직접 작성하고 위치별 logits와 정답 ID의 모양을 추적했다. | Day 7 trace에서 `final_norm` 출력 `(2, 8, 64)`와 logits `(2, 8, 300)`을 확인했다. 초기 loss, tiny-batch overfit, checkpoint 복원 테스트를 확인했다. |
| `HINTS.md` 1·2단계 (Day 7) | 각 토큰 위치를 어휘 크기 `V`의 분류 문제 하나로 보고, 배치와 위치 축을 같은 순서로 펼쳐 logits의 각 행을 정답 ID 하나와 짝짓는 방법을 참고했다. | 배치 2개, 위치 3개인 예에서 logits가 `(6, V)`, 정답이 `(6,)`이 되는 것을 먼저 계산한 뒤 `flatten`으로 구현했다. | 손계산 cross-entropy와의 일치, 위치별 정답 정렬, 초기 loss를 확인하는 테스트 3개가 통과했다. |
| AI (Day 7) | 생성 테스트의 `NoneType` 오류를 함께 확인하고, 생성 반복문과 반환문의 위치를 점검했다. 은닉 벡터와 logits의 차이, 위치 인덱스의 장치, 초기 loss가 `ln(V)`에 가까운 이유, tiny-batch overfit으로 확인할 수 있는 범위에 대해 답변을 점검받았다. | 세 TODO를 직접 작성하고 생성 테스트의 실패 로그를 확인했다. 수정 후에는 selfcheck 개념 질문 네 개에 내 말로 답했다. | 모델·학습 테스트와 Day 7 selfcheck에서 각각 28개가 통과했다. Tiny-batch 테스트에서 한 배치를 학습할 수 있음을 확인했고, 일반화는 별도 검증이 필요하다고 정리했다. |
| 교재 6.1~6.3, 6.5~6.7 (Day 8 지정 범위) | 분류 미세 튜닝의 목적, 라벨 데이터의 준비와 배치 구성, 분류 헤드 교체, 분류 loss와 정확도 계산을 참고했다. 과제에서는 NSMC 리뷰와 직접 사전 학습한 모델을 사용하고, 마지막 유효 위치를 선택했다. | 기존 헤드의 입력 크기로 출력이 두 개인 Linear를 만들고, 어느 층에 gradient를 허용할지 정리했다. | 헤드 출력 모양과 학습 가능 층을 테스트하고, Smoke·Light checkpoint로 분류 루프를 실행했다. |
| `HINTS.md` Day 8 1·2단계까지 | 오른쪽 패딩에서 마지막 유효 위치를 구하는 방법, 전부 PAD인 경우의 처리, 배치 행 번호와 위치를 함께 인덱싱하는 방법을 참고했다. | `arange`로 위치를 만들고, `torch.where`로 PAD를 `-1`로 표시한 뒤 행별 최댓값을 구했다. | 마지막 non-pad 선택, 수동으로 고른 위치와의 일치, 전부 PAD인 경우를 테스트했다. 노트북에서 패딩 길이만 바꾼 경우도 비교했다. |
| AI (Day 8 구현·개념 점검) | 마지막 유효 위치가 앞선 토큰을 볼 수 있는 이유, 일부 층을 동결하는 이유, 다음 토큰 loss와 감성 분류 loss의 차이를 내 말로 설명하고 점검받았다. | `prepare_for_classification`과 `last_token_logits`를 단계별로 작성하고 selfcheck 질문 세 개에 직접 답했다. | Day 8 테스트 11개, 전체 selfcheck 84개 통과와 분류 실행 결과를 확인했다. |
| AI (Day 8 노트북 실행·결과 해석) | Python 커널과 CUDA 환경, Windows의 subprocess 인코딩 오류, BPE 윈도에서 `�`가 생기는 이유, train·validation loss가 평가하는 대상을 확인했다. | 오류 메시지와 커널 출력을 확인하고, Basic 실행에서 BPE 학습·인코딩·모델 학습 로그를 비교했다. | 노트북의 CUDA 출력, selfcheck, 윈도의 토큰 ID 정렬, 규모별 loss 기록을 확인했다. |

---

## 7. 회고

- 이해한 개념:
  `finetune.prepare_for_classification`과 교재 6.5를 연결해 사전 학습 모델의 어휘 출력층을 감성 분류 헤드로 교체하는 과정을 확인했다. `train.calc_loss_batch`는 위치마다 다음 토큰을 평가하고, `finetune.calc_loss_batch`는 `last_token_logits`가 선택한 리뷰당 `(2,)` logits로 감성 라벨 하나를 평가한다.
- 남은 질문:
  교재 6.6~6.7과 `finetune.train_classifier_simple`의 평가 방식을 기준으로, 같은 구조와 데이터에 사전 학습 checkpoint 초기화와 무작위 초기화를 각각 적용하면 검증 정확도가 얼마나 달라질까? 비교할 때는 리뷰 수, 최대 길이, epoch와 평가 대상 배치를 동일하게 두어야 한다.
- 다시 구현할 때 확인할 것:
  `finetune.last_token_logits`에 패딩이 없는 입력, 길이가 다른 오른쪽 패딩, 전부 PAD인 입력을 먼저 넣겠다. `finetune.calc_accuracy_loader`의 `num_batches`가 정하는 평가 샘플 수를 결과와 함께 기록하겠다. `train.train_model_simple`에서는 마지막 평가 step과 전체 학습 step을 둘 다 남기겠다.
