# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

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
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `get_pair_counts`에서 `AttributeError`, 빈 입력에서는 `None`, 이후 모든 빈도가 `0`으로 나옴 | `[]`, `[5, 5, 5]` | 각각 `{}`, `{(5, 5): 2}`를 반환해야 함 | 리스트에 딕셔너리의 `.get()`을 호출함. 이후 빈 딕셔너리로 바꿨지만, 읽은 빈도에 1을 더해 저장하는 과정이 빠져 있었음. | 빈 딕셔너리로 시작해 쌍마다 빈도를 1씩 올리고, 반복문 밖에서 반환함. `TestGetPairCounts` 3개 통과. |
| `merge_pair`에서 `IndexError`가 나고 원본 리스트도 변경됨 | `[1, 2, 3]`, 쌍 `(1, 2)`, 새 ID `99` | 결과는 `[99, 3]`이고 원본은 `[1, 2, 3]` 그대로여야 함 | 마지막 위치에서 오른쪽 원소를 먼저 읽었고, 새 ID를 원본 리스트에 대입함. | 오른쪽 원소가 있을 때만 쌍을 비교하고 새 리스트에 결과를 추가함. 일치하면 두 칸, 그 외에는 한 칸 이동하도록 수정해 `TestMergePair` 4개 통과. |
| `train()`의 손계산 테스트가 실행된 뒤 종료되지 않음 | `abab`, 목표 어휘 크기 `261` | 첫 병합 뒤 어휘는 260개에서 261개로 늘고 `ids`는 `[260, 260]`이 되어야 함 | 쌍을 골라도 새 토큰을 어휘에 추가하거나 병합 결과를 `ids`에 저장하지 않아 같은 상태를 반복함. | 최빈 쌍의 빈도가 2 미만이면 종료하고, 그 외에는 병합을 등록한 뒤 `ids`를 갱신함. 병합 순서 손계산 테스트 통과. |
| 손계산은 통과했지만 `decode()`에서 `TypeError`, 저장 후 불러오기에서 `ValueError` 발생 | `abab`로 학습한 뒤 새 ID `260` 조회 | `merges[0]`은 `(101, 102)`, `id_to_token[260]`은 `b'ab'`이어야 함 | 병합 규칙인 ID 튜플을 `id_to_token`에 저장해 디코딩과 저장 형식이 기대하는 바이트가 빠짐. | 두 ID의 바이트를 이어 붙여 양방향 어휘에 등록하고 규칙은 `merges`에 기록함. 한글 복원과 저장·불러오기를 포함해 BPE 테스트 17개 통과. |
| Day 3 윈도 손계산에서 세 번째 샘플도 만들 수 있다고 판단함. | `[10, 20, 30, 40, 50]`, `max_length=3`, `stride=1` | 세 번째 입력은 `[30, 40, 50]`이지만 정답은 `[40, 50]`뿐이다. 입력과 정답 모두 길이가 3이어야 한다. | 입력을 자를 수 있는지만 확인하고, 마지막 입력 토큰 `50`의 다음 토큰이 있는지 확인하지 않았다. | 반복문의 끝값을 `len(token_ids) - max_length`로 두어 시작 위치 `0`, `1`만 포함했다. 샘플 수와 불완전한 정답 제외를 포함한 Dataset 테스트 6개가 모두 통과했다. |
| Day 4 마스크 적용에서 가려진 점수를 `0`으로 만들면 미래 토큰에 가중치가 남을 수 있음을 손계산으로 확인함. | 점수 행 `[2/√2, 1/√2]`에서 두 번째 Key를 가림. | 미래 Key의 가중치는 `0`이어야 하고, 이 예에서는 남은 가중치의 합이 `1`이어야 한다. | Softmax 전에 점수를 `0`으로 바꾸면 `exp(0) = 1`이라 해당 Key가 가중치를 받는다. Softmax 후 가중치만 `0`으로 바꾸면 남은 가중치가 다시 정규화되지 않는다. | Softmax 전에 가려진 점수를 `-inf`로 채워 가중치 `[1, 0]`, 출력 `[3, 0]`을 손으로 구했다. 미래 가중치가 `0`이고 미래 토큰을 바꿔도 과거 출력이 그대로인지 테스트로 확인했다. |
| `forward` 초안에서 Q만 head로 나눠 K·V와 모양이 맞지 않았다. Attention 출력의 head를 합치는 단계도 빠져 있었다. | `B=1`, `T=3`, `H=2`, `D=2`, `d_out=4` | Attention에 들어가는 Q·K·V는 모두 `(1, 2, 3, 2)`여야 하지만 K·V는 `(1, 3, 4)`였다. `out_proj`에는 head를 합친 `(1, 3, 4)`가 들어가야 한다. | Q에만 head 분리와 축 교환을 적용했고, attention의 결과를 토큰별로 합치기 전에 `out_proj`에 넘겼다. | K·V에도 같은 변환을 적용하고, attention 출력은 `(B, T, H, D)`로 축을 바꾼 뒤 `(B, T, d_out)`으로 합쳤다. 출력 모양과 head 분리를 포함해 Day 5 테스트 12개가 모두 통과했다. |
| Day 7 greedy 생성 테스트 5개에서 반환값이 `None`으로 나와 실패했다. | 토큰 4개인 입력 `(1, 4)`, `max_new_tokens=5`, `context_size=32` | 입력에 새 토큰 5개를 이어 붙인 `(1, 9)` 텐서를 반환해야 한다. | 마지막 위치의 logits에서 토큰 하나를 골라 붙이는 계산만 작성했고, 생성 반복문과 `return idx`가 빠져 있었다. | 최근 문맥을 자르고 마지막 위치에서 `argmax`로 고른 토큰을 붙이는 작업을 요청한 횟수만큼 반복한 뒤, 반복문 밖에서 전체 시퀀스를 반환했다. 토큰 추가, 결정적 생성, 마지막 위치 선택, 문맥 길이 제한과 `temperature=0` 비교를 포함해 모델·학습 테스트 28개가 통과했다. |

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

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
