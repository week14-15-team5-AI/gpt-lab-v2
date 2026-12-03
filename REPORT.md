# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반  | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | ---- | ---- | -------------- |
|     |      |      |                |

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

#### Day 1. LLM과 GPT 기본 개념 정리

1. 사전학습은 레이블이 없는 대규모 텍스트로 다음것을 예측하고 기본 파운데이션 모델이고 미세 튜닝은 레이블이 있는 작은데이터를 가지고 특정작업을 하고 직업특화 모델에 잘어울린다
2. 자기지도학습으로 학습 텍스트에서 다음 실제 나오는 단어를 정답레이블로 바로 쓸수있어서 사람이 레이블을 달지않아도 대규모 텍스트로 학습할수있다
3. BERT는 마스킹부분을 예측할수있는 인코더방식이고 앞뒤방향을 모두보고 분류작업을 잘한다 . GPT는 디코더 방식으로 다음단어를 맞추는데 앞에 문장을 보고 예측을 하고 생성을 잘 한다
4. 단어 단위마다 처리를 하는데 자기회귀 생성으로 먼저 입력한 텍스트를 토큰화 시키고나면 그 다음문장을 예측하고 그 토큰을 입력한 텍스트 맨끝에 붙힌다음 다시 다음 토큰 하나를 또 예측하고 반복함

#### Day 2. byte-level BPE 정리

1. 바이트 토큰은 UTF-8 바이트 하나에 대응하는 고정된 기본 토큰이고, BPE merge 토큰은 텍스트에서 가장 자주 붙어 나온 두 토큰을 합쳐 새로 만든 토큰이다.
2. 먼저 인코딩 할때 UTF-8 바이트를 빠짐없이 토큰에 담고 BPE는 바이트를 묶기만 해서 정보가 사라지지않는다 디코딩할때 토큰 바이트를 원래대로 이어붙이고 마지막에 한번만 UTF-8로 해석 하기때문에 다시 합쳐도 원문이 복원된다
3. 가장 자주 붙어 나오는 두 토큰을 하나로 합쳐 사전에 새 토큰으로 등록하는 일을, 더 합칠 게 없거나 사전이 목표 크기가 될 때까지 반복한다.

#### Day 3. Next-token Dataset과 Embedding 정리

1. gpt는 지금까지 토큰으로 다음 토큰을 맞추는 모델이라서 각 위치의 정답은 input에서 한칸 뒤의 토큰이다. 한칸 밀면 input 한조각으로 정답n개를 한번에 만들수있음
2. stride를 작게하면 샘플수가 늘어나고 이웃한 인덱스끼리 토큰이 겹친다. 데이터를 더많이 쓰는 대신 같은 토큰을 여러번 봐서 과적합 위험이 커질수있음
3. 토큰임베딩은 토큰 ID로 조회한 벡터로 토큰이 무엇인지이고 포지션 임베딩은 위치번호로 조회한 벡터로 몇번째 자리에 있는지 표현함 셀프어텐션은 순서를 구분하지 못해서 둘을 더해서 같은 토큰이라도 자리에 따라 벡터가 달라지게한다

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

**`get_pair_counts`**

- 판단: `zip(ids, ids[1:])`으로 쌍을 만들고 `.get(pair, 0) + 1`로 셌다.
- 주의: 셀 때는 겹쳐도 된다. `[5, 5, 5]`에서 `(5, 5)`는 2번이다.

**`merge_pair`**

- 판단: 이동 칸 수가 1칸 또는 2칸으로 달라서 `for` 대신 `while`을 썼다.
- 주의: 합칠 때는 겹치면 안 된다. `[5, 5, 5]` → `[99, 5]`.
- 주의: 다음 칸 확인(`i < len(ids) - 1`)이 비교보다 앞에 와야 한다.

**`train`**

- 판단: 등록보다 중단 확인을 먼저 해서 빈도 1짜리 토큰이 들어가지 않게 했다.
- 판단: 새 ID는 `len(self.id_to_token)`으로 정하고 `new_id`에 담아 세 곳에 썼다.
- 주의: 동점이면 ID가 작은 쌍을 골라야 제공된 vocab과 결과가 같다.
- 주의: `encode`가 `merges`를 같은 순서로 다시 적용하므로 기록 순서가 중요하다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

**`GPTDatasetV1.__init__` 슬라이딩 윈도 루프**

- 판단: 시작 위치 `i`를 `range(0, len(token_ids) - max_length, stride)`로 돌렸다. target 마지막 인덱스가 `i + max_length`이고 이 값이 `len(token_ids)`보다 작아야 하므로 `i < len(token_ids) - max_length`이다.
- 판단: input은 `token_ids[i : i + max_length]`, target은 한 칸 뒤인 `token_ids[i + 1 : i + max_length + 1]`로 잘랐다.
- 주의: input만 보면 `max_length`개면 되지만 target까지 만들려면 `max_length + 1`개가 필요하다. `[10, 11, 12, 13, 14]`, `max_length = 3`에서 시작 2는 target에 없는 인덱스 5가 필요해서 쓸 수 없다. 남는 토큰은 채우지 않고 버린다.
- 주의: target 조각은 `self.target_ids`에 넣어야 한다. `input_ids`에 넣으면 `target_ids`가 비어 `__getitem__`에서 `IndexError`가 난다.
- 주의: 이웃한 조각끼리 `max_length − stride`개 토큰이 겹친다. 길이 10, `max_length = 4`일 때 stride 4 → 2개(겹침 0), stride 2 → 3개(겹침 2), stride 1 → 6개(겹침 3).
- 검증: `pytest tests/test_dataset.py` 6개 통과.

### 2.3 Attention (single-head, causal multi-head)

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: \_**\_ vs \_\_**
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss \_**\_ -> 최종 loss \_\_** (\_\_\_\_ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모  | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
| ----- | ----: | ------: | -----------: | ---: | --------- | --------------- | -------------------- |
| Smoke |   300 |      32 |              |      |           |                 |                      |
| Light |  1000 |      64 |              |      |           |                 |                      |
| Basic |  3000 |     128 |              |      |           |                 |                      |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

---

## 5. 오류와 해결

| 증상 (오류 메시지)                                                                                                      | 최소 입력                  | 실제 tensor 상태·실패한 불변조건                     | 원인                                                                          | 수정 후 검증                                                                                                                            |
| ----------------------------------------------------------------------------------------------------------------------- | -------------------------- | ---------------------------------------------------- | ----------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| (Day 2 `get_pair_counts`) 에러 없이 `{1: 3, 2: 4, 3: 1}`처럼 숫자별 개수가 나옴 | `get_pair_counts([1, 2, 1, 2, 3])` | 기대값 `{(1, 2): 2, (2, 1): 1, (2, 3): 1}`과 다름. 키가 쌍이 아니라 숫자 하나 | `zip(ids, ids[1:])`이 준 쌍을 안쪽 `for`로 다시 풀어서 숫자를 하나씩 셈 | 안쪽 `for`를 없애고 쌍 자체를 키로 `pair_count[pair] = pair_count.get(pair, 0) + 1` → `TestGetPairCounts` 통과 |
| (Day 2 `merge_pair`) `IndexError: list index out of range` | `merge_pair([1, 2, 3], (7, 8), 99)` | 마지막 칸 `i = 2`에서 없는 `ids[3]`에 접근 | `while i < len(ids)`는 `ids[i]`만 보장하고 `ids[i+1]`은 보장하지 않음 | `i < len(ids) - 1 and (ids[i], ids[i+1]) == pair`로 다음 칸 확인을 비교 앞에 둠 (`and`가 앞이 거짓이면 뒤를 계산 안 함) → `TestMergePair` 통과 |
| (Day 2 `train`) `TypeError: '<' not supported between instances of 'tuple' and 'int'` | `BPETokenizer(vocab_size=300).train("aaabdaaabac")` | `max_pair`가 `(101, 101)` 같은 튜플인데 숫자 2와 비교 | `max(counts, key=...)`는 빈도가 아니라 딕셔너리 키(쌍)를 돌려줌 | `counts[max_pair] < 2`로 그 쌍의 빈도를 꺼내서 비교 |
| (Day 2 `train`) `KeyError: 260` | `BPETokenizer(vocab_size=300).train("aaabdaaabac")` | 두 번째 반복에서 `ids`에는 260이 있는데 `id_to_token`에는 260 키가 없음 | 처음엔 새 토큰을 사전에 등록하지 않아 사전이 안 커지고 `new_id`가 계속 260. 등록을 추가한 뒤에도 `id_to_token[new_byte] = new_id`처럼 키·값을 반대로 넣음 | `id_to_token[new_id] = new_byte`(ID → bytes), `token_to_id[new_byte] = new_id`(bytes → ID), `merges.append(max_pair)` → merge 순서 `[(101, 101), (101, 102), (260, 261)]` 확인, `pytest tests/test_bpe.py` 17개 통과 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용                       | 먼저 시도한 것                          | 직접 검증한 방법                                                                                                                         |
| --------------------------------------- | ------------------------------------ | --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| AI (Claude)                             | Day 1 selfcheck 4문항 답 피드백 받음 | 교재 1장 읽고 4문항 먼저 내 말로 답해봄 | 틀린 부분(사용자 입력으로 학습한다고 한 것, 미세튜닝을 전처리라고 한 것, 자기회귀 생성 빠뜨린 것) 교재 1.3·1.6 다시 읽고 고쳐서 재답변함 |

---

## 7. 회고

- 이해한 개념: 정규식(공백) 토큰화는 띄어쓰기와 조사에 따라 같은 말도 다른 토큰이 되어 어휘사전이 커지고, 사전에 없는 단어는 알 수 없는 단어로 처리되어 정보가 사라진다.
  BPE는 자주 나오는 조각을 토큰으로 합치고 처음 보는 단어도 바이트 단위로 쪼개 표현할 수 있어서 이 문제를 줄인다.
- 남은 질문:
- 다시 구현할 때 확인할 것:
