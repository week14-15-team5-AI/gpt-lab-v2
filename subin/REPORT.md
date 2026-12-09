# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반    | 팀명 | 팀원              | 구현·리뷰 방식                                                                                                                    |
| ----- | ---- | ----------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| 302반 | 5팀  | YYJ, hyeonju, Ysb | 구현: 각자 『밑바닥부터 만들면서 배우는 LLM』 책을 공부하며 직접 구현<br>리뷰: 팀원 코드를 서로 비교해 가장 잘 정리된 코드를 머지 |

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

![mini GPT 전체 흐름](images/model_flow.png)

설명:

#### Day 1. LLM과 GPT 기본 개념 정리

1. **사전 학습과 미세 튜닝은 각각 어떤 데이터로 무엇을 학습하는가?**
   사전학습은 레이블이 없는 대규모 텍스트로 다음것을 예측하고 기본 파운데이션 모델이고 미세 튜닝은 레이블이 있는 작은데이터를 가지고 특정작업을 하고 직업특화 모델에 잘어울린다
2. **레이블 없는 텍스트만으로 사전 학습할 수 있는 이유는 무엇인가?**
   자기지도학습으로 학습 텍스트에서 다음 실제 나오는 단어를 정답레이블로 바로 쓸수있어서 사람이 레이블을 달지않아도 대규모 텍스트로 학습할수있다
3. **인코더 기반 모델(BERT)과 디코더 기반 모델(GPT)은 무엇이 다른가?**
   BERT는 마스킹부분을 예측할수있는 인코더방식이고 앞뒤방향을 모두보고 분류작업을 잘한다 . GPT는 디코더 방식으로 다음단어를 맞추는데 앞에 문장을 보고 예측을 하고 생성을 잘 한다
4. **GPT는 다음 token 예측만 학습하는데 어떻게 긴 문장을 생성하는가?**
   단어 단위마다 처리를 하는데 자기회귀 생성으로 먼저 입력한 텍스트를 토큰화 시키고나면 그 다음문장을 예측하고 그 토큰을 입력한 텍스트 맨끝에 붙힌다음 다시 다음 토큰 하나를 또 예측하고 반복함

#### Day 2. byte-level BPE 정리

1. **byte token과 BPE merge token의 차이는 무엇인가?**
   바이트 토큰은 UTF-8 바이트 하나에 대응하는 고정된 기본 토큰이고, BPE merge 토큰은 텍스트에서 가장 자주 붙어 나온 두 토큰을 합쳐 새로 만든 토큰이다.
2. **한글 한 글자가 3 byte인데 decode 후 원문이 복원되는 이유는 무엇인가?**
   먼저 인코딩 할때 UTF-8 바이트를 빠짐없이 토큰에 담고 BPE는 바이트를 묶기만 해서 정보가 사라지지않는다 디코딩할때 토큰 바이트를 원래대로 이어붙이고 마지막에 한번만 UTF-8로 해석 하기때문에 다시 합쳐도 원문이 복원된다
3. **BPE 학습은 한 번 반복할 때 무엇을 고르고 어디에 기록하며, 언제 멈추는가?**
   가장 자주 붙어 나오는 두 토큰을 하나로 합쳐 사전에 새 토큰으로 등록하는 일을, 더 합칠 게 없거나 사전이 목표 크기가 될 때까지 반복한다.

#### Day 3. Next-token Dataset과 Embedding 정리

1. **input과 target이 한 칸 차이인 이유는 무엇인가?**
   gpt는 지금까지 토큰으로 다음 토큰을 맞추는 모델이라서 각 위치의 정답은 input에서 한칸 뒤의 토큰이다. 한칸 밀면 input 한조각으로 정답n개를 한번에 만들수있음
2. **stride를 max_length보다 작게 하면 샘플 수와 겹침이 어떻게 달라지는가?**
   stride를 작게하면 샘플수가 늘어나고 이웃한 인덱스끼리 토큰이 겹친다. 데이터를 더많이 쓰는 대신 같은 토큰을 여러번 봐서 과적합 위험이 커질수있음
3. **token embedding과 position embedding은 각각 무엇을 표현하는가?**
   토큰임베딩은 토큰 ID로 조회한 벡터로 토큰이 무엇인지이고 포지션 임베딩은 위치번호로 조회한 벡터로 몇번째 자리에 있는지 표현함 셀프어텐션은 순서를 구분하지 못해서 둘을 더해서 같은 토큰이라도 자리에 따라 벡터가 달라지게한다

#### Day 4. Single-head Attention 정리

1. **attention score의 (i, j)는 무엇을 뜻하는가?**
   i는 보는쪽으로 쿼리 행이고 j는 보이는쪽의 key 열이다. 토큰 i(query)와 토큰j(key)의 점곱으로 가중치를 구하기위한 점수로 씀
2. **score를 sqrt(head_dim)으로 나누는 이유는 무엇인가?**
   차원이 크면 점곱값이 커지고, 그러면 소프트맥스가 한쪽으로 쏠려 그래디언트가 작아진다
3. **causal mask의 대각선을 가리면 안 되는 이유는 무엇인가?**
   대각선은 자기 자신으로 미래가 아니다. 입력으로 주어진 정보기때문에 커닝이 아니고, 가리게 되면 첫 행이 전부 -inf가 되기 때문에 소프트맥스가 NaN이 된다

#### Day 5. Causal Multi-Head Attention 정리

1. **Day 4의 attention 함수를 head마다 반복 호출하지 않고 한 번에 쓸 수 있는 이유는 무엇인가?**
   Day 4 함수는 마지막 두 축 (T, D)만 쓰고, 앞쪽 축은 독립적으로 반복할 batch 축으로 처리한다. head 축 H를 앞으로 빼 두면 H도 문장 축 B처럼 batch 축이 되어, 문장끼리 섞이지 않듯 head끼리도 섞이지 않고 각자 따로 attention이 계산된다. 그래서 for문 없이 함수를 한 번만 호출해도 된다.
2. **multi-head attention은 Q, K, V를 여러 head로 나누고 다시 합쳐 무엇을 얻으려 하는가?**
   각 head가 서로 다른 관계를 따로 학습하게 한다. head가 하나뿐이면 한 토큰이 한가지 분포만 가질수있지만 여러 head면 여러관점을 동시에 볼수있다. 각 head 결과를 이어붙이고 out_proj로 섞어서 여러관점을 하나로 합침
3. **미래 token을 바꿔도 과거 출력이 변하지 않는다는 검증은 무엇을 보장하는가?**
   causal 성질인 미래 정보가 새지않기 때문이고 미래토큰이 과거출력에 영향을 주면 정답을 미리 보고 배끼는셈이라서 미래토큰이 없어서 제대로 동작하지 않을수 있음 그래서 mask의 결과로 확인한다
4. **transpose 후 view 전에 contiguous()가 필요한 이유는 무엇인가?**
   transpose는 메모리를 옮기지 않고 읽는 순서만 바꾸는데, view는 메모리에 놓인 순서대로만 끊어 읽을 수 있어서 그대로 view하면 RuntimeError가 난다. contiguous()가 데이터를 바뀐 순서대로 새 메모리에 복사해 주기 때문에 그 뒤에 view를 할 수 있다.

#### Day 6. LayerNorm, FeedForward, TransformerBlock 정리

1. **LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는 무엇인가?**
   토큰 임베딩 벡터 하나의 마지막 차원(emb_dim) 값들을 묶어서 평균과 분산을 구한다. 토큰마다 독립적으로 정규화해서 배치 크기나 문장 길이에 영향을 받지 않는다. 층을 깊게 쌓아도 각 층 입력의 크기와 분포가 일정하게 유지되어서 학습이 안정적이고 수렴이 빨라진다.
2. **attention과 FeedForward 중 token 사이 정보를 섞는 모듈은 무엇인가?**
   attention이다. 각 토큰이 앞쪽 토큰들을 보고 가중합으로 정보를 모아서 토큰 사이 정보를 섞는다. FeedForward는 토큰마다 따로 변환해서 토큰끼리 섞지 않는다.
3. **shortcut(residual) 연결에서 입력과 변환 결과가 같은 표현 크기를 가져야 하는 이유는 무엇인가?**
   shortcut은 입력과 변환 결과를 원소별로 더하기(x + f(x)) 때문에 두 텐서의 크기가 같아야 한다. 블록의 입출력 크기가 같기 때문에 같은 블록을 여러 개 쌓을 수 있고, 덧셈으로 생긴 경로로 그레디언트가 앞쪽 층까지 줄지 않고 전달되어서 그레디언트 소실 문제를 막는다.

#### Day 7. GPTModel, language modeling loss, greedy generation 정리

1. **final_norm 출력과 out_head의 logits는 각각 무엇을 표현하는가?**
   final_norm은 앞쪽 문맥을 반영한 벡터를 정규화한 것이고, out_head는 C차원 벡터를 vocab 크기 V로 바꾸는 층이다. 결과로 logits는 각 위치에서 다음 토큰이 vocab 각 단어일 점수다.
2. **position index가 input과 같은 device에 있어야 하는 이유는 무엇인가?**
   서로 다른 디바이스에 있으면 텐서끼리 연산을 하지 못한다.
3. **학습 전 loss가 ln(vocab_size) 근처인 이유는 무엇인가?**
   학습 전 모델은 아무것도 몰라서 V개 토큰에 거의 같은 확률을 준다. 정답 토큰의 확률도 약 1/V이므로 loss는 -ln(1/V) = ln(V)가 된다.
4. **tiny-batch overfit이 확인하는 것과 확인하지 못하는 것은 무엇인가?**
   같은 작은 batch를 반복 학습해서 loss가 뚜렷하게 내려가면, token shift부터 forward, loss, backward, step까지 계산 graph와 gradient가 끊기지 않고 연결되어 있다는 것을 확인할 수 있다. 하지만 그 batch를 외운 것일 뿐이라 처음 보는 데이터에서도 잘하는지는 확인하지 못한다.

#### Day 8. 감성 분류 head 정리

1. **문장 분류에서 마지막 non-pad token을 사용하는 이유는 무엇인가?**
   causal attention mask 설정 때문에 마지막 토큰이 이전에 있는 모든 토큰의 데이터에 접근할 수 있어서 가장 많은 정보를 제공한다. 그래서 실제 마지막 토큰의 출력만 문장 전체를 반영한다. 오른쪽에 붙은 pad는 이 위치에서 보이지 않으므로 패딩 길이와 상관없이 같은 결과가 나온다.
2. **out_head를 분류용 Linear로 바꾼 뒤 일부 층만 학습하는 이유는 무엇인가?**
   out_head는 vocab_size개 점수(다음 token 예측)를 내지만, 감성 분류에는 부정/긍정 2개 점수가 필요하므로 교체한다. 새 head는 무작위로 초기화되므로 반드시 학습해야 한다. 나머지 층은 사전 학습에서 익힌 언어 지식을 보존하기 위해 동결한다. 그러면 학습할 parameter가 줄어 빠르고, 과적합이 줄어든다. 다만 마지막 블록과 final_norm은 풀어서 표현이 분류 과제에 맞게 조정되도록 한다.
3. **사전 학습 loss와 감성 분류 loss의 목적은 어떻게 다른가?**
   사전 학습은 모든 위치에서 다음 단어를 맞히고, 감성 분류는 문장당 한 번 2지선다를 맞혀서 특정 과제에 쓰게 만든다.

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

- 판단: 시작 위치 `i`를 `range(0, len(token_ids) - max_length, stride)`로 돌렸다. target 마지막 인덱스 `i + max_length`가 `len(token_ids)`보다 작아야 하기 때문이다.
- 판단: input은 `token_ids[i : i + max_length]`, target은 한 칸 뒤인 `token_ids[i + 1 : i + max_length + 1]`로 잘랐다.
- 주의: target까지 만들려면 `max_length + 1`개가 필요하고, 남는 토큰은 채우지 않고 버린다. target 조각을 `input_ids`에 넣으면 `__getitem__`에서 `IndexError`가 난다.
- 주의: 이웃한 조각끼리 `max_length − stride`개 토큰이 겹친다.

### 2.3 Attention (single-head, causal multi-head)

**`scaled_dot_product_attention` (Day 4)**

- 판단: 점수는 `queries @ keys.transpose(-2, -1)`로 구했다. 마지막 두 축만 바꿔야 `(B, T, D)`와 `(B, H, T, D)`에서 모두 동작한다.
- 판단: mask는 softmax 전에 `masked_fill(mask, -torch.inf)`로 적용하고, `softmax(scores / D**0.5, dim=-1)`로 각 행의 합을 1로 만들었다. 반환하는 `attn_weights`는 dropout 전 값이다.
- 주의: 3차원 이상에서 `keys.T`는 축 순서를 전부 뒤집어 shape 에러가 난다.
- 주의: mask 적용만 `if mask is not None:` 안에 두고 softmax는 항상 실행해야 한다.

**`MultiHeadAttention.forward` (Day 5)**

- 판단: head 분리는 `view(B, T, H, D)` → `transpose(1, 2)`, 결합은 그 역순인 `transpose(1, 2)` → `contiguous().view(B, T, d_out)` → `out_proj`로 했다.
- 판단: score·mask·softmax는 Day 4 함수에 맡겼다. mask는 `causal_mask`가 True면 `self.mask.bool()[:T, :T]`, False면 `None`을 넘겼다.
- 주의: 결합할 때 transpose 없이 바로 view하면 에러 없이 head와 token이 섞인다.
- 주의: `causal_mask is not None`은 False에서도 True가 된다. bool 인자는 `if causal_mask:`로 검사한다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

**`LayerNorm.forward` (Day 6)**

- 판단: 평균과 분산은 `dim=-1, keepdim=True`로 마지막 차원(emb_dim)에서 구했다. token마다 따로 정규화해야 하고, `keepdim=True`여야 `(B, T, 1)`이 남아서 `x - mean`이 브로드캐스팅된다.
- 판단: 분산은 `unbiased=False`(n으로 나눔)를 썼다. 교재와 `nn.LayerNorm`의 수치에 맞추기 위해서다.
- 판단: `eps`는 `sqrt` 안에 더해 분산이 0일 때 0으로 나누는 것을 막았다.
- 주의: scale/shift는 한 번만 적용한다. 처음에 `out`에서 적용하고 `return`에서 한 번 더 적용했는데, 초기값(scale=1, shift=0)에서는 결과가 같아 평균/분산 테스트는 통과하고 `test_uses_scale_and_shift`에서만 잡혔다.

**`FeedForward.__init__` (Day 6)**

- 판단: `nn.Sequential(Linear(C, 4C), GELU(), Linear(4C, C))`. 4배로 넓혀 표현력을 늘리고, 다시 C로 줄여 입출력 shape을 맞췄다.
- 주의: GELU를 빼면 두 Linear가 하나의 선형 변환으로 합쳐져서 층을 두 개 둔 의미가 없어진다.
- 주의: Linear는 마지막 축에만 적용되므로 FFN은 token끼리 섞지 않는다. token 사이를 섞는 건 attention이다.

**`TransformerBlock.forward` (Day 6)**

- 판단: Pre-LN 구조로 `norm → 서브층 → drop_shortcut → + shortcut`을 attention과 FFN 경로에 한 번씩 썼다. dropout은 residual을 더하기 전에 적용한다.
- 판단: `shortcut = x`는 두 번 저장한다. 두 번째는 첫 residual을 더한 뒤의 x이다.
- 주의: `x = self.norm2`처럼 `(x)`를 빼면 LayerNorm 모듈이 x에 들어가고, 에러는 다음 줄 Linear에서 `must be Tensor, not LayerNorm`으로 난다.

**`GPTModel.forward` (Day 7)**

- 판단: `batch_size, seq_len = in_idx.shape`로 T를 꺼내고, 위치 번호 `torch.arange(seq_len, device=in_idx.device)`를 `pos_emb`에 넣었다. `pos_emb`에는 token ID가 아니라 0..T-1 위치 번호가 들어간다.
- 판단: `tok_embeds (B, T, C) + pos_embeds (T, C)`는 브로드캐스팅으로 더하고, `drop_emb → trf_blocks → final_norm → out_head` 순서로 흘려 logits `(B, T, V)`를 반환했다. softmax는 하지 않는다.
- 주의: `self.tok_emb`는 레이어 자체라 `self.tok_emb(in_idx)`처럼 호출해야 한다. forward 안에서 만든 `tok_embeds`는 지역 변수라 `self.`를 붙이면 안 된다.
- 주의: `seq_len = in_idx.shape`처럼 풀지 않고 받으면 `torch.Size([B, T])` 전체가 들어가 `arange`에서 TypeError가 난다.

**`generate_text_simple` (Day 7)**

- 판단: `max_new_tokens`번 반복하면서 `idx[:, -context_size:]`로 뒤쪽 context만 잘라 넣었다. 자르지 않으면 T가 `context_length`를 넘어 `pos_emb` 인덱스 범위를 벗어난다.
- 판단: 다음 토큰 예측에는 마지막 위치만 필요하므로 `logits[:, -1, :]`를 썼고, `argmax(dim=-1, keepdim=True)`로 `(B, 1)` 모양을 유지해 `torch.cat(..., dim=1)`로 이어 붙였다.
- 판단: 생성 중에는 gradient가 필요 없으므로 모델 호출을 `torch.no_grad()`로 감쌌다.
- 주의: `keepdim=True`가 없으면 `(B,)`가 되어 `cat`에서 shape 에러가 난다.

**`calc_loss_batch` (Day 7)**

- 판단: logits `(B, T, V)`는 `flatten(0, 1)`로 `(B*T, V)`, target은 `flatten()`으로 `(B*T,)`로 펼쳐 `cross_entropy`에 넣었다. 각 위치가 독립적인 다음 토큰 분류 문제라 펼쳐도 의미가 같다.
- 판단: `train.py`에 `F` import가 없어서 `torch.nn.functional.cross_entropy`로 전체 경로를 썼다.
- 주의: 펼칠 대상은 `input_batch`가 아니라 logits와 `target_batch`다.
- 주의: 펼친 두 텐서가 아니라 cross entropy 결과인 scalar를 반환해야 `loss.backward()`, `loss.item()`이 동작한다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

**`prepare_for_classification` (Day 8)**

- 판단: 모든 parameter를 동결한 뒤 `out_head`를 `Linear(model.out_head.in_features, num_classes)`로 교체했다. 새 Linear는 기본값이 학습 가능이다.
- 판단: `trf_blocks[-1]`과 `final_norm`만 다시 풀고 `model`을 반환했다.
- 주의: 동결을 교체 뒤에 하면 새 head까지 언다. `model.parameters() = False`는 SyntaxError라서 parameter를 하나씩 설정해야 한다.
- 주의: 교재의 `BASE_CONFIG`는 이 파일에 없어서 emb_dim은 기존 head의 `in_features`에서 읽는다.

**`last_token_logits` (Day 8)**

- 판단: `(input_batch != pad_token_id).sum(dim=1) - 1`로 마지막 유효 위치를 구하고, 전부 pad인 샘플의 −1은 `clamp(min=0)`으로 막았다.
- 판단: `logits[torch.arange(logits.shape[0]), last]`로 샘플마다 한 위치를 골라 `(B, num_classes)`를 반환했다.
- 주의: `- 1`을 빼면 pad 칸을 읽거나 인덱스 T가 범위를 벗어난다.
- 주의: docstring의 `B`는 shape 표기일 뿐 변수가 아니다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed in 8.43s. shape trace(SMOKE_CONFIG, batch=2, seq_len=8)에서 input ids `(2, 8)` → tok + pos `(2, 8, 64)` → trf_blocks 2개 `(2, 8, 64)` → final_norm `(2, 8, 64)` → logits `(2, 8, 300)`으로 1장 흐름과 같은 shape를 확인했다. 파라미터 수 140,160.
- 초기 loss와 `ln(vocab_size)` 비교: 5.388 vs ln(200) = 5.298 (차이 0.09, vocab_size=200 테스트 설정, batch (4, 16)). 거의 균등분포로 찍고 있어 loss 계산이 정상이다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): `MultiHeadAttention(d_in=8, d_out=8, num_heads=2)`, T=4, head 0 기준
  - mask 적용 전: 첫 행 `[0.03, 0.11, 0.37, 0.49]`처럼 모든 칸에 값이 있어 미래 token도 본다.
  - mask 적용 후: 대각선 위쪽이 모두 0이고 첫 행은 `[1.00, 0, 0, 0]`. 3번째 행은 `[0.65, 0.20, 0.08, 0.06]` → `[0.69, 0.22, 0.09, 0]`으로 가린 칸을 빼고 다시 정규화됐다. 마지막 행은 가릴 미래가 없어 전후가 같다. 행 합은 모두 1.00.
  - 미래 token 변경: 마지막 token만 바꿨을 때 위치별 출력 차이 `[0.00, 0.00, 0.00, 0.62]`. 과거 위치 출력은 변하지 않고 마지막 위치만 바뀌어 미래 정보가 새지 않는다.
- tiny-batch overfit: 초기 loss 3.772 -> 최종 loss 0.007 (200 step, vocab_size=50, batch (2, 8), AdamW lr=3e-3). 초기의 약 0.2%까지 떨어져 forward부터 step까지 gradient가 연결되어 있음을 확인했다. 같은 batch를 외운 결과라 일반화 성능을 뜻하지는 않는다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

|              Smoke loss curve              |              Light loss curve              |              Basic loss curve              |
| :----------------------------------------: | :----------------------------------------: | :----------------------------------------: |
| ![Smoke loss curve](images/smoke_loss.png) | ![Light loss curve](images/light_loss.png) | ![Basic loss curve](images/basic_loss.png) |

| 규모  | vocab | context | parameter 수 |                step | 실행 범위                          | train loss 변화 | validation loss 변화 |
| ----- | ----: | ------: | -----------: | ------------------: | ---------------------------------- | --------------- | -------------------- |
| Smoke |   300 |      32 |      140,160 |        67 (1 epoch) | 끝까지 실행, tokens seen 7,808     | 5.750 → 4.556   | 5.802 → 4.434        |
| Light |  1000 |      64 |      660,224 | 800 (160 × 5 epoch) | 끝까지 실행, tokens seen 358,912   | 7.072 → 5.434   | 7.063 → 5.634        |
| Basic |  3000 |     128 |    2,954,112 | 784 (392 × 2 epoch) | 끝까지 실행, tokens seen 1,230,848 | 8.165 → 6.743   | 8.162 → 6.790        |

**Smoke, Light, Basic 비교**

| 항목        | Smoke                  | Light                     | Basic                        |
| ----------- | ---------------------- | ------------------------- | ---------------------------- |
| 학습 텍스트 | 5천 자                 | 10만 자                   | 약 140만 자                  |
| train / val | 270 / 55 sample        | 1,282 / 128 sample        | 6,281 / 557 sample           |
| batch × ctx | 4 × 32                 | 8 × 64                    | 16 × 128                     |
| 학습량      | 1 epoch, 67 step       | 5 epoch, 800 step         | 2 epoch, 784 step            |
| tokens seen | 7,808                  | 358,912 (Smoke의 약 46배) | 1,230,848 (Light의 약 3.4배) |
| 시작 loss   | 5.750 (ln 300 = 5.70)  | 7.072 (ln 1000 = 6.91)    | 8.165 (ln 3000 = 8.01)       |
| 줄어든 폭   | train −1.19, val −1.37 | train −1.64, val −1.43    | train −1.42, val −1.37       |

- 시작 loss는 세 규모 모두 ln(vocab_size) 근처다. vocab 크기가 다르면 맞혀야 할 선택지 수가 달라서, 마지막 loss가 Light(5.43)가 Smoke(4.56)보다 높아도 Light가 더 못한 것은 아니다. loss 값은 같은 vocab끼리만 비교한다.
- Smoke는 평가 점이 4개이고 평가 batch가 3개(`eval_iter=3`)라 마지막에 train loss가 4.483 → 4.556으로 살짝 오르는 흔들림이 보인다. val loss는 계속 내려갔다.
- Light는 epoch 1~2에서 loss가 6.3 근처에 머물렀다. 이때 생성 결과가 `이는이는…` 반복이라, 자주 나오는 token만 내는 단계에 잠시 멈춘 것으로 보인다. epoch 3부터 다시 내려갔다.
- Light는 epoch 3부터 train loss가 val보다 빨리 내려가 마지막 차이가 0.2가 됐다. 같은 1,282개 sample을 5번 보면서 학습 데이터에 맞춰지기 시작한 것이다. val loss는 아직 내려가고 있으므로 과적합 전 단계다.
- Basic은 train과 val loss가 끝까지 거의 겹친다(마지막 차이 0.05). 각 sample을 2번만 봐서 학습 데이터에 맞춰질 틈이 없었고, loss가 마지막까지 내려가고 있어 epoch를 늘리면 더 내려갈 여지가 있다.

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 CPU (Mac, `gpt-lab.ipynb`). Light 사전 학습은 encode 23.2초, 학습 총 37초. Basic은 BPE 학습, encode(922초), 사전 학습까지 약 2시간
- loss curve: 위 Smoke / Light / Basic loss curve 그림
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Basic, prompt `이 영화는`, greedy 생성
  - Ep 1 (Step 200): `이 영화는가고가 이해이해이나이 이에가고이해이해이에가고지이 …` 짧은 token 조각만 반복
  - Ep 2 (Step 600): `이 영화는 그려다 내가 본거라의 감동을 이러가 이러가리의 감동을 영화..너무너무너무…` 띄어쓰기와 `감동을`, `영화` 같은 단어가 나오고 앞부분은 문장 모양에 가까워졌지만, 뒤에서 `너무` 반복에 빠짐
  - 참고 Light Ep 5 (Step 700): `이 영화는거지않는 ㅇ� 정말 정말이 없는 900년대로 정말 정말. 90년전에 900년전에 90000년전에 대`
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): Light 사전 학습 checkpoint를 backbone으로 사용. train 4,000개 / val 800개, max_length 64(Light context_length), epoch 3, batch 16, AdamW lr 5e-4. 학습 parameter 198,402 / 전체 532,482 (새 head + 마지막 block + final_norm)
- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - loss: train 0.835 → 0.557, val 0.808 → 0.695. train은 내려갔지만 val은 0.68~0.72 사이에서 거의 그대로다. 두 class를 반반 찍을 때의 loss ln 2 = 0.693과 비슷하다.
  - 정확도 (epoch 1 → 2 → 3): train 58.75% → 71.25% → 66.25%, val 53.44% → 54.37% → 59.69%. 평가에 batch 5개만 써서(train 80개, val 320개 sample) 값이 흔들린다.
  - 예측 예시 5개 중 3개 정답

    | 정답 | 예측 | 문장                                                   |
    | ---- | ---- | ------------------------------------------------------ |
    | 부정 | 긍정 | 개재미없다. 감독의 연출력의 한계                       |
    | 긍정 | 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
    | 부정 | 부정 | 소주미라클을 만들어라                                  |
    | 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요..       |
    | 부정 | 긍정 | 블랙 코미디가 싫어요.                                  |

  - 관찰: val 정확도는 반반 찍기(50%)보다 조금 높은 수준이다. `재미없다`, `싫어요`처럼 부정 단어가 분명한 문장도 긍정으로 틀렸다. backbone이 10만 자, 5 epoch만 사전 학습해서 문장 의미를 충분히 담지 못한 것으로 보인다.

### 추가 실험 Basic backbone 감성 분류

Light backbone 분류의 val 정확도가 낮아서, 사전 학습을 더 많이 한 Basic backbone으로 바꾸면 나아지는지 확인했다.

- 실행 조건: Light와 같은 조건(train 4,000개 / val 800개, epoch 3, batch 16, AdamW lr 5e-4)에서 backbone만 Basic 사전 학습 checkpoint로 바꿨다. max_length는 Basic context_length인 128이다. 학습 parameter 445,058 / 전체 2,378,498 (새 head + 마지막 block + final_norm)

![Light vs Basic 감성 분류 loss와 정확도](images/sentiment_light_vs_basic.png)

- loss: train 0.678 → 0.549, val 0.714 → 0.685. 시작 loss부터 ln 2 = 0.693 근처이고, val은 끝까지 0.67~0.76 사이에서 거의 그대로다.
- 정확도 (epoch 1 → 2 → 3): train 61.25% → 63.75% → 77.50%, val 56.25% → 60.00% → 61.25%

<table>
<tr>
<td valign="top">

**예측 예시** (5개 중 1개 정답, Light와 같은 5문장)

| 정답 | 예측 | 문장 |
| ---- | ---- | ---- |
| 부정 | 긍정 | 개재미없다. 감독의 연출력의 한계 |
| 긍정 | 부정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
| 부정 | 부정 | 소주미라클을 만들어라 |
| 긍정 | 부정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
| 부정 | 긍정 | 블랙 코미디가 싫어요. |

</td>
<td valign="top">

**Light와 비교**

| 항목 | Light | Basic |
| ---- | ----: | ----: |
| 학습 parameter | 198,402 | 445,058 |
| val loss | 0.808 → 0.695 | 0.714 → 0.685 |
| val 정확도 (마지막) | 59.69% | 61.25% |
| train 정확도 (마지막) | 66.25% | 77.50% |
| 예측 예시 5개 | 3개 정답 | 1개 정답 |

</td>
</tr>
</table>

- 관찰: val 정확도는 epoch마다 올라 Light보다 1.6%p 높지만, 평가 sample 320개 기준으로 약 5문장 차이라 우연으로도 생길 수 있는 크기다. val loss가 ln 2 근처에 머물러 모델이 여전히 거의 반반으로 예측한다. train 정확도만 77.5%로 올라 val과 16%p 벌어졌는데, 학습 parameter가 Light의 2배 이상이라 4,000개 학습 문장에 더 맞춰진 것으로 보인다. 예측 예시는 1/5로 더 나빠 보이지만 5개는 비교 근거로 너무 적다. Basic 사전 학습도 2 epoch만 해서 val loss가 6.79(ln 3000 = 8.01)에서 멈췄으므로, backbone이 아직 부정 표현을 구분할 만큼 학습되지 않은 것으로 보인다.

---

## 5. 오류와 해결

| 증상 (오류 메시지)                                                                                                                                               | 최소 입력                                                           | 실제 tensor 상태·실패한 불변조건                                                                                                                                                  | 원인                                                                                                                                                       | 수정 후 검증                                                                                                                                                                                                         |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| (Day 2 `get_pair_counts`) 에러 없이 `{1: 3, 2: 4, 3: 1}`처럼 숫자별 개수가 나옴                                                                                  | `get_pair_counts([1, 2, 1, 2, 3])`                                  | 기대값 `{(1, 2): 2, (2, 1): 1, (2, 3): 1}`과 다름. 키가 쌍이 아니라 숫자 하나                                                                                                     | `zip(ids, ids[1:])`이 준 쌍을 안쪽 `for`로 다시 풀어서 숫자를 하나씩 셈                                                                                    | 안쪽 `for`를 없애고 쌍 자체를 키로 `pair_count[pair] = pair_count.get(pair, 0) + 1` → `TestGetPairCounts` 통과                                                                                                       |
| (Day 2 `merge_pair`) `IndexError: list index out of range`                                                                                                       | `merge_pair([1, 2, 3], (7, 8), 99)`                                 | 마지막 칸 `i = 2`에서 없는 `ids[3]`에 접근                                                                                                                                        | `while i < len(ids)`는 `ids[i]`만 보장하고 `ids[i+1]`은 보장하지 않음                                                                                      | `i < len(ids) - 1 and (ids[i], ids[i+1]) == pair`로 다음 칸 확인을 비교 앞에 둠 (`and`가 앞이 거짓이면 뒤를 계산 안 함) → `TestMergePair` 통과                                                                       |
| (Day 2 `train`) `TypeError: '<' not supported between instances of 'tuple' and 'int'`                                                                            | `BPETokenizer(vocab_size=300).train("aaabdaaabac")`                 | `max_pair`가 `(101, 101)` 같은 튜플인데 숫자 2와 비교                                                                                                                             | `max(counts, key=...)`는 빈도가 아니라 딕셔너리 키(쌍)를 돌려줌                                                                                            | `counts[max_pair] < 2`로 그 쌍의 빈도를 꺼내서 비교                                                                                                                                                                  |
| (Day 2 `train`) `KeyError: 260`                                                                                                                                  | `BPETokenizer(vocab_size=300).train("aaabdaaabac")`                 | 두 번째 반복에서 `ids`에는 260이 있는데 `id_to_token`에는 260 키가 없음                                                                                                           | 처음엔 새 토큰을 사전에 등록하지 않아 사전이 안 커지고 `new_id`가 계속 260. 등록을 추가한 뒤에도 `id_to_token[new_byte] = new_id`처럼 키·값을 반대로 넣음  | `id_to_token[new_id] = new_byte`(ID → bytes), `token_to_id[new_byte] = new_id`(bytes → ID), `merges.append(max_pair)` → merge 순서 `[(101, 101), (101, 102), (260, 261)]` 확인, `pytest tests/test_bpe.py` 17개 통과 |
| (Day 4 점곱) `RuntimeError: Expected size for first two dimensions of batch2 tensor to be: [2, 2] but got: [2, 3].`                                              | `x = [[[1,0],[0,1],[1,1]]]` (1, 3, 2)로 `x @ x.T`                   | `x.T`의 shape이 `(2, 3)` 전치가 아니라 `(2, 3, 1)`. 점수가 `(B, T, T)`가 되어야 하는데 행렬 곱 자체가 안 됨                                                                       | `.T`는 3차원 이상에서 마지막 두 축이 아니라 축 순서를 전부 뒤집음 (`(B, T, D)` → `(D, T, B)`)                                                              | `queries @ keys.transpose(-2, -1)`로 마지막 두 축만 전치 → shape 에러 사라짐                                                                                                                                         |
| (Day 4) `ValueError: too many values to unpack (expected 2)`                                                                                                     | 테스트의 `out, w = scaled_dot_product_attention(q, k, v)`           | 반환값이 하나라 `(context_vec, attn_weights)` 두 개로 못 나눔. 그 하나도 `masked / attn_weights`(나누기)라 문맥 벡터가 아님                                                       | 문맥 벡터를 values 가중합이 아니라 나누기로 계산했고, 반환을 튜플로 하지 않음                                                                              | `return used @ values, attn_weights`로 가중합과 dropout 전 weight를 함께 반환. softmax 축도 `dim=1` → `dim=-1`로 수정                                                                                                |
| (Day 5 head 결합) 처음 `view(B, T, D)`로 썼을 때는 원소 개수가 맞지 않아 RuntimeError가 날 상황이었고, `view(B, T, d_out)`으로 고친 뒤에는 에러 없이 결과만 틀림 | `context_vec` (B=1, H=2, T=2, D=1), 값 head1: [a, b], head2: [c, d] | 기대는 token0: [a, c], token1: [b, d]인데 `(B, H, T, D)`를 바로 view하면 token0: [a, b], token1: [c, d]. 한 token 자리에 같은 head의 여러 token 값이 들어감 (head와 token이 섞임) | 결합은 분리(`view` 다음 `transpose`)의 역순이어야 하는데 `transpose(1, 2)`를 빠뜨림. 교재는 이 transpose를 attention 계산 줄 끝에 붙여 두어서 옮길 때 놓침 | `transpose(1, 2).contiguous().view(B, T, d_out)` 순서로 고친 뒤 테스트 12개 통과                                                                                                                                     |
| (Day 7 `GPTModel.forward`) `TypeError: arange() received an invalid combination of arguments - got (torch.Size, ...)`                                            | `in_idx` (B, T)                                                     | `seq_len`에 숫자 T가 아니라 `torch.Size([B, T])` 전체가 들어감                                                                                                                    | 안 쓰는 `batch_size`를 지우면서 `seq_len = in_idx.shape`가 되어 shape를 풀어 받지 못함                                                                     | `batch_size, seq_len = in_idx.shape`로 되돌림                                                                                                                                                                        |
| (Day 7 `calc_loss_batch`) `AttributeError: 'tuple' object has no attribute 'dim'`                                                                                | `x, y = randint(0, 200, (2, 8))`                                    | 반환값이 scalar loss가 아니라 `(logits_flat, targets_flat)` 튜플                                                                                                                  | 펼치기까지만 하고 cross entropy로 채점하지 않음. `backward()`·`.item()`은 scalar가 필요함                                                                  | `torch.nn.functional.cross_entropy(logits_flat, targets_flat)` 결과(scalar)를 반환 → 테스트 28개 통과                                                                                                                |
| (Day 8 `last_token_logits`) 코드 검토에서 발견: 에러 없이 pad 칸을 읽거나 `IndexError`                                                                           | `[[512, 88, 0, 0], [45, 610, 233, 19]]`                             | non-pad 개수 `[2, 4]`를 그대로 인덱스로 씀. 1번째 행은 pad 칸(2)을 읽고, 2번째 행은 인덱스 4가 T=4 범위를 벗어남                                                                  | 개수와 인덱스가 1 차이 난다는 점을 놓침                                                                                                                    | `sum(dim=1) - 1` → `[1, 3]`. 전부 pad인 샘플의 −1은 `clamp(min=0)`으로 0이 되게 함                                                                                                                                   |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI)   | 질문·참고 내용                                                                                                                                                          | 먼저 시도한 것                                                                                                                                                                                                    | 직접 검증한 방법                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| AI (Claude)                               | Day 1·4 selfcheck 답 피드백, Day 4 개념 질문(점곱, softmax, 문맥 벡터, QKV, causal mask, dropout)                                                                       | 교재(1장, 3.1~3.5.1)를 먼저 읽고 내 말로 답하거나 정리해서 질문함                                                                                                                                                 | 틀린 부분은 교재를 다시 읽고 고쳐서 재답변함. Day 4는 T=3 예제를 손으로 계산해 테스트 기대값과 비교                                                                                                                                                                                                                                                                                                                                                                                                             |
| 교재 (『밑바닥부터 만들면서 배우는 LLM』) | Day 4 과제 요구사항 학습<br>Day 5 멀티 헤드 어텐션 구현 참고<br>Day 7 텍스트 생성 손실 계산(5.1.2) 참고                                                                 | Day 4: 교재를 읽고 코드를 따라 쳐봄<br>Day 5: 교재의 `MultiHeadAttention` 코드를 읽고 과제 forward에 옮겨 봄<br>Day 7: 교재의 손실 계산 과정(softmax → 정답 확률 → -log → 평균)을 읽고 `calc_loss_batch`를 구현함 | Day 4: 교재 코드와 과제 docstring의 차이(`keys.T` → `transpose(-2, -1)`, mask를 밖에서 받음)를 확인하고 `pytest tests/test_attention_practice.py`로 확인<br>Day 5: 교재는 forward 안에서 score·mask·softmax를 직접 계산하지만 과제는 Day 4 함수를 호출하는 차이를 확인함. 결합할 때 교재 코드의 `transpose(1, 2)`를 빠뜨렸다가 고친 뒤 테스트 12개 통과<br>Day 7: 처음엔 펼친 텐서 두 개를 반환해 테스트에서 `AttributeError`가 났고, 교재대로 cross entropy 결과(scalar)를 반환하도록 고친 뒤 테스트 28개 통과 |
| HINTS.md (Day 4 힌트 1~2단계)             | 점수 계산을 위한 keys 전치(`transpose(-2, -1)`), `@`의 batch 동작, mask broadcast, `masked_fill(mask, -torch.inf)`                                                      | docstring만 보고 먼저 구현함 (`keys.T`로 점곱)                                                                                                                                                                    | 힌트대로 마지막 두 축만 전치하도록 고친 뒤 shape 에러가 사라진 것 확인, 테스트 10개 통과                                                                                                                                                                                                                                                                                                                                                                                                                        |
| HINTS.md (Day 8 힌트 2단계)               | `last_token_logits`의 마지막 유효 위치 계산: `(input_batch != pad_token_id).sum(dim=1) - 1`로 non-pad 개수에서 1을 빼고, 전부 pad인 샘플의 −1은 `clamp(min=0)`으로 막기 | docstring만 보고 먼저 구현함 (코드 6-4 `SpamDataset`의 `max_length is None` 패턴을 가져와 `self`를 쓰는 바람에 `NameError`)                                                                                       | 힌트의 `torch.arange(B, ...)`를 그대로 옮겨 `NameError: B`가 났고, `logits.shape[0]`으로 고친 뒤 테스트 통과                                                                                                                                                                                                                                                                                                                                                                                                    |

---

## 7. 회고

- 이해한 개념:
  1. 정규식(공백) 토큰화는 띄어쓰기와 조사에 따라 같은 말도 다른 토큰이 되어 어휘사전이 커지고, 사전에 없는 단어는 알 수 없는 단어로 처리되어 정보가 사라진다. BPE는 자주 나오는 조각을 토큰으로 합치고 처음 보는 단어도 바이트 단위로 쪼개 표현할 수 있어서 이 문제를 줄인다.
  2. 같은 backbone이라도 out_head만 바꾸면 "다음 token 예측"에서 "문장 분류"로 과제가 바뀐다. causal 구조 때문에 문장 전체를 본 위치는 실제 마지막 token뿐이라, 오른쪽 padding이 있으면 `[:, -1]`이 아니라 마지막 non-pad 위치를 골라야 한다.
- 남은 질문:
  1. train과 validation의 차이가 작으면 무조건 좋은 걸까?
  2. 이번 과제처럼 대부분의 층을 동결한 상태에서도 dropout이 효과가 있을까?
- 다시 구현할 때 확인할 것:
  1. head 분리와 결합은 서로 역순이다. 분리는 `view(B, T, H, D)` → `transpose(1, 2)`, 결합은 `transpose(1, 2)` → `contiguous().view(B, T, d_out)`. `view`는 token 축 T가 head 축 H보다 앞에 있을 때만 쓴다. 순서가 틀려도 shape가 맞으면 에러가 안 나므로 결과를 꼭 확인한다.
