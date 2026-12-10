# 과제 - mini GPT LLM 구현

PyTorch 기본 모듈로 작은 GPT 계열 언어 모델을 구현하며 대규모 언어 모델(LLM)의 기본 개념과 동작 원리를 이해하는 교육용 과제입니다.

목표는 자연스러운 문장 생성이나 분류 정확도 경쟁이 아닙니다. 다음 흐름을 코드와 실험으로 연결하고, 각 구성 요소가 왜 필요한지 설명하는 것이 목표입니다.

```text
text -> BPE token -> next-token Dataset -> embedding
     -> causal self-attention -> TransformerBlock x N -> logits -> loss / generation
     -> out_head 교체 -> 마지막 non-pad 위치 -> 감성 분류
```

세부 과제 안내는 함께 배포된 과제 문서 「과제 - GPT LLM 구현」을 먼저 읽으세요.

## 빠른 시작

```bash
conda create -n gpt-lab python=3.12 -y
conda activate gpt-lab
pip install -r requirements.txt
python download_data.py

python tools/selfcheck.py --day 1
```

Day 1은 코드 없이 LLM과 GPT의 기본 개념을 공부하는 날입니다. TODO 구현은 Day 2의 BPE부터 시작합니다. 처음에는 전체 테스트가 실패하는 것이 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\gpt-lab-v2
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### Colab

모델 학습에는 GPU 런타임을 권장합니다. `gpt-lab.ipynb`를 Colab에서 열고 **런타임 -> 런타임 유형 변경**에서 GPU를 선택한 뒤 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/gpt-lab-v2`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 데이터

`python download_data.py`가 NSMC 원본을 내려받아 다음 파일을 `data/`에 만듭니다. 노트북은 파일이 없으면 자동으로 실행합니다. 생성된 데이터와 checkpoint는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

| 파일 | 용도 |
| --- | --- |
| `data/nsmc_lm_train.txt`, `data/nsmc_lm_val.txt` | next-token 사전 학습 텍스트 |
| `data/nsmc_sentiment_{train,val,test}.jsonl` | 감성 분류 데이터 |
| `data/nsmc_bpe_vocab_smoke.json`, `data/nsmc_bpe_vocab_light.json` | 제공 BPE vocabulary |

## 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 2 | `src/bpe.py` | `get_pair_counts`, `merge_pair`, `BPETokenizer.train`의 병합 루프 |
| 3 | `src/dataset.py` | `GPTDatasetV1.__init__`의 슬라이딩 윈도 루프 |
| 4 | `src/attention_practice.py` | `scaled_dot_product_attention` (Day 5에서 재사용) |
| 5 | `src/attention.py` | `MultiHeadAttention.forward` |
| 6 | `src/model.py` | `LayerNorm.forward`, `FeedForward.__init__`의 `self.layers`, `TransformerBlock.forward` |
| 7 | `src/model.py` | `GPTModel.forward`, `generate_text_simple` |
| 7 | `src/train.py` | `calc_loss_batch` |
| 8 | `src/finetune.py` | `prepare_for_classification`, `last_token_logits` |

이름과 구조는 교재 코드(`GPTDatasetV1`, `MultiHeadAttention`, `GPTModel`, `train_model_simple`, `train_classifier_simple` 등)를 따릅니다. BPE의 특수 token·encode·decode·save·load, `create_dataloader_v1`, 각 모듈의 생성자, GELU, `train_model_simple`·평가·checkpoint·sampling(`src/train.py`), 감성 데이터셋과 `train_classifier_simple`(`src/finetune.py`), 실행 규모별 설정(`src/configs.py`)은 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

TODO의 docstring에는 입력·출력 shape, 지켜야 할 조건, 자주 하는 실수가 있습니다. 그것만으로 막히면 `HINTS.md`의 힌트를 1단계부터 하나씩 여세요. 몇 단계 힌트를 사용했는지 `REPORT.md`의 "참고와 AI 사용"에 기록합니다.

## Day별 진행

Day는 학습 순서를 구분하는 이름입니다. 현재 Day의 테스트와 개념 질문을 확인했다면 날짜를 기다리지 말고 다음 Day로 진행하세요.

각 Day의 TODO를 작성하기 전에 교재 『밑바닥부터 만들면서 배우는 LLM』의 해당 범위를 먼저 읽습니다. 읽을 범위와 교재와 다른 점은 과제 문서의 각 Day 절에 있습니다.

| Day | 주제 | 먼저 읽을 교재 | 확인 명령 |
| ---: | --- | --- | --- |
| 1 | LLM과 GPT 기본 개념 (코드 없음) | 1장 전체(1.1~1.8) | `python tools/selfcheck.py --day 1` |
| 2 | byte-level BPE | 2.1~2.5 | `python tools/selfcheck.py --day 2` |
| 3 | Next-token Dataset과 Embedding | 2.6~2.8 | `python tools/selfcheck.py --day 3` |
| 4 | Single-head Attention | 3.1~3.4, 3.5.1 | `python tools/selfcheck.py --day 4` |
| 5 | Causal Multi-Head Attention | 3.5.2~3.5.3, 3.6 | `python tools/selfcheck.py --day 5` |
| 6 | LayerNorm, FeedForward, TransformerBlock | 4.1~4.5 | `python tools/selfcheck.py --day 6` |
| 7 | GPTModel, loss, greedy generation, Smoke 실행 | 4.6~4.7, 5.1.1~5.1.3, 5.2, 5.4 | `python tools/selfcheck.py --day 7 --trace` |
| 8 | 감성 분류 head, Light 실행, 여건에 따른 Basic 확장 | 6.1~6.3, 6.5~6.7 | `python tools/selfcheck.py --day 8` |

Day 1의 교재 1장 읽기 안내와 참고 자료(영상, 인터랙티브 시각화, 한국어 자료)는 과제 문서 7.1절에 있습니다. 모든 Day를 마치면 `python tools/selfcheck.py --all`로 전체 테스트를 확인하고 `REPORT.md`를 완성합니다.

실행 규모는 Unit -> Smoke -> Light -> Basic 순서로 넓힙니다. 설정은 `src/configs.py`에 있으며, tokenizer와 모델의 vocabulary 크기가 같은지 `assert_vocab_match`로 확인합니다.

| 규모 | 데이터·설정 | 진행 기준 |
| --- | --- | --- | 
| Smoke | 5천 자, vocab 300, context 32 | 반드시 실행 |
| Light | 10만 자, vocab 1000, context 64 | Smoke 통과 후 이어서 실행 |
| Basic | 사전 학습 텍스트 전체(약 140만 자), vocab 3000, context 128 | 여건이 허락하는 범위까지 실행 |

## AI 활용

AI는 개념 이해, PyTorch API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다. 받은 설명은 작은 tensor, 테스트, PyTorch 공식 동작 중 하나로 직접 검증하고 `REPORT.md`에 기록합니다.

## 완료 기준

```bash
python tools/selfcheck.py --all
```

- 직접 구현 대상 TODO 완성과 전체 테스트 통과
- Smoke 실행 후 Light, 가능한 범위의 Basic 실행과 결과 기록
- BPE, embedding, causal self-attention, TransformerBlock, next-token loss, autoregressive generation, classification의 역할을 코드 없이 설명
- `REPORT.md`와 AI·참고 기록 작성

자연스러운 생성 결과, 높은 분류 정확도, 하이퍼파라미터 탐색 결과는 완료 기준이 아닙니다.
## 


## 발표: 디코딩만 바꾸면 리뷰가 자연스러워질까?

### 1. 전체 흐름

| 범례 | 의미 |
|---|---|
| 직사각형 | 처리 단계 |
| 원통 | 입력 데이터 또는 저장된 가중치 |
| 둥근 상자 | 출력 결과 |
| 화살표의 라벨 | 단계 사이에 전달되는 값 |

```mermaid
flowchart TD
    A[("데이터셋 (NSMC 영화 리뷰)")]
    A -->|"사전 학습용 텍스트"| V["BPE 토크나이저 학습<br/>인접 쌍 빈도 집계 → 최빈 쌍 병합"]
    V -->|"학습한 BPE 어휘·병합 규칙"| B["토큰화 (BPE 인코딩)<br/>텍스트 → UTF-8 바이트 → 토큰 ID"]
    A -->|"인코딩할 텍스트"| B
    B --> C["슬라이딩 윈도우를 이용한 데이터 샘플링<br/>(입력·타깃 쌍 구성, 타깃은 입력보다 한 토큰 뒤)<br/>예시: 입력 [10, 20, 30] · 타깃 [20, 30, 40]"]

    subgraph GPT["GPT 순전파 (GPTModel.forward)"]
        I["임베딩 (토큰 ID를 벡터로 변환)<br/>토큰 임베딩 + 위치 임베딩<br/>(토큰의 종류와 순서를 함께 전달)"]
        subgraph T["TransformerBlock 반복 (문맥을 단계적으로 반영)"]
            direction TD
            N1["pre-LayerNorm (어텐션 입력 정규화)"]
            N1 --> AT["Causal multi-head attention<br/>(현재·이전 토큰의 정보 결합 후 잔차 연결)"]
            AT --> N2["pre-LayerNorm (FFN 입력 정규화)"]
            N2 --> FF["FFN (토큰별 비선형 변환 후 잔차 연결)"]
        end
        I --> N1
        FF --> O["언어 모델 출력 헤드<br/>최종 정규화 → 어휘별 logits<br/>(다음 토큰 후보마다 점수 계산)"]
    end

    C -->|"입력 토큰"| I
    C -->|"정답 토큰"| L["다음 토큰 손실 (calc_loss_batch)<br/>위치별 교차 엔트로피<br/>(실제 다음 토큰에 얼마나 높은 확률을 줬는지 평가)"]
    O -->|"예측 logits"| L
    L --> U["모델 학습 (역전파 · 가중치 갱신)<br/>(다음 토큰 예측 손실을 줄이도록 학습)"]
    U --> D[("체크포인트 (사전 학습 가중치)<br/>(생성과 분류에 학습 결과 재사용)")]

    D --> G["자기회귀 생성<br/>최근 문맥 → 마지막 위치의 logits → 새 토큰 추가<br/>(새 토큰을 다음 예측의 문맥에 포함)"]
    G --> E["디코딩 전략 비교 (같은 모델·프롬프트)<br/>Greedy · Temperature · Top-k<br/>(토큰 선택 방식에 따른 출력 차이 관찰)"]
    D --> F["분류 미세 튜닝 (감성 분류)<br/>분류 헤드 교체 · 마지막 블록과 final_norm 조정<br/>(사전 학습 표현을 긍정·부정 분류에 맞게 조정)"]
    F -->|"마지막 non-pad 토큰 위치에서 선택"| H(["분류 점수 (긍정·부정 logits)"])
```

### 2. 검증과 규모별 실행

| 검증 | 결과 |
|---|---|
| 전체 자가 점검 | 84개 통과 |
| Tiny-batch overfit | 고정 배치 200스텝, loss 5.6743 → 0.0030 |
| Basic CPU 전처리 | BPE 1,610초 + 인코딩 692초 = 38분 22초 |

#### 사전 학습 실행 결과

| 규모 | 어휘 크기 | 문맥 길이 | 파라미터 | Epoch / 전체 step | Train loss | 검증 loss | 균등 예측 기준 `ln(vocab_size)` | 검증 loss 감소폭 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Smoke | 300 | 32 | 140,160 | 1 / 67 | 5.750 → 4.556 | 5.802 → 4.434 | 5.704 | 1.368 |
| Light | 1,000 | 64 | 660,224 | 5 / 800 | 7.094 → 5.456 | 7.063 → 5.630 | 6.908 | 1.433 |
| Basic | 3,000 | 128 | 2,954,112 | 2 / 784 | 8.161 → 6.744 | 8.162 → 6.809 | 8.006 | 1.353 |

#### 학습 곡선과 검증 loss 비교

![검증 loss 2×2 비교: 처음과 마지막 기록, 균등 예측 기준 대비 변화, 원래 값, 감소폭](validation-loss-grid.png)

![Smoke 사전 학습 loss 곡선](assets/pretraining/loss_smoke.png)

![Light 사전 학습 loss 곡선](assets/pretraining/loss_light.png)

![Basic 사전 학습 loss 곡선](assets/pretraining/loss_basic.png)

### 3. 실험과 결과

#### 실험 설계

| 항목 | 내용 |
|---|---|
| 출발점 | Light의 greedy 출력에서 반복 관찰 |
| 가설 1 | Greedy → T=0.8 샘플링 · 반복 감소 |
| 가설 2 | T=0.8 유지 + top-k 20 · 대체 문자 감소 |
| 통제 조건 | Light·Basic 체크포인트, 프롬프트 3개, 새 토큰 40개, 샘플링 seed 0·1·2 |
| 근거 | [교재 5.3](https://livebook.manning.com/learn/build-a-large-language-model-from-scratch/chapter-5) · [디코딩 비교 논문](https://arxiv.org/abs/1904.09751) |

#### 선행 연구 · GPT-2 Large, 생성문 5,000개, 최대 200토큰

| 지표 | 뜻 |
|---|---|
| 생성문 perplexity | 생성된 토큰에 모델이 부여한 확률의 척도. 낮을수록 모델에 예측하기 쉬운 출력 |
| 반복 발생률 | 생성 끝에서 같은 2토큰 이상 구절이 세 번 이상 연속 반복된 출력의 비율 |

| 논문의 디코딩 설정 | 생성문 perplexity | 반복 발생률 |
|---|---:|---:|
| 사람이 작성한 텍스트 | 12.38 | 0.28% |
| Greedy | 1.50 | 73.66% |
| Temperature 샘플링 (`T=0.9`) | 10.25 | 0.66% |
| Top-k (`k=40`) | 6.88 | 0.78% |
| Top-k + temperature (`k=40, T=0.7`) | 3.48 | 8.86% |
| Top-p (`p=0.95`) | 13.13 | 0.36% |

#### 우리 실험 · Light와 Basic, 생성문 42개

| 모델 | 디코딩 설정 | 출력 수 | 생성문 perplexity | 반복 발생률 | `�` 합계 |
|---|---|---:|---:|---:|---:|
| Light | Greedy | 3 | 29.95 | 0/3 (0%) | 3 |
| Light | Temperature 0.8 | 9 | 128.62 | 0/9 (0%) | 44 |
| Light | Temperature 0.8 + top-k 20 | 9 | 52.90 | 0/9 (0%) | 15 |
| Basic | Greedy | 3 | 37.95 | 0/3 (0%) | 0 |
| Basic | Temperature 0.8 | 9 | 449.09 | 0/9 (0%) | 10 |
| Basic | Temperature 0.8 + top-k 20 | 9 | 92.23 | 0/9 (0%) | 0 |

#### 문자 단위 평가

| 모델 | 디코딩 설정 | 중복 4문자 구간 평균 | 중복이 나온 출력 | 동일 문자 최장 연속 | 대체 문자 비율 |
|---|---|---:|---:|---:|---:|
| Light | Greedy | 11.87% | 2/3 | 10 | 2.48% |
| Light | Temperature 0.8 | 0.00% | 0/9 | 4 | 12.75% |
| Light | Temperature 0.8 + top-k 20 | 0.00% | 0/9 | 3 | 4.60% |
| Basic | Greedy | 21.84% | 3/3 | 2 | 0.00% |
| Basic | Temperature 0.8 | 0.00% | 0/9 | 1 | 2.02% |
| Basic | Temperature 0.8 + top-k 20 | 0.31% | 1/9 | 2 | 0.00% |

| 지표 | 계산 |
|---|---|
| 중복 4문자 구간 | 공백 제외, 글자·숫자로 이루어진 4문자 구간에서 중복 비율을 구해 출력별 평균 |
| 동일 문자 최장 연속 | 공백 제외, 같은 글자 또는 숫자가 이어진 최대 길이 |
| 대체 문자 비율 | 대체 문자 수 ÷ 공백을 제외한 생성 문자 수 |

#### 핵심 결과

| 비교 | 결과 | 해석 |
|---|---|---|
| 논문 기준 반복 발생률 | 우리 출력 0/42 | 40토큰 출력에 끝부분 반복 기준 적용. 중간 반복과 한 토큰 반복은 집계 대상 밖 |
| Greedy → T=0.8 | 중복 4문자 구간 Light 11.87% → 0%, Basic 21.84% → 0% | 문자 단위 중복 감소 |
| T=0.8 → top-k 20 추가 | 대체 문자 비율 Light 12.75% → 4.60%, Basic 2.02% → 0% | 두 체크포인트에서 감소 관찰 |
| Light 짝비교 · 9쌍 | 7쌍 감소 · 1쌍 동일 · 1쌍 증가, 평균 −3.22개 | 같은 프롬프트·seed끼리 비교 |
| Light 점이연 상관 · 18개 출력 | **r = −0.653** | top-k 적용 여부(0/1)와 대체 문자 수의 음의 상관 |
| 문장 자연스러움 | 유창성·일관성 미채점 | 블라인드 평가 필요 |

### 4. 더 좋은 모델로 가는 다음 실험

| 순서 | 고정 조건 | 바꿀 변수 | 판단 기준 |
|---|---|---|---|
| 1. 기존 체크포인트로 추론 | 모델별 같은 프롬프트·seed·길이 | 먼저 T=0.8 고정, top-k 미적용 / 5 / 20 / 50. 이후 k를 고정해 T 비교 | 블라인드 유창성·일관성, 중복 4문자 구간, 대체 문자 비율 |
| 2. 같은 크기로 추가 학습 | 모델 구조·토크나이저·검증셋·디코딩 | 학습 토큰 수 | 검증 loss, 블라인드 점수, 학습 시간 |
| 3. 모델 크기 효과 검증 | 토크나이저·검증셋·학습 토큰 수 | 폭 또는 층 수 | 같은 지표로 품질 차이 측정. 학습 시간도 기록 |

### 질의응답 자료

| 자료 | 내용 |
|---|---|
| [SCRIPT.md](SCRIPT.md) | 4분 발표 원고 |
| [REPORT.md](REPORT.md) · [gpt-lab.ipynb](gpt-lab.ipynb) | 실행 조건, 검증, 원본 출력 |
| [팀원 감성 분류](https://github.com/week14-15-team5-AI/gpt-lab-v2/blob/subin/add-folder/subin/REPORT.md) | 검증 320건 관찰 정확도 Light 59.69%, Basic 61.25%. 최대 길이 64 vs 128 |
| [팀원 디코딩](https://github.com/week14-15-team5-AI/gpt-lab-v2/blob/hyeonju_test/REPORT.md) | 별도 조건의 top-k 5 실험에서 대체 문자 Light 1~3개, Basic 0개 |
| [Kaplan 외](https://arxiv.org/abs/2001.08361) · [Chinchilla](https://arxiv.org/abs/2203.15556) | 모델 크기·학습 토큰·연산 예산과 성능의 관계 |
