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


###  · 전체 흐름

| 범례 | 의미 |
|---|---|
| 직사각형 | 처리 단계 |
| 원통 | 입력 데이터 또는 저장된 가중치 |
| 둥근 상자 | 출력 결과 |
| 화살표의 라벨 | 단계 사이에 전달되는 값 |

```mermaid
flowchart TD
    A[("데이터셋 (NSMC 영화 리뷰)")] --> B["토큰화 (BPE)<br/>텍스트 → UTF-8 바이트 → 토큰 ID"]
    V["토크나이저 학습 (BPE 어휘 구성)<br/>인접 쌍 빈도 집계 → 최빈 쌍 병합<br/>(자주 함께 나오는 바이트를 한 토큰으로 표현)"] --> B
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


### · 검증과 규모별 실행

- **전체 자가 점검** · 84개 통과
- **Tiny-batch overfit** · 같은 배치로 200스텝 학습, loss **5.6743 → 0.0030**
- **규모별 검증 loss** · 첫 평가 → 마지막 기록

**사전 학습 실행 결과**

| 규모 | 어휘 크기 | 문맥 길이 | 파라미터 | Epoch / 전체 step | Train loss | 검증 loss | 균등 예측 기준 `ln(vocab_size)` | 검증 loss 감소폭 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Smoke | 300 | 32 | 140,160 | 1 / 67 | 5.750 → 4.556 | 5.802 → 4.434 | 5.704 | 1.368 |
| Light | 1,000 | 64 | 660,224 | 5 / 800 | 7.094 → 5.456 | 7.063 → 5.630 | 6.908 | 1.433 |
| Basic | 3,000 | 128 | 2,954,112 | 2 / 784 | 8.161 → 6.744 | 8.162 → 6.809 | 8.006 | 1.353 |

- **실행 환경** · Windows 로컬 Jupyter · PyTorch `2.7.1+cu118` · GTX 1660 Ti
- **Basic CPU 전처리** · BPE 어휘 학습 1,610초 + 인코딩 692초 = **38분 22초**
- **loss 해석** · 첫 평가 → 마지막 기록. 어휘와 데이터가 달라 각 실행 안에서의 변화로 해석

![검증 loss 2×2 비교: 처음과 마지막 기록, 균등 예측 기준 대비 변화, 원래 값, 감소폭](validation-loss-grid.png)

**학습 중 loss 변화**

![Smoke 사전 학습 loss 곡선](assets/pretraining/loss_smoke.png)

![Light 사전 학습 loss 곡선](assets/pretraining/loss_light.png)

![Basic 사전 학습 loss 곡선](assets/pretraining/loss_basic.png)

상세 실행 조건과 분류 결과는 [REPORT.md](REPORT.md), 학습 로그는 [gpt-lab.ipynb](gpt-lab.ipynb)에 있다.

### · 실험과 결과

- **선택 이유와 가설** 이미 학습한 Light 모델을 재사용하면 추가 학습 없이 토큰 선택 방식의 영향만 볼 수 있다. Greedy에는 반복이 많고, temperature로 후보 선택을 다양하게 하면서 top-k로 후보를 제한하면 더 리뷰다운 출력이 나올 것으로 예상했다.
- **조건** Light 모델과 프롬프트 `이 영화는`을 고정했다. 노트북 셀은 각 설정에서 seed를 `0`으로 다시 설정하고 새 토큰 `40`개를 생성했다. 세 설정은 greedy, `temperature=0.8`, `temperature=0.8 + top-k=20`이다.

| 설정 | 발표자 인터뷰의 생성 예시 일부 | `�` 개수 · 인터뷰 기록 / 노트북 저장 출력 |
|---|---|---:|
| Greedy | `이 영화는거지않는 이영화` | 2 / 6 |
| Temperature 0.8 | `간 재미없개 딱 참�이션` | 7 / 7 |
| Temperature 0.8 + top-k 20 | `한 스토리을 수지만 99점이 아깝` | 1 / 2 |

- **관찰과 해석** 인터뷰 기록에서 greedy는 표현을 반복했고 `�`도 나왔다. Top-k를 추가한 출력에는 리뷰다운 표현이 더 눈에 띄었고, 두 기록 모두 `�`가 가장 적었다. Top-k는 점수로 후보를 제한하므로 UTF-8 유효성을 직접 검사하지 않는다. `�` 개수는 디코딩 결과에 나타난 대체 문자 수이며 문장 자연스러움은 별도로 판단해야 한다.
- **실험 후 판단** 각 기록의 세 출력은 한 프롬프트에서 얻은 예시다. 설정별 우열을 정하려면 여러 프롬프트와 seed로 반복하고, 반복 구절·`�` 개수·문장 자연스러움을 함께 비교해야 한다. 최대 확률을 따르는 생성에서도 반복이 나타날 수 있다는 선행 연구를 참고했다. [Holtzman 외, 2020](https://arxiv.org/abs/1904.09751)

### · 더 좋은 모델로 가는 다음 실험

**우리 질문** 같은 장비에서 파라미터를 늘리는 것과, 현재 크기로 더 많은 학습 토큰을 보는 것 중 어느 쪽이 생성 품질을 더 높일까?

1. 기존 Light와 Basic 체크포인트에 같은 프롬프트 목록, seed 목록, 디코딩 설정을 적용해 먼저 재검증한다. 생성 길이 기준은 두 모델의 어휘가 다르므로 토큰 예산과 출력 글자 수를 함께 기록한다. 이 비교에는 데이터·어휘·문맥 길이의 차이도 포함된다.
2. 추가 학습이 가능하면 토크나이저와 검증셋을 고정하고 현재 크기에서 학습 토큰을 늘린 실험부터 한다. 모델 크기 효과는 별도 비교에서 학습 토큰을 고정하고 측정한다. 두 실험 모두 학습 시간도 남긴다.

Kaplan 외는 언어 모델의 교차 엔트로피가 모델 크기, 데이터, 학습 연산량과 함께 달라짐을 보였다. Hoffmann 외는 같은 연산 예산에서 70B 파라미터에 학습 토큰을 약 4배 사용한 Chinchilla가 280B Gopher를 여러 평가에서 앞선 사례를 보고했다. 이 연구들은 장비가 제한된 상황에서 모델 크기와 학습 토큰을 함께 고려할 근거를 준다. [Kaplan 외, 2020](https://arxiv.org/abs/2001.08361) · [Hoffmann 외, 2022](https://arxiv.org/abs/2203.15556)

### 질의응답용 · 팀원 추가 실험

- **Basic으로 바꾸면 감성 분류가 나아졌나?** 팀원의 별도 실행에서 마지막 검증 정확도는 Light **59.69%**, Basic **61.25%**였다. 학습/검증 리뷰 수(4,000/800), 3 epoch, 배치 크기 16, 학습률은 맞췄다. 최대 입력 길이는 Light 64, Basic 128이었고 체크포인트의 사전 학습 조건도 달랐다. 검증 정확도를 평가한 320건에서는 약 5건 차이였다. [팀원 감성 분류 실험](https://github.com/week14-15-team5-AI/gpt-lab-v2/blob/subin/add-folder/subin/REPORT.md)
- **다른 조건에서도 깨진 글자가 줄었나?** 팀원의 별도 생성 실험은 프롬프트 하나에서 30토큰을 생성하고 seed 0·1·2를 비교했다. Top-k 5에서 대체 문자 수는 Light **1~3개**, Basic **0개**였다. 본 발표의 top-k 20 실험과 조건이 다르며, 이 결과는 후속 반복 실험을 설계할 때 참고했다. [팀원 디코딩 실험](https://github.com/week14-15-team5-AI/gpt-lab-v2/blob/hyeonju_test/REPORT.md)
