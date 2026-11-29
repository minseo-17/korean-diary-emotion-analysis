# Korean Diary Emotion Analysis

한국어 일기에서 여러 감정을 동시에 분석하고, 날짜별 감정 기록을 누적하여 감정 달력과 긍정·부정 변화 그래프로 확인할 수 있는 **KoBERT 기반 다중 감정 분석 시스템**입니다.

KoBERT 다중 라벨 분류 결과에 **감정별 threshold**, **한국어 문맥 검증형 후처리**, **최종 대표 감정 중립 보정 규칙**을 적용해 일기 감정 분석에 맞게 개선했습니다.

---

## 빠른 실행

| 목적 | 노트북 |
|---|---|
| **최종 사용자 시스템** | `notebooks/11_diary_system_user.ipynb` |
| **30개 데모 동작 평가** | `notebooks/12_diary_system_evaluation.ipynb` |
| **대표 감정 개선 및 합성 일기 5,000개 평가** | `notebooks/13_representative_improvement.ipynb` |

실행 순서:

```text
1. Python 3.11 가상환경 생성
2. requirements.txt 설치
3. SKT KoBERT tokenizer 설치
4. models/kobert_kote_nall_e5.pt 준비
5. 11_diary_system_user.ipynb에서 Run All
```

> `11_diary_system_user.ipynb`는 같은 `notebooks` 폴더의 `10_diary_system.ipynb` 분석 로직을 사용합니다. 10번 노트북을 삭제하거나 셀 순서를 임의로 변경하지 않는 것을 권장합니다.

---

## 1. 프로젝트 목표

일기에는 하나의 감정만 존재하지 않습니다.

> 오늘 시험을 잘 봐서 뿌듯했지만 다음 발표가 걱정되고 너무 피곤했다.

이 문장에는 `뿌듯함`, `불안/걱정`, `힘듦/지침` 등이 동시에 나타날 수 있습니다. 이를 고려해 다음 기능을 구현했습니다.

- 한국어 일기 문장 분리 및 KoBERT 기반 **KOTE 44개 감정 다중 라벨 분석**
- 감정별 threshold 및 부정·가정·타인 감정 등 문맥 검증형 후처리
- 44개 세부 감정을 **7개 대표 감정**으로 집계
- 최종 대표 감정에 **중립 보정 규칙(0.74)** 적용
- 날짜별 일기 저장, 감정 달력 및 긍정·부정 변화 그래프
- 코드 수정 없이 사용할 수 있는 Jupyter 사용자 인터페이스
- 30개 데모 동작 평가 및 별도 합성 일기 5,000개 추가 평가

---

## 2. 데이터셋

### KOTE

한국어 온라인 댓글 기반 다중 감정 데이터셋 **KOTE (Korean Online That-gul Emotions)**를 사용했습니다.

- 전체 데이터: 50,000개 댓글
- 정서 라벨: **44개**, 다중 라벨(Multi-label)
- Train: 40,000 / Validation: 5,000 / Test: 5,000

```text
data/raw/
├─ train.tsv
├─ val.tsv
└─ test.tsv
```

### 대표 감정 평가용 합성 일기

```text
data/
├─ synthetic_diary_tuning_5000.csv
└─ synthetic_diary_test_5000.csv
```

- `synthetic_diary_tuning_5000.csv`: 최종 대표 감정 판정 방식과 중립 기준값을 비교·조정할 때 사용
- `synthetic_diary_test_5000.csv`: 판정 방법을 고정한 뒤 성능을 확인한 **별도 합성 일기 5,000개**


---

## 3. 모델 구조

기본 모델은 `skt/kobert-base-v1`입니다.

```text
한국어 문장
   ↓
KoBERT Tokenizer
   ↓
BertModel
   ↓
[CLS] hidden state
   ↓
Dropout
   ↓
Linear(768 → 44)
   ↓
Sigmoid
   ↓
44개 감정별 확률
```

다중 라벨 분류 학습에는 `BCEWithLogitsLoss`를 사용했습니다. 감정별 확률에 서로 다른 threshold를 적용해 여러 감정을 함께 탐지합니다.

---

## 4. 주요 개선 내용

### 4.1 다중 감정 분석

단일 감정만 출력하지 않고 **44개 감정의 확률**을 각각 계산합니다. 사용자 화면에서는 주요 세부 감정 **Top 5**도 함께 표시합니다.

### 4.2 감정별 threshold

모든 감정에 동일한 기준값을 적용하지 않고 Validation set에서 감정별 threshold를 계산해 출력 특성의 차이를 보완했습니다.

### 4.3 문맥 검증형 직접 감정 탐지

감정 표현이 등장하더라도 반드시 작성자 자신의 현재 감정이라고 보지는 않습니다. 다음과 같은 문맥을 검사합니다.

- 부정: `행복하지 않았다`, `안 피곤하다`
- 가정: `합격하면 행복할 것 같다`
- 희망·예상: `행복했으면 좋겠다`, `절망할 것 같았다`
- 타인 감정: `친구가 행복해 보였다`
- 인용·전달, 과거 회상, 원인절의 행동 주체와 감정 경험자 구분

문맥상 현재 작성자의 감정이 아닌 것으로 판단된 세부 감정은 사용자용 Top 5와 조정 점수 계산에서 제한적으로 제외합니다.

### 4.4 대표 감정과 최종 중립 규칙

44개 세부 감정을 다음 7개 대표 감정으로 묶습니다.

```text
행복 · 기대 · 슬픔 · 분노 · 불안 · 피로 · 중립
```

`13_representative_improvement.ipynb`에서 여러 대표 감정 결정 방식을 비교한 결과, 최종 사용자 시스템에는 **방법 1: 중립 규칙**을 채택했습니다.

```text
하루 분석 결과의 neutral_score >= 0.74
    → 최종 대표 감정 = 중립
그 외
    → 기존 대표 감정 유지
```

이 규칙은 **KoBERT의 44개 세부 감정 예측이나 모델 가중치를 변경하지 않고**, 하루 대표 감정이 결정된 뒤에만 적용하는 후처리입니다.

---

## 5. 핵심 노트북

| 파일 | 역할 |
|---|---|
| `02_kobert_multilabel_train.ipynb` | KoBERT 44개 감정 다중 라벨 모델 학습 |
| `03_kobert_singlelabel_baseline.ipynb` | Single-label baseline과 Multi-label 모델 비교 |
| `10_diary_system.ipynb` | NLP 분석 로직, 문맥 검증, 대표 감정, 감정 달력과 그래프 |
| `11_diary_system_user.ipynb` | 최종 사용자 실행 인터페이스(중립 규칙 적용) |
| `12_diary_system_evaluation.ipynb` | **30개 데모 일기**의 소규모 동작 평가 |
| `13_representative_improvement.ipynb` | 대표 감정 결정 방법 비교, 최종 방법 채택 및 **합성 일기 5,000개** 평가 |

일반적인 시연이나 실제 사용에는 **11번 노트북**을 실행합니다.

---

## 6. 사용자 기능

`11_diary_system_user.ipynb`에서는 `ipywidgets` 기반 사용자 인터페이스를 제공합니다.

### 일기 작성

- 작성 날짜 지정, 여러 줄 일기 입력
- 감정 분석 또는 분석 후 저장
- 원문과 대표 감정, 세부 감정 Top 5, 긍정·부정 점수 확인

### 월간 감정

- 연도·월 선택, 월간 감정 요약
- 대표 감정 분포 및 감정 달력
- 일별 긍정·부정 변화 그래프

### 날짜별 조회

- 저장한 날짜 선택 및 해당 일기의 원문·분석 결과 재조회

---

## 7. 데모 데이터와 실제 사용자 데이터

11번 노트북에서는 두 가지 모드를 분리합니다.

- **데모 데이터 30개:** 2026년 9월 1일~30일, 일곱 대표 감정이 포함된 평가·시연 데이터입니다. 데모 모드에서는 기준 데이터 보호를 위해 저장 기능을 비활성화합니다.
- **내 일기:** 사용자가 직접 작성한 일기를 별도 파일에 저장합니다.

```text
data/sample_diary_11_user.csv
```

---

## 8. 30개 데모 시나리오 평가

`12_diary_system_evaluation.ipynb`는 현재 11번 시스템의 최종 로직을 실행하여 **30개 고정 데모 일기의 목표 대표 감정과 예측 대표 감정**을 비교합니다.

| 목표 감정 | 정답 / 전체 | 정답률 |
|---|---:|---:|
| 행복 | 5 / 5 | 100% |
| 기대 | 4 / 5 | 80% |
| 슬픔 | 4 / 4 | 100% |
| 분노 | 3 / 4 | 75% |
| 불안 | 4 / 4 | 100% |
| 피로 | 4 / 4 | 100% |
| 중립 | 0 / 4 | 0% |
| **전체** | **24 / 30** | **80.0%** |

주요 오분류는 `중립 → 행복` 3회, `중립 → 피로` 1회, `분노 → 슬픔` 1회, `기대 → 행복` 1회입니다. 방법 1을 적용해도 이 30개 데모에서는 대표 감정 판정이 바뀐 사례가 없었습니다.

> **30개 데모의 80.0%는 소규모 동작 확인 결과입니다.** 별도 합성 5,000개 평가의 96.46%와 데이터셋 및 평가 목적이 다르므로 동일한 성능 지표로 합쳐 해석하지 않습니다. 두 수치는 KoBERT 자체의 44개 감정 분류 정확도가 아니라, **최종 대표 감정 판정의 정답률**입니다.

---

## 9. 대표 감정 판정 개선 및 합성 일기 5,000개 평가

`13_representative_improvement.ipynb`에서는 KoBERT 모델 자체는 유지하고, 하루의 **최종 대표 감정을 선택하는 방법**만 비교했습니다.

| 방법 | 설명 |
|---|---|
| 기존 (10) | 7개 대표 감정 그룹 점수 중 가장 큰 그룹 선택 |
| **방법 1: 중립 규칙** | 기존 방식에 `neutral_score >= 0.74` 보정 추가 |
| 방법 2-G | 7개 그룹 점수를 입력으로 사용하는 로지스틱 회귀 |
| 방법 2-A | 44개 감정 확률과 7개 그룹 점수를 입력으로 사용하는 로지스틱 회귀 |

### 별도 합성 일기 5,000개 평가 결과

| 방법 | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---:|---:|
| 기존 (10) | 91.54% | 82.77% | 80.69% |
| **방법 1: 중립 규칙** | **96.46%** | **96.39%** | **96.54%** |
| 방법 2-G | 86.44% | 82.73% | 84.00% |
| 방법 2-A | 90.86% | 87.79% | 89.14% |

방법 1의 감정 구분별 결과는 다음과 같습니다.

- **중립 정답률: 95.77%**
- **비중립 정답률: 96.50%**

중립 규칙은 추가 분류기를 학습하지 않고 기준값 하나로 조정하기 때문에, 최종 시스템의 단순성과 합성 평가 결과를 함께 고려하여 채택했습니다.

 96.46%는 합성 일기 5,000개에 대한 정확도입니다. 실제 사용자 일기 전체에서 동일한 성능을 보장하지 않습니다.

관련 결과 파일은 `outputs/evaluation_13_synthetic_compare.csv`, `outputs/evaluation_13_synthetic_emotion_accuracy.png`, `outputs/evaluation_13_synthetic_confusion.png` 등에서 확인할 수 있습니다.

---

## 10. 개발 과정

중간 버전은 최종 코드의 발전 과정을 확인하기 위해 유지합니다.

| 버전 | 주요 내용 |
|---|---|
| 04 | 일기 감정 분석 시스템 기본 구조 |
| 05 | 중립·그래프·감정 그룹 구성 |
| 06 | 문장 분리 및 긍정·부정 집계 개선 |
| 07 | 감정별 threshold, 직접 감정 우선 처리 |
| 08 | 문맥 검증형 직접 감정 탐지 도입 |
| 08-v2 | 실제 오판 사례 수정, Top 5 보정, 대표 감정 우세도 |
| 09 | `~서` 원인절 처리 개선 및 상세 사용자 화면 |
| 10 | 최종 분석 로직 + 단순화된 사용자 카드 |
| 11 | 날짜 지정, 저장, 월간 조회, 데모/실사용 분리 UI |
| 12 | 30개 데모 일기 소규모 동작 평가 |
| 13 | 대표 감정 판정 방식 비교, 방법 1 채택 및 합성 일기 5,000개 추가 평가 |

---

## 11. 프로젝트 구조

```text
korean-diary-emotion-analysis/
├─ data/
│  ├─ raw/
│  │  ├─ train.tsv
│  │  ├─ val.tsv
│  │  └─ test.tsv
│  ├─ sample_diary.csv
│  ├─ synthetic_diary_tuning_5000.csv
│  └─ synthetic_diary_test_5000.csv
├─ models/
│  └─ kobert_kote_nall_e5.pt       # 실행 시 필요한 학습 모델
├─ notebooks/
│  ├─ 02_kobert_multilabel_train.ipynb
│  ├─ 03_kobert_singlelabel_baseline.ipynb
│  ├─ 04_diary_system.ipynb
│  ├─ ...
│  ├─ 10_diary_system.ipynb
│  ├─ 11_diary_system_user.ipynb
│  ├─ 12_diary_system_evaluation.ipynb
│  └─ 13_representative_improvement.ipynb
├─ outputs/
├─ .gitignore
├─ README.md
└─ requirements.txt
```

> 위 `models/`는 **실행 시 필요한 배치 위치**를 나타냅니다. 학습된 모델은 저장소에 포함하지 않으며, GitHub Releases v1.0에서 다운로드하여 models/ 폴더에 배치합니다.

---

## 12. 실행 환경 및 설치

권장 환경:

```text
Python 3.11
transformers 4.44.2
PyTorch
pandas
numpy
scikit-learn
matplotlib
ipywidgets 8.1.9
```

Windows PowerShell 기준:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

SKT 공식 KoBERT tokenizer 설치:

```powershell
python -m pip install "https://github.com/SKTBrain/KoBERT/archive/refs/heads/master.zip#subdirectory=kobert_hf"
```

---

## 13. 학습된 모델 파일

모델 파일(369MB)은 GitHub 파일 크기 제한 때문에 **Releases**에 올려 두었습니다.

1. [kobert_kote_nall_e5.pt 다운로드](https://github.com/minseo-17/korean-diary-emotion-analysis/releases/download/v1.0/kobert_kote_nall_e5.pt)
2. 프로젝트의 `models/` 폴더에 넣습니다.

```text
models/kobert_kote_nall_e5.pt
```

SHA256: `797a806cb599ea002bd2a6dff9259a97718d9dc4366942d3302e5c05dd6b052b`

```powershell
Get-FileHash .\models\kobert_kote_nall_e5.pt -Algorithm SHA256
```

---

## 14. 실행 방법

### 사용자 시스템

VS Code 또는 Jupyter에서 `notebooks/11_diary_system_user.ipynb`를 열고 프로젝트 `.venv` 커널을 선택한 뒤 **Run All**을 실행합니다. 10번 노트북은 같은 `notebooks` 폴더에 있어야 합니다.

### 30개 데모 평가

`notebooks/12_diary_system_evaluation.ipynb`를 **Run All**로 실행하면 목표 감정과 예측 감정, 전체·감정별 정답률, 혼동 행렬 및 오분류 사례를 확인할 수 있습니다.

### 대표 감정 개선 및 합성 5,000개 평가

`notebooks/13_representative_improvement.ipynb`를 실행하면 기존 방식과 방법 1·2-G·2-A의 대표 감정 성능 비교, 중립 기준값, 합성 5,000개 정답률, 감정별 결과 및 혼동 행렬을 확인할 수 있습니다.

---

## 15. 현재 한계 및 향후 개선

현재 확인된 주요 한계는 다음과 같습니다.

1. **합성 평가와 실제 일기의 차이:** 합성 5,000개에서는 높은 성능을 보였지만 실제 사용자 일기의 다양한 문체와 표현에서도 같은 정확도가 유지된다고 단정할 수 없습니다.
2. **여러 감정 중 대표 감정 한 개 선정:** 비슷한 강도의 감정이 공존하면 하나의 감정으로 축약하는 과정에서 일부 정보가 줄어들 수 있습니다.
3. **규칙 기반 문맥 검증:** 부정·가정·인용·타인의 감정 등 다양한 문맥을 모든 한국어 표현에 대해 완벽하게 판정하지는 못합니다.
4. **실제 일기 정답 데이터 부족:** 30개 데모와 합성 데이터 외에 다양한 실제 일기 문체로 작성된 독립 검증 데이터가 추가로 필요합니다.

향후에는 실제 일기에 감정 정답을 부여한 평가셋을 구축하고, 문맥 처리 및 대표 감정 판정의 일반화 성능을 추가 검증할 계획입니다.

---

## 16. 참고 자료

- KOTE Dataset: https://github.com/searle-j/KOTE
- KOTE Paper: https://arxiv.org/abs/2205.05300
- SKTBrain KoBERT: https://github.com/SKTBrain/KoBERT
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- 수업 및 구현 참고 코드: `deep-learning-from-scratch-2`

---

## 핵심 흐름

```text
한국어 일기
   ↓
문장 분리 및 KoBERT 44개 다중 감정 예측
   ↓
감정별 threshold + 문맥 검증형 후처리
   ↓
7개 대표 감정 집계
   ↓
최종 중립 규칙 적용 (neutral_score >= 0.74)
   ↓
대표 감정 + 세부 감정 Top 5
   ↓
날짜별 저장 · 감정 달력 · 긍정/부정 변화 그래프
   ↓
11번 사용자 시스템
   ├─ 12번: 30개 데모 동작 평가
   └─ 13번: 방법 비교 및 합성 일기 5,000개 추가 평가
```
