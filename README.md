# 고려 품새 동작 분류

태권도 고려 품새의 **손날 옆막기(Block), 거듭 옆차기(Kick), 표적지르기(Punch)** 를 분류한다. 한 동작의 시작과 끝을 수동으로 정한 짧은 클립 하나에 한 라벨을 예측한다. 연속 품새의 구간을 자동으로 찾거나 동작의 완성도를 채점하지 않는다.

## 1. 설치

Python 3.12와 PyTorch 2.15.0 CPU에서 재현했다. 초기 실험은 Python 3.10.11과 PyTorch 2.14.1 CPU로 진행했다. 패키지 버전과 실행 장치에 따라 결과가 달라질 수 있다. 모든 명령은 이 README가 있는 폴더에서 실행한다.

Windows PowerShell 예시

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

PowerShell에서 활성화가 제한되면 명령의 python을 .\.venv\Scripts\python.exe로 대체한다. macOS와 Linux는 가상환경 생성 후 `source .venv/bin/activate`로 활성화한다.

## 2. 저장된 모델로 바로 실행

```bash
python scripts/predict.py data/test_keypoints/T01.npz
python scripts/evaluate.py
python scripts/test_chart.py
```

첫 명령은 거듭 옆차기 예시 한 건을 분류한다. 두 번째는 독립 테스트 24개의 라벨과 softmax 점수를 results/predictions.csv에 저장한다. 마지막은 아래의 혼동 행렬과 방향별 비교를 그린다. 예측 라벨은 가장 높은 점수의 클래스다.

![독립 테스트의 혼동 행렬과 촬영 시작 방향별 결과](results/Koryo_Test.png)

직접 준비한 영상에 적용하려면 한 사람이 전신을 보이며 세 기술 중 하나를 수행하는 짧은 클립을 사용한다. 아래의 example.mp4는 사용자가 준비하는 로컬 파일이다. 다른 동작도 세 클래스 중 하나로 예측되므로 점수가 높아도 동작이 맞다고 단정할 수 없다.

```bash
python scripts/predict.py example.mp4
```

## 3. 학습과 검증 재현

```bash
python scripts/expand.py
python scripts/chart.py
python scripts/final60.py
python scripts/evaluate.py
python scripts/test_chart.py
```

- expand.py는 저장된 관절 좌표에서 입력을 다시 만들고 30개와 60개 데이터셋에 대해 원본별 교차검증을 실행한다. chart.py는 두 조건의 MLP 혼동 행렬을 비교한다.
- final60.py는 확장 실험에서 만든 all60.npz로 최종 MLP를 학습한다. checkpoints/mlp_all60.pth에 가중치를 다시 저장하며 evaluate.py가 이를 불러온다. 재실행 시 같은 이름의 결과를 덮어쓴다.
- 영상이 없는 상태에서는 좌표 추출을 건너뛴다. 클립 60개를 직접 갖고 있는 경우에만 data/manifest60.csv의 path에 맞춰 배치하고 첫 단계에서 `python scripts/p1_koryo.py`를 실행한다. 기존 관절 파일을 다시 쓰므로 복사본에서 실행한다. p2_koryo.py는 시계열 변환 함수, p3_train_mlp.py와 p3_compare.py는 모델과 비교 학습 함수다.

### 데이터 구성과 분할

공개 원본 10편에서 각 클래스 2개씩 총 60개를 잘랐다. 원본 한 편의 6개를 검증에 배정하고 다른 영상으로만 학습했다. 각 원본이 검증에 한 번씩 등장한다. 원본 ID는 파일 단위이며 시연자 10명이 모두 다르다는 의미는 아니다.

| 파일 | 내용 |
|---|---|
| [sources.csv](data/sources.csv) | YouTube 출처 10개. 목록 순번은 원본 ID와 별개다. |
| [manifest60.csv](data/manifest60.csv) | 원본 파일명, 원본 그룹, 정답, 구간, 프레임 수 |
| data/original.csv, data/new.csv | 기존 원본 S01–S05와 추가 원본 S06–S10의 클립 목록 |
| data/raw_keypoints/ | 학습 및 검증용 관절 파일 60개 |
| [segments.csv](data/segments.csv), data/test_keypoints/ | 직접 촬영한 영상 4편의 24개 구간과 관절 파일. 종료 프레임 제외 |
| results/expansion/30 및 60 | 학습 기록, 원본별 예측 및 혼동 행렬 |

MediaPipe Pose에서 관절 33개의 (x, −y, z)를 추출한다. 누락된 중간 프레임을 선형 보간하고 양 끝은 가까운 관측값으로 채운다. 각 클립을 30시점으로 맞춰 모델에 30 × 99 배열을 입력한다. 클래스 순서는 0 Block, 1 Kick, 2 Punch다. 테스트 파일의 xy는 시각화에 사용한 화면 좌표와 가시성 값이다.

MLP는 입력을 펼쳐 2,970, 128, 64, 3 순으로 연결하고 두 은닉층에 ReLU를 적용한다. LSTM은 은닉 크기 64의 마지막 상태를 선형층에 전달한다. 반전 조건은 학습 중 50% 확률로 좌우 관절 순서를 교환하고 x축 부호를 뒤집는다. 공통 설정은 Adam, 학습률 0.001, 교차 엔트로피, 배치 크기 16, 30에포크, 시드 42다. 증강용 난수 시드는 142다.

## 4. 결과

**MLP는 학습 데이터를 늘린 뒤 기존 5편의 검증 클립을 모두 맞혔다(30/30, 100%).** 추가 5편에서는 손날 옆막기 한 건(`block_07_02`)을 표적지르기로 분류했다. 전체 10편의 교차검증 정확도는 **59/60(98.3%)**였다.

| 모델 | 초기 학습, 기존 5편 | 학습 확대 후 기존 5편 | 학습 확대 후 추가 5편 | 학습 확대 후 전체 10편 |
|---|---:|---:|---:|---:|
| MLP | 24/30 (80.0%) | 30/30 (100%) | 29/30 (96.7%) | 59/60 (98.3%) |
| LSTM | 19/30 (63.3%) | 26/30 (86.7%) | 29/30 (96.7%) | 55/60 (91.7%) |
| LSTM + 좌우 반전 | 19/30 (63.3%) | 28/30 (93.3%) | 28/30 (93.3%) | 56/60 (93.3%) |

각 열은 검증에 사용한 원본을 기준으로 구분했다. 매회 원본 한 편의 6개 클립을 검증용으로 제외하고 나머지 클립으로 학습했다. 30에포크 시점의 예측을 집계했다.

- **학습 확대 효과** — 같은 30개를 검증하면서 회당 학습량을 24개에서 54개로 늘렸다. MLP가 막기와 지르기를 서로 혼동한 횟수는 6건에서 0건으로 줄었다.
- **전체 교차검증** — 학습 확대 후 기존 5편과 추가 5편의 결과를 합쳤다. [검증 기록](results/expansion/60/scores.csv)의 `all`은 `original`과 `new`의 합이다.

![원본을 늘리기 전후의 MLP 혼동 행렬](results/expansion/Koryo_MLP.png)

선택한 MLP를 60개 전체로 다시 학습한 뒤 새로운 시연자의 직접 촬영 영상에서 16/24 (66.7%)를 맞혔다. 오답 8건 중 5건이 막기와 지르기 사이의 혼동이었다. 방향별 시연이 한 번씩이므로 촬영 각도만의 효과를 분리할 수 없다.

## 5. 데모 실행

동영상 렌더링에는 FFmpeg 실행 파일(libx264 포함)이 PATH에 있어야 한다. Windows는 맑은 고딕, Linux는 Noto Sans CJK KR 및 fontconfig가 필요하다. 아래 명령으로 원본 영상 없이 저장한 관절 좌표와 실제 예측을 함께 재생하는 local_only/Koryo_Skeleton.mp4를 생성한다.

```bash
python scripts/evaluate.py
python scripts/demo.py
```

제출용 데모는 같은 관절과 예측을 직접 촬영한 클립 위에 표시한다. 이 저장소에서는 영상 없이 동일한 순서로 관절 움직임을 0.5배속으로 재생한다. 클립이 끝나면 마지막 화면을 0.4초 유지한다. 영상과 개인 촬영 캡처는 저장소에 포함하지 않는다.

## 6. 폴더 구성과 결과 확인

| 폴더 | 내용 |
|---|---|
| checkpoints | 최종 MLP 가중치 |
| data | 학습 및 검증용 관절 60개, 독립 테스트용 관절 24개, 라벨, 구간과 출처 |
| results | 교차검증 기록, 테스트 예측과 그래프 |
| scripts | 전처리, 학습, 평가, 예측 및 데모 코드 |
| utils | 데이터 구성과 보고서 수치 검증 |

`python utils/check_results.py`는 파일 구성과 분류 결과가 보고서에 기록한 값과 일치하는지 확인한다. 다른 환경에서 재학습한 뒤에는 차이가 날 수 있다.
