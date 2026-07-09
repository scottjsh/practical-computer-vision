# Practical Computer Vision — 1차 과제

Git을 활용한 코드 관리와 픽셀 단위 이미지 처리(OpenCV) 실습 저장소입니다.

## 파일 구성

```
practical-computer-vision/
├── red_color_detection.py    # 빨간색 영역 감지 예제 (본 과제)
├── sample.jpg                # 빨간색 감지 분석 대상 이미지
├── image_preprocessing.py    # AI 학습용 이미지 전처리 + 이상치 필터링 (추가 요청)
├── preprocessed_samples/     # 전처리 결과 이미지 5장
└── README.md
```

## 실행 방법

```bash
# 가상환경 생성 및 패키지 설치
python3 -m venv venv
source venv/bin/activate
pip install opencv-python numpy

# 빨간색 영역 감지 (Original / Red Filtered 창 표시, 아무 키나 누르면 종료)
python red_color_detection.py

# 이미지 전처리 (raw_images/ 폴더에 원본 이미지를 넣고 실행)
python image_preprocessing.py
```

## 1. 빨간색 영역 감지 (red_color_detection.py)

`sample.jpg`를 로드해 BGR→HSV 색공간으로 변환한 뒤, 빨간색 두 범위
(Hue 0~10, 170~180)의 마스크를 만들어 빨간 영역만 추출해 표시합니다.
빨간색은 Hue 원에서 0도 양끝에 걸쳐 있어 범위를 두 개로 나눠 잡아야 합니다.

## 2. 이미지 전처리 (image_preprocessing.py)

### 이미지 출처

[Hugging Face — ethz/food101](https://huggingface.co/datasets/ethz/food101)
데이터셋에서 받은 음식 이미지 12장을 `raw_images/` 폴더에 넣고 사용했습니다.
(원본 이미지는 용량 문제로 저장소에 포함하지 않았습니다)

### 전처리 과정 (기본 문제)

| 단계 | 함수 | 내용 |
|---|---|---|
| 크기 조정 | `cv2.resize` | 224×224로 축소 (CNN 표준 입력 크기, INTER_AREA 보간) |
| 색상 변환 | `cv2.cvtColor` + 정규화 | Grayscale 변환 후 0~255 → 0~1 범위로 Normalize |
| 노이즈 제거 | `cv2.GaussianBlur` | 5×5 가우시안 블러로 센서/압축 노이즈 완화 |
| 데이터 증강 | `cv2.flip` / `warpAffine` / HSV 조작 | 좌우 반전, 15도 회전, 색상 변화(색조 이동+채도 증가) |

### 이상치 필터링 (심화 문제)

전처리 전에 학습에 부적합한 이미지를 걸러냅니다.

| 기준 | 방법 | 임계값 |
|---|---|---|
| 너무 어두운 이미지 | Grayscale 평균 밝기 계산 | 평균 밝기 40 미만이면 제거 |
| 객체가 너무 작은 이미지 | Blur → Otsu 이진화 → 윤곽선 검출로 최대 객체 면적 비율 계산 | 전체 면적의 3% 미만이면 제거 |

실행 로그 (테스트용으로 어둡게 만든 이미지와 작은 객체 이미지가 실제로 제거됨):

```
[1] 이미지 로드 및 이상치 필터링
  dark_test.jpg: 제거 - 너무 어두움 (평균 밝기 14.1 < 40)
  food101_00000_beignets.jpg: 통과 (밝기 98.2, 객체 비율 0.2338)
  ...
  small_object_test.jpg: 제거 - 객체 너무 작음 (최대 객체 비율 0.0011 < 0.03)
  => 12장 통과
```

### 결과물 (preprocessed_samples/ — 5장)

| 파일 | 내용 |
|---|---|
| `food101_00000_beignets_preprocessed.png` | 전처리 파이프라인 결과 (224×224, Grayscale+Normalize+Blur) |
| `food101_05000_pork_chop_preprocessed.png` | 전처리 파이프라인 결과 (다른 음식) |
| `food101_00000_beignets_aug_flip.png` | 데이터 증강 — 좌우 반전 |
| `food101_00000_beignets_aug_rotate.png` | 데이터 증강 — 15도 회전 |
| `food101_00000_beignets_aug_color.png` | 데이터 증강 — 색상 변화 |
