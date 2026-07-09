import cv2
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "raw_images"
OUTPUT_DIR = Path(__file__).resolve().parent / "preprocessed_samples"

DARK_THRESHOLD = 40
MIN_OBJECT_RATIO = 0.03


def resize_image(image):
    return cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)


def to_grayscale_normalized(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    normalized = gray.astype(np.float32) / 255.0
    return normalized


def remove_noise(image):
    return cv2.GaussianBlur(image, (5, 5), 0)


def augment_flip(image):
    return cv2.flip(image, 1)


def augment_rotate(image, angle=15):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height))


def augment_color(image, hue_shift=10, saturation_scale=1.2):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    h = ((h.astype(np.int16) + hue_shift) % 180).astype(np.uint8)
    s = np.clip(s.astype(np.float32) * saturation_scale, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)


def preprocess(image):
    resized = resize_image(image)
    normalized = to_grayscale_normalized(resized)
    denoised = remove_noise(normalized)
    return denoised


def mean_brightness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def max_object_ratio(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if cv2.countNonZero(binary) > binary.size / 2:
        binary = cv2.bitwise_not(binary)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    largest = max(cv2.contourArea(c) for c in contours)
    return largest / (image.shape[0] * image.shape[1])


def is_outlier(image):
    brightness = mean_brightness(image)
    if brightness < DARK_THRESHOLD:
        return True, f"너무 어두움 (평균 밝기 {brightness:.1f} < {DARK_THRESHOLD})"
    ratio = max_object_ratio(image)
    if ratio < MIN_OBJECT_RATIO:
        return True, f"객체 너무 작음 (최대 객체 비율 {ratio:.4f} < {MIN_OBJECT_RATIO})"
    return False, f"통과 (밝기 {brightness:.1f}, 객체 비율 {ratio:.4f})"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("[1] 이미지 로드 및 이상치 필터링")
    passed = []
    for path in sorted(RAW_DIR.glob("*.jpg")):
        image = cv2.imread(str(path))
        if image is None:
            print(f"  {path.name}: 읽기 실패 -> 제거")
            continue
        outlier, reason = is_outlier(image)
        print(f"  {path.name}: {'제거 - ' + reason if outlier else reason}")
        if not outlier:
            passed.append((path, image))
    print(f"  => {len(passed)}장 통과\n")

    if len(passed) < 2:
        print("통과한 이미지가 부족해 종료합니다.")
        return

    print("[2] 전처리 및 저장 (preprocessed_samples/ 에 5장)")
    saved = []

    for path, image in passed[:2]:
        processed = preprocess(image)
        out = OUTPUT_DIR / f"{path.stem}_preprocessed.png"
        cv2.imwrite(str(out), (processed * 255).astype(np.uint8))
        saved.append(out.name)

    first_path, first_image = passed[0]
    resized = resize_image(first_image)
    augments = [
        ("aug_flip", augment_flip(resized)),
        ("aug_rotate", augment_rotate(resized)),
        ("aug_color", augment_color(resized)),
    ]
    for name, aug in augments:
        out = OUTPUT_DIR / f"{first_path.stem}_{name}.png"
        cv2.imwrite(str(out), aug)
        saved.append(out.name)

    for name in saved:
        print(f"  저장: {name}")
    print(f"  => 총 {len(saved)}장 저장 완료")


if __name__ == "__main__":
    main()
