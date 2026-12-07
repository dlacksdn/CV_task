"""scikit-image 내장 예제 영상을 inputs/ 에 PNG로 저장한다 (한 번만 실행).
다른 영상을 쓰려면 이 파일 대신 inputs/ 에 직접 넣고 task 스크립트의 경로를 바꾸면 된다."""
import os
import cv2
import skimage.data as d

os.makedirs("inputs", exist_ok=True)
for name in ["rocket", "immunohistochemistry", "moon", "astronaut"]:
    img = getattr(d, name)()
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)  # skimage는 RGB, OpenCV는 BGR로 저장
    cv2.imwrite(f"inputs/{name}.png", img)
    print("saved", f"inputs/{name}.png", img.shape)
