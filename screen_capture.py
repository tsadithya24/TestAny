import mss
import numpy as np
import cv2

def capture_screen(save_path="output/raw.png"):
    with mss.mss() as sct:
        monitor = sct.monitors[1]  # Primary screen
        screenshot = sct.grab(monitor)
        img = np.array(screenshot)

        # Convert BGRA → BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        cv2.imwrite(save_path, img)
        return img
