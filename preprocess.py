import cv2
import numpy as np

def enhance_for_ocr(img):
    """
    Enhanced preprocessing specifically for menu bar OCR
    Improves small text recognition accuracy
    """
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # Upscale image 2x for better small text recognition
    height, width = gray.shape
    gray = cv2.resize(gray, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)
    
    # Denoise while preserving edges
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    # Sharpen for better character edges
    kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
    sharpened = cv2.filter2D(denoised, -1, kernel)
    
    # Enhance contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(sharpened)
    
    # Increase brightness slightly for dark text
    enhanced = cv2.convertScaleAbs(enhanced, alpha=1.1, beta=10)
    
    return enhanced

def preprocess_image(img, save_path="output/processed.png"):
    """
    Standard preprocessing - kept for compatibility
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Light blur to reduce noise
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # Try to enhance contrast for better text detection
    # Use CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(blur)

    # Adaptive threshold (OCR friendly)
    thresh = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    cv2.imwrite(save_path, thresh)
    return thresh
