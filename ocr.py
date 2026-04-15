import pytesseract
import cv2
import numpy as np
import hashlib
import pickle
import os
from pathlib import Path

# UPDATE THIS PATH if needed
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# OCR Cache for performance optimization
CACHE_DIR = Path("cache/ocr")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _get_image_hash(img):
    """Generate hash for image caching"""
    return hashlib.md5(img.tobytes()).hexdigest()

def _load_from_cache(img_hash):
    """Load cached OCR results"""
    cache_file = CACHE_DIR / f"{img_hash}.pkl"
    if cache_file.exists():
        try:
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        except:
            return None
    return None

def _save_to_cache(img_hash, results):
    """Save OCR results to cache"""
    cache_file = CACHE_DIR / f"{img_hash}.pkl"
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(results, f)
    except:
        pass

def extract_text(img, use_cache=True, min_confidence=60, min_text_length=2):
    """
    Extract text with caching and improved filtering
    
    Args:
        img: Input image
        use_cache: Whether to use caching
        min_confidence: Minimum OCR confidence (default: 60)
        min_text_length: Minimum text length to consider (default: 2)
    """
    # Check cache first
    if use_cache:
        img_hash = _get_image_hash(img)
        cached = _load_from_cache(img_hash)
        if cached is not None:
            return cached
    
    # Try multiple OCR passes with different configurations for better menu detection
    results = []
    
    # Pass 1: Standard configuration for general text
    data = pytesseract.image_to_data(
        img,
        output_type=pytesseract.Output.DICT,
        config="--oem 3 --psm 6"
    )
    
    n = len(data["text"])
    for i in range(n):
        text = data["text"][i].strip()
        conf = int(data["conf"][i])

        # Improved filtering: higher confidence + minimum length
        if text != "" and conf > min_confidence and len(text) >= min_text_length:
            x, y, w, h = (
                data["left"][i],
                data["top"][i],
                data["width"][i],
                data["height"][i]
            )

            results.append({
                "text": text,
                "bbox": [x, y, w, h],
                "confidence": conf
            })
    
    # Pass 2: Single line mode for menu items (better for horizontal text)
    try:
        data2 = pytesseract.image_to_data(
            img,
            output_type=pytesseract.Output.DICT,
            config="--oem 3 --psm 7"  # Single text line mode
        )
        
        n2 = len(data2["text"])
        for i in range(n2):
            text = data2["text"][i].strip()
            conf = int(data2["conf"][i])

            # Use same improved filtering
            if text != "" and conf > min_confidence and len(text) >= min_text_length:
                x, y, w, h = (
                    data2["left"][i],
                    data2["top"][i],
                    data2["width"][i],
                    data2["height"][i]
                )
                
                # Avoid duplicates
                is_duplicate = False
                for existing in results:
                    ex, ey, ew, eh = existing["bbox"]
                    if abs(x - ex) < 10 and abs(y - ey) < 10:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    results.append({
                        "text": text,
                        "bbox": [x, y, w, h],
                        "confidence": conf
                    })
    except Exception as e:
        if use_cache:
            pass  # If second pass fails, continue with first pass results
    
    # Save to cache
    if use_cache:
        _save_to_cache(img_hash, results)
    
    return results
