"""
PaddleOCR Worker - Runs in separate environment with NumPy >= 2.0
Communicates via JSON over stdin/stdout for process isolation
"""

# Must set environment variables BEFORE any paddle imports
import os
os.environ['FLAGS_use_mkldnn'] = '0'
os.environ['MKLDNN_VERBOSE'] = '0'
os.environ['FLAGS_enable_pir_in_executor'] = '0'  # Disable PIR executor
os.environ['FLAGS_enable_pir_api'] = '0'  # Disable PIR API
os.environ['FLAGS_use_stride_kernel'] = '0'  # Disable stride kernel
os.environ['PADDLE_DISABLE_ONEDNN'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import json

# Redirect stdout temporarily during imports to suppress PaddleOCR debug messages
_original_stdout = sys.stdout
_original_stderr = sys.stderr
sys.stdout = sys.stderr  # Redirect print statements to stderr

try:
    import cv2
    import numpy as np
    import hashlib
    import pickle
    from pathlib import Path
finally:
    # Restore stdout for JSON communication
    sys.stdout = _original_stdout

# OCR Cache
CACHE_DIR = Path(__file__).parent.parent / "cache" / "ocr"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Lazy load PaddleOCR
_paddle_ocr = None

def get_paddle_ocr():
    """Lazy initialize PaddleOCR"""
    global _paddle_ocr
    if _paddle_ocr is None:
        try:
            # Redirect stdout during PaddleOCR initialization to suppress debug messages
            old_stdout = sys.stdout
            sys.stdout = sys.stderr
            
            from paddleocr import PaddleOCR
            # Initialize with correct parameters for PaddleOCR 2.7
            _paddle_ocr = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                show_log=False  # Disable logging
            )
            
            # Restore stdout
            sys.stdout = old_stdout 
            print("[PaddleWorker] PaddleOCR initialized successfully", file=sys.stderr)
        except Exception as e:
            # Restore stdout on error too
            sys.stdout = old_stdout
            print(f"[PaddleWorker] Failed to initialize PaddleOCR: {e}", file=sys.stderr)
            raise
    return _paddle_ocr

def _correct_ocr_errors(text):
    """Post-processing to fix common OCR mistakes in UI text"""
    corrections = {
        'Fe ': 'File ',
        'Fie ': 'File ',
        'Fle ': 'File ',
        'Hdp': 'Help',
        'Hep': 'Help',
        'Hlp': 'Help',
        'Oevices': 'Devices',
        'Devlces': 'Devices',
        'WC ': 'UVC ',
        'Camea': 'Camera',
        'Carnera': 'Camera',
        'Edl': 'Edit',
        'Edt': 'Edit',
        'Vew': 'View',
        'Vlew': 'View',
        'Toois': 'Tools',
        'Toos': 'Tools',
        'Windw': 'Window',
        'Wndow': 'Window',
        'Seach': 'Search',
        'Serch': 'Search',
        'Optons': 'Options',
        'Optlons': 'Options',
        'Setings': 'Settings',
        'Settins': 'Settings',
        'Prevew': 'Preview',
        'Prevlew': 'Preview',
        '|': 'I',
        '0': 'O',
    }
    
    for wrong, right in corrections.items():
        text = text.replace(wrong, right)
    return text

def enhance_for_ocr(img):
    """Pre-process image for better OCR results"""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    h, w = gray.shape
    gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    enhanced = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    kernel = np.ones((2, 2), np.uint8)
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
    
    return enhanced

def process_ocr(image_path, min_confidence=0.2):
    """Process OCR on image file"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {"error": f"Failed to load image: {image_path}"}
        
        img_hash = hashlib.md5(img.tobytes()).hexdigest()
        cache_file = CACHE_DIR / f"{img_hash}_paddle.pkl"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    cached_results = pickle.load(f)
                    print(f"[PaddleWorker] Using cached results", file=sys.stderr)
                    return {"results": cached_results, "cached": True}
            except:
                pass
        
        ocr = get_paddle_ocr()
        print(f"[PaddleWorker] Enhancing image for OCR...", file=sys.stderr)
        enhanced_img = enhance_for_ocr(img)
        
        if len(enhanced_img.shape) == 2:
            img_bgr = cv2.cvtColor(enhanced_img, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = enhanced_img
        
        if img_bgr.dtype != np.uint8:
            if img_bgr.max() <= 1.0:
                img_bgr = (img_bgr * 255).astype(np.uint8)
            else:
                img_bgr = img_bgr.astype(np.uint8)
        
        print(f"[PaddleWorker] Running PaddleOCR...", file=sys.stderr)
        result = ocr.ocr(img_bgr)
        
        print(f"[PaddleWorker] Raw OCR result type: {type(result)}", file=sys.stderr)
        
        results = []
        
        if not result:
            print(f"[PaddleWorker] No text detected by PaddleOCR", file=sys.stderr)
            return {"results": results, "cached": False}
        
        # Handle PaddleOCR 3.x format (dict with rec_texts, rec_scores, rec_polys)
        if isinstance(result, list) and len(result) > 0:
            page_result = result[0]
            
            if isinstance(page_result, dict):
                # PaddleOCR 3.x format
                print(f"[PaddleWorker] Using PaddleOCR 3.x format", file=sys.stderr)
                rec_texts = page_result.get('rec_texts', [])
                rec_scores = page_result.get('rec_scores', [])
                rec_polys = page_result.get('rec_polys', [])
                
                print(f"[PaddleWorker] Found {len(rec_texts)} text elements", file=sys.stderr)
                
                for idx, (text, score, poly) in enumerate(zip(rec_texts, rec_scores, rec_polys)):
                    try:
                        if score < min_confidence:
                            continue
                        
                        text_stripped = text.strip()
                        if not text_stripped:
                            continue
                        
                        corrected_text = _correct_ocr_errors(text_stripped)
                        
                        # Convert poly to bbox
                        x_coords = [float(p[0]) for p in poly]
                        y_coords = [float(p[1]) for p in poly]
                        
                        x = int(min(x_coords)) // 2
                        y = int(min(y_coords)) // 2
                        w = int(max(x_coords) - min(x_coords)) // 2
                        h = int(max(y_coords) - min(y_coords)) // 2
                        
                        if w < 5 or h < 5:
                            continue
                        
                        if len(corrected_text) <= 2 and score < 0.4:
                            continue
                        
                        results.append({
                            "text": corrected_text,
                            "bbox": [x, y, w, h],
                            "confidence": int(score * 100)
                        })
                        
                        print(f"[PaddleWorker]   ✓ '{corrected_text}' (conf: {int(score*100)}%)", file=sys.stderr)
                        
                    except Exception as e:
                        print(f"[PaddleWorker] Skipping detection {idx}: {e}", file=sys.stderr)
                        continue
                
            elif isinstance(page_result, list):
                # Old PaddleOCR 2.x format
                print(f"[PaddleWorker] Using PaddleOCR 2.x format", file=sys.stderr)
                print(f"[PaddleWorker] Page result has {len(page_result)} detections", file=sys.stderr)
                
                for idx, item in enumerate(page_result):
                    try:
                        if not item or len(item) < 2:
                            continue
                        
                        bbox_points = item[0]
                        text_data = item[1]
                        
                        if not bbox_points or not text_data:
                            continue
                        
                        if isinstance(text_data, (list, tuple)):
                            text = str(text_data[0])
                            conf = float(text_data[1]) if len(text_data) > 1 else 0.5
                        else:
                            text = str(text_data)
                            conf = 0.5
                        
                        if conf < min_confidence:
                            continue
                        
                        text_stripped = text.strip()
                        corrected_text = _correct_ocr_errors(text_stripped)
                        
                        x_coords = [float(p[0]) for p in bbox_points if len(p) >= 2]
                        y_coords = [float(p[1]) for p in bbox_points if len(p) >= 2]
                        
                        if not x_coords or not y_coords:
                            continue
                        
                        x = int(min(x_coords)) // 2
                        y = int(min(y_coords)) // 2
                        w = int(max(x_coords) - min(x_coords)) // 2
                        h = int(max(y_coords) - min(y_coords)) // 2
                        
                        if w < 5 or h < 5:
                            continue
                        
                        if len(corrected_text) <= 2 and conf < 0.4:
                            continue
                        
                        results.append({
                            "text": corrected_text,
                            "bbox": [x, y, w, h],
                            "confidence": int(conf * 100)
                        })
                        
                    except Exception as e:
                        print(f"[PaddleWorker] Skipping detection {idx}: {e}", file=sys.stderr)
                        continue
        
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(results, f)
        except:
            pass
        
        print(f"[PaddleWorker] Extracted {len(results)} text elements", file=sys.stderr)
        return {"results": results, "cached": False}
        
    except Exception as e:
        return {"error": str(e)}

def main():
    """Main loop: read JSON requests from stdin, process, write JSON to stdout"""
    print("[PaddleWorker] Started and ready", file=sys.stderr)
    
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            
            request = json.loads(line.strip())
            action = request.get("action")
            
            if action == "ocr":
                image_path = request.get("image_path")
                min_confidence = request.get("min_confidence", 0.2)
                
                if not image_path:
                    response = {"error": "Missing image_path"}
                else:
                    result = process_ocr(image_path, min_confidence)
                    if "error" in result:
                        response = {"error": result["error"], "results": None}
                    else:
                        response = {"results": result["results"], "cached": result.get("cached", False), "error": None}
            
            elif action == "ping":
                response = {"status": "ok"}
            
            elif action == "exit":
                response = {"status": "exiting"}
                print(json.dumps(response), flush=True)
                break
            
            else:
                response = {"error": f"Unknown action: {action}"}
            
            print(json.dumps(response), flush=True)
            
        except json.JSONDecodeError as e:
            error_response = {"error": f"Invalid JSON: {e}"}
            print(json.dumps(error_response), flush=True)
        except Exception as e:
            error_response = {"error": f"Worker error: {e}"}
            print(json.dumps(error_response), flush=True)

if __name__ == "__main__":
    main()
