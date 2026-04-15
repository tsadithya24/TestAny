import cv2
import numpy as np

# Configuration for detection thresholds
DETECTION_CONFIG = {
    'min_width': 15,  # Reduced from 20 for small elements
    'min_height': 8,   # Reduced from 10 for small elements
    'max_width': 300,
    'max_height': 300,
    'min_aspect_ratio': 0.5,  # Adjusted from 0.8
    'max_aspect_ratio': 20,   # Increased from 15
    'min_ocr_confidence': 30,
    'button_min_size': 15,     # For blob detection
}

def calculate_iou(box1, box2):
    """Calculate Intersection over Union for deduplication"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Calculate intersection
    x_left = max(x1, x2)
    y_top = max(y1, y2)
    x_right = min(x1 + w1, x2 + w2)
    y_bottom = min(y1 + h1, y2 + h2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection = (x_right - x_left) * (y_bottom - y_top)
    union = w1 * h1 + w2 * h2 - intersection
    
    return intersection / union if union > 0 else 0

def deduplicate_elements(elements, iou_threshold=0.5):
    """Remove overlapping elements using IoU"""
    if not elements:
        return []
    
    # Sort by confidence (if available) or size
    sorted_elements = sorted(
        elements,
        key=lambda x: x.get('confidence', 0) * (x['bbox'][2] * x['bbox'][3]),
        reverse=True
    )
    
    filtered = []
    for elem in sorted_elements:
        is_duplicate = False
        for kept in filtered:
            iou = calculate_iou(elem['bbox'], kept['bbox'])
            if iou > iou_threshold:
                is_duplicate = True
                break
        
        if not is_duplicate:
            filtered.append(elem)
    
    return filtered

def extract_color_features(img, bbox):
    """Extract color-based features for classification"""
    try:
        x, y, w, h = bbox
        roi = img[y:y+h, x:x+w]
        
        if roi.size == 0:
            return None
        
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Calculate mean color values
        mean_h = np.mean(hsv[:, :, 0])
        mean_s = np.mean(hsv[:, :, 1])
        mean_v = np.mean(hsv[:, :, 2])
        
        # Check if it's likely a button (saturated, distinct color)
        is_colored = mean_s > 30
        is_bright = mean_v > 50
        
        return {
            'mean_hue': mean_h,
            'mean_saturation': mean_s,
            'mean_value': mean_v,
            'is_colored': is_colored,
            'is_bright': is_bright
        }
    except Exception as e:
        return None

def detect_button_blobs(processed_img, original_img):
    ui_elements = []
    debug_img = original_img.copy()

    # Invert image (buttons are dark)
    inv = cv2.bitwise_not(processed_img)

    # Morphological closing to merge button areas
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Use configurable thresholds for better small element detection
        if w < DETECTION_CONFIG['button_min_size'] or h < DETECTION_CONFIG['button_min_size']:
            continue
        if w > DETECTION_CONFIG['max_width'] or h > DETECTION_CONFIG['max_height']:
            continue

        # Aspect ratio ~ square or rectangular buttons
        ar = w / float(h)
        if ar < 0.3 or ar > 5.0:
            continue
        
        # Add color features
        color_features = extract_color_features(original_img, [x, y, w, h])

        element = {
            "type": "button",
            "text": "",
            "bbox": [x, y, w, h]
        }
        
        if color_features:
            element['color_features'] = color_features
        
        ui_elements.append(element)

        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 0, 255), 2)

    cv2.imwrite("output/button_blobs.png", debug_img)
    return ui_elements


def text_based_ui_fallback(ocr_results, existing_elements):
    ui_elements = existing_elements.copy()

    for ocr in ocr_results:
        text = ocr["text"]
        conf = ocr["confidence"]

        # Use configurable confidence threshold
        if conf < DETECTION_CONFIG['min_ocr_confidence']:
            continue

        # Ignore junk symbols (but keep menu-like text)
        if len(text) == 1 and not text.isalnum():
            continue

        x, y, w, h = ocr["bbox"]

        # Smaller padding for menu items
        pad = 8
        bbox = [max(0, x - pad), max(0, y - pad), w + 2*pad, h + 2*pad]

        ui_elements.append({
            "type": "button",
            "text": text,
            "bbox": bbox
        })

    return ui_elements


def detect_ui_elements(original_img, processed_img, ocr_results):
    ui_elements = []
    debug_img = original_img.copy()

    # Edge detection
    edges = cv2.Canny(processed_img, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Use configurable thresholds for small elements
        if w < DETECTION_CONFIG['min_width'] or h < DETECTION_CONFIG['min_height']:
            continue

        # Rectangle heuristic - more lenient for menu items
        aspect_ratio = w / float(h)
        if aspect_ratio < DETECTION_CONFIG['min_aspect_ratio'] or aspect_ratio > DETECTION_CONFIG['max_aspect_ratio']:
            continue

        # Check OCR text inside this rectangle
        texts_inside = []
        for ocr in ocr_results:
            ox, oy, ow, oh = ocr["bbox"]
            if ox > x and oy > y and (ox + ow) < (x + w) and (oy + oh) < (y + h):
                texts_inside.append(ocr["text"])

        if texts_inside:
            element_type = "button"
            label = " ".join(texts_inside)
        else:
            element_type = "textbox"
            label = ""
        
        # Add color-based classification
        color_features = extract_color_features(original_img, [x, y, w, h])

        element = {
            "type": element_type,
            "text": label,
            "bbox": [x, y, w, h]
        }
        
        if color_features:
            element['color_features'] = color_features
            # Enhance type classification with color
            if color_features['is_colored'] and color_features['is_bright']:
                element['type'] = 'button'  # Colored elements more likely buttons
        
        ui_elements.append(element)

        # Draw blue rectangle (UI element)
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imwrite("output/ui_detected.png", debug_img)
    return ui_elements
