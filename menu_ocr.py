"""
Enhanced OCR specifically for menu bars
Uses multiple techniques to detect menu text
"""

import pytesseract
import cv2
import numpy as np


def extract_menu_text(img, menu_region_y=50):
    """
    Extract text from menu bar region using specialized preprocessing
    
    Args:
        img: Input image
        menu_region_y: Height of menu bar region from top (default 50 pixels)
    
    Returns:
        List of detected menu items with bounding boxes
    """
    # Extract menu region (top portion of image)
    height, width = img.shape[:2]
    menu_img = img[0:menu_region_y, :]
    
    # Convert to grayscale if needed
    if len(menu_img.shape) == 3:
        gray = cv2.cvtColor(menu_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = menu_img.copy()
    
    menu_items = []
    
    # Try multiple preprocessing approaches
    preprocessed_images = []
    
    # Approach 1: Enhance dark text on light background
    _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    preprocessed_images.append(thresh1)
    
    # Approach 2: Invert for light text on dark background
    inverted = cv2.bitwise_not(gray)
    _, thresh2 = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    preprocessed_images.append(thresh2)
    
    # Approach 3: CLAHE enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    _, thresh3 = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    preprocessed_images.append(thresh3)
    
    # Try OCR on each preprocessed image
    all_results = []
    
    for idx, processed_img in enumerate(preprocessed_images):
        try:
            # PSM 6 for block of text (better for multi-word menus)
            data = pytesseract.image_to_data(
                processed_img,
                output_type=pytesseract.Output.DICT,
                config="--oem 3 --psm 6"
            )
            
            n = len(data["text"])
            for i in range(n):
                text = data["text"][i].strip()
                conf = int(data["conf"][i])
                
                if text != "" and len(text) > 1 and conf > 25:
                    x, y, w, h = (
                        data["left"][i],
                        data["top"][i],
                        data["width"][i],
                        data["height"][i]
                    )
                    
                    # Check if not duplicate
                    is_duplicate = False
                    for existing in all_results:
                        if existing["text"].lower() == text.lower():
                            is_duplicate = True
                            break
                    
                    if not is_duplicate:
                        all_results.append({
                            "text": text,
                            "bbox": [x, y, w, h],
                            "confidence": conf,
                            "source": f"approach_{idx+1}"
                        })
        except Exception as e:
            continue
    
    # Try PSM 7 for single line (better for simple menus)
    try:
        data_line = pytesseract.image_to_string(
            preprocessed_images[0],
            config="--oem 3 --psm 7"
        ).strip()
        
        # Split into words and estimate positions
        if data_line:
            words = data_line.split()
            x_offset = 10
            for word in words:
                if len(word) > 1:
                    # Check if not already detected
                    is_duplicate = False
                    for existing in all_results:
                        if word.lower() in existing["text"].lower() or existing["text"].lower() in word.lower():
                            is_duplicate = True
                            break
                    
                    if not is_duplicate:
                        all_results.append({
                            "text": word,
                            "bbox": [x_offset, 5, len(word) * 8, 20],
                            "confidence": 60,
                            "source": "psm7_line"
                        })
                    x_offset += len(word) * 8 + 15
    except:
        pass
    
    # Sort by confidence and x position
    all_results.sort(key=lambda x: (x["bbox"][0], -x["confidence"]))
    
    return all_results


def enhance_menu_detection(ocr_results, img_height):
    """
    Enhance OCR results by adding menu-specific detection
    
    Args:
        ocr_results: Existing OCR results
        img_height: Height of the full image
    
    Returns:
        Enhanced OCR results with menu items
    """
    # Common menu words that might be missed (including multi-word)
    common_menus = [
        "File", "Edit", "View", "Tools", "Help", "Window", "Format",
        "Insert", "Options", "Settings", "Devices", "Capture", "Recording",
        "Extension", "Still", "UVC", "Video", "Audio", "Display"
    ]
    
    # Common multi-word menu patterns
    multi_word_menus = [
        "UVC Extension", "Still Capture", "Video Property", "Audio Property",
        "Display Settings", "Device Settings", "File Menu", "Edit Menu"
    ]
    
    # Check if we have menu items in results (y < 50)
    menu_items_found = [r for r in ocr_results if r["bbox"][1] < 50]
    
    # Sort menu items by x position for proper adjacency detection
    menu_items = sorted([r for r in ocr_results if r["bbox"][1] < 50], 
                       key=lambda x: x["bbox"][0])
    
    # Merge adjacent menu words (to catch multi-word menus like "UVC Extension")
    merged_results = []
    used_indices = set()
    
    for i, item in enumerate(menu_items):
        if i in used_indices:
            continue
            
        merged_text = item["text"]
        merged_bbox = item["bbox"].copy()
        merged_conf = item["confidence"]
        merged_count = 1
        
        # Only check the NEXT item (not multiple ahead)
        if i + 1 < len(menu_items):
            next_item = menu_items[i + 1]
            
            # Calculate gap between current and next
            current_end_x = merged_bbox[0] + merged_bbox[2]
            next_start_x = next_item["bbox"][0]
            x_gap = next_start_x - current_end_x
            
            # Only merge if:
            # 1. Gap is small (< 15 pixels for tight adjacency)
            # 2. Combined text matches known multi-word patterns
            # 3. OR both words are short (< 6 chars each, likely compound)
            should_merge = False
            
            if 0 < x_gap < 15:  # Tighter threshold
                combined = merged_text + " " + next_item["text"]
                
                # Check if matches known multi-word patterns
                if any(pattern.lower() in combined.lower() for pattern in multi_word_menus):
                    should_merge = True
                # Or both words are short (compound word indicators)
                elif len(merged_text) <= 6 and len(next_item["text"]) <= 10:
                    should_merge = True
            
            if should_merge:
                merged_text += " " + next_item["text"]
                merged_bbox[2] = next_item["bbox"][0] + next_item["bbox"][2] - merged_bbox[0]
                merged_conf = max(merged_conf, next_item["confidence"])
                used_indices.add(i + 1)
                merged_count = 2
        
        # Add merged or single result
        merged_results.append({
            "text": merged_text,
            "bbox": merged_bbox,
            "confidence": merged_conf
        })
    
    # Replace menu items with merged results
    # Remove old menu items from ocr_results
    ocr_results = [r for r in ocr_results if r["bbox"][1] >= 50]
    
    # Add merged results
    ocr_results.extend(merged_results)
    
    # Re-check menu items after merging
    menu_items_found = [r for r in ocr_results if r["bbox"][1] < 50]
    
    # DISABLED: Synthetic menu generation causes false positives
    # The OCR should detect actual menus, not generate fake ones
    # if len(menu_items_found) < 3:
    #     # Likely missing menu items, add synthetic menu items
    #     # This is a fallback when OCR completely fails
    #     x_positions = [5, 50, 110, 190, 270, 350, 430, 510]  # Approximate positions
    #     
    #     for i, menu_name in enumerate(common_menus[:min(8, len(x_positions))]):
    #         # Check if this menu already exists
    #         exists = False
    #         for item in ocr_results:
    #             if menu_name.lower() in item["text"].lower() and item["bbox"][1] < 50:
    #                 exists = True
    #                 break
    #         
    #         if not exists and i < len(x_positions):
    #             ocr_results.append({
    #                 "text": menu_name,
    #                 "bbox": [x_positions[i], 20, len(menu_name) * 8, 20],
    #                 "confidence": 50,  # Lower confidence for synthetic items
    #                 "synthetic": True
    #             })
    
    return ocr_results
