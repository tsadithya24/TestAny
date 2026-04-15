"""
Interaction Classifier Module
Classifies UI elements as interaction candidates and assigns action types
"""

def classify_interaction_type(element):
    """
    Classify what type of interaction an element supports
    Returns: interaction_type, confidence_score
    """
    element_type = element.get("type", "unknown")
    text = element.get("text", "").lower()
    bbox = element.get("bbox", [0, 0, 0, 0])
    x, y, w, h = bbox
    
    # Calculate aspect ratio
    aspect_ratio = w / float(h) if h > 0 else 0
    
    # Menu bar keywords (common menu items)
    menu_keywords = [
        "file", "edit", "view", "tools", "help", "window", "format",
        "insert", "options", "settings", "preferences", "about",
        "devices", "capture", "recording", "extension"
    ]
    
    # Button detection logic
    button_keywords = [
        "button", "btn", "submit", "ok", "cancel", "yes", "no",
        "apply", "save", "delete", "add", "create", "login", "sign",
        "start", "stop", "play", "pause", "next", "back", "close",
        "confirm", "accept", "reject", "continue", "finish", "open"
    ]
    
    # Input field detection
    input_keywords = [
        "search", "enter", "input", "username", "password", "email",
        "name", "address", "phone", "text", "comment", "message"
    ]
    
    # Link detection
    link_keywords = [
        "http", "www", "link", "click here", "learn more", "read more",
        "details", "view", "download", "upload"
    ]
    
    interaction_data = {
        "element_id": f"{x}_{y}_{w}_{h}",
        "type": element_type,
        "text": element.get("text", ""),
        "bbox": bbox,
        "center": [x + w//2, y + h//2],
        "interaction_type": "unknown",
        "action_hint": "none",
        "confidence": 0.0,
        "is_interactive": False,
        "metadata": {}
    }
    
    # Classify based on type and text content
    if element_type == "button":
        interaction_data["interaction_type"] = "clickable"
        interaction_data["action_hint"] = "click"
        interaction_data["is_interactive"] = True
        
        # Check if it's a menu item (typically at top of screen, small height, text-based)
        if y < 100 and h < 30 and any(keyword in text for keyword in menu_keywords):
            interaction_data["confidence"] = 0.95
            interaction_data["metadata"]["element_category"] = "menu_item"
        # Higher confidence if it has button-like text
        elif any(keyword in text for keyword in button_keywords):
            interaction_data["confidence"] = 0.9
        # Icon buttons (small, no text or minimal text)
        elif w < 60 and h < 60 and len(text) < 3:
            interaction_data["confidence"] = 0.75
            interaction_data["metadata"]["element_category"] = "icon_button"
        else:
            interaction_data["confidence"] = 0.7
            
    elif element_type == "textbox":
        # Check if it's likely an input field
        if any(keyword in text for keyword in input_keywords):
            interaction_data["interaction_type"] = "typeable"
            interaction_data["action_hint"] = "type"
            interaction_data["is_interactive"] = True
            interaction_data["confidence"] = 0.85
        else:
            # Could be a clickable textbox or label
            interaction_data["interaction_type"] = "clickable"
            interaction_data["action_hint"] = "click"
            interaction_data["is_interactive"] = True
            interaction_data["confidence"] = 0.6
            
    elif any(keyword in text for keyword in link_keywords):
        interaction_data["interaction_type"] = "clickable"
        interaction_data["action_hint"] = "click"
        interaction_data["is_interactive"] = True
        interaction_data["confidence"] = 0.8
        interaction_data["metadata"]["likely_link"] = True
    
    # Size-based heuristics
    if w > 80 and h > 25 and h < 60:
        # Button-like dimensions
        if interaction_data["interaction_type"] == "unknown":
            interaction_data["interaction_type"] = "clickable"
            interaction_data["action_hint"] = "click"
            interaction_data["is_interactive"] = True
            interaction_data["confidence"] = 0.5
    
    # Menu bar items (top area, small height, wide)
    if y < 100 and h < 35 and w > 30 and w < 200:
        if interaction_data["interaction_type"] == "unknown" or interaction_data["confidence"] < 0.7:
            interaction_data["interaction_type"] = "clickable"
            interaction_data["action_hint"] = "click"
            interaction_data["is_interactive"] = True
            interaction_data["confidence"] = 0.85
            interaction_data["metadata"]["likely_menu_item"] = True
    
    # Toolbar icons (small square-ish buttons, typically at bottom or top)
    if (y < 100 or y > 700) and 15 < w < 80 and 15 < h < 80:
        if 0.5 < aspect_ratio < 2.0:
            if interaction_data["interaction_type"] == "unknown":
                interaction_data["interaction_type"] = "clickable"
                interaction_data["action_hint"] = "click"
                interaction_data["is_interactive"] = True
                interaction_data["confidence"] = 0.70
                interaction_data["metadata"]["likely_toolbar_icon"] = True
    
    if w > 150 and h > 20 and h < 40 and aspect_ratio > 4:
        # Input field dimensions (wide and short)
        if "type" not in interaction_data["action_hint"]:
            interaction_data["interaction_type"] = "typeable"
            interaction_data["action_hint"] = "type"
            interaction_data["is_interactive"] = True
            interaction_data["confidence"] = max(interaction_data["confidence"], 0.65)
            interaction_data["metadata"]["likely_input"] = True
    
    return interaction_data


def filter_interaction_candidates(elements, min_confidence=0.5):
    """
    Filter elements to only include those that are likely interactive
    Also filters out taskbar and system UI elements, and helper/instructional text
    """
    candidates = []
    
    # Helper text patterns to exclude (case-insensitive)
    helper_text_patterns = [
        'select an application',
        'select anapplication',
        'from file menu',
        'from filemenu',
        'to start testing',
        'tostarttesting',
        'start testing',
        'click here to',
        'please select',
        'choose an application'
    ]
    
    for element in elements:
        classified = classify_interaction_type(element)
        
        # Get element text for filtering
        element_text = classified.get("text", "").lower().strip()
        
        # Filter out helper/instructional text
        is_helper_text = any(pattern in element_text for pattern in helper_text_patterns)
        if is_helper_text:
            continue
        
        # Filter out very long text elements (likely paragraphs or instructions)
        # Menu items and buttons are typically short (< 50 chars)
        if len(element_text) > 100:
            continue
        
        # Filter out taskbar elements (typically y > 720 for windowed apps)
        bbox = classified.get("bbox", [0, 0, 0, 0])
        y = bbox[1]
        
        # Skip elements in taskbar area (bottom ~100 pixels of screen)
        # Typical app window is around 720-800px tall, taskbar below that
        if y > 720:
            continue
        
        if classified["is_interactive"] and classified["confidence"] >= min_confidence:
            candidates.append(classified)
    
    # Sort by confidence (most confident first)
    candidates.sort(key=lambda x: x["confidence"], reverse=True)
    
    return candidates


def group_by_region(candidates, grid_size=100):
    """
    Group interaction candidates by screen regions for spatial reasoning
    """
    regions = {}
    
    for candidate in candidates:
        x, y = candidate["center"]
        region_x = x // grid_size
        region_y = y // grid_size
        region_key = f"region_{region_x}_{region_y}"
        
        if region_key not in regions:
            regions[region_key] = []
        
        regions[region_key].append(candidate)
    
    return regions
