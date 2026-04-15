"""
Planner Agent - Test Script Generator
Receives enriched UI context from RAG and generates test scripts
"""

import json
from datetime import datetime
from typing import List, Dict, Any


class PlannerAgent:
    """
    Planner Agent for generating test scripts
    Uses Vision Agent data + User Manual context
    """
    
    def __init__(self, name="PlannerAgent"):
        self.name = name
        self.last_plan = None
        
    def receive_perception(self, planner_input: Dict) -> Dict:
        """
        Receive enriched perception data and generate test plan
        
        Args:
            planner_input: Enriched data from RAG system
            
        Returns:
            Test plan with test scripts
        """
        print(f"\n[{self.name}] 📨 Received enriched perception data")
        
        manual_available = planner_input.get("manual_available", False)
        ui_elements = planner_input.get("ui_elements", [])
        
        print(f"[{self.name}] 📊 Processing:")
        print(f"[{self.name}]    • UI Elements: {len(ui_elements)}")
        print(f"[{self.name}]    • Manual Available: {'Yes' if manual_available else 'No'}")
        
        # Generate test plan
        test_plan = self.generate_test_plan(planner_input)
        
        self.last_plan = test_plan
        
        print(f"\n[{self.name}] ✅ Test plan generated!")
        print(f"[{self.name}]    • Test Cases: {len(test_plan['test_cases'])}")
        
        return test_plan
    
    def generate_test_plan(self, planner_input: Dict) -> Dict:
        """
        Generate comprehensive test plan
        
        Args:
            planner_input: Enriched perception data
            
        Returns:
            Test plan with test cases
        """
        test_plan = {
            "plan_id": f"plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "timestamp": datetime.now().isoformat(),
            "planner": self.name,
            "application": "Target Application",
            "manual_guided": planner_input.get("manual_available", False),
            "test_cases": [],
            "execution_order": [],
            "summary": {}
        }
        
        ui_elements = planner_input.get("ui_elements", [])
        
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

        # Title bar symbols that OCR may detect (minimize/maximize/close buttons, window title).
        # These are single characters or short symbol sequences; never valid menu/UI items.
        title_bar_symbols = {
            '\u2212', '\u2013', '\u2014',   # minus/en-dash/em-dash (minimize)
            '\u25a1', '\u25a0', '\u25fb',    # white/black square (maximize)
            '\u00d7', '\u2715', '\u2716',    # multiplication sign / ✕ / ✖ (close)
            '_', '\u2500',                   # underscore or horizontal bar
        }

        # Filter out elements with no text (empty strings or "(no text)") and helper texts
        filtered_elements = []
        for element in ui_elements:
            text = element.get("text", "").strip()
            text_lower = text.lower()

            # Check if it's empty
            if not text or text in ["", "(no text)", "no text"]:
                continue

            # Drop lone title bar symbols (minimize / maximize / close characters)
            if text in title_bar_symbols:
                print(f"[{self.name}]    • Excluded title bar symbol: '{text}'")
                continue

            # Check if it contains helper text patterns
            is_helper = any(pattern in text_lower for pattern in helper_text_patterns)
            if is_helper:
                print(f"[{self.name}]    • Excluded helper text: '{text[:60]}...'")
                continue

            # Check if it's too long (> 100 chars likely instructional text)
            if len(text) > 100:
                print(f"[{self.name}]    • Excluded long text: '{text[:60]}...'")
                continue

            filtered_elements.append(element)
        
        print(f"[{self.name}]    • Filtered: {len(ui_elements)} → {len(filtered_elements)} elements (removed helper/no-text items)")
        
        # Split menu bar elements into individual menu items
        expanded_elements = []
        for element in filtered_elements:
            # Check if element is a full menu bar OR a merged menu word
            if self._is_menu_bar(element):
                menu_items = self._split_menu_bar(element)
                expanded_elements.extend(menu_items)
                print(f"[{self.name}]    • Split menu bar: '{element.get('text', '')[:50]}...' → {len(menu_items)} items")
            elif self._is_merged_menu_word(element):
                # Split merged words like "RecordingHelp" → ["Recording", "Help"]
                split_items = self._split_merged_word(element)
                expanded_elements.extend(split_items)
                print(f"[{self.name}]    • Split merged word: '{element.get('text', '')}' → {len(split_items)} items")
            else:
                expanded_elements.append(element)
        
        print(f"[{self.name}]    • Expanded: {len(filtered_elements)} → {len(expanded_elements)} elements (after menu splitting)")
        
        # Generate test cases for each UI element
        for idx, element in enumerate(expanded_elements, 1):
            test_case = self.generate_test_case(element, idx)
            test_plan["test_cases"].append(test_case)
            test_plan["execution_order"].append(test_case["test_id"])
        
        # Add summary
        test_plan["summary"] = {
            "total_test_cases": len(test_plan["test_cases"]),
            "clickable_tests": len([tc for tc in test_plan["test_cases"] if tc["action_type"] == "click"]),
            "input_tests": len([tc for tc in test_plan["test_cases"] if tc["action_type"] == "type"]),
            "manual_guided_tests": len([tc for tc in test_plan["test_cases"] if tc.get("manual_guided", False)])
        }
        
        return test_plan
    
    def generate_test_case(self, element: Dict, test_num: int) -> Dict:
        """
        Generate test case for a UI element
        
        Args:
            element: UI element with manual context
            test_num: Test case number
            
        Returns:
            Test case dictionary
        """
        element_text = element.get("text", "").strip()
        # Skip if no text
        if not element_text or element_text in ["(no text)", "no text"]:
            element_text = "Unnamed Element"
        
        action = element.get("action", "click")
        location = element.get("location", [0, 0])
        manual_context = element.get("manual_context", [])
        test_hints = element.get("test_hints", [])
        
        test_case = {
            "test_id": f"TC_{test_num:03d}",
            "test_name": f"Test {element_text}",
            "element_id": element.get("element_id"),
            "priority": self._calculate_priority(element),
            "action_type": action,
            "target": {
                "text": element_text,
                "location": location,
                "type": element.get("type", "unknown")
            },
            "manual_guided": len(manual_context) > 0,
            "test_steps": [],
            "expected_results": [],
            "preconditions": [],
            "postconditions": []
        }
        
        # Generate test steps based on action type and manual context
        if action == "click":
            test_case["test_steps"] = self._generate_click_test_steps(element, manual_context)
            test_case["expected_results"] = self._generate_click_expected_results(element, manual_context)
        elif action == "type":
            test_case["test_steps"] = self._generate_type_test_steps(element, manual_context)
            test_case["expected_results"] = self._generate_type_expected_results(element, manual_context)
        
        # Add test hints from manual
        if test_hints:
            test_case["test_hints"] = test_hints
        
        # Add manual reference
        if manual_context:
            test_case["manual_reference"] = manual_context[0][:200] + "..."
        
        return test_case
    
    def _calculate_priority(self, element: Dict) -> str:
        """Calculate test priority based on element properties"""
        confidence = element.get("confidence", 0)
        has_manual = len(element.get("manual_context", [])) > 0
        
        if confidence > 0.85 and has_manual:
            return "HIGH"
        elif confidence > 0.70 or has_manual:
            return "MEDIUM"
        else:
            return "LOW"
    
    def _is_menu_bar(self, element: Dict) -> bool:
        """
        Detect if element is a menu bar (typically at top of window with multiple menu items)
        
        Args:
            element: UI element to check
            
        Returns:
            True if element appears to be a menu bar
        """
        location = element.get("location", [0, 0])
        text = element.get("text", "").strip()
        
        # Menu bars are typically at the top (y < 60)
        y_pos = location[1] if len(location) > 1 else 0
        
        # Must be near the top
        if y_pos >= 60:
            return False
        
        # Check if text contains typical menu words
        menu_keywords = ['File', 'Edit', 'View', 'Tools', 'Help', 'Window', 'Options', 
                        'Settings', 'Devices', 'Capture', 'Recording', 'Format', 'Insert',
                        'UVCExtension']
        
        keyword_count = sum(1 for keyword in menu_keywords if keyword in text)
        
        # Count capital letters (merged words like "RecordingHelp" have multiple capitals)
        import re
        capital_count = len(re.findall(r'[A-Z]', text))
        
        # Consider it a menu bar if:
        # 1. It's near the top (y < 60) AND
        # 2. Has 2+ menu keywords OR has 4+ capitals (merged words) OR is long (40+ chars)
        is_menu = keyword_count >= 2 or capital_count >= 4 or len(text) > 40
        
        return is_menu
    
    def _is_merged_menu_word(self, element: Dict) -> bool:
        """
        Detect if element is a merged menu word (like "RecordingHelp")
        
        Args:
            element: UI element to check
            
        Returns:
            True if element appears to be merged menu words
        """
        location = element.get("location", [0, 0])
        text = element.get("text", "").strip()
        
        # Must be near the top (menu region)
        y_pos = location[1] if len(location) > 1 else 0
        if y_pos >= 60:
            return False
        
        # Check for camelCase or merged capitals
        import re
        # Find sequences like "RecordingHelp" (capital followed by lowercase, then another capital)
        has_merged_pattern = bool(re.search(r'[A-Z][a-z]+[A-Z]', text))
        
        # Check if it contains known menu words
        menu_keywords = ['File', 'Edit', 'View', 'Tools', 'Help', 'Window', 'Options', 
                        'Settings', 'Devices', 'Capture', 'Recording', 'Format', 'Insert']
        
        contains_menu_word = any(keyword in text for keyword in menu_keywords)
        
        # It's a merged word if it has the pattern AND contains menu keywords
        return has_merged_pattern and contains_menu_word
    
    def _split_merged_word(self, element: Dict) -> List[Dict]:
        """
        Split a single merged word like "RecordingHelp" into ["Recording", "Help"]
        
        Args:
            element: Element with merged word
            
        Returns:
            List of split elements
        """
        text = element.get("text", "")
        location = element.get("location", [0, 0])
        
        # Split on capital letters; keep consecutive caps (acronyms) together
        import re
        # Known compound items that must never be split
        _known_compounds = ['UVCExtension', 'UVC Extension']
        if text.strip() in _known_compounds:
            return [element]
        parts = re.findall(r'[A-Z]+[a-z]*', text)

        if len(parts) <= 1:
            # Only one part, return original
            return [element]
        
        # Create individual elements
        elements = []
        bbox = element.get("bbox", None)
        if bbox and len(bbox) >= 4:
            left_x = bbox[0]
            total_width = bbox[2]
            base_y = bbox[1] + bbox[3] // 2
        else:
            cx = location[0] if len(location) > 0 else 0
            cy = location[1] if len(location) > 1 else 0
            total_width = max(len(text) * 8, 1)
            left_x = max(0, cx - total_width // 2)
            base_y = cy

        total_text_len = len(text) or 1

        for idx, part in enumerate(parts):
            if not part.strip():
                continue

            # Proportional position within bbox based on char offsets
            part_start = text.find(part)
            if part_start < 0:
                part_start = sum(len(p) for p in parts[:idx])
            part_center_char = part_start + len(part) / 2
            x_coord = left_x + int((part_center_char / total_text_len) * total_width)

            new_element = {
                "text": part.strip(),
                "location": [x_coord, base_y],
                "action": "click",  # Override to click for menu items
                "confidence": element.get("confidence", 0.8),
                "type": "menu_item",
                "element_id": f"{element.get('element_id', 'merged')}_{idx}",
                "is_menu_item": True,
                "manual_context": element.get("manual_context", []),
                "test_hints": ["menu_item"]
            }
            
            elements.append(new_element)

        print(f"[{self.name}]      → Split into: {[e['text'] for e in elements]}")
        
        return elements if elements else [element]

    
    def _split_menu_bar(self, menu_element: Dict) -> List[Dict]:
        """
        Split a merged menu bar text into individual menu items
        
        Args:
            menu_element: Menu bar element with merged text
            
        Returns:
            List of individual menu item elements
        """
        text = menu_element.get("text", "")
        location = menu_element.get("location", [0, 0])
        
        # Known multi-word/acronym menu items that must never be broken apart.  
        # Stored as (canonical_label, list_of_OCR_variants).
        compound_menu_items = [
            ('UVCExtension', ['UVC Extension', 'UVCExtension', 'UVC  Extension']),
        ]

        # If the whole element text IS a single known compound item, return it as-is.
        text_stripped = text.strip()
        for canonical, variants in compound_menu_items:
            if text_stripped in variants:
                import re as _re
                bbox = menu_element.get('bbox', None)
                if bbox and len(bbox) >= 4:
                    cx = bbox[0] + bbox[2] // 2
                    cy = bbox[1] + bbox[3] // 2
                else:
                    cx = location[0] if len(location) > 0 else 0
                    cy = location[1] if len(location) > 1 else 0
                single = {
                    'text': canonical,
                    'location': [cx, cy],
                    'action': 'click',
                    'confidence': menu_element.get('confidence', 0.8),
                    'type': 'menu_item',
                    'element_id': f"{menu_element.get('element_id', 'menu')}_0",
                    'is_menu_item': True,
                    'bbox': menu_element.get('bbox'),
                    'manual_context': menu_element.get('manual_context', []),
                    'test_hints': ['menu_item'],
                }
                print(f"[{self.name}]      → Kept compound item as-is: '{canonical}'")
                return [single]

        # Normalize OCR variants of known compound names inside a longer merged string
        import re
        for canonical, variants in compound_menu_items:
            for variant in variants:
                if variant != canonical and variant in text:
                    text = text.replace(variant, canonical)

        # Common menu words to split on (order matters - longer words first, but NOT merged compound words)
        menu_words = ['UVCExtension', 'Settings', 'Recording', 'Devices',
                     'Capture', 'Options', 'Window', 'Format', 'Insert', 'Tools',
                     'Help', 'File', 'Edit', 'View']

        # Find all menu words in the text and their positions
        menu_items = []
        used_indices = set()

        # First pass: extract known menu words
        for word in menu_words:
            idx = 0
            while idx < len(text):
                pos = text.find(word, idx)
                if pos >= 0 and pos not in used_indices:
                    # Make sure we're at a word boundary (capital letter or start)
                    if pos == 0 or text[pos].isupper():
                        menu_items.append((pos, word))
                        for i in range(pos, pos + len(word)):
                            used_indices.add(i)
                        idx = pos + len(word)
                    else:
                        idx = pos + 1
                else:
                    break

        # Second pass: split remaining text on capital letters (for unknown merged words)
        # Use [A-Z]+[a-z]* so consecutive capitals (acronyms) stay together
        if not menu_items:
            parts = re.findall(r'[A-Z]+[a-z]*', text)
            menu_items = [(0, part) for part in parts if part]
        
        # Sort by position in original text
        menu_items.sort(key=lambda x: x[0])
        
        # Remove duplicates and extract just the words
        seen = set()
        unique_items = []
        for pos, word in menu_items:
            if word not in seen:
                seen.add(word)
                unique_items.append(word)
        
        # If nothing found, return original element
        if not unique_items:
            return [menu_element]
        
        # Create individual elements for each menu item
        elements = []
        bbox = menu_element.get("bbox", None)
        if bbox and len(bbox) >= 4:
            left_x = bbox[0]
            total_width = bbox[2]
            base_y = bbox[1] + bbox[3] // 2
        else:
            cx = location[0] if len(location) > 0 else 0
            cy = location[1] if len(location) > 1 else 0
            total_width = max(len(text) * 8, 1)
            left_x = max(0, cx - total_width // 2)
            base_y = cy

        total_text_len = len(text) or 1

        for idx, item in enumerate(unique_items):
            if not item.strip():
                continue

            # Find where this word begins in the original merged text
            word_start = text.find(item)
            if word_start < 0:
                word_start = idx * (total_text_len // max(len(unique_items), 1))
            word_center_char = word_start + len(item) / 2

            # Proportional x position within the bounding box
            x = left_x + int((word_center_char / total_text_len) * total_width)
            y = base_y
            
            new_element = {
                "text": item.strip(),
                "location": [x, y],
                "action": "click",  # Override to click for menu items
                "confidence": menu_element.get("confidence", 0.8),
                "type": "menu_item",
                "element_id": f"{menu_element.get('element_id', 'menu')}_{idx}",
                "is_menu_item": True,
                "manual_context": menu_element.get("manual_context", []),
                "test_hints": ["menu_item"]
            }
            
            elements.append(new_element)
        
        print(f"[{self.name}]      → Split into: {[e['text'] for e in elements]}")
        
        return elements if elements else [menu_element]
    
    def _generate_click_test_steps(self, element: Dict, manual_context: List) -> List[str]:
        """Generate test steps for click action"""
        element_text = element.get("text", "element")
        steps = [
            "1. Launch the application",
            "2. Wait for application to fully load",
            f"3. Locate '{element_text}' element",
            f"4. Click on '{element_text}'"
        ]
        
        # Add manual-guided steps
        if manual_context:
            for ctx in manual_context:
                if "before" in ctx.lower() or "first" in ctx.lower():
                    steps.insert(1, f"   - Note: {ctx[:100]}")
        
        steps.append("5. Observe the result")
        
        return steps
    
    def _generate_click_expected_results(self, element: Dict, manual_context: List) -> List[str]:
        """Generate expected results for click action"""
        element_text = element.get("text", "element")
        
        results = [
            f"- '{element_text}' should be clickable",
            "- Application should respond to the click"
        ]
        
        # Add manual-guided expectations
        if manual_context:
            for ctx in manual_context:
                if "open" in ctx.lower() or "display" in ctx.lower() or "show" in ctx.lower():
                    results.append(f"- {ctx[:100]}")
                    break
        else:
            results.append("- Appropriate action should be triggered")
        
        return results
    
    def _generate_type_test_steps(self, element: Dict, manual_context: List) -> List[str]:
        """Generate test steps for type action"""
        element_text = element.get("text", "input field")
        
        steps = [
            "1. Launch the application",
            "2. Wait for application to fully load",
            f"3. Locate '{element_text}' input field",
            f"4. Click on '{element_text}' to focus",
            "5. Type test data into the field",
            "6. Verify input is accepted"
        ]
        
        return steps
    
    def _generate_type_expected_results(self, element: Dict, manual_context: List) -> List[str]:
        """Generate expected results for type action"""
        results = [
            "- Input field should accept keyboard input",
            "- Typed text should be visible",
            "- Text should be properly formatted"
        ]
        
        if manual_context:
            for ctx in manual_context:
                if "format" in ctx.lower() or "valid" in ctx.lower():
                    results.append(f"- {ctx[:100]}")
        
        return results
    
    def export_test_plan(self, output_path: str):
        """
        Export test plan to JSON file
        
        Args:
            output_path: Path to save the test plan
        """
        if not self.last_plan:
            raise ValueError("No test plan available. Generate a plan first.")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.last_plan, f, indent=2, ensure_ascii=False)
        
        print(f"[{self.name}] 💾 Test plan exported to: {output_path}")
    
    def get_test_script_summary(self) -> str:
        """Get human-readable summary of test plan"""
        if not self.last_plan:
            return "No test plan available."
        
        summary = "\n" + "=" * 70 + "\n"
        summary += "TEST PLAN SUMMARY\n"
        summary += "=" * 70 + "\n"
        summary += f"Plan ID: {self.last_plan['plan_id']}\n"
        summary += f"Generated: {self.last_plan['timestamp']}\n"
        summary += f"Manual Guided: {'Yes' if self.last_plan['manual_guided'] else 'No'}\n\n"
        
        stats = self.last_plan['summary']
        summary += "📊 STATISTICS:\n"
        summary += f"  • Total Test Cases: {stats['total_test_cases']}\n"
        summary += f"  • Clickable Tests: {stats['clickable_tests']}\n"
        summary += f"  • Input Tests: {stats['input_tests']}\n"
        summary += f"  • Manual Guided: {stats['manual_guided_tests']}\n\n"
        
        summary += "🎯 TEST CASES:\n"
        summary += "-" * 70 + "\n"
        
        for idx, test_case in enumerate(self.last_plan['test_cases'][:10], 1):
            priority = test_case['priority']
            name = test_case['test_name']
            action = test_case['action_type'].upper()
            manual = "📖" if test_case['manual_guided'] else ""
            
            summary += f"{idx:2d}. [{priority:6s}] [{action:5s}] {name} {manual}\n"
        
        if len(self.last_plan['test_cases']) > 10:
            summary += f"\n... and {len(self.last_plan['test_cases']) - 10} more test cases\n"
        
        summary += "=" * 70 + "\n"
        
        return summary
