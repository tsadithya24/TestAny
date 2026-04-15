"""
Test Executor Agent
Executes generated test plans automatically with menu navigation support
"""

import json
import time
import os
from datetime import datetime
from typing import Dict, List, Any
import pyautogui
import cv2
import numpy as np
from pathlib import Path

# Configure PyAutoGUI
pyautogui.PAUSE = 0.5  # 500ms pause between actions
pyautogui.FAILSAFE = True  # Move mouse to corner to abort


class TestExecutor:
    """
    Executes test plans with automated mouse/keyboard control
    Supports menu navigation, dropdown handling, and result validation
    """
    
    def __init__(self, headless=False):
        self.headless = headless
        self.test_results = []
        self.screenshots_dir = None
        self.current_test_id = None
        
        # Get screen size
        self.screen_width, self.screen_height = pyautogui.size()
        print(f"[TestExecutor] Screen size: {self.screen_width}x{self.screen_height}")
        
    def load_test_plan(self, test_plan_file: str) -> Dict:
        """Load test plan from JSON file"""
        print(f"[TestExecutor] Loading test plan: {test_plan_file}")
        
        with open(test_plan_file, 'r') as f:
            test_plan = json.load(f)
        
        print(f"[TestExecutor] Loaded {len(test_plan.get('test_cases', []))} test cases")
        return test_plan
    
    def execute_test_plan(self, test_plan_file: str, target_window_rect: tuple = None) -> Dict:
        """
        Execute complete test plan
        
        Args:
            test_plan_file: Path to test plan JSON
            target_window_rect: (x, y, width, height) of target window
            
        Returns:
            Execution report dictionary
        """
        print(f"\n{'='*60}")
        print(f"[TestExecutor] 🚀 Starting Test Execution")
        print(f"{'='*60}\n")
        
        # Load test plan
        test_plan = self.load_test_plan(test_plan_file)
        
        # Create output directory for screenshots
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_output_dir = Path(test_plan_file).parent
        self.screenshots_dir = base_output_dir / f"execution_{timestamp}"
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        print(f"[TestExecutor] Screenshots: {self.screenshots_dir}")
        
        # Store window info if provided
        self.target_window = target_window_rect
        
        # Execute each test case
        test_cases = test_plan.get('test_cases', [])
        execution_order = test_plan.get('execution_order', [tc['test_id'] for tc in test_cases])
        
        print(f"\n[TestExecutor] Executing {len(test_cases)} test cases...\n")
        
        for test_id in execution_order:
            # Find test case
            test_case = next((tc for tc in test_cases if tc['test_id'] == test_id), None)
            if not test_case:
                print(f"[TestExecutor] ⚠️  Test case {test_id} not found")
                continue
            
            # Execute test case
            result = self.execute_test_case(test_case)
            self.test_results.append(result)
            
            # Brief pause between tests
            time.sleep(0.5)
        
        # Generate report
        report = self.generate_report(test_plan)
        
        print(f"\n{'='*60}")
        print(f"[TestExecutor] ✅ Execution Complete")
        print(f"{'='*60}\n")
        
        return report
    
    def execute_test_case(self, test_case: Dict) -> Dict:
        """Execute a single test case"""
        test_id = test_case['test_id']
        test_name = test_case['test_name']
        action_type = test_case['action_type']
        target = test_case['target']
        
        self.current_test_id = test_id
        
        print(f"[{test_id}] 🔵 Executing: {test_name[:60]}...")
        
        result = {
            'test_id': test_id,
            'test_name': test_name,
            'status': 'FAILED',
            'execution_time': 0,
            'error': None,
            'screenshots': [],
            'actions_performed': [],
            'timestamp': datetime.now().isoformat()
        }
        
        start_time = time.time()
        
        try:
            # Take before screenshot
            before_screenshot = self.capture_screenshot(f"{test_id}_before")
            result['screenshots'].append(before_screenshot)
            
            # Get target location (adjust if within window bounds)
            location = target['location']
            if self.target_window:
                x, y, w, h = self.target_window
                location = [x + location[0], y + location[1]]
            
            # Check if this is a menu item
            is_menu_item = target.get('type') == 'menu_item' or target.get('text', '').strip() in ['File', 'Edit', 'View', 'Tools', 'Help', 'Devices', 'Options', 'Capture', 'Recording', 'UVCExtension']
            
            # Execute action based on type
            if action_type == 'click':
                success = self.perform_click(location, target.get('text', ''), is_menu_item)
                result['actions_performed'].append(f"Clicked at ({location[0]}, {location[1]})")
            elif action_type == 'type':
                success = self.perform_type(location, "Test Input")
                result['actions_performed'].append(f"Typed at ({location[0]}, {location[1]})")
            else:
                success = False
                result['error'] = f"Unknown action type: {action_type}"
            
            # Small delay to let UI respond
            time.sleep(0.5)
            
            # Take after screenshot
            after_screenshot = self.capture_screenshot(f"{test_id}_after")
            result['screenshots'].append(after_screenshot)
            
            # Check if something changed (basic validation)
            if success:
                changed = self.detect_screen_change(before_screenshot, after_screenshot)
                if changed:
                    result['status'] = 'PASSED'
                    print(f"[{test_id}] ✅ PASSED - UI responded to action")
                else:
                    result['status'] = 'WARNING'
                    result['error'] = "No visible UI change detected"
                    print(f"[{test_id}] ⚠️  WARNING - No UI change detected")
            else:
                print(f"[{test_id}] ❌ FAILED - Action execution failed")
                
        except Exception as e:
            result['error'] = str(e)
            print(f"[{test_id}] ❌ FAILED - {str(e)}")
            
            # Try to capture error screenshot
            try:
                error_screenshot = self.capture_screenshot(f"{test_id}_error")
                result['screenshots'].append(error_screenshot)
            except:
                pass
        
        result['execution_time'] = time.time() - start_time
        
        return result
    
    def perform_click(self, location: List[int], element_text: str = "", is_menu_item: bool = False) -> bool:
        """
        Perform click action with menu handling
        
        Args:
            location: [x, y] coordinates
            element_text: Text of element (used for menu detection)
            is_menu_item: Whether this is a menu item (explicit flag)
            
        Returns:
            True if click succeeded
        """
        try:
            x, y = location
            
            # Check if this is a menu bar item (top of screen OR explicit flag)
            if not is_menu_item:
                is_menu_item = y < 60
            
            if is_menu_item:
                print(f"  → Menu item detected: '{element_text}', using hover technique")
                # For menu items: hover first to open dropdown
                pyautogui.moveTo(x, y, duration=0.3)
                time.sleep(0.3)
                pyautogui.click(x, y)
                
                # Wait longer for dropdown menu to appear
                time.sleep(0.8)
            else:
                # Regular click
                print(f"  → Clicking at ({x}, {y})")
                pyautogui.click(x, y)
            
            return True
            
        except Exception as e:
            print(f"  ❌ Click failed: {e}")
            return False
    
    def perform_type(self, location: List[int], text: str) -> bool:
        """
        Perform type action (click then type)
        
        Args:
            location: [x, y] coordinates
            text: Text to type
            
        Returns:
            True if typing succeeded
        """
        try:
            x, y = location
            
            # Click to focus the field
            print(f"  → Clicking input field at ({x}, {y})")
            pyautogui.click(x, y)
            time.sleep(0.3)
            
            # Type the text
            print(f"  → Typing: '{text}'")
            pyautogui.write(text, interval=0.1)
            
            return True
            
        except Exception as e:
            print(f"  ❌ Type failed: {e}")
            return False
    
    def capture_screenshot(self, name: str) -> str:
        """Capture screenshot and return file path"""
        try:
            screenshot_path = self.screenshots_dir / f"{name}.png"
            
            if self.target_window:
                # Capture specific window region
                x, y, w, h = self.target_window
                screenshot = pyautogui.screenshot(region=(x, y, w, h))
            else:
                # Capture full screen
                screenshot = pyautogui.screenshot()
            
            screenshot.save(screenshot_path)
            return str(screenshot_path)
            
        except Exception as e:
            print(f"  ⚠️  Screenshot failed: {e}")
            return None
    
    def detect_screen_change(self, before_path: str, after_path: str) -> bool:
        """
        Detect if screen changed between two screenshots
        
        Args:
            before_path: Path to before screenshot
            after_path: Path to after screenshot
            
        Returns:
            True if significant change detected
        """
        if not before_path or not after_path:
            return False
        
        try:
            # Load images
            img1 = cv2.imread(before_path)
            img2 = cv2.imread(after_path)
            
            if img1 is None or img2 is None:
                return False
            
            # Ensure same size
            if img1.shape != img2.shape:
                return True  # Different sizes = change
            
            # Calculate difference
            diff = cv2.absdiff(img1, img2)
            diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            
            # Count changed pixels
            _, thresh = cv2.threshold(diff_gray, 30, 255, cv2.THRESH_BINARY)
            changed_pixels = np.count_nonzero(thresh)
            total_pixels = thresh.size
            
            change_percentage = (changed_pixels / total_pixels) * 100
            
            # Consider significant if >1% of pixels changed
            is_changed = change_percentage > 1.0
            
            if is_changed:
                print(f"  📊 Screen change: {change_percentage:.2f}% pixels changed")
            
            return is_changed
            
        except Exception as e:
            print(f"  ⚠️  Change detection failed: {e}")
            return False
    
    def generate_report(self, test_plan: Dict) -> Dict:
        """Generate execution report"""
        
        total = len(self.test_results)
        passed = len([r for r in self.test_results if r['status'] == 'PASSED'])
        failed = len([r for r in self.test_results if r['status'] == 'FAILED'])
        warnings = len([r for r in self.test_results if r['status'] == 'WARNING'])
        
        report = {
            'execution_id': f"exec_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'timestamp': datetime.now().isoformat(),
            'test_plan_id': test_plan.get('plan_id'),
            'application': test_plan.get('application'),
            'summary': {
                'total_tests': total,
                'passed': passed,
                'failed': failed,
                'warnings': warnings,
                'pass_rate': (passed / total * 100) if total > 0 else 0
            },
            'test_results': self.test_results,
            'screenshots_directory': str(self.screenshots_dir)
        }
        
        # Save JSON report
        report_path = self.screenshots_dir / "execution_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"[TestExecutor] 📊 Execution Summary")
        print(f"{'='*60}")
        print(f"  Total Tests:  {total}")
        print(f"  ✅ Passed:     {passed}")
        print(f"  ❌ Failed:     {failed}")
        print(f"  ⚠️  Warnings:   {warnings}")
        print(f"  Pass Rate:    {report['summary']['pass_rate']:.1f}%")
        print(f"{'='*60}")
        print(f"  Report: {report_path}")
        print(f"{'='*60}\n")
        
        # Generate HTML report
        self.generate_html_report(report)
        
        return report
    
    def generate_html_report(self, report: Dict):
        """Generate HTML report with screenshots"""
        html_path = self.screenshots_dir / "execution_report.html"
        
        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Test Execution Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #333; border-bottom: 3px solid #4CAF50; padding-bottom: 10px; }}
        .summary {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 20px 0; }}
        .stat {{ background: #f9f9f9; padding: 20px; border-radius: 8px; text-align: center; border-left: 4px solid #4CAF50; }}
        .stat.failed {{ border-left-color: #f44336; }}
        .stat.warning {{ border-left-color: #ff9800; }}
        .stat-value {{ font-size: 32px; font-weight: bold; color: #333; }}
        .stat-label {{ font-size: 14px; color: #666; margin-top: 5px; }}
        .test-case {{ background: #f9f9f9; margin: 15px 0; padding: 20px; border-radius: 8px; border-left: 4px solid #2196F3; }}
        .test-case.passed {{ border-left-color: #4CAF50; }}
        .test-case.failed {{ border-left-color: #f44336; }}
        .test-case.warning {{ border-left-color: #ff9800; }}
        .test-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px; }}
        .test-id {{ font-weight: bold; color: #333; font-size: 16px; }}
        .status {{ padding: 5px 15px; border-radius: 20px; font-size: 12px; font-weight: bold; }}
        .status.PASSED {{ background: #4CAF50; color: white; }}
        .status.FAILED {{ background: #f44336; color: white; }}
        .status.WARNING {{ background: #ff9800; color: white; }}
        .test-name {{ color: #666; font-size: 14px; margin-bottom: 10px; }}
        .screenshots {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 15px; margin-top: 15px; }}
        .screenshot {{ text-align: center; }}
        .screenshot img {{ max-width: 100%; border: 2px solid #ddd; border-radius: 4px; }}
        .screenshot-label {{ font-size: 12px; color: #666; margin-top: 5px; }}
        .actions {{ background: #fff; padding: 10px; border-radius: 4px; font-size: 13px; color: #666; margin-top: 10px; }}
        .error {{ background: #ffebee; padding: 10px; border-radius: 4px; color: #c62828; margin-top: 10px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🧪 Test Execution Report</h1>
        <p><strong>Execution ID:</strong> {report['execution_id']}</p>
        <p><strong>Timestamp:</strong> {report['timestamp']}</p>
        <p><strong>Application:</strong> {report['application']}</p>
        
        <div class="summary">
            <div class="stat">
                <div class="stat-value">{report['summary']['total_tests']}</div>
                <div class="stat-label">Total Tests</div>
            </div>
            <div class="stat">
                <div class="stat-value">{report['summary']['passed']}</div>
                <div class="stat-label">✅ Passed</div>
            </div>
            <div class="stat failed">
                <div class="stat-value">{report['summary']['failed']}</div>
                <div class="stat-label">❌ Failed</div>
            </div>
            <div class="stat warning">
                <div class="stat-value">{report['summary']['warnings']}</div>
                <div class="stat-label">⚠️ Warnings</div>
            </div>
        </div>
        
        <h2>Test Results</h2>
"""
        
        for result in report['test_results']:
            status_class = result['status'].lower()
            screenshots_html = ""
            
            for screenshot in result['screenshots']:
                if screenshot:
                    screenshot_name = Path(screenshot).name
                    label = screenshot_name.split('_')[-1].replace('.png', '').title()
                    screenshots_html += f"""
                    <div class="screenshot">
                        <img src="{screenshot_name}" alt="{label}">
                        <div class="screenshot-label">{label}</div>
                    </div>
                    """
            
            actions_html = ""
            if result['actions_performed']:
                actions_html = f"""
                <div class="actions">
                    <strong>Actions:</strong> {', '.join(result['actions_performed'])}
                </div>
                """
            
            error_html = ""
            if result['error']:
                error_html = f"""
                <div class="error">
                    <strong>Error:</strong> {result['error']}
                </div>
                """
            
            html += f"""
        <div class="test-case {status_class}">
            <div class="test-header">
                <div class="test-id">{result['test_id']}</div>
                <div class="status {result['status']}">{result['status']}</div>
            </div>
            <div class="test-name">{result['test_name']}</div>
            <div><strong>Execution Time:</strong> {result['execution_time']:.2f}s</div>
            {actions_html}
            {error_html}
            <div class="screenshots">
                {screenshots_html}
            </div>
        </div>
"""
        
        html += """
    </div>
</body>
</html>
"""
        
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"[TestExecutor] 📄 HTML Report: {html_path}")


# Standalone execution
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python test_executor.py <test_plan.json>")
        sys.exit(1)
    
    test_plan_file = sys.argv[1]
    
    executor = TestExecutor()
    report = executor.execute_test_plan(test_plan_file)
    
    print(f"\n✅ Execution complete!")
    print(f"   Pass rate: {report['summary']['pass_rate']:.1f}%")
