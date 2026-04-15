"""
Vision Agent - Main Agent Class
Handles screen capture, OCR, UI detection, and produces structured output for Planner Agent
"""

from datetime import datetime
import traceback
from screen_capture import capture_screen
from preprocess import preprocess_image
from ocr import extract_text
from detect_ui import detect_ui_elements, text_based_ui_fallback, detect_button_blobs, deduplicate_elements
from interaction_classifier import classify_interaction_type, filter_interaction_candidates, group_by_region
from menu_ocr import extract_menu_text, enhance_menu_detection

# Try to import better OCR engines
try:
    from ocr_easyocr import extract_text_easyocr
    USE_EASYOCR = True
except ImportError:
    USE_EASYOCR = False
    print("[VisionAgent] EasyOCR not available. Install with: pip install easyocr")

# PaddleOCR via subprocess (separate environment with NumPy >= 2.0)
try:
    from paddle_client import PaddleOCRClient, extract_text_paddleocr_subprocess
    USE_PADDLEOCR = True
    print("[VisionAgent] PaddleOCR subprocess client loaded (NumPy >= 2.0 environment)")
except ImportError:
    USE_PADDLEOCR = False
    print("[VisionAgent] PaddleOCR client not available. Install paddle_ocr_env first.")


class VisionAgentError(Exception):
    """Base exception for Vision Agent errors"""
    pass


class ScreenCaptureError(VisionAgentError):
    """Raised when screen capture fails"""
    pass


class OCRError(VisionAgentError):
    """Raised when OCR processing fails"""
    pass


class DetectionError(VisionAgentError):
    """Raised when UI detection fails"""
    pass


class VisionAgent:
    """
    Vision Agent - Responsible for perceptual representation of UI
    
    Capabilities:
    - Screen capture
    - OCR-based semantic extraction
    - Spatial localization of UI elements
    - Identifying interaction candidates
    """
    
    def __init__(self, min_confidence=0.7, debug=True, enable_deduplication=True, iou_threshold=0.5, ocr_engine='paddleocr'):
        """
        Initialize Vision Agent
        
        Args:
            min_confidence: Minimum confidence for interaction candidates (default: 0.7)
            debug: Enable debug logging
            enable_deduplication: Enable element deduplication
            iou_threshold: IoU threshold for deduplication (default: 0.5)
            ocr_engine: OCR engine to use ('paddleocr', 'easyocr', or 'tesseract')
        """
        self.min_confidence = min_confidence
        self.debug = debug
        self.last_perception = None
        self.enable_deduplication = enable_deduplication
        self.iou_threshold = iou_threshold
        
        # Determine OCR engine
        if ocr_engine == 'paddleocr' and USE_PADDLEOCR:
            self.ocr_engine = 'paddleocr'
        elif ocr_engine == 'easyocr' and USE_EASYOCR:
            self.ocr_engine = 'easyocr'
        else:
            self.ocr_engine = 'tesseract'
        
        if self.debug:
            print(f"[VisionAgent] Initialized with {self.ocr_engine.upper()} OCR engine")
        self.enable_deduplication = enable_deduplication
        self.iou_threshold = iou_threshold
    
    def perceive(self, img=None):
        """
        Main perception pipeline - captures and analyzes the screen
        
        Args:
            img: Optional pre-captured image array. If None, captures screen automatically.
        
        Returns structured perceptual representation for Planner Agent
        """
        try:
            if self.debug:
                print("[VisionAgent] 🎯 Starting perception pipeline...")
            
            # Step 1: Screen Capture
            if img is None:
                if self.debug:
                    print("[VisionAgent] 📸 Capturing screen...")
                try:
                    img = capture_screen()
                except Exception as e:
                    raise ScreenCaptureError(f"Screen capture failed: {e}")
            else:
                if self.debug:
                    print("[VisionAgent] 📸 Using provided image...")
            
            # Step 2: Preprocessing
            if self.debug:
                print("[VisionAgent] 🔧 Preprocessing image...")
            try:
                processed = preprocess_image(img)
            except Exception as e:
                if self.debug:
                    print(f"[VisionAgent] ⚠️  Preprocessing warning: {e}")
                processed = img  # Fallback to original
            
            # Step 3: OCR Extraction with enhanced PaddleOCR
            if self.debug:
                print(f"[VisionAgent] 📝 Running OCR ({self.ocr_engine.upper()}) with preprocessing...")
            try:
                if self.ocr_engine == 'paddleocr':
                    # Use subprocess-based PaddleOCR (NumPy >= 2.0 environment)
                    ocr_results = extract_text_paddleocr_subprocess(img, min_confidence=0.2)
                elif self.ocr_engine == 'easyocr':
                    ocr_results = extract_text_easyocr(processed, min_confidence=0.2)
                else:
                    ocr_results = extract_text(processed, min_confidence=60)
                
                # Filter out low-confidence results and very small detections at edges
                # Remove items at the very top edge (likely window chrome) with low confidence
                filtered_ocr = []
                img_height = img.shape[0]
                for item in ocr_results:
                    bbox = item['bbox']
                    y_pos = bbox[1] if len(bbox) == 4 else bbox[0][1]
                    conf = item['confidence']
                    
                    # Skip if at top edge (y < 10) and low confidence (< 70)
                    if y_pos < 10 and conf < 70:
                        if self.debug:
                            print(f"[VisionAgent]    ⚠️  Filtered edge text: '{item['text']}' (y={y_pos}, conf={conf})")
                        continue
                    
                    filtered_ocr.append(item)
                
                ocr_results = filtered_ocr
                
            except Exception as e:
                raise OCRError(f"OCR extraction failed: {e}")
            
            
            if self.debug:
                print(f"[VisionAgent]    ✓ Detected {len(ocr_results)} text elements")
            
            # Step 4: UI Element Detection
            if self.debug:
                print("[VisionAgent] 🔍 Detecting UI elements...")
            try:
                ui_elements = detect_ui_elements(img, processed, ocr_results)
                ui_elements = text_based_ui_fallback(ocr_results, ui_elements)
            except Exception as e:
                if self.debug:
                    print(f"[VisionAgent] ⚠️  UI detection warning: {e}")
                ui_elements = []
            
            if self.debug:
                print(f"[VisionAgent]    ✓ Detected {len(ui_elements)} UI elements (before dedup)")
            
            # Step 5: Button Blob Detection
            if self.debug:
                print("[VisionAgent] 🔘 Detecting button blobs...")
            try:
                blob_buttons = detect_button_blobs(processed, img)
                ui_elements.extend(blob_buttons)
            except Exception as e:
                if self.debug:
                    print(f"[VisionAgent] ⚠️  Blob detection warning: {e}")
            
            if self.debug:
                print(f"[VisionAgent]    ✓ Total elements: {len(ui_elements)} (before dedup)")
            
            # Step 6: Deduplication
            if self.enable_deduplication:
                if self.debug:
                    print("[VisionAgent] 🧹 Deduplicating elements...")
                try:
                    ui_elements = deduplicate_elements(ui_elements, self.iou_threshold)
                    if self.debug:
                        print(f"[VisionAgent]    ✓ {len(ui_elements)} elements after deduplication")
                except Exception as e:
                    if self.debug:
                        print(f"[VisionAgent] ⚠️  Deduplication warning: {e}")
            
            # Step 7: Classify Interaction Candidates
            if self.debug:
                print("[VisionAgent] 🎮 Classifying interaction candidates...")
            try:
                interaction_candidates = filter_interaction_candidates(
                    ui_elements, 
                    min_confidence=self.min_confidence
                )
            except Exception as e:
                if self.debug:
                    print(f"[VisionAgent] ⚠️  Classification warning: {e}")
                interaction_candidates = []
            
            if self.debug:
                print(f"[VisionAgent]    ✓ Found {len(interaction_candidates)} interactive elements")
            
            # Step 8: Spatial Grouping
            try:
                regions = group_by_region(interaction_candidates)
            except Exception as e:
                if self.debug:
                    print(f"[VisionAgent] ⚠️  Spatial grouping warning: {e}")
                regions = []
            
            # Step 9: Build Structured Output
            perception = self._build_perception_output(
                ocr_results, 
                ui_elements, 
                interaction_candidates,
                regions
            )
            
            self.last_perception = perception
            
            if self.debug:
                print(f"[VisionAgent] ✅ Perception complete!")
                print(f"[VisionAgent]    📊 Summary:")
                print(f"[VisionAgent]       - OCR elements: {len(ocr_results)}")
                print(f"[VisionAgent]       - UI elements: {len(ui_elements)}")
                print(f"[VisionAgent]       - Interactive candidates: {len(interaction_candidates)}")
                print(f"[VisionAgent]       - Spatial regions: {len(regions)}")
            
            return perception
            
        except VisionAgentError as e:
            # Re-raise Vision Agent specific errors
            raise
        except Exception as e:
            # Catch any unexpected errors
            error_msg = f"Unexpected error in perception pipeline: {e}"
            if self.debug:
                print(f"[VisionAgent] ❌ {error_msg}")
                print(traceback.format_exc())
            raise VisionAgentError(error_msg)
    
    def _build_perception_output(self, ocr_results, ui_elements, candidates, regions):
        """
        Build structured output for downstream agents
        """
        return {
            "timestamp": datetime.now().isoformat(),
            "agent": "VisionAgent",
            "version": "1.0",
            
            # Raw perceptual data
            "raw_data": {
                "ocr_elements": ocr_results,
                "ui_elements": ui_elements
            },
            
            # Interaction candidates (primary output for Planner)
            "interaction_candidates": candidates,
            
            # Spatial organization
            "spatial_regions": regions,
            
            # Summary statistics
            "summary": {
                "total_ocr_elements": len(ocr_results),
                "total_ui_elements": len(ui_elements),
                "interactive_elements": len(candidates),
                "clickable_count": sum(1 for c in candidates if c["action_hint"] == "click"),
                "typeable_count": sum(1 for c in candidates if c["action_hint"] == "type"),
                "high_confidence_count": sum(1 for c in candidates if c["confidence"] > 0.8)
            },
            
            # Action space for Planner Agent
            "available_actions": self._generate_action_space(candidates)
        }
    
    def _generate_action_space(self, candidates):
        """
        Generate list of available actions for the Planner Agent
        """
        actions = []
        
        for idx, candidate in enumerate(candidates):
            action = {
                "action_id": f"action_{idx}",
                "element_id": candidate["element_id"],
                "action_type": candidate["action_hint"],
                "target": {
                    "text": candidate["text"],
                    "location": candidate["center"],
                    "bbox": candidate["bbox"]
                },
                "confidence": candidate["confidence"],
                "interaction_type": candidate["interaction_type"]
            }
            actions.append(action)
        
        return actions
    
    def get_last_perception(self):
        """
        Retrieve the last perception result
        """
        return self.last_perception
    
    def send_to_planner(self, planner_agent):
        """
        Send perception data to Planner Agent
        Interface for agent-to-agent communication
        """
        if self.last_perception is None:
            raise ValueError("No perception data available. Call perceive() first.")
        
        if self.debug:
            print("[VisionAgent] 📤 Sending perception to Planner Agent...")
        
        # This would be the integration point with Planner Agent
        return planner_agent.receive_perception(self.last_perception)
    
    def get_summary_report(self):
        """
        Generate human-readable summary of perception
        """
        if self.last_perception is None:
            return "No perception data available."
        
        summary = self.last_perception["summary"]
        candidates = self.last_perception["interaction_candidates"]
        
        report = "\n" + "="*60 + "\n"
        report += "VISION AGENT - PERCEPTION REPORT\n"
        report += "="*60 + "\n"
        report += f"Timestamp: {self.last_perception['timestamp']}\n"
        report += "\n📊 SUMMARY:\n"
        report += f"  • Total OCR Elements: {summary['total_ocr_elements']}\n"
        report += f"  • Total UI Elements: {summary['total_ui_elements']}\n"
        report += f"  • Interactive Elements: {summary['interactive_elements']}\n"
        report += f"    - Clickable: {summary['clickable_count']}\n"
        report += f"    - Typeable: {summary['typeable_count']}\n"
        report += f"    - High Confidence: {summary['high_confidence_count']}\n"
        report += "\n🎯 TOP INTERACTION CANDIDATES:\n"
        
        for idx, candidate in enumerate(candidates[:10], 1):
            report += f"  {idx}. [{candidate['action_hint'].upper()}] "
            report += f"\"{candidate['text'] or '(no text)'}\" "
            report += f"@ {candidate['center']} "
            report += f"(conf: {candidate['confidence']:.2f})\n"
        
        if len(candidates) > 10:
            report += f"  ... and {len(candidates) - 10} more\n"
        
        report += "="*60 + "\n"
        
        return report
