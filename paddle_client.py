"""
PaddleOCR Client - Communicates with PaddleOCR worker in separate environment
Uses subprocess communication for process isolation
"""

import json
import subprocess
import sys
import os
from pathlib import Path
from typing import List, Dict, Optional

class PaddleOCRClient:
    """
    Client to communicate with PaddleOCR worker process
    Handles subprocess management and JSON-based IPC
    """
    
    def __init__(self, python_path: Optional[str] = None):
        """
        Initialize client
        
        Args:
            python_path: Path to Python interpreter in paddle_ocr_env
                        If None, will try to auto-detect
        """
        self.process = None
        self.python_path = python_path
        self.paddle_site_packages = None  # Will be set during auto-detection
        
        # Auto-detect python path if not provided
        if self.python_path is None:
            self.python_path = self._find_paddle_python()
        
        # Path to worker script - MUST use same logic as _find_paddle_python
        # Determine project root based on execution context
        if getattr(sys, 'frozen', False):
            # Running as frozen EXE
            project_root = Path(sys.executable).parent
        else:
            # Running as script
            project_root = Path(__file__).parent.parent
        
        self.worker_script = project_root / "paddle_ocr_env" / "paddle_worker.py"
        
        if not self.worker_script.exists():
            raise FileNotFoundError(f"Worker script not found: {self.worker_script}")
    
    def _find_python_registry(self, versions):
        """Search the Windows registry for a Python interpreter of given versions."""
        try:
            import winreg
            for hive in [winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER]:
                for ver in versions:
                    for subkey in [
                        f'SOFTWARE\\Python\\PythonCore\\{ver}\\InstallPath',
                        f'SOFTWARE\\WOW6432Node\\Python\\PythonCore\\{ver}\\InstallPath',
                    ]:
                        try:
                            key = winreg.OpenKey(hive, subkey)
                            path, _ = winreg.QueryValueEx(key, 'ExecutablePath')
                            winreg.CloseKey(key)
                            if path and os.path.exists(path):
                                return path
                        except OSError:
                            continue
        except ImportError:
            pass
        return None

    def _find_paddle_python(self) -> str:
        """
        Try to find Python interpreter in paddle_ocr_env
        """
        # Determine project root based on execution context
        if getattr(sys, 'frozen', False):
            # Running as frozen EXE
            project_root = Path(sys.executable).parent
        else:
            # Running as script
            project_root = Path(__file__).parent.parent
        
        # When frozen, find a suitable Python 3.10 to run the paddle worker.
        # We always use PYTHONPATH to point at paddle_ocr_env/Lib/site-packages
        # so we don't need the venv stubs to work cross-machine.
        if getattr(sys, 'frozen', False):
            self.paddle_site_packages = project_root / "paddle_ocr_env" / "Lib" / "site-packages"
            if self.paddle_site_packages.exists():
                print(f"[PaddleOCRClient] paddle_site_packages: {self.paddle_site_packages}")
            else:
                print(f"[PaddleOCRClient] WARNING: paddle_site_packages not found at {self.paddle_site_packages}")

            # 1. Symlink/copy placed by installer at _internal\python.exe
            bundled = project_root / "_internal" / "python.exe"
            if bundled.exists():
                print(f"[PaddleOCRClient] Using bundled python: {bundled}")
                return str(bundled)

            # 2. Windows registry — look for Python 3.10 or 3.11 installed on this machine
            python_from_reg = self._find_python_registry(['3.10', '3.11', '3.9'])
            if python_from_reg:
                print(f"[PaddleOCRClient] Using registry python: {python_from_reg}")
                return python_from_reg

            # 3. Common fixed install paths
            for candidate in [
                r"C:\Python_x64\python.exe",
                r"C:\Python310\python.exe",
                r"C:\Python311\python.exe",
                r"C:\Python39\python.exe",
                r"C:\Program Files\Python310\python.exe",
                r"C:\Program Files\Python311\python.exe",
            ]:
                if os.path.exists(candidate):
                    print(f"[PaddleOCRClient] Using fallback python: {candidate}")
                    return candidate

            raise FileNotFoundError(
                "Could not find a Python 3.10+ interpreter to run the OCR worker.\n"
                "Please install Python 3.10 from https://www.python.org/downloads/ "
                "and relaunch the application."
            )
        
        # Check common locations (for non-frozen execution)
        possible_paths = [
            project_root / "paddle_ocr_env" / "Scripts" / "python.exe",  # Windows venv
            project_root / "paddle_ocr_env" / "bin" / "python",  # Linux venv
            project_root / "paddle_venv" / "Scripts" / "python.exe",
            project_root / "paddle_venv" / "bin" / "python",
        ]
        
        for path in possible_paths:
            if path.exists():
                print(f"[PaddleOCRClient] Found Python at: {path}")
                # Also set paddle_site_packages for non-frozen execution
                self.paddle_site_packages = path.parent.parent / "Lib" / "site-packages"
                return str(path)
        
        # If not found, use system Python and hope it has PaddleOCR
        print("[PaddleOCRClient] Warning: Could not find paddle_ocr_env, using system Python")
        return sys.executable
    
    def start(self):
        """Start the PaddleOCR worker process"""
        if self.process is not None:
            print("[PaddleOCRClient] Worker already running")
            return
        
        try:
            print(f"[PaddleOCRClient] Starting worker: {self.python_path}")
            print(f"[PaddleOCRClient] Worker script: {self.worker_script}")
            
            # Validate paths before subprocess call
            python_exe = Path(self.python_path)
            if not python_exe.exists():
                raise FileNotFoundError(
                    f"Python executable not found: {self.python_path}\n"
                    f"Expected location: {python_exe}\n"
                    f"This usually means the executable was not built correctly."
                )
            
            if not self.worker_script.exists():
                raise FileNotFoundError(
                    f"Worker script not found: {self.worker_script}\n"
                    f"paddle_ocr_env folder may be missing or incomplete."
                )
            
            print(f"[PaddleOCRClient] ✓ Python exists: {python_exe.exists()}")
            print(f"[PaddleOCRClient] ✓ Worker script exists: {self.worker_script.exists()}")
            
            # Set environment variables to disable problematic PaddlePaddle features
            # These MUST be set before the subprocess starts
            env = os.environ.copy()
            
            # CRITICAL: Set PYTHONPATH only for subprocess, not parent process
            # This ensures PaddleOCR packages are found without affecting main app
            if self.paddle_site_packages and self.paddle_site_packages.exists():
                env['PYTHONPATH'] = str(self.paddle_site_packages)
                print(f"[PaddleOCRClient] Subprocess PYTHONPATH: {self.paddle_site_packages}")
            
            env['FLAGS_use_mkldnn'] = '0'
            env['MKLDNN_VERBOSE'] = '0'
            env['FLAGS_enable_pir_in_executor'] = '0'  # Disable PIR executor
            env['FLAGS_enable_pir_api'] = '0'  # Disable PIR API
            env['FLAGS_use_stride_kernel'] = '0'  # Disable stride kernel
            env['PADDLE_DISABLE_ONEDNN'] = '1'
            env['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'  # Skip connectivity check
            env['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # Allow multiple OpenMP libraries
            
            # Ensure python_path is absolute
            python_cmd = str(Path(self.python_path).resolve())
            worker_script_cmd = str(self.worker_script.resolve())
            
            print(f"[PaddleOCRClient] Subprocess command:")
            print(f"[PaddleOCRClient]   Python: {python_cmd}")
            print(f"[PaddleOCRClient]   Script: {worker_script_cmd}")
            
            self.process = subprocess.Popen(
                [python_cmd, worker_script_cmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,  # Line buffered
                universal_newlines=True,
                env=env,  # Pass environment variables
                creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
            )
            
            # Wait a bit for initialization
            import time
            time.sleep(2)
            
            # Check if process is still alive
            if self.process.poll() is not None:
                stderr_output = self.process.stderr.read()
                error_msg = (
                    f"Worker process died on startup.\n"
                    f"Python path used: {python_cmd}\n"
                    f"Worker script: {worker_script_cmd}\n"
                    f"stderr: {stderr_output}\n"
                )
                if "cannot find" in stderr_output.lower() or "not found" in stderr_output.lower():
                    error_msg += (
                        f"\n⚠️  PATH RESOLUTION ERROR\n"
                        f"The worker script or Python executable could not be found.\n"
                        f"This happens when the application was built incorrectly.\n"
                        f"\nREQUIRED STRUCTURE:\n"
                        f"  {Path(sys.executable).parent}/_internal/python.exe\n"
                        f"  {Path(sys.executable).parent}/paddle_ocr_env/paddle_worker.py\n"
                        f"\nSOLUTION: Rebuild and reinstall the application."
                    )
                raise RuntimeError(error_msg)
            
            # Test with ping
            response = self._send_request({"action": "ping"})
            if response.get("status") == "ok":
                print("[PaddleOCRClient] Worker started successfully")
            else:
                print(f"[PaddleOCRClient] Worker ping failed: {response}")
                
        except Exception as e:
            print(f"[PaddleOCRClient] Failed to start worker: {e}")
            if self.process:
                try:
                    stderr_output = self.process.stderr.read()
                    if stderr_output:
                        print(f"[PaddleOCRClient] Worker stderr: {stderr_output}")
                except:
                    pass
            raise
    
    def _send_request(self, request: dict) -> dict:
        """
        Send JSON request to worker and get response
        
        Args:
            request: Dictionary to send as JSON
            
        Returns:
            Response dictionary
        """
        if self.process is None:
            raise RuntimeError("Worker process not started")
        
        try:
            # Send request
            request_json = json.dumps(request) + "\n"
            self.process.stdin.write(request_json)
            self.process.stdin.flush()
            
            # Read response
            response_line = self.process.stdout.readline()
            if not response_line:
                raise RuntimeError("Worker process closed unexpectedly")
            
            response = json.loads(response_line.strip())
            return response
            
        except Exception as e:
            print(f"[PaddleOCRClient] Communication error: {e}")
            raise
    
    def extract_text(self, image_path: str, min_confidence: float = 0.2) -> List[Dict]:
        """
        Extract text from image using PaddleOCR
        
        Args:
            image_path: Path to image file
            min_confidence: Minimum confidence threshold (0.0 - 1.0)
            
        Returns:
            List of dicts with 'text', 'bbox', 'confidence'
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Ensure worker is running
        if self.process is None:
            self.start()
        
        # Send OCR request
        request = {
            "action": "ocr",
            "image_path": str(image_path),
            "min_confidence": min_confidence
        }
        
        response = self._send_request(request)
        
        if response.get("error"):
            raise RuntimeError(f"OCR failed: {response['error']}")
        
        results = response.get("results", [])
        cached = response.get("cached", False)
        
        if cached:
            print(f"[PaddleOCRClient] Using cached results ({len(results)} items)")
        else:
            print(f"[PaddleOCRClient] Extracted {len(results)} text elements")
        
        return results
    
    def stop(self):
        """Stop the worker process gracefully"""
        if self.process is None:
            return
        
        try:
            # Send exit command
            self._send_request({"action": "exit"})
            
            # Wait for process to exit
            self.process.wait(timeout=5)
            print("[PaddleOCRClient] Worker stopped gracefully")
            
        except Exception as e:
            print(f"[PaddleOCRClient] Error stopping worker: {e}")
            # Force kill if necessary
            if self.process:
                self.process.kill()
                print("[PaddleOCRClient] Worker force killed")
        finally:
            self.process = None
    
    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()
    
    def __del__(self):
        """Cleanup on deletion"""
        self.stop()


# Convenience function
def extract_text_paddleocr_subprocess(img, min_confidence=0.2) -> List[Dict]:
    """
    Extract text using subprocess-based PaddleOCR (for compatibility)
    
    This function saves the image temporarily and uses the worker process
    
    Args:
        img: numpy array (BGR or grayscale)
        min_confidence: Minimum confidence threshold
        
    Returns:
        List of text detections
    """
    import cv2
    import tempfile
    import time
    import numpy as np
    
    # Save image to temp file - use correct path for frozen executable
    if getattr(sys, 'frozen', False):
        # Running as frozen EXE
        project_root = Path(sys.executable).parent
        print(f"[PaddleOCR] Running as frozen executable")
        print(f"[PaddleOCR] sys.executable: {sys.executable}")
        print(f"[PaddleOCR] project_root: {project_root}")
    else:
        # Running as script
        project_root = Path(__file__).parent.parent
        print(f"[PaddleOCR] Running as script")
        print(f"[PaddleOCR] __file__: {__file__}")
        print(f"[PaddleOCR] project_root: {project_root}")
    
    temp_dir = project_root / "shared" / "screenshots"
    print(f"[PaddleOCR] temp_dir: {temp_dir}")
    print(f"[PaddleOCR] temp_dir exists before mkdir: {temp_dir.exists()}")
    temp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PaddleOCR] temp_dir exists after mkdir: {temp_dir.exists()}")
    
    temp_path = temp_dir / f"ocr_temp_{int(time.time() * 1000)}.png"
    print(f"[PaddleOCR] Saving screenshot to: {temp_path}")
    cv2.imwrite(str(temp_path), img)
    print(f"[PaddleOCR] Screenshot saved, file exists: {temp_path.exists()}")
    
    print(f"[PaddleOCR] Saved temp image for OCR: {temp_path}")
    print(f"[PaddleOCR] Image shape: {img.shape}, dtype: {img.dtype}")
    print(f"[PaddleOCR] Mean pixel value: {np.mean(img):.2f}")
    
    try:
        # Use client to process
        with PaddleOCRClient() as client:
            results = client.extract_text(str(temp_path), min_confidence)
        print(f"[PaddleOCR] Extracted {len(results)} text elements")
        return results
    finally:
        # Keep temp file for debugging - DON'T delete it
        print(f"[PaddleOCR] Kept temp file for debugging: {temp_path}")
        pass


if __name__ == "__main__":
    # Test the client
    import cv2
    
    # Test with a sample image
    test_img_path = r"D:\Final Year Project\shared\screenshots\test.png"
    
    if not os.path.exists(test_img_path):
        print("Creating test image...")
        import numpy as np
        # Create a simple test image with text
        img = np.ones((200, 400, 3), dtype=np.uint8) * 255
        cv2.putText(img, "Test OCR", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
        cv2.imwrite(test_img_path, img)
    
    print("Testing PaddleOCR client...")
    with PaddleOCRClient() as client:
        results = client.extract_text(test_img_path)
        print(f"\nFound {len(results)} text elements:")
        for r in results:
            print(f"  - '{r['text']}' (confidence: {r['confidence']}%)")
