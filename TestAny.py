"""
Vision Agent - GUI Application
Full-screen desktop application with embedded target app and collapsible sidebar
"""

import os
import sys

# CRITICAL: Setup paths and DLLs FIRST, before any other imports
if getattr(sys, 'frozen', False):
    exe_dir = os.path.dirname(sys.executable)
    venv_base = os.path.join(os.path.dirname(os.path.dirname(exe_dir)), 'venv310')
    venv_site = os.path.join(venv_base, 'Lib', 'site-packages')
    
    # Remove Python 3.13 paths that interfere
    for path in sys.path[:]:
        if 'Python3' in path and 'site-packages' in path and 'venv310' not in path:
            sys.path.remove(path)
    
    # Add venv310 at position 0
    if os.path.exists(venv_site):
        if venv_site in sys.path:
            sys.path.remove(venv_site)
        sys.path.insert(0, venv_site)
    
    # Add ALL torch DLL directories
    dll_paths = [
        os.path.join(venv_site, 'torch', 'lib'),
        os.path.join(venv_site, 'torch'),
        os.path.join(venv_site, 'nvidia', 'cublas', 'bin'),
        os.path.join(venv_site, 'nvidia', 'cudnn', 'bin'),
    ]
    
    for dll_path in dll_paths:
        if os.path.exists(dll_path):
            try:
                os.add_dll_directory(dll_path)
            except Exception:
                pass

import customtkinter as ctk
from tkinter import filedialog, messagebox, Menu
import subprocess
import threading
import time
import json
from datetime import datetime
from vision_agent import VisionAgent
from planner_agent import PlannerAgent

# Add system Python's site-packages to path for RAG dependencies
# This allows the frozen EXE to use packages installed via pip
def add_system_python_path():
    """Add system Python's site-packages to sys.path for external dependencies"""
    added_paths = []
    try:
        # Method 1: Check for venv310 folder - look in multiple locations
        if getattr(sys, 'frozen', False):
            # Running as frozen EXE
            exe_dir = os.path.dirname(sys.executable)
            print(f"[TestAny] EXE directory: {exe_dir}")
            
            # IMPORTANT: Remove any system Python paths that might interfere
            # (e.g., C:\Python313\Lib\site-packages)
            paths_to_remove = []
            for path in sys.path[:]:  # Use slice to iterate over copy
                if 'Python3' in path and 'site-packages' in path and 'venv310' not in path:
                    paths_to_remove.append(path)
                    print(f"[TestAny] Removing interfering path: {path}")
            
            for path in paths_to_remove:
                sys.path.remove(path)
            
            # Try multiple possible locations for venv310
            possible_paths = [
                # Grandparent directory (D:\Final Year Project\venv310)
                os.path.join(os.path.dirname(os.path.dirname(exe_dir)), 'venv310', 'Lib', 'site-packages'),
                # Parent directory (dist/venv310)
                os.path.join(os.path.dirname(exe_dir), 'venv310', 'Lib', 'site-packages'),
                # Same directory as EXE (dist/TestAny/venv310)
                os.path.join(exe_dir, 'venv310', 'Lib', 'site-packages'),
            ]
            
            for venv_site_packages in possible_paths:
                if os.path.exists(venv_site_packages):
                    # Remove it if already in sys.path
                    if venv_site_packages in sys.path:
                        sys.path.remove(venv_site_packages)
                    # Insert at position 0 to ensure it's checked FIRST
                    sys.path.insert(0, venv_site_packages)
                    added_paths.append(venv_site_packages)
                    print(f"[TestAny] Added venv310 at position 0: {venv_site_packages}")
                    break
        
        # Method 2: Check user site-packages
        import site
        user_site = site.getusersitepackages()
        if user_site and os.path.exists(user_site):
            if user_site not in sys.path:
                sys.path.insert(0, user_site)
                added_paths.append(user_site)
                print(f"[TestAny] Added user site-packages: {user_site}")
        
        # Method 3: Find system Python and get its site-packages
        import shutil
        python_exe = shutil.which("python") or shutil.which("python3")
        if python_exe:
            result = subprocess.run(
                [python_exe, "-c", "import site; print('\\n'.join(site.getsitepackages()))"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode == 0:
                for site_pkg in result.stdout.strip().split('\n'):
                    site_pkg = site_pkg.strip()
                    if site_pkg and os.path.exists(site_pkg) and site_pkg not in sys.path:
                        sys.path.insert(0, site_pkg)
                        added_paths.append(site_pkg)
                        print(f"[TestAny] Added system site-packages: {site_pkg}")
        
        return len(added_paths) > 0
    except Exception as e:
        print(f"[TestAny] Could not add system Python path: {e}")
    return False

# Try to add system Python packages if running as frozen app
if getattr(sys, 'frozen', False):
    print(f"[TestAny] Running as frozen EXE")
    print(f"[TestAny] Current sys.path: {sys.path[:3]}...")  # Show first 3 entries
    add_system_python_path()
    print(f"[TestAny] Updated sys.path: {sys.path[:3]}...")  # Show first 3 entries after update

# RAG system is optional (requires langchain installed via pip)
# Import will be attempted later after GUI is initialized
RAG_AVAILABLE = False
RAGSystem = None
PlannerContext = None

import pygetwindow as gw
import psutil
import win32gui # type: ignore
import win32con # type: ignore
import win32process # type: ignore


class SplashScreen:
    """
    Startup splash screen as a CTkToplevel on top of the hidden main root.
    This avoids the 'two CTk()' problem — there is only ever one Tk root.
    """

    # (label text, delay_ms before moving to NEXT step)
    STEPS = [
        ("Initializing AI engine...",                         500),
        ("Loading OCR model (PaddleOCR)...",                  700),
        ("Loading sentence embeddings (all-MiniLM-L6-v2)...", 700),
        ("Building vector index (FAISS)...",                  600),
        ("Warming up Vision Agent...",                        500),
        ("Preparing Planner Agent...",                        500),
        ("Almost there — launching TestAny...",               700),
    ]

    def __init__(self, parent, on_done):
        """
        parent  : the main CTk() root (already created, currently withdrawn)
        on_done : called when the splash sequence finishes
        """
        self.on_done = on_done
        self._step_idx = 0

        W, H = 620, 360
        sw = parent.winfo_screenwidth()
        sh = parent.winfo_screenheight()
        x = (sw - W) // 2
        y = (sh - H) // 2

        # Use a plain Toplevel so we don't fight CTkToplevel's own withdraw logic
        import tkinter as _tk
        self.win = _tk.Toplevel(parent)
        self.win.title("TestAny")
        self.win.geometry(f"{W}x{H}+{x}+{y}")
        self.win.resizable(False, False)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg="#0d1b2a")

        # ── outer border (canvas trick for rounded feel on Windows) ──
        canvas = __import__("tkinter").Canvas(
            self.win, width=W, height=H, bg="#0d1b2a",
            highlightthickness=0
        )
        canvas.pack(fill="both", expand=True)

        # blue rounded-rect border
        r = 14
        canvas.create_rectangle(0, 0, W, H, fill="#1e90ff", outline="")
        canvas.create_rectangle(2, 2, W-2, H-2, fill="#0d1b2a", outline="")

        # ── embed CTk widgets on top of canvas via a Frame ───────────
        card = ctk.CTkFrame(self.win, fg_color="#0d1b2a", corner_radius=0,
                            width=W-4, height=H-4)
        card.place(x=2, y=2)

        ctk.CTkLabel(
            card, text="TestAny",
            font=ctk.CTkFont(size=52, weight="bold"),
            text_color="#1e90ff"
        ).place(relx=0.5, rely=0.22, anchor="center")

        ctk.CTkLabel(
            card, text="Universal AI-Powered Quality Testing",
            font=ctk.CTkFont(size=14),
            text_color="#7ec8e3"
        ).place(relx=0.5, rely=0.38, anchor="center")

        ctk.CTkFrame(card, height=1, fg_color="#1e3a5a", corner_radius=0
                     ).place(relx=0.1, rely=0.48, relwidth=0.8)

        self._progress = ctk.DoubleVar(value=0.0)
        ctk.CTkProgressBar(
            card, variable=self._progress,
            width=460, height=14, corner_radius=7,
            fg_color="#1a2a3a", progress_color="#1e90ff"
        ).place(relx=0.5, rely=0.62, anchor="center")

        self._status = ctk.StringVar(value="Starting up…")
        ctk.CTkLabel(
            card, textvariable=self._status,
            font=ctk.CTkFont(size=12),
            text_color="#aac4d8"
        ).place(relx=0.5, rely=0.76, anchor="center")

        ctk.CTkLabel(
            card, text="v1.0  ·  Vision Agent · Planner Agent · Executor Agent",
            font=ctk.CTkFont(size=10),
            text_color="#3a5a70"
        ).place(relx=0.5, rely=0.91, anchor="center")

        self.win.update_idletasks()
        self.win.lift()

        # kick off step sequence
        self.win.after(100, self._advance_step)

    # ── step sequencing ───────────────────────────────────────────────

    def _advance_step(self):
        idx = self._step_idx
        if idx >= len(self.STEPS):
            self._finish()
            return
        label, delay = self.STEPS[idx]
        self._status.set(label)
        self._animate_bar((idx + 1) / len(self.STEPS))
        self._step_idx += 1
        self.win.after(delay, self._advance_step)

    def _animate_bar(self, target, _step=0.018):
        cur = self._progress.get()
        if self.win.winfo_exists() and cur < target - _step:
            self._progress.set(cur + _step)
            self.win.after(16, lambda: self._animate_bar(target, _step))
        else:
            self._progress.set(target)

    def _finish(self):
        self._progress.set(1.0)
        self.win.after(400, self._launch)

    def _launch(self):
        self.win.destroy()
        self.on_done()


class VisionAgentGUI:
    def __init__(self):
        self.app = ctk.CTk()
        self.app.title("TestAny - Universal Quality Testing Tool")

        # Set theme
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Hide the main window until the splash is done
        self.app.withdraw()

        # Variables
        self.app_path = None
        self.app_process = None
        self.vision_agent = None
        self.vision_analysis = None

        # Initialize RAG system (optional) - will be loaded after UI is ready
        self.rag_system = None
        self.rag_available = False

        self.planner_agent = PlannerAgent()
        self.manual_path = None
        self.test_plan = None
        self.last_test_plan_file = None  # Track last generated test plan for execution
        self.sidebar_collapsed = False
        self.embedded_hwnd = None
        self.embed_frame = None
        self._capture_title_bar_height = 0  # pixels cropped from top to exclude title bar

        self.setup_menu_bar()
        self.setup_ui()

        # Show splash; on completion reveal & maximise the main window
        SplashScreen(self.app, on_done=self._on_splash_done)

    def _on_splash_done(self):
        """Called when the splash finishes — show and maximise the main app."""
        self.app.deiconify()
        self.app.state("zoomed")
        # Start RAG loading now that the window is visible
        self.app.after(100, self.try_load_rag_system)

    def try_load_rag_system(self):
        """Try to import and initialize RAG system"""
        try:
            self.log_status("Initializing RAG system...")
            self.log_status(f"Python sys.path has {len(sys.path)} entries")
            
            # Show first few paths for debugging
            if getattr(sys, 'frozen', False):
                self.log_status(f"Running as frozen EXE from: {os.path.dirname(sys.executable)}")
                
                # FIX sys.path priority - remove ALL external Python installations
                self.log_status("Fixing sys.path priority...")
                
                exe_dir = os.path.dirname(sys.executable)
                internal_dir = os.path.join(exe_dir, '_internal')
                
                # Remove ALL external Python paths (system Python interfering)
                paths_to_remove = []
                for path in sys.path[:]:
                    # Keep only paths inside our application directory
                    if path and not path.startswith(exe_dir):
                        # This is an external path - check if it's a Python installation
                        if 'python' in path.lower() or 'site-packages' in path.lower():
                            paths_to_remove.append(path)
                            self.log_status(f"  Removing external: {path}")
                
                for path in paths_to_remove:
                    sys.path.remove(path)
                
                # Ensure _internal is at the top of sys.path
                if internal_dir in sys.path:
                    sys.path.remove(internal_dir)
                sys.path.insert(0, internal_dir)
                
                self.log_status(f"  ✓ Prioritized bundled packages")
                
                # Show updated sys.path
                for i, p in enumerate(sys.path[:5]):
                    self.log_status(f"  sys.path[{i}]: {p}")
            
            # Try importing RAG modules
            self.log_status("Attempting to import RAG modules...")
            try:
                # When frozen: force-load rag_system.py from disk to bypass stale
                # frozen bytecode (built from an older version of rag_system.py).
                if getattr(sys, 'frozen', False):
                    import importlib.util
                    exe_dir = os.path.dirname(sys.executable)
                    rag_candidates = [
                        os.path.join(exe_dir, 'rag_system.py'),
                        os.path.join(exe_dir, '_internal', 'rag_system.py'),
                    ]
                    loaded = False
                    for rag_path in rag_candidates:
                        if os.path.exists(rag_path):
                            self.log_status(f"Loading rag_system.py from disk: {rag_path}")
                            spec = importlib.util.spec_from_file_location('rag_system', rag_path)
                            mod = importlib.util.module_from_spec(spec)
                            sys.modules['rag_system'] = mod
                            spec.loader.exec_module(mod)
                            loaded = True
                            break
                    if not loaded:
                        self.log_status("rag_system.py not found on disk, falling back to frozen module")

                from rag_system import RAGSystem, PlannerContext
                self.log_status("✓ RAG modules imported successfully")
            except ImportError as ie:
                self.log_status(f"✗ Failed to import rag_system: {str(ie)}")
                raise
            except Exception as ex:
                self.log_status(f"✗ Error importing rag_system: {str(ex)}")
                raise
            
            # Initialize RAG system
            self.log_status("Creating RAG system instance...")
            try:
                self.rag_system = RAGSystem()
                self.log_status("✓ RAG system instance created")
            except Exception as re:
                self.log_status(f"✗ Failed to create RAG instance: {str(re)}")
                raise
            
            self.rag_available = True
            self.log_status("✓ RAG system loaded successfully")
            
        except Exception as e:
            self.log_status(f"RAG system not available: {str(e)}")
            self.rag_available = False
            self.rag_system = None
    
    def setup_menu_bar(self):
        """Setup menu bar"""
        menubar = Menu(self.app)
        self.app.config(menu=menubar)
        
        # File Menu
        file_menu = Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Select Application...", command=self.browse_application)
        file_menu.add_command(label="Upload Manual...", command=self.upload_manual)
        file_menu.add_separator()
        file_menu.add_command(label="Export Results...", command=self.export_results)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.app.quit)
        
        # View Menu
        view_menu = Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Toggle Sidebar", command=self.toggle_sidebar)
        
        # Help Menu
        help_menu = Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
        
    def setup_ui(self):
        """Setup the main UI layout with sidebar and embedded app"""
        
        # Main container with horizontal layout
        main_container = ctk.CTkFrame(self.app, fg_color="transparent")
        main_container.pack(fill="both", expand=True)
        
        # Left Sidebar (Collapsible)
        self.sidebar_frame = ctk.CTkFrame(main_container, width=360, corner_radius=0, fg_color="#1a1a2e", border_width=0)
        self.sidebar_frame.pack(side="left", fill="y", padx=0, pady=0)
        self.sidebar_frame.pack_propagate(False)
        
        self.setup_sidebar()
        
        # Right Content Area (Embedded Application)
        self.content_frame = ctk.CTkFrame(main_container, corner_radius=0)
        self.content_frame.pack(side="right", fill="both", expand=True, padx=0, pady=0)
        
        self.setup_content_area()
    
    def setup_sidebar(self):
        """Setup collapsible sidebar with controls"""
        
        # Sidebar Header
        header_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="#16213e", corner_radius=0, height=70)
        header_frame.pack(fill="x", pady=0)
        header_frame.pack_propagate(False)
        
        title_label = ctk.CTkLabel(
            header_frame,
            text="Menu",
            font=ctk.CTkFont(size=22, weight="bold")
        )
        title_label.pack(pady=18)
        
        # Collapse button
        collapse_btn = ctk.CTkButton(
            header_frame,
            text="◀",
            width=30,
            height=30,
            command=self.toggle_sidebar,
            fg_color="transparent",
            hover_color="#2a2a2a"
        )
        collapse_btn.place(relx=1.0, rely=0.5, anchor="e", x=-10)
        
        # Scrollable frame for controls
        scroll_frame = ctk.CTkScrollableFrame(self.sidebar_frame, fg_color="transparent")
        scroll_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Application Info Section
        self.setup_app_info_section(scroll_frame)
        
        # Control Buttons Section
        self.setup_sidebar_controls(scroll_frame)
        
        # Status Section
        self.setup_sidebar_status(scroll_frame)
        
    def setup_app_info_section(self, parent):
        """Application info in sidebar"""
        info_frame = ctk.CTkFrame(parent, fg_color="#0f3460", corner_radius=10, border_width=1, border_color="#16213e")
        info_frame.pack(fill="x", pady=(0, 15))
        
        label = ctk.CTkLabel(
            info_frame,
            text="Application",
            font=ctk.CTkFont(size=15, weight="bold"),
            anchor="w"
        )
        label.pack(anchor="w", padx=15, pady=(15, 8))
        
        self.app_name_label = ctk.CTkLabel(
            info_frame,
            text="No application selected",
            font=ctk.CTkFont(size=12),
            anchor="w",
            text_color="gray"
        )
        self.app_name_label.pack(anchor="w", padx=15, pady=(0, 10))
        
        self.manual_status_label = ctk.CTkLabel(
            info_frame,
            text="Manual: Not uploaded",
            font=ctk.CTkFont(size=11),
            anchor="w",
            text_color="gray"
        )
        self.manual_status_label.pack(anchor="w", padx=15, pady=(5, 15))
    
    def setup_sidebar_controls(self, parent):
        """Control buttons in sidebar"""
        controls_frame = ctk.CTkFrame(parent, fg_color="#0f3460", corner_radius=10, border_width=1, border_color="#16213e")
        controls_frame.pack(fill="x", pady=(0, 15))
        
        label = ctk.CTkLabel(
            controls_frame,
            text="Controls",
            font=ctk.CTkFont(size=15, weight="bold"),
            anchor="w"
        )
        label.pack(anchor="w", padx=15, pady=(15, 12))
        
        # Upload Manual Button
        self.upload_manual_btn = ctk.CTkButton(
            controls_frame,
            text="Upload Manual",
            height=42,
            command=self.upload_manual,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#7B2CBF",
            hover_color="#5A189A",
            corner_radius=8
        )
        self.upload_manual_btn.pack(fill="x", padx=15, pady=(0, 10))
        
        # Launch Button
        self.launch_btn = ctk.CTkButton(
            controls_frame,
            text="Launch App",
            height=42,
            command=self.launch_application,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#2E7D32",
            hover_color="#1B5E20",
            corner_radius=8,
            state="disabled"
        )
        self.launch_btn.pack(fill="x", padx=15, pady=(0, 10))
        
        # Stop Button
        self.stop_btn = ctk.CTkButton(
            controls_frame,
            text="Stop App",
            height=42,
            command=self.stop_application,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#C62828",
            hover_color="#B71C1C",
            corner_radius=8,
            state="disabled"
        )
        self.stop_btn.pack(fill="x", padx=15, pady=(0, 10))
        
        # Separator
        separator = ctk.CTkFrame(controls_frame, height=2, fg_color="#333333")
        separator.pack(fill="x", padx=15, pady=15)
        
        # Analyze Button
        self.analyze_btn = ctk.CTkButton(
            controls_frame,
            text="Analyze UI",
            height=48,
            command=self.analyze_application,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#0277BD",
            hover_color="#01579B",
            corner_radius=10,
            state="disabled"
        )
        self.analyze_btn.pack(fill="x", padx=15, pady=(0, 10))
        
        # Generate Tests Button
        self.generate_tests_btn = ctk.CTkButton(
            controls_frame,
            text="Generate Tests",
            height=48,
            command=self.generate_test_script,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#F57C00",
            hover_color="#E65100",
            corner_radius=10,
            state="disabled"
        )
        self.generate_tests_btn.pack(fill="x", padx=15, pady=(0, 10))
        
        # Execute Tests Button
        self.execute_tests_btn = ctk.CTkButton(
            controls_frame,
            text="▶ Execute Tests",
            height=48,
            command=self.execute_tests,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#7B1FA2",
            hover_color="#6A1B9A",
            corner_radius=10,
            state="disabled"
        )
        self.execute_tests_btn.pack(fill="x", padx=15, pady=(0, 10))
        
        # Export Button
        self.export_btn = ctk.CTkButton(
            controls_frame,
            text="Export Results",
            height=42,
            command=self.export_results,
            font=ctk.CTkFont(size=13, weight="bold"),
            corner_radius=8,
            state="disabled"
        )
        self.export_btn.pack(fill="x", padx=15, pady=(0, 15))
    
    def setup_sidebar_status(self, parent):
        """Status section in sidebar"""
        status_frame = ctk.CTkFrame(parent, fg_color="#0f3460", corner_radius=10, border_width=1, border_color="#16213e")
        status_frame.pack(fill="both", expand=True, pady=(0, 0))
        
        label = ctk.CTkLabel(
            status_frame,
            text="Status",
            font=ctk.CTkFont(size=15, weight="bold"),
            anchor="w"
        )
        label.pack(anchor="w", padx=15, pady=(15, 12))
        
        # Status text area
        self.status_text = ctk.CTkTextbox(
            status_frame,
            height=200,
            font=ctk.CTkFont(size=11, family="Consolas"),
            wrap="word",
            fg_color="#1a1a2e",
            border_width=1,
            border_color="#16213e"
        )
        self.status_text.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        self.status_text.insert("1.0", "Ready to start testing...\n")
        self.status_text.configure(state="disabled")
    
    def setup_content_area(self):
        """Setup content area for embedded application"""
        
        # Header
        header_frame = ctk.CTkFrame(self.content_frame, fg_color="#16213e", corner_radius=0, height=70)
        header_frame.pack(fill="x", pady=0)
        header_frame.pack_propagate(False)
        
        self.app_title_label = ctk.CTkLabel(
            header_frame,
            text="Target Application Window",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        self.app_title_label.pack(pady=18)
        
        # Embedded application frame
        self.embed_frame = ctk.CTkFrame(self.content_frame, fg_color="#16213e", corner_radius=0, border_width=2, border_color="#0f3460")
        self.embed_frame.pack(fill="both", expand=True, padx=2, pady=2)
        
        # Bind resize event to automatically adjust embedded window
        self.embed_frame.bind("<Configure>", self.on_frame_resize)
        
        # Placeholder message
        self.placeholder_label = ctk.CTkLabel(
            self.embed_frame,
            text="Select an application from File menu\nto start testing",
            font=ctk.CTkFont(size=16),
            text_color="gray"
        )
        self.placeholder_label.place(relx=0.5, rely=0.5, anchor="center")
    
    def toggle_sidebar(self):
        """Toggle sidebar visibility"""
        if self.sidebar_collapsed:
            self.sidebar_frame.pack(side="left", fill="y", padx=0, pady=0, before=self.content_frame)
            self.sidebar_collapsed = False
        else:
            self.sidebar_frame.pack_forget()
            self.sidebar_collapsed = True
        
        # Resize embedded window if present
        if self.embedded_hwnd:
            self.app.update_idletasks()
            self.resize_embedded_window()
    
    def show_about(self):
        """Show about dialog"""
        messagebox.showinfo(
            "About Vision Agent",
            "Vision Agent - Universal Automated UI Testing\n\n"
            "Version: 2.0\n"
            "A comprehensive testing tool for ANY Windows desktop application\n\n"
            "Features:\n"
            "• Vision-based UI analysis\n"
            "• RAG-powered test generation\n"
            "• Embedded application testing\n"
            "• Universal compatibility"
        )
    
    def browse_application(self):
        """Browse for application executable"""
        file_path = filedialog.askopenfilename(
            title="Select Application to Test",
            filetypes=[("Executable files", "*.exe"), ("All files", "*.*")]
        )
        
        if file_path:
            self.app_path = file_path
            self.app_name_label.configure(
                text=f"{os.path.basename(file_path)}",
                text_color="white"
            )
            self.launch_btn.configure(state="normal")
            self.log_status(f"Selected application: {os.path.basename(file_path)}")
    
    def upload_manual(self):
        """Upload user manual for RAG"""
        file_path = filedialog.askopenfilename(
            title="Upload User Manual",
            filetypes=[
                ("PDF files", "*.pdf"),
                ("Word documents", "*.docx"),
                ("Text files", "*.txt"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.log_status(f"Processing manual: {os.path.basename(file_path)}")
            
            # Check if RAG system is available
            if self.rag_system is None:
                error_msg = "RAG system not available. Install required packages: pip install langchain chromadb sentence-transformers"
                self.log_status(f"Error: {error_msg}")
                messagebox.showerror("RAG Not Available", error_msg)
                return
            
            try:
                self.rag_system.load_user_manual(file_path)
                self.manual_path = file_path
                self.manual_status_label.configure(
                    text=f"Manual: {os.path.basename(file_path)}",
                    text_color="white"
                )
                self.log_status("Manual loaded successfully!")
            except Exception as e:
                self.log_status(f"Error: {str(e)}")
                messagebox.showerror("Error", f"Failed to upload manual: {str(e)}")
    
    def launch_application(self):
        """Launch application and embed it in the GUI"""
        if not self.app_path:
            messagebox.showerror("Error", "Please select an application first")
            return
        
        try:
            self.log_status(f"Launching {os.path.basename(self.app_path)}...")
            
            # Hide placeholder
            if hasattr(self, 'placeholder_label'):
                self.placeholder_label.destroy()
            
            # Launch application
            self.app_process = subprocess.Popen(self.app_path)
            self.log_status("Waiting for window to appear...")
            
            # Try to get the window handle with retries
            def find_main_window_by_pid(pid, retries=10):
                """Find main window handle by process ID with retries"""
                for attempt in range(retries):
                    time.sleep(0.5)  # Wait between attempts
                    
                    windows = []
                    def callback(hwnd, _):
                        if win32gui.IsWindowVisible(hwnd):
                            _, window_pid = win32process.GetWindowThreadProcessId(hwnd)
                            if window_pid == pid:
                                # Get window title and class
                                title = win32gui.GetWindowText(hwnd)
                                class_name = win32gui.GetClassName(hwnd)
                                
                                # Filter out non-main windows
                                if title and class_name not in ['MSCTFIME UI', 'IME']:
                                    windows.append((hwnd, title, class_name))
                        return True
                    
                    win32gui.EnumWindows(callback, None)
                    
                    if windows:
                        # Prefer windows with titles
                        main_windows = [w for w in windows if w[1]]
                        if main_windows:
                            self.log_status(f"🪟 Found window: {main_windows[0][1]}")
                            return main_windows[0][0]
                        elif windows:
                            return windows[0][0]
                
                return None
            
            # Get window handle
            hwnd = find_main_window_by_pid(self.app_process.pid)
            
            if hwnd:
                self.embedded_hwnd = hwnd
                self.app_title_label.configure(
                    text=f"{os.path.basename(self.app_path)}"
                )
                
                # Embed the window (simplified approach - set as child)
                # Get the frame's window ID
                frame_hwnd = self.embed_frame.winfo_id()
                
                # Set the target app as child of our frame
                win32gui.SetParent(hwnd, frame_hwnd)
                
                # Force update to get correct dimensions
                self.app.update_idletasks()
                self.resize_embedded_window()
                
                # Show the window
                win32gui.ShowWindow(hwnd, win32con.SW_SHOW)
                
                self.log_status("Application launched and embedded successfully!")
                
                # Update buttons
                self.launch_btn.configure(state="disabled")
                self.stop_btn.configure(state="normal")
                self.analyze_btn.configure(state="normal")
                
            else:
                self.log_status("⚠️ Could not embed window, but app is running")
                messagebox.showwarning(
                    "Warning", 
                    "Application launched but could not be embedded.\n"
                    "The app is running in a separate window."
                )
                
        except Exception as e:
            self.log_status(f"Launch failed: {str(e)}")
            messagebox.showerror("Error", f"Failed to launch application: {str(e)}")
    
    def stop_application(self):
        """Stop the running application"""
        if self.app_process:
            try:
                self.log_status("⏹ Stopping application...")
                self.app_process.terminate()
                self.app_process.wait(timeout=5)
                self.app_process = None
                self.embedded_hwnd = None
                
                # Recreate placeholder
                self.placeholder_label = ctk.CTkLabel(
                    self.embed_frame,
                    text="Application stopped\n\nLaunch again to continue testing",
                    font=ctk.CTkFont(size=16),
                    text_color="gray"
                )
                self.placeholder_label.place(relx=0.5, rely=0.5, anchor="center")
                
                self.log_status("✅ Application stopped")
                
                # Update buttons
                self.launch_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")
                self.analyze_btn.configure(state="disabled")
                
            except Exception as e:
                self.log_status(f"Error stopping app: {str(e)}")
    
    def resize_embedded_window(self):
        """Resize embedded window to fit the current embed frame size"""
        if self.embedded_hwnd:
            try:
                # Get current frame dimensions
                width = self.embed_frame.winfo_width()
                height = self.embed_frame.winfo_height()
                
                # Resize the embedded window
                win32gui.MoveWindow(self.embedded_hwnd, 0, 0, width, height, True)
            except Exception as e:
                print(f"Error resizing embedded window: {e}")
    
    def on_frame_resize(self, event):
        """Handle embed frame resize event"""
        if self.embedded_hwnd:
            # Small delay to ensure frame has updated
            self.app.after(10, self.resize_embedded_window)
    
    def log_status(self, message):
        """Log status message"""
        self.status_text.configure(state="normal")
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.status_text.insert("end", f"[{timestamp}] {message}\n")
        self.status_text.see("end")
        self.status_text.configure(state="disabled")
    
    def analyze_application(self):
        """Analyze the application UI"""
        if not self.app_process or not self.embedded_hwnd:
            messagebox.showerror("Error", "Please launch the application first")
            return
        
        # Run in separate thread to avoid freezing GUI
        thread = threading.Thread(target=self._analyze_thread, daemon=True)
        thread.start()
    
    def _analyze_thread(self):
        """Thread function for analysis"""
        try:
            self.log_status("Starting UI analysis...")
            self.analyze_btn.configure(state="disabled", text="Analyzing...")
            
            # Initialize Vision Agent if not already done
            if self.vision_agent is None:
                self.log_status("Initializing Vision Agent...")
                # Use PaddleOCR (Python 3.10 compatible - best for UI text)
                self.vision_agent = VisionAgent(
                    min_confidence=0.3,  # Lower threshold for menu bar detection
                    debug=False,
                    ocr_engine='paddleocr'  # PaddleOCR - best accuracy for UI text
                )
            
            # Wait a bit to ensure window is fully rendered
            self.log_status("Waiting for window to render...")
            time.sleep(1.5)  # Give the embedded window time to render content
            
            # Capture the embedded window
            if self.embedded_hwnd:
                import mss
                import numpy as np
                import cv2
                from PIL import Image
                
                # Get window position and size
                rect = win32gui.GetWindowRect(self.embedded_hwnd)
                x, y, x2, y2 = rect
                width = x2 - x
                height = y2 - y
                
                # Log window info
                window_title = win32gui.GetWindowText(self.embedded_hwnd)
                self.log_status(f"Capturing window: '{window_title}' at ({x},{y}) size {width}x{height}")
                
                # Ensure window is visible and in foreground
                if not win32gui.IsWindowVisible(self.embedded_hwnd):
                    self.log_status("⚠️ Warning: Window is not visible!")
                
                # Bring window to front briefly to ensure it's rendering
                try:
                    win32gui.SetForegroundWindow(self.embedded_hwnd)
                    time.sleep(0.3)
                except:
                    pass  # Might fail if window is embedded
                
                # Determine title bar height ONLY (exclude title bar + frame, keep menu bar).
                # ClientToScreen(0,0) gives the top of the client area = below title bar + menu bar.
                # We subtract the menu bar height (SM_CYMENU) so the crop stops before the menu bar.
                try:
                    client_screen_y = win32gui.ClientToScreen(self.embedded_hwnd, (0, 0))[1]
                    full_nonclient_height = max(0, client_screen_y - y)
                    # Subtract menu bar height if the window has a system menu bar
                    menu_handle = win32gui.GetMenu(self.embedded_hwnd)
                    if menu_handle:
                        import win32api
                        menu_bar_height = win32api.GetSystemMetrics(win32con.SM_CYMENU)
                    else:
                        menu_bar_height = 0
                    title_bar_height = max(0, full_nonclient_height - menu_bar_height)
                except Exception:
                    title_bar_height = 0
                self._capture_title_bar_height = title_bar_height
                if title_bar_height > 0:
                    self.log_status(f"Title bar detected: {title_bar_height}px — will exclude from analysis (menu bar kept)")

                with mss.mss() as sct:
                    monitor = {
                        "left": x,
                        "top": y,
                        "width": width,
                        "height": height
                    }
                    screenshot = sct.grab(monitor)
                    img_array = np.array(screenshot)

                    # Convert BGRA to BGR (same as capture_screen function)
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_BGRA2BGR)

                    # Crop out the title bar so OCR/detection never sees the
                    # minimize/maximize/close buttons or the window title text.
                    if title_bar_height > 0:
                        img_array = img_array[title_bar_height:, :]

                    # Save for debugging
                    cv2.imwrite("output/raw.png", img_array)

                    # Log image stats for debugging
                    mean_val = np.mean(img_array)
                    self.log_status(f"Captured image mean brightness: {mean_val:.1f}/255")
                    if mean_val < 50:
                        self.log_status("⚠️ Warning: Captured image is very dark!")
                
                self.log_status("Screenshot captured from embedded window")
            else:
                # Fallback: use full screen
                img_array = self.vision_agent.capture_screen()
                self.log_status("Screenshot captured (full screen fallback)")
            
            # Run vision analysis
            self.vision_analysis = self.vision_agent.perceive(img_array)
            
            if self.vision_analysis:
                self.log_status(f"Analysis complete: {len(self.vision_analysis)} elements detected")
                
                # Save results
                self.save_analysis_results()
                
                # Enable generate test button
                self.generate_tests_btn.configure(state="normal")
                self.export_btn.configure(state="normal")
            else:
                self.log_status("No UI elements detected")
            
        except Exception as e:
            self.log_status(f"Analysis failed: {str(e)}")
            messagebox.showerror("Error", f"Analysis failed: {str(e)}")
        
        finally:
            self.analyze_btn.configure(state="normal", text="Analyze UI")
    def save_analysis_results(self):
        """Save analysis results to JSON"""
        try:
            # Use EXE directory for output
            if getattr(sys, 'frozen', False):
                base_dir = os.path.dirname(sys.executable)
            else:
                base_dir = os.path.dirname(os.path.abspath(__file__))
            
            output_dir = os.path.join(base_dir, "output")
            os.makedirs(output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            output_file = os.path.join(output_dir, f"analysis_{timestamp}.json")
            
            # Convert numpy types to native Python types for JSON serialization
            def convert_to_serializable(obj):
                """Recursively convert numpy types to Python native types"""
                import numpy as np
                
                if isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (np.integer, np.int64, np.int32)):
                    return int(obj)
                elif isinstance(obj, (np.floating, np.float64, np.float32)):
                    return float(obj)
                elif isinstance(obj, (np.bool_, bool)):
                    return bool(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                else:
                    return obj
            
            serializable_data = convert_to_serializable(self.vision_analysis)
            
            with open(output_file, 'w') as f:
                json.dump(serializable_data, f, indent=2)
            
            self.log_status(f"Results saved: {output_file}")
            
        except Exception as e:
            self.log_status(f"Could not save results: {str(e)}")
    
    def generate_test_script(self):
        """Generate test script using Planner Agent"""
        if not self.vision_analysis:
            messagebox.showerror("Error", "Please analyze the application first")
            return
        
        # Run in separate thread
        thread = threading.Thread(target=self._generate_tests_thread, daemon=True)
        thread.start()
    
    def _generate_tests_thread(self):
        """Thread function for test generation"""
        try:
            self.log_status("Generating test cases...")
            self.generate_tests_btn.configure(state="disabled", text="Generating...")
            
            # Enrich with RAG if manual is loaded
            if self.rag_system.manual_loaded:
                self.log_status("Enriching with manual context...")
                from rag_system import RAGSystem
                enriched_data = self.rag_system.enrich_perception_data(self.vision_analysis)
            else:
                self.log_status("No manual loaded, using vision data only...")
                enriched_data = self.vision_analysis
            
            # Build planner input
            from rag_system import PlannerContext
            planner_input = PlannerContext.build_planner_input(enriched_data)
            
            # Generate tests
            test_plan = self.planner_agent.receive_perception(planner_input)
            
            if test_plan:
                self.log_status(f"Test plan created successfully!")
                self.log_status(f"   - Test cases: {len(test_plan.get('test_cases', []))}")
                
                # Save test plan - use EXE directory
                if getattr(sys, 'frozen', False):
                    base_dir = os.path.dirname(sys.executable)
                else:
                    base_dir = os.path.dirname(os.path.abspath(__file__))
                
                output_dir = os.path.join(base_dir, "output")
                os.makedirs(output_dir, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_file = os.path.join(output_dir, f"test_plan_{timestamp}.json")
                
                with open(output_file, 'w') as f:
                    json.dump(test_plan, f, indent=2)
                
                self.log_status(f"Test plan saved: {output_file}")
                
                # Store the test plan file for execution
                self.last_test_plan_file = output_file
                self.test_plan = test_plan
                
                # Enable execute button
                self.execute_tests_btn.configure(state="normal")
                
                messagebox.showinfo(
                    "Success",
                    f"Test plan generated successfully!\n\n"
                    f"Test Cases: {len(test_plan.get('test_cases', []))}\n"
                    f"Saved to: {output_file}\n\n"
                    f"Click 'Execute Tests' to run automated tests."
                )
            else:
                self.log_status("Test generation failed")
                
        except Exception as e:
            self.log_status(f"Test generation failed: {str(e)}")
            messagebox.showerror("Error", f"Failed to generate tests: {str(e)}")
        
        finally:
            self.generate_tests_btn.configure(state="normal", text="Generate Tests")
    
    def export_results(self):
        """Export all results"""
        if not self.vision_analysis:
            messagebox.showwarning("Warning", "No results to export")
            return
        
        try:
            folder = filedialog.askdirectory(title="Select Export Folder")
            if folder:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # Convert numpy types to native Python types for JSON serialization
                def convert_to_serializable(obj):
                    """Recursively convert numpy types to Python native types"""
                    import numpy as np
                    
                    if isinstance(obj, dict):
                        return {k: convert_to_serializable(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [convert_to_serializable(item) for item in obj]
                    elif isinstance(obj, (np.integer, np.int64, np.int32)):
                        return int(obj)
                    elif isinstance(obj, (np.floating, np.float64, np.float32)):
                        return float(obj)
                    elif isinstance(obj, (np.bool_, bool)):
                        return bool(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    else:
                        return obj
                
                serializable_data = convert_to_serializable(self.vision_analysis)
                
                # Export analysis
                analysis_file = os.path.join(folder, f"analysis_{timestamp}.json")
                with open(analysis_file, 'w') as f:
                    json.dump(serializable_data, f, indent=2)
                
                self.log_status(f"Exported to: {folder}")
                messagebox.showinfo("Success", f"Results exported to:\n{folder}")
                
        except Exception as e:
            self.log_status(f"Export failed: {str(e)}")
            messagebox.showerror("Error", f"Export failed: {str(e)}")
    
    def execute_tests(self):
        """Execute generated test plan"""
        if not self.last_test_plan_file:
            messagebox.showwarning("Warning", "Please generate tests first")
            return
        
        if not os.path.exists(self.last_test_plan_file):
            messagebox.showerror("Error", "Test plan file not found")
            return
        
        # Run in separate thread
        thread = threading.Thread(target=self._execute_tests_thread, daemon=True)
        thread.start()
    
    def _execute_tests_thread(self):
        """Thread function for test execution"""
        try:
            self.log_status("Starting test execution...")
            self.execute_tests_btn.configure(state="disabled", text="⏳ Executing...")
            
            # Import test executor
            from test_executor import TestExecutor
            
            # Get window rectangle if embedded
            target_window_rect = None
            if self.embedded_hwnd:
                rect = win32gui.GetWindowRect(self.embedded_hwnd)
                x, y, x2, y2 = rect
                # Offset y by the title bar height that was cropped during analysis
                # so that element coordinates (which are relative to the cropped image)
                # map correctly back to screen coordinates when clicking.
                tb = self._capture_title_bar_height
                target_window_rect = (x, y + tb, x2 - x, y2 - y - tb)
                self.log_status(f"Target window: {target_window_rect}")
            
            # Create executor
            executor = TestExecutor()
            
            # Execute test plan
            self.log_status("Executing test cases...")
            report = executor.execute_test_plan(
                self.last_test_plan_file,
                target_window_rect=target_window_rect
            )
            
            # Show results
            passed = report['summary']['passed']
            total = report['summary']['total_tests']
            pass_rate = report['summary']['pass_rate']
            
            self.log_status(f"✅ Execution complete!")
            self.log_status(f"   Passed: {passed}/{total} ({pass_rate:.1f}%)")
            
            # Open HTML report
            html_report = os.path.join(
                report['screenshots_directory'],
                'execution_report.html'
            )
            
            result = messagebox.askyesno(
                "Execution Complete",
                f"Test execution completed!\n\n"
                f"✅ Passed: {passed}/{total}\n"
                f"Pass Rate: {pass_rate:.1f}%\n\n"
                f"Would you like to open the HTML report?"
            )
            
            if result and os.path.exists(html_report):
                import webbrowser
                webbrowser.open(html_report)
            
        except Exception as e:
            self.log_status(f"Execution failed: {str(e)}")
            messagebox.showerror("Error", f"Test execution failed:\n{str(e)}")
            import traceback
            traceback.print_exc()
        
        finally:
            self.execute_tests_btn.configure(state="normal", text="▶ Execute Tests")
    
    def run(self):
        """Run the application main loop"""
        self.app.mainloop()

def main():
    """Main entry point — splash is shown inside VisionAgentGUI before the window appears."""
    app = VisionAgentGUI()
    app.run()

if __name__ == "__main__":
    main()
