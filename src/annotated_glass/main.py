"""
annotated-glass main application module.

Captures images from a laptop camera, sends them to a local VLM via the Ollama
OpenAI-compatible API, draws bounding boxes and labels on detected objects, and
displays the annotated image fullscreen.  Images are retaken every 5 seconds
(configurable).  An exit button sits in the upper-right corner; pressing Escape
also quits.
"""

import argparse
import base64
import io
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox

try:
    import cv2
except ImportError:  # pragma: no cover
    print("Error: opencv-python is required.  Install with: pip install opencv-python")
    sys.exit(1)

try:
    from PIL import Image, ImageTk
except ImportError:  # pragma: no cover
    print("Error: Pillow is required.  Install with: pip install Pillow")
    sys.exit(1)

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    print("Error: openai is required.  Install with: pip install openai")
    sys.exit(1)

from annotated_glass.utils import draw_annotations, extract_json

# Re-export for convenience / backwards compatibility
__all__ = ["AnnotatedGlassApp", "main", "draw_annotations", "extract_json"]

# ---------------------------------------------------------------------------
# Prompt sent to the VLM
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = (
    "You are an object detection assistant. "
    "Analyse the image and identify the most prominent objects. "
    "Return ONLY a valid JSON object – no markdown, no extra text – "
    "with this exact structure:\n"
    '{"objects": [{"label": "object name", "bbox": [x1, y1, x2, y2]}, ...]}\n'
    "where x1, y1, x2, y2 are normalised floating-point coordinates in the "
    "range [0.0, 1.0] with (x1, y1) being the top-left corner and "
    "(x2, y2) the bottom-right corner of the bounding box."
)

_USER_TEXT = (
    "Identify the most prominent objects in this image and return "
    "their bounding boxes as JSON."
)


# ---------------------------------------------------------------------------
# Main application class
# ---------------------------------------------------------------------------

class AnnotatedGlassApp:
    """Fullscreen tkinter application that annotates camera frames with a VLM.

    Parameters
    ----------
    root:
        The tkinter ``Tk`` root window.
    model:
        Ollama model name (e.g. ``"qwen3-vl:8b"``).
    base_url:
        Base URL of the Ollama OpenAI-compatible endpoint.
    camera_index:
        OpenCV camera device index.
    interval:
        Seconds between successive image captures.
    """

    def __init__(
        self,
        root: tk.Tk,
        *,
        model: str = "qwen3-vl:8b",
        base_url: str = "http://localhost:11434/v1",
        camera_index: int = 0,
        interval: float = 5.0,
    ) -> None:
        self.root = root
        self.model = model
        self.interval = interval
        self.client = OpenAI(base_url=base_url, api_key="ollama")

        self._photo_ref = None  # Prevents garbage collection of the PhotoImage
        self.running = True

        self._build_ui()
        self._open_camera(camera_index)

        self._worker = threading.Thread(target=self._capture_loop, daemon=True)
        self._worker.start()

        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.bind("<Escape>", lambda _e: self.quit())

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.root.title("Annotated Glass")
        self.root.attributes("-fullscreen", True)
        self.root.configure(bg="black")

        # Image canvas – fills the entire window
        self.canvas = tk.Canvas(self.root, bg="black", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Exit button – upper-right corner
        self.exit_btn = tk.Button(
            self.root,
            text="✕  Exit",
            command=self.quit,
            bg="#cc0000",
            fg="white",
            activebackground="#ff0000",
            activeforeground="white",
            font=("Arial", 12, "bold"),
            bd=0,
            padx=14,
            pady=7,
            cursor="hand2",
            relief=tk.FLAT,
        )
        self.exit_btn.place(relx=1.0, rely=0.0, anchor="ne", x=-12, y=12)
        self.exit_btn.lift()

        # Status bar – bottom-left corner
        self._status_var = tk.StringVar(value="Initialising…")
        self._status_label = tk.Label(
            self.root,
            textvariable=self._status_var,
            bg="#222222",
            fg="#dddddd",
            font=("Arial", 10),
            padx=8,
            pady=4,
            anchor="w",
        )
        self._status_label.place(relx=0.0, rely=1.0, anchor="sw", x=12, y=-12)
        self._status_label.lift()

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------

    def _open_camera(self, index: int) -> None:
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Camera Error",
                    f"Could not open camera at index {index}.\n"
                    "Check that no other application is using the camera.",
                ),
            )

    # ------------------------------------------------------------------
    # Background worker
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        while self.running:
            t0 = time.monotonic()
            self._capture_and_annotate()
            elapsed = time.monotonic() - t0
            wait = max(0.0, self.interval - elapsed)
            # Sleep in short slices so quit() stays responsive.
            deadline = time.monotonic() + wait
            while self.running and time.monotonic() < deadline:
                time.sleep(0.05)

    def _set_status(self, message: str) -> None:
        if self.running:
            self.root.after(0, self._status_var.set, message)

    def _capture_and_annotate(self) -> None:
        self._set_status("Capturing image…")

        if not self.cap.isOpened():
            self._set_status("Error: camera not available")
            return

        ret, frame = self.cap.read()
        if not ret:
            self._set_status("Error: could not read frame from camera")
            return

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        self._set_status(f"Analysing with {self.model}…")
        try:
            objects = self._call_vlm(image)
            annotated = draw_annotations(image.copy(), objects)
            count = len(objects)
            noun = "object" if count == 1 else "objects"
            self._set_status(
                f"Found {count} {noun}  –  next capture in {self.interval:.0f}s"
            )
        except Exception as exc:  # noqa: BLE001
            annotated = image
            self._set_status(f"VLM error: {exc}")

        if self.running:
            self.root.after(0, self._update_display, annotated)

    # ------------------------------------------------------------------
    # VLM call
    # ------------------------------------------------------------------

    def _call_vlm(self, image: Image.Image) -> list:
        """Send *image* to the VLM and return a list of detected objects."""
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        },
                        {"type": "text", "text": _USER_TEXT},
                    ],
                },
            ],
        )

        print(f"VLM response: {response}")

        content = response.choices[0].message.content or ""
        print(f"VLM content: {content}")
        data = extract_json(content)
        return data.get("objects", [])

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def _update_display(self, image: Image.Image) -> None:
        """Scale *image* to fill the screen and render it on the canvas."""
        w = self.root.winfo_width() or self.root.winfo_screenwidth()
        h = self.root.winfo_height() or self.root.winfo_screenheight()

        img_copy = image.copy()
        img_copy.thumbnail((w, h), Image.LANCZOS)

        photo = ImageTk.PhotoImage(img_copy)
        self.canvas.delete("all")
        self.canvas.create_image(w // 2, h // 2, image=photo, anchor="center")
        self._photo_ref = photo  # Prevent garbage collection

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def quit(self) -> None:
        """Stop the worker, release the camera, and destroy the window."""
        self.running = False
        if hasattr(self, "cap") and self.cap.isOpened():
            self.cap.release()
        try:
            self.root.destroy()
        except tk.TclError:
            pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI arguments and launch the application."""
    parser = argparse.ArgumentParser(
        prog="annotated-glass",
        description=(
            "Annotated Glass – fullscreen VLM-powered camera annotation tool.\n"
            "Requires Ollama (https://ollama.ai/) running locally with a vision model."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", "-m",
        default="qwen3-vl:8b",
        metavar="MODEL",
        help="Ollama model name to use (default: qwen3-vl:8b)",
    )
    parser.add_argument(
        "--base-url", "-u",
        default="http://localhost:11434/v1",
        metavar="URL",
        help="Ollama OpenAI-compatible API base URL (default: http://localhost:11434/v1)",
    )
    parser.add_argument(
        "--camera", "-c",
        type=int,
        default=1,
        metavar="INDEX",
        help="OpenCV camera device index (default: 1)",
    )
    parser.add_argument(
        "--interval", "-i",
        type=float,
        default=5.0,
        metavar="SECONDS",
        help="Seconds between image captures (default: 5)",
    )
    args = parser.parse_args()

    root = tk.Tk()
    AnnotatedGlassApp(
        root,
        model=args.model,
        base_url=args.base_url,
        camera_index=args.camera,
        interval=args.interval,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
