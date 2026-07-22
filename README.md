# annotated-glass

A VLM-powered fullscreen camera annotation GUI.  The tool captures images from
your laptop's built-in camera, sends them to a local
[Vision Language Model](https://ollama.ai/) running in Ollama, and displays the
annotated image — with bounding boxes and labels — fullscreen on your screen.
Images are retaken every 5 seconds.

## Features

- Captures frames from the laptop camera every 5 seconds (configurable)
- Sends images to a local VLM through the Ollama OpenAI-compatible API
- Parses the JSON response containing bounding boxes and labels
- Draws labelled bounding boxes on the image
- Displays the annotated image in fullscreen
- **Exit** button in the upper-right corner (or press **Escape**)
- Status bar showing what the application is currently doing
- Permissively licensed dependencies only (Apache-2.0 / MIT / BSD / PSF)

## Requirements

| Requirement | Notes |
|---|---|
| Python ≥ 3.8 | Tested on 3.10+ |
| [Ollama](https://ollama.ai/download) | Must be running locally |
| A vision model in Ollama | e.g. `gemma4:e4b`, `llava:13b`, `moondream` |
| A webcam / built-in camera | OpenCV device index 0 by default |

## Installation

```bash
pip install annotated-glass
```

## Quick start

1. **Install and start Ollama** – https://ollama.ai/download

2. **Pull a vision model**

   ```bash
   ollama pull llava
   ```

3. **Run annotated-glass**

   ```bash
   annotated-glass
   ```

   Or via Python:

   ```bash
   python -m annotated_glass
   ```

## CLI options

```
usage: annotated-glass [-h] [--model MODEL] [--base-url URL]
                       [--camera INDEX] [--interval SECONDS]

options:
  -h, --help               show this help message and exit
  --model, -m MODEL        Ollama model name (default: llava)
  --base-url, -u URL       Ollama API base URL
                           (default: http://localhost:11434/v1)
  --camera, -c INDEX       OpenCV camera device index (default: 0)
  --interval, -i SECONDS   Seconds between captures (default: 5)
```

### Examples

```bash
# Use a larger model for better accuracy
annotated-glass --model llava:13b

# Use a second camera
annotated-glass --camera 1

# Ollama running on another machine
annotated-glass --base-url http://192.168.1.100:11434/v1

# Capture every 10 seconds
annotated-glass --interval 10
```

## Keyboard shortcuts

| Key | Action |
|---|---|
| **Escape** | Quit |

## Dependencies

All dependencies use permissive open-source licences.

| Package | Licence |
|---|---|
| [opencv-python](https://pypi.org/project/opencv-python/) | Apache-2.0 |
| [Pillow](https://pypi.org/project/Pillow/) | HPND (MIT-like) |
| [openai](https://pypi.org/project/openai/) | Apache-2.0 |
| [numpy](https://pypi.org/project/numpy/) | BSD-3-Clause |

`tkinter` is part of the Python standard library (PSF licence).

## How it works

```
Camera frame
    │
    ▼
Base-64 JPEG
    │
    ▼  (OpenAI-compatible API → Ollama)
VLM response: {"objects": [{"label": "...", "bbox": [x1,y1,x2,y2]}, ...]}
    │
    ▼
Draw bounding boxes + labels (Pillow)
    │
    ▼
Display fullscreen (tkinter)
```

Bounding box coordinates returned by the model are expected to be normalised
floats in `[0, 1]`.  If the model returns pixel coordinates instead, the
application converts them automatically.

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

## Licence

MIT
