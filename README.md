# AutoAnnotation Studio

A PyQt6 desktop annotation studio with **SAM 2** video object tracking and COCO dataset export.

## Requirements

- Windows 10/11
- NVIDIA GPU with CUDA support (PyTorch CUDA 12.8)
- [uv](https://docs.astral.sh/uv/) (installed automatically by `setup.ps1` if missing)

## Setup

Run the setup script to create the `uv` virtual environment, install all dependencies (PyQt6, PyTorch CUDA 12.8, SAM 2, OpenCV), and download the `sam2.1_hiera_base_plus.pt` checkpoint into `models/`:

```powershell
.\setup.ps1
```

## Running the App

Launch the Qt Annotation Studio:

```powershell
.\run.ps1
```

## Project Structure

- `desktop_studio.py` — PyQt6 Annotation Studio main window and controls
- `qt_canvas.py` — Interactive bounding-box canvas and thumbnail timeline model
- `annotation_app.py` — Workspace management, draft/tag state, and COCO assembly
- `pool_annotation.py` — SAM 2 video predictor tracking and COCO validation
- `pyproject.toml` — `uv` project and dependency configuration
- `setup.ps1` — Environment, dependency, and model setup script
- `run.ps1` — Launcher for the Qt application
