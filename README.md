# Neon Hand Strings

A Python webcam effect inspired by the Instagram reel: MediaPipe tracks two
hands, then OpenCV draws glowing animated strings between matching fingertips.

## Setup

Python 3.10 or 3.11 is recommended.

The MediaPipe version is pinned because newer `0.10.x` releases removed the
lightweight webcam API this project uses.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Hold both hands in front of the camera with the palms visible and separated.
Good, even lighting gives the most stable tracking.

## Controls

- `Q` or `Esc`: quit
- `C`: change neon palette
- `T`: toggle motion trails
- `H`: toggle the status display
- `S`: save a frame in `snapshots/`

If the wrong camera opens, run `python app.py --camera 1`.

## Demo mode

You can test the renderer without a webcam or MediaPipe:

```powershell
python app.py --demo
```

To render one preview image without opening a window:

```powershell
python app.py --demo --headless --frames 2 --output preview.jpg
```
