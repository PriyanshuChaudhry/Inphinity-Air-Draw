# ✏️ Inphinity Air Draw

Real-time air drawing application using **Python**, **OpenCV**, and **MediaPipe**.  
Draw in the air with your index finger — your webcam tracks your hand and renders strokes on screen.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)

---

## 🎯 Features

| Feature | Description |
|---------|-------------|
| ✋ Hand Tracking | MediaPipe detects 21 hand landmarks in real time |
| ☝️ Index-Finger Drawing | Draw when only the index finger is raised |
| ✋ Gesture Pause | Raise multiple fingers to stop drawing (move without a trail) |
| 🎨 Colour Palette | On-screen buttons — Red, Green, Blue, Yellow, White |
| 🧹 Clear Canvas | Hover over the CLEAR button to erase everything |
| 🔄 Smoothing | Exponential moving average interpolation for smooth lines |
| 📊 FPS Counter | Live frames-per-second display |

---

## 🚀 Quick Start

### 1. Clone / Download
```bash
git clone <your-repo-url>
cd "Inphinity Air Draw"
```

### 2. Install dependencies
```bash
py -3.10 -m pip install opencv-python mediapipe numpy
```

### 3. Download the hand landmarker model (one-time)
```bash
py -3.10 -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task', 'hand_landmarker.task')"
```

### 4. Run
```bash
py -3.10 air_draw.py
```

> Press **`q`** or **ESC** to quit.

---

## 🎮 How to Use

1. **Hold up your index finger only** → starts drawing.
2. **Raise more fingers** → stops drawing (the cursor moves without a trail).
3. **Hover your index finger over a colour button** at the top → switches drawing colour.
4. **Hover over CLEAR** → erases all strokes.

---

## 🏗️ Project Structure

```
Inphinity Air Draw/
├── air_draw.py              # Main application
├── hand_landmarker.task     # MediaPipe model (downloaded)
├── requirements.txt         # Python dependencies
└── README.md                # You are here
```

---

## ⚙️ Configuration

Edit the constants at the top of `air_draw.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `CANVAS_WIDTH` | 1280 | Requested webcam width |
| `CANVAS_HEIGHT` | 720 | Requested webcam height |
| `LINE_THICKNESS` | 4 | Stroke width in pixels |
| `SMOOTHING_FACTOR` | 0.45 | 0 = no smoothing, 1 = max lag |
| `COLOURS` | 5 presets | BGR colour dict — add your own! |

---

## 📄 License

MIT — use it however you like.


## Connect with Me
💼 LinkedIn: https://www.linkedin.com/in/priyanshu-chaudhary-1b7593255/
💻 GitHub: https://github.com/PriyanshuChaudhry
📺 YouTube: https://www.youtube.com/@theinphinitymind


🔥 Built with passion by <b> Priyanshu Chaudhary 