# M4 MoCap

Real-time human motion capture and 3D body mesh generation for Apple Silicon (M4).

A lightweight alternative to GPU-heavy solutions like EasyMocap, designed to run entirely on Mac with M4 chip.

## Features

- **Real-time pose detection** using MediaPipe
- **3D body mesh generation** with SMPL model (or simplified fallback)
- **Web-based 3D visualization** with Three.js
- **Apple Metal (MPS) acceleration** for PyTorch operations
- **WebSocket streaming** for real-time updates
- **Export to OBJ** for use in other 3D software

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Video Input    │────▶│  Python Backend  │────▶│  Web Frontend   │
│  (Camera/File)  │     │                  │     │                 │
└─────────────────┘     │  ┌────────────┐  │     │  ┌───────────┐  │
                        │  │ MediaPipe  │  │     │  │ Three.js  │  │
                        │  │ Pose Det.  │  │     │  │ Renderer  │  │
                        │  └─────┬──────┘  │     │  └───────────┘  │
                        │        │         │     │                 │
                        │  ┌─────▼──────┐  │     └─────────────────┘
                        │  │ SMPL Fit   │  │
                        │  │ (MPS/CPU)  │  │
                        │  └────────────┘  │
                        └──────────────────┘
```

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.9+
- Camera (built-in or external) for live capture

## Installation

### 1. Create virtual environment

```bash
cd m4-mocap
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Download SMPL model

For full SMPL body mesh:

1. Register at https://smpl.is.tue.mpg.de/
2. Download SMPL model files
3. Place in `models/smpl/` directory:
   ```
   models/smpl/
   ├── SMPL_NEUTRAL.pkl
   ├── SMPL_MALE.pkl
   └── SMPL_FEMALE.pkl
   ```

Without SMPL files, the app uses a simplified geometric body model.

## Usage

### Start the server

```bash
python run.py
```

Or with options:

```bash
python run.py --host 0.0.0.0 --port 8000 --reload
```

### Open the web interface

Navigate to http://localhost:8000 in your browser.

### Controls

1. **Start Camera** - Begin real-time motion capture
2. **Upload Video** - Process a video file
3. **Reset View** - Reset 3D camera position
4. **Wireframe** - Toggle wireframe display
5. **Skeleton** - Toggle skeleton overlay
6. **Export OBJ** - Download current mesh as .obj file

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/ws` | WebSocket | Real-time pose streaming |
| `/process_video` | POST | Process uploaded video |
| `/health` | GET | Health check |
| `/model_info` | GET | Model information |

## WebSocket Protocol

### Client → Server

```json
// Send frame for processing
{"type": "frame", "data": "data:image/jpeg;base64,..."}

// Start server camera
{"type": "start_camera", "camera_id": 0}

// Stop camera
{"type": "stop_camera"}
```

### Server → Client

```json
{
  "type": "pose",
  "vertices": [[x, y, z], ...],
  "faces": [[i, j, k], ...],
  "joints": [[x, y, z], ...],
  "keypoints_2d": [[x, y], ...],
  "visibility": [0.9, 0.8, ...],
  "preview": "data:image/jpeg;base64,..."
}
```

## Performance Tips

1. **Use server-side camera** (default) for better performance
2. **Lower MediaPipe complexity** if needed:
   ```python
   PoseDetector(model_complexity=1)  # 0, 1, or 2
   ```
3. **Reduce SMPL iterations** for faster (less accurate) fitting:
   ```python
   smpl_fitter.fit(keypoints, confidence, num_iters=30)
   ```

## Comparison with EasyMocap

| Feature | EasyMocap | M4 MoCap |
|---------|-----------|----------|
| GPU Required | NVIDIA CUDA | No (Apple MPS optional) |
| Multi-view | Yes | Single view |
| Model | SMPL/SMPL-X | SMPL (or simplified) |
| Real-time | Depends | Yes |
| Web UI | No | Yes |
| Platform | Linux (CUDA) | macOS (Apple Silicon) |

## Project Structure

```
m4-mocap/
├── backend/
│   ├── __init__.py
│   ├── pose_detector.py    # MediaPipe integration
│   ├── smpl_fitter.py      # SMPL model fitting
│   └── server.py           # FastAPI server
├── frontend/
│   ├── index.html          # Web interface
│   ├── css/style.css       # Styles
│   └── js/
│       ├── main.js         # App logic
│       ├── smpl_renderer.js # Three.js renderer
│       └── websocket_client.js
├── models/                  # SMPL model files
├── requirements.txt
├── run.py                   # Entry point
└── README.md
```

## Troubleshooting

### "MPS not available"

Your Mac may not support Metal Performance Shaders. The app will fall back to CPU.

### "SMPL model not found"

This is normal. The app works without SMPL using a simplified body model. Download SMPL for higher quality meshes.

### Camera not working

1. Check camera permissions in System Preferences
2. Try a different `camera_id` (0, 1, 2...)
3. Use "Upload Video" as alternative

### WebSocket connection failed

1. Check if server is running
2. Try refreshing the page
3. Check browser console for errors

## License

MIT License - feel free to use for personal and commercial projects.

## Credits

- [MediaPipe](https://mediapipe.dev/) - Pose detection
- [SMPL](https://smpl.is.tue.mpg.de/) - Body model
- [Three.js](https://threejs.org/) - 3D rendering
- [FastAPI](https://fastapi.tiangolo.com/) - Web framework
