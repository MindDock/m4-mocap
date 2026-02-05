"""FastAPI WebSocket Server for Real-time MoCap"""

import asyncio
import json
import base64
import cv2
import numpy as np
from typing import Optional, Dict, Set
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from .pose_detector import PoseDetector
from .smpl_fitter import SMPLFitter, SimplifiedBodyModel


class ConnectionManager:
    """Manage WebSocket connections"""

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)

    async def broadcast(self, message: str):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except:
                disconnected.append(connection)
        for conn in disconnected:
            self.active_connections.discard(conn)


# Global instances
pose_detector: Optional[PoseDetector] = None
smpl_fitter: Optional[SMPLFitter] = None
simplified_model: Optional[SimplifiedBodyModel] = None
connection_manager = ConnectionManager()
video_capture: Optional[cv2.VideoCapture] = None
is_streaming = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize models on startup"""
    global pose_detector, smpl_fitter, simplified_model

    print("Initializing M4 MoCap pipeline...")
    pose_detector = PoseDetector(model_complexity=2)
    simplified_model = SimplifiedBodyModel(resolution=8)

    # Try to load SMPL model
    try:
        # Use absolute path relative to project root
        import os
        project_root = Path(__file__).parent.parent
        model_path = project_root / 'models'
        smpl_fitter = SMPLFitter(model_path=str(model_path), gender='male')
        print("SMPL model loaded successfully")
    except Exception as e:
        print(f"SMPL model not available: {e}")
        print("Using simplified body model")
        smpl_fitter = None

    print("Pipeline ready!")
    yield

    # Cleanup
    global video_capture
    if video_capture is not None:
        video_capture.release()


app = FastAPI(
    title="M4 MoCap",
    description="Real-time Motion Capture for Apple M4",
    lifespan=lifespan
)

# CORS for web client
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
static_path = Path(__file__).parent.parent / "frontend"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


@app.get("/")
async def root():
    """Serve the main web interface"""
    index_path = static_path / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse("<h1>M4 MoCap Server Running</h1><p>Frontend not found</p>")


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "pose_detector": pose_detector is not None,
        "smpl_fitter": smpl_fitter is not None,
        "simplified_model": simplified_model is not None
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time pose streaming"""
    await connection_manager.connect(websocket)
    print(f"Client connected. Total connections: {len(connection_manager.active_connections)}")

    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)

            if message['type'] == 'frame':
                # Decode base64 image
                img_data = base64.b64decode(message['data'].split(',')[1])
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                # Process frame
                result = await process_frame(frame)
                await websocket.send_text(json.dumps(result))

            elif message['type'] == 'start_camera':
                # Start camera streaming
                await start_camera_stream(websocket, message.get('camera_id', 0))

            elif message['type'] == 'stop_camera':
                global is_streaming
                is_streaming = False

    except WebSocketDisconnect:
        connection_manager.disconnect(websocket)
        print(f"Client disconnected. Total connections: {len(connection_manager.active_connections)}")


async def process_frame(frame: np.ndarray) -> Dict:
    """Process a single frame and return mesh data"""
    global pose_detector, smpl_fitter, simplified_model

    # Detect pose
    pose_result = pose_detector.detect(frame)

    if pose_result is None:
        return {
            'type': 'no_pose',
            'message': 'No pose detected'
        }

    # Get SMPL keypoints
    keypoints, confidence = pose_detector.get_smpl_keypoints(pose_result)

    # Fit SMPL or use simplified model
    if smpl_fitter is not None:
        try:
            smpl_output = smpl_fitter.fit(keypoints, confidence, num_iters=5)
            vertices = smpl_output.vertices
            faces = smpl_output.faces
            joints = smpl_output.joints
        except Exception as e:
            print(f"SMPL fitting error: {e}")
            vertices, faces = simplified_model.create_mesh(keypoints)
            joints = keypoints
    else:
        vertices, faces = simplified_model.create_mesh(keypoints)
        joints = keypoints

    # Prepare response
    return {
        'type': 'pose',
        'vertices': vertices.tolist(),
        'faces': faces.tolist(),
        'joints': joints.tolist(),
        'keypoints_2d': pose_result.landmarks_2d.tolist(),
        'visibility': pose_result.visibility.tolist()
    }


async def start_camera_stream(websocket: WebSocket, camera_id: int = 0):
    """Start streaming from camera"""
    global video_capture, is_streaming

    video_capture = cv2.VideoCapture(camera_id)
    if not video_capture.isOpened():
        await websocket.send_text(json.dumps({
            'type': 'error',
            'message': f'Cannot open camera {camera_id}'
        }))
        return

    is_streaming = True
    print(f"Started camera stream from camera {camera_id}")

    try:
        while is_streaming:
            ret, frame = video_capture.read()
            if not ret:
                break

            # Process frame
            result = await process_frame(frame)

            # Also send the frame as preview
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            result['preview'] = f'data:image/jpeg;base64,{frame_base64}'

            await websocket.send_text(json.dumps(result))

            # Control frame rate (~30fps)
            await asyncio.sleep(1/30)

    finally:
        video_capture.release()
        is_streaming = False
        print("Camera stream stopped")


@app.post("/process_video")
async def process_video(file: UploadFile = File(...)):
    """Process an uploaded video file"""
    global pose_detector, smpl_fitter, simplified_model

    # Save uploaded file temporarily
    temp_path = Path(f"/tmp/{file.filename}")
    with open(temp_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # Process video
    cap = cv2.VideoCapture(str(temp_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Cannot open video file")

    results = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pose_result = pose_detector.detect(frame)
        if pose_result is not None:
            keypoints, confidence = pose_detector.get_smpl_keypoints(pose_result)

            if smpl_fitter is not None:
                smpl_output = smpl_fitter.fit(keypoints, confidence, num_iters=30)
                results.append({
                    'frame': frame_count,
                    'vertices': smpl_output.vertices.tolist(),
                    'faces': smpl_output.faces.tolist(),
                    'joints': smpl_output.joints.tolist(),
                    'body_pose': smpl_output.body_pose.tolist()
                })
            else:
                vertices, faces = simplified_model.create_mesh(keypoints)
                results.append({
                    'frame': frame_count,
                    'vertices': vertices.tolist(),
                    'faces': faces.tolist(),
                    'joints': keypoints.tolist()
                })

        frame_count += 1

    cap.release()
    temp_path.unlink()  # Clean up

    return {
        'total_frames': frame_count,
        'processed_frames': len(results),
        'data': results
    }


@app.get("/model_info")
async def model_info():
    """Get information about the loaded models"""
    return {
        'smpl_available': smpl_fitter is not None,
        'simplified_model': simplified_model is not None,
        'smpl_vertices': 6890 if smpl_fitter else 0,
        'smpl_joints': 24
    }


def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the server"""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
