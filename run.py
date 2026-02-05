#!/usr/bin/env python3
"""
M4 MoCap - Main Entry Point
Real-time Motion Capture for Apple M4

Usage:
    python run.py [--host HOST] [--port PORT] [--reload]
"""

import argparse
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))


def check_dependencies():
    """Check if required packages are installed"""
    missing = []

    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        if torch.backends.mps.is_available():
            print("  MPS (Metal): Available")
        else:
            print("  MPS (Metal): Not available (will use CPU)")
    except ImportError:
        missing.append('torch')

    try:
        import mediapipe
        print(f"MediaPipe: {mediapipe.__version__}")
    except ImportError:
        missing.append('mediapipe')

    try:
        import cv2
        print(f"OpenCV: {cv2.__version__}")
    except ImportError:
        missing.append('opencv-python')

    try:
        import fastapi
        print(f"FastAPI: {fastapi.__version__}")
    except ImportError:
        missing.append('fastapi')

    try:
        import uvicorn
        print(f"Uvicorn: {uvicorn.__version__}")
    except ImportError:
        missing.append('uvicorn')

    try:
        import smplx
        print(f"SMPL-X: Available")
    except ImportError:
        print("SMPL-X: Not available (will use simplified model)")

    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False

    return True


def check_smpl_model():
    """Check if SMPL model files exist"""
    model_path = Path(__file__).parent / "models" / "smpl"

    if not model_path.exists():
        print(f"\nSMPL model not found at: {model_path}")
        print("To use full SMPL model, download from:")
        print("  https://smpl.is.tue.mpg.de/")
        print("And place files in the 'models/smpl' directory.")
        print("\nThe app will use a simplified body model instead.\n")
        return False

    return True


def main():
    parser = argparse.ArgumentParser(description="M4 MoCap Server")
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8000, help='Port to bind to')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    parser.add_argument('--check', action='store_true', help='Check dependencies only')

    args = parser.parse_args()

    print("=" * 50)
    print("M4 MoCap - Real-time Motion Capture")
    print("=" * 50)
    print()

    # Check dependencies
    print("Checking dependencies...")
    if not check_dependencies():
        sys.exit(1)

    print()
    check_smpl_model()

    if args.check:
        print("Dependency check complete.")
        sys.exit(0)

    # Run server
    print("=" * 50)
    print(f"Starting server at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop")
    print("=" * 50)

    import uvicorn
    uvicorn.run(
        "backend.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == "__main__":
    main()
