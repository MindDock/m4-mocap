/**
 * M4 MoCap - Main Application
 */

class MoCapApp {
    constructor() {
        // Components
        this.client = null;
        this.renderer = null;

        // DOM elements
        this.videoElement = document.getElementById('videoElement');
        this.overlayCanvas = document.getElementById('overlayCanvas');
        this.previewImage = document.getElementById('previewImage');
        this.startCameraBtn = document.getElementById('startCameraBtn');
        this.stopCameraBtn = document.getElementById('stopCameraBtn');
        this.videoUpload = document.getElementById('videoUpload');
        this.resetViewBtn = document.getElementById('resetViewBtn');
        this.toggleWireframeBtn = document.getElementById('toggleWireframeBtn');
        this.toggleSkeletonBtn = document.getElementById('toggleSkeletonBtn');
        this.exportBtn = document.getElementById('exportBtn');
        this.inputStatus = document.getElementById('inputStatus');
        this.connectionStatus = document.getElementById('connectionStatus');
        this.modelType = document.getElementById('modelType');
        this.poseStatus = document.getElementById('poseStatus');

        // State
        this.isStreaming = false;
        this.useServerCamera = true;  // Use server-side camera processing
        this.localStream = null;
        this.frameInterval = null;

        this.init();
    }

    async init() {
        // Initialize 3D renderer
        this.renderer = new SMPLRenderer('threeContainer');

        // Initialize WebSocket client
        this.client = new MoCapClient();
        this.setupClientCallbacks();

        // Setup UI event listeners
        this.setupEventListeners();

        // Connect to server
        await this.connectToServer();

        // Check model info
        await this.checkModelInfo();
    }

    setupClientCallbacks() {
        this.client.onPoseData = (data) => {
            // Update 3D mesh
            if (data.vertices && data.faces) {
                this.renderer.updateMesh(data.vertices, data.faces);
            }

            // Update skeleton
            if (data.joints) {
                this.renderer.updateSkeleton(data.joints);
            }

            // Draw 2D keypoints overlay
            if (data.keypoints2d && data.visibility) {
                this.overlayCanvas.width = this.videoElement.videoWidth || 640;
                this.overlayCanvas.height = this.videoElement.videoHeight || 480;
                drawKeypoints(this.overlayCanvas, data.keypoints2d, data.visibility, POSE_CONNECTIONS);
            }

            this.poseStatus.textContent = 'Tracking';
            this.poseStatus.style.color = '#4ade80';
        };

        this.client.onPreviewFrame = (base64Image) => {
            // Show server camera preview
            this.previewImage.src = base64Image;
            this.previewImage.style.display = 'block';
            this.videoElement.style.display = 'none';
        };

        this.client.onStatusChange = (status, message) => {
            this.updateConnectionStatus(status);

            if (status === 'no_pose') {
                this.poseStatus.textContent = 'No pose detected';
                this.poseStatus.style.color = '#fbbf24';
            }
        };

        this.client.onError = (error) => {
            console.error('Client error:', error);
            this.inputStatus.textContent = `Error: ${error.message}`;
        };
    }

    setupEventListeners() {
        // Camera controls
        this.startCameraBtn.addEventListener('click', () => this.startCamera());
        this.stopCameraBtn.addEventListener('click', () => this.stopCamera());

        // Video upload
        this.videoUpload.addEventListener('change', (e) => this.handleVideoUpload(e));

        // 3D view controls
        this.resetViewBtn.addEventListener('click', () => this.renderer.resetView());

        this.toggleWireframeBtn.addEventListener('click', () => {
            const isWireframe = this.renderer.toggleWireframe();
            this.toggleWireframeBtn.classList.toggle('active', isWireframe);
        });

        this.toggleSkeletonBtn.addEventListener('click', () => {
            const showSkeleton = this.renderer.toggleSkeleton();
            this.toggleSkeletonBtn.classList.toggle('active', showSkeleton);
        });

        this.exportBtn.addEventListener('click', () => this.renderer.exportOBJ());
    }

    async connectToServer() {
        this.updateConnectionStatus('connecting');
        this.inputStatus.textContent = 'Connecting to server...';

        try {
            await this.client.connect();
            this.inputStatus.textContent = 'Connected. Ready to start.';
        } catch (error) {
            this.inputStatus.textContent = 'Failed to connect. Please check server.';
            console.error('Connection failed:', error);
        }
    }

    updateConnectionStatus(status) {
        const statusEl = this.connectionStatus;
        const textEl = statusEl.querySelector('.text');

        statusEl.classList.remove('connected');

        switch (status) {
            case 'connected':
                statusEl.classList.add('connected');
                textEl.textContent = 'Connected';
                break;
            case 'disconnected':
                textEl.textContent = 'Disconnected';
                break;
            case 'connecting':
            case 'reconnecting':
                textEl.textContent = 'Connecting...';
                break;
            case 'failed':
                textEl.textContent = 'Connection Failed';
                break;
        }
    }

    async checkModelInfo() {
        try {
            const response = await fetch('/model_info');
            const info = await response.json();

            if (info.smpl_available) {
                this.modelType.textContent = `SMPL (${info.smpl_vertices} vertices)`;
            } else {
                this.modelType.textContent = 'Simplified Model';
            }
        } catch (error) {
            this.modelType.textContent = 'Unknown';
        }
    }

    async startCamera() {
        if (this.isStreaming) return;

        this.startCameraBtn.disabled = true;
        this.stopCameraBtn.disabled = false;
        this.inputStatus.textContent = 'Starting camera...';

        if (this.useServerCamera) {
            // Use server-side camera (recommended for performance)
            // Camera ID: 0 = built-in, 1 = external (adjust as needed)
            this.client.startCamera(1);
            this.isStreaming = true;
            this.inputStatus.textContent = 'Camera streaming (server-side)';
        } else {
            // Use browser camera with client-side frame capture
            try {
                this.localStream = await navigator.mediaDevices.getUserMedia({
                    video: { width: 640, height: 480, facingMode: 'user' }
                });

                this.videoElement.srcObject = this.localStream;
                this.videoElement.style.display = 'block';
                this.previewImage.style.display = 'none';

                await this.videoElement.play();

                // Start sending frames
                this.isStreaming = true;
                this.frameInterval = setInterval(() => {
                    if (this.isStreaming && this.client.isConnected) {
                        const frame = captureVideoFrame(this.videoElement, 0.7);
                        this.client.sendFrame(frame);
                    }
                }, 1000 / 30);  // 30 FPS

                this.inputStatus.textContent = 'Camera streaming (client-side)';
            } catch (error) {
                console.error('Camera error:', error);
                this.inputStatus.textContent = `Camera error: ${error.message}`;
                this.startCameraBtn.disabled = false;
                this.stopCameraBtn.disabled = true;
            }
        }
    }

    stopCamera() {
        this.isStreaming = false;

        if (this.useServerCamera) {
            this.client.stopCamera();
        } else {
            // Stop local camera
            if (this.frameInterval) {
                clearInterval(this.frameInterval);
                this.frameInterval = null;
            }

            if (this.localStream) {
                this.localStream.getTracks().forEach(track => track.stop());
                this.localStream = null;
            }

            this.videoElement.srcObject = null;
        }

        this.startCameraBtn.disabled = false;
        this.stopCameraBtn.disabled = true;
        this.inputStatus.textContent = 'Camera stopped';
        this.poseStatus.textContent = 'No pose';
        this.poseStatus.style.color = '';

        // Clear overlay
        const ctx = this.overlayCanvas.getContext('2d');
        ctx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
    }

    async handleVideoUpload(event) {
        const file = event.target.files[0];
        if (!file) return;

        this.inputStatus.textContent = 'Processing video...';

        // Create form data
        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/process_video', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();
            this.inputStatus.textContent = `Processed ${result.processed_frames}/${result.total_frames} frames`;

            // Play back the animation
            if (result.data && result.data.length > 0) {
                this.playAnimation(result.data);
            }
        } catch (error) {
            console.error('Upload error:', error);
            this.inputStatus.textContent = `Upload error: ${error.message}`;
        }

        // Clear input
        event.target.value = '';
    }

    playAnimation(frames, fps = 30) {
        let frameIndex = 0;

        // Cache faces from first frame (they're usually consistent)
        if (frames.length > 0 && frames[0].faces) {
            this.currentFaces = frames[0].faces;
        }

        const animate = () => {
            if (frameIndex >= frames.length) {
                frameIndex = 0;  // Loop
            }

            const frame = frames[frameIndex];

            if (frame.vertices) {
                // Use frame's faces or cached faces
                const faces = frame.faces || this.currentFaces;
                this.renderer.updateMesh(frame.vertices, faces);
            }

            if (frame.joints) {
                this.renderer.updateSkeleton(frame.joints);
            }

            frameIndex++;
            this.poseStatus.textContent = `Frame ${frameIndex}/${frames.length}`;

            if (this.isPlaying) {
                setTimeout(animate, 1000 / fps);
            }
        };

        this.isPlaying = true;
        animate();
    }

    stopAnimation() {
        this.isPlaying = false;
    }
}

// Start app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.app = new MoCapApp();
});
