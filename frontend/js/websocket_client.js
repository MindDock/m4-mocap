/**
 * WebSocket Client for M4 MoCap
 * Handles communication with the Python backend
 */

class MoCapClient {
    constructor(url = null) {
        this.url = url || `ws://${window.location.host}/ws`;
        this.ws = null;
        this.isConnected = false;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 5;
        this.reconnectDelay = 2000;

        // Callbacks
        this.onPoseData = null;
        this.onStatusChange = null;
        this.onError = null;
        this.onPreviewFrame = null;
    }

    connect() {
        return new Promise((resolve, reject) => {
            try {
                this.ws = new WebSocket(this.url);

                this.ws.onopen = () => {
                    console.log('WebSocket connected');
                    this.isConnected = true;
                    this.reconnectAttempts = 0;
                    this.updateStatus('connected');
                    resolve();
                };

                this.ws.onclose = (event) => {
                    console.log('WebSocket closed:', event.code, event.reason);
                    this.isConnected = false;
                    this.updateStatus('disconnected');
                    this.attemptReconnect();
                };

                this.ws.onerror = (error) => {
                    console.error('WebSocket error:', error);
                    if (this.onError) this.onError(error);
                    reject(error);
                };

                this.ws.onmessage = (event) => {
                    this.handleMessage(event.data);
                };

            } catch (error) {
                reject(error);
            }
        });
    }

    handleMessage(data) {
        try {
            const message = JSON.parse(data);

            switch (message.type) {
                case 'pose':
                    if (this.onPoseData) {
                        this.onPoseData({
                            vertices: message.vertices,
                            faces: message.faces,
                            joints: message.joints,
                            keypoints2d: message.keypoints_2d,
                            visibility: message.visibility
                        });
                    }
                    // Handle preview frame if included
                    if (message.preview && this.onPreviewFrame) {
                        this.onPreviewFrame(message.preview);
                    }
                    break;

                case 'no_pose':
                    this.updateStatus('no_pose', message.message);
                    break;

                case 'error':
                    console.error('Server error:', message.message);
                    if (this.onError) this.onError(new Error(message.message));
                    break;

                default:
                    console.log('Unknown message type:', message.type);
            }
        } catch (error) {
            console.error('Error parsing message:', error);
        }
    }

    updateStatus(status, message = '') {
        if (this.onStatusChange) {
            this.onStatusChange(status, message);
        }
    }

    attemptReconnect() {
        if (this.reconnectAttempts >= this.maxReconnectAttempts) {
            console.log('Max reconnection attempts reached');
            this.updateStatus('failed');
            return;
        }

        this.reconnectAttempts++;
        console.log(`Reconnecting... Attempt ${this.reconnectAttempts}`);
        this.updateStatus('reconnecting');

        setTimeout(() => {
            this.connect().catch(() => {});
        }, this.reconnectDelay);
    }

    /**
     * Send a video frame for processing
     * @param {string} base64Image - Base64 encoded image data
     */
    sendFrame(base64Image) {
        if (!this.isConnected) {
            console.warn('Not connected');
            return;
        }

        this.ws.send(JSON.stringify({
            type: 'frame',
            data: base64Image
        }));
    }

    /**
     * Start camera streaming on the server
     * @param {number} cameraId - Camera device ID (default: 0)
     */
    startCamera(cameraId = 0) {
        if (!this.isConnected) {
            console.warn('Not connected');
            return;
        }

        this.ws.send(JSON.stringify({
            type: 'start_camera',
            camera_id: cameraId
        }));
    }

    /**
     * Stop camera streaming
     */
    stopCamera() {
        if (!this.isConnected) {
            console.warn('Not connected');
            return;
        }

        this.ws.send(JSON.stringify({
            type: 'stop_camera'
        }));
    }

    /**
     * Disconnect from server
     */
    disconnect() {
        if (this.ws) {
            this.ws.close();
            this.ws = null;
        }
        this.isConnected = false;
    }
}

/**
 * Utility: Capture frame from video element
 */
function captureVideoFrame(videoElement, quality = 0.8) {
    const canvas = document.createElement('canvas');
    canvas.width = videoElement.videoWidth;
    canvas.height = videoElement.videoHeight;

    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoElement, 0, 0);

    return canvas.toDataURL('image/jpeg', quality);
}

/**
 * Utility: Draw 2D keypoints on canvas
 */
function drawKeypoints(canvas, keypoints, visibility, connections = null) {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw connections first (behind points)
    if (connections) {
        ctx.strokeStyle = 'rgba(79, 140, 255, 0.6)';
        ctx.lineWidth = 2;

        connections.forEach(([i, j]) => {
            if (visibility[i] > 0.5 && visibility[j] > 0.5) {
                ctx.beginPath();
                ctx.moveTo(keypoints[i][0], keypoints[i][1]);
                ctx.lineTo(keypoints[j][0], keypoints[j][1]);
                ctx.stroke();
            }
        });
    }

    // Draw keypoints
    keypoints.forEach((point, i) => {
        if (visibility[i] > 0.5) {
            const alpha = visibility[i];
            ctx.fillStyle = `rgba(74, 222, 128, ${alpha})`;
            ctx.beginPath();
            ctx.arc(point[0], point[1], 4, 0, Math.PI * 2);
            ctx.fill();
        }
    });
}

// MediaPipe pose connections
const POSE_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 7],  // left face
    [0, 4], [4, 5], [5, 6], [6, 8],  // right face
    [9, 10],                          // mouth
    [11, 12],                         // shoulders
    [11, 13], [13, 15],              // left arm
    [12, 14], [14, 16],              // right arm
    [11, 23], [12, 24],              // torso
    [23, 24],                         // hips
    [23, 25], [25, 27],              // left leg
    [24, 26], [26, 28],              // right leg
    [27, 29], [29, 31],              // left foot
    [28, 30], [30, 32],              // right foot
    [15, 17], [15, 19], [15, 21],    // left hand
    [16, 18], [16, 20], [16, 22],    // right hand
];

// Export
window.MoCapClient = MoCapClient;
window.captureVideoFrame = captureVideoFrame;
window.drawKeypoints = drawKeypoints;
window.POSE_CONNECTIONS = POSE_CONNECTIONS;
