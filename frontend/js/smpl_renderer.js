/**
 * SMPL/Body Mesh Renderer using Three.js
 * Optimized for real-time visualization
 */

class SMPLRenderer {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = null;
        this.bodyMesh = null;
        this.skeleton = null;
        this.wireframe = false;
        this.showSkeleton = true;
        this.groundPlane = null;

        // Performance tracking
        this.frameCount = 0;
        this.lastTime = performance.now();
        this.fps = 0;

        this.init();
    }

    init() {
        // Scene
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x12121a);

        // Camera
        const aspect = this.container.clientWidth / this.container.clientHeight;
        this.camera = new THREE.PerspectiveCamera(50, aspect, 0.1, 100);
        this.camera.position.set(0, 1, 3);

        // Renderer
        this.renderer = new THREE.WebGLRenderer({
            antialias: true,
            powerPreference: 'high-performance'
        });
        this.renderer.setSize(this.container.clientWidth, this.container.clientHeight);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        this.container.appendChild(this.renderer.domElement);

        // Controls
        this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
        this.controls.target.set(0, 0.9, 0);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.05;
        this.controls.minDistance = 1;
        this.controls.maxDistance = 10;
        this.controls.update();

        // Lighting
        this.setupLighting();

        // Ground plane
        this.setupGround();

        // Handle resize
        window.addEventListener('resize', () => this.onResize());

        // Start render loop
        this.animate();
    }

    setupLighting() {
        // Ambient light
        const ambient = new THREE.AmbientLight(0x404060, 0.5);
        this.scene.add(ambient);

        // Key light
        const keyLight = new THREE.DirectionalLight(0xffffff, 1);
        keyLight.position.set(2, 3, 2);
        keyLight.castShadow = true;
        keyLight.shadow.mapSize.width = 1024;
        keyLight.shadow.mapSize.height = 1024;
        this.scene.add(keyLight);

        // Fill light
        const fillLight = new THREE.DirectionalLight(0x8888ff, 0.3);
        fillLight.position.set(-2, 1, -1);
        this.scene.add(fillLight);

        // Rim light
        const rimLight = new THREE.DirectionalLight(0xff8844, 0.2);
        rimLight.position.set(0, 1, -3);
        this.scene.add(rimLight);
    }

    setupGround() {
        // Grid helper
        const grid = new THREE.GridHelper(4, 20, 0x2a2a3a, 0x1a1a25);
        this.scene.add(grid);

        // Ground plane for shadows
        const groundGeo = new THREE.PlaneGeometry(10, 10);
        const groundMat = new THREE.ShadowMaterial({ opacity: 0.3 });
        this.groundPlane = new THREE.Mesh(groundGeo, groundMat);
        this.groundPlane.rotation.x = -Math.PI / 2;
        this.groundPlane.position.y = 0;
        this.groundPlane.receiveShadow = true;
        this.scene.add(this.groundPlane);
    }

    updateMesh(vertices, faces) {
        // Validate input
        if (!vertices || !Array.isArray(vertices) || vertices.length === 0) {
            console.warn('Invalid vertices data');
            return;
        }

        // Remove old mesh
        if (this.bodyMesh) {
            this.scene.remove(this.bodyMesh);
            this.bodyMesh.geometry.dispose();
            this.bodyMesh.material.dispose();
        }

        // Create geometry
        const geometry = new THREE.BufferGeometry();

        // Flatten vertices
        const positions = new Float32Array(vertices.flat());
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));

        // Set indices (faces) - generate default if not provided
        if (faces && Array.isArray(faces) && faces.length > 0) {
            const indices = new Uint32Array(faces.flat());
            geometry.setIndex(new THREE.BufferAttribute(indices, 1));
        } else {
            // Generate simple triangles for point cloud visualization
            const numVerts = vertices.length;
            const indices = [];
            for (let i = 0; i < numVerts - 2; i += 3) {
                indices.push(i, i + 1, i + 2);
            }
            if (indices.length > 0) {
                geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(indices), 1));
            }
        }

        // Compute normals
        geometry.computeVertexNormals();

        // Material
        const material = new THREE.MeshStandardMaterial({
            color: 0x4f8cff,
            roughness: 0.5,
            metalness: 0.1,
            wireframe: this.wireframe,
            side: THREE.DoubleSide
        });

        // Create mesh
        this.bodyMesh = new THREE.Mesh(geometry, material);
        this.bodyMesh.castShadow = true;
        this.bodyMesh.receiveShadow = true;

        // Center the mesh (SMPL is usually centered at pelvis)
        // Adjust Y position so feet touch ground
        const bbox = new THREE.Box3().setFromObject(this.bodyMesh);
        const minY = bbox.min.y;
        this.bodyMesh.position.y = -minY;

        this.scene.add(this.bodyMesh);

        // Update vertex count
        document.getElementById('vertexCount').textContent = vertices.length;
    }

    updateSkeleton(joints) {
        // Remove old skeleton
        if (this.skeleton) {
            this.scene.remove(this.skeleton);
        }

        if (!this.showSkeleton) return;

        this.skeleton = new THREE.Group();

        // Joint spheres
        const jointGeo = new THREE.SphereGeometry(0.02, 8, 8);
        const jointMat = new THREE.MeshBasicMaterial({ color: 0x4ade80 });

        joints.forEach((joint, i) => {
            const sphere = new THREE.Mesh(jointGeo, jointMat);
            sphere.position.set(joint[0], joint[1], joint[2]);
            this.skeleton.add(sphere);
        });

        // Bone connections (SMPL skeleton)
        const boneConnections = [
            [0, 1], [0, 2], [0, 3],           // pelvis to legs and spine
            [1, 4], [2, 5], [3, 6],           // upper legs and spine
            [4, 7], [5, 8], [6, 9],           // lower legs and spine
            [7, 10], [8, 11],                 // ankles to feet
            [9, 12], [9, 13], [9, 14],        // spine to neck and collars
            [12, 15],                          // neck to head
            [13, 16], [14, 17],               // collars to shoulders
            [16, 18], [17, 19],               // shoulders to elbows
            [18, 20], [19, 21],               // elbows to wrists
            [20, 22], [21, 23]                // wrists to hands
        ];

        const boneMat = new THREE.LineBasicMaterial({ color: 0x4ade80, linewidth: 2 });

        boneConnections.forEach(([i, j]) => {
            if (i < joints.length && j < joints.length) {
                const points = [
                    new THREE.Vector3(...joints[i]),
                    new THREE.Vector3(...joints[j])
                ];
                const boneGeo = new THREE.BufferGeometry().setFromPoints(points);
                const bone = new THREE.Line(boneGeo, boneMat);
                this.skeleton.add(bone);
            }
        });

        // Adjust skeleton position to match mesh
        if (this.bodyMesh) {
            this.skeleton.position.y = this.bodyMesh.position.y;
        }

        this.scene.add(this.skeleton);
    }

    toggleWireframe() {
        this.wireframe = !this.wireframe;
        if (this.bodyMesh) {
            this.bodyMesh.material.wireframe = this.wireframe;
        }
        return this.wireframe;
    }

    toggleSkeleton() {
        this.showSkeleton = !this.showSkeleton;
        if (this.skeleton) {
            this.skeleton.visible = this.showSkeleton;
        }
        return this.showSkeleton;
    }

    resetView() {
        this.camera.position.set(0, 1, 3);
        this.controls.target.set(0, 0.9, 0);
        this.controls.update();
    }

    exportOBJ() {
        if (!this.bodyMesh) {
            console.warn('No mesh to export');
            return null;
        }

        const exporter = new THREE.OBJExporter();
        const result = exporter.parse(this.bodyMesh);

        // Download file
        const blob = new Blob([result], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'mocap_mesh.obj';
        a.click();
        URL.revokeObjectURL(url);

        return result;
    }

    onResize() {
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;

        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();

        this.renderer.setSize(width, height);
    }

    animate() {
        requestAnimationFrame(() => this.animate());

        // Update controls
        this.controls.update();

        // Render
        this.renderer.render(this.scene, this.camera);

        // FPS counter
        this.frameCount++;
        const now = performance.now();
        if (now - this.lastTime >= 1000) {
            this.fps = this.frameCount;
            this.frameCount = 0;
            this.lastTime = now;
            document.getElementById('fpsCount').textContent = this.fps;
        }
    }

    dispose() {
        // Clean up Three.js resources
        if (this.bodyMesh) {
            this.bodyMesh.geometry.dispose();
            this.bodyMesh.material.dispose();
        }
        this.renderer.dispose();
    }
}

// Export for use in main.js
window.SMPLRenderer = SMPLRenderer;
