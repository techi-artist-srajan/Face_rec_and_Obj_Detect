"""
Flask Web Application for Face Recognition and Object Detection
Provides live camera feed with real-time detection and recognition.
Optimized with threading for parallel detection.
"""
import os
import cv2
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from flask import Flask, render_template, Response, jsonify, request
from face_recognition import FaceRecognizer
from object_detection import ObjectDetector
from utils import ensure_directories, FACES_DIR, get_registered_persons

app = Flask(__name__)

# Global variables
camera = None
camera_lock = threading.Lock()
face_recognizer = None
object_detector = None
is_registering = False
registration_images = []
registration_target = 20


def get_camera():
    """Get or create camera instance with retry logic."""
    global camera
    if camera is None or not camera.isOpened():
        # Try to open camera with different backends
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            camera = cv2.VideoCapture(0, backend)
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for less latency
                print(f"Camera opened successfully with backend {backend}")
                break
        else:
            print("Warning: Could not open camera with any backend")
    return camera


def create_error_frame(message="Camera not available"):
    """Create an error frame to display when camera fails."""
    import numpy as np
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (40, 40, 40)  # Dark gray background
    
    # Draw error message
    cv2.putText(frame, message, (100, 220), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(frame, "Please check camera connection", (80, 260), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    return frame


def init_models():
    """Initialize ML models."""
    global face_recognizer, object_detector
    print("Initializing models...")
    face_recognizer = FaceRecognizer()
    object_detector = ObjectDetector(model_name="yolov8n.pt")
    print("Models initialized!")


def generate_frames():
    """Generate frames for video streaming with performance optimizations."""
    global is_registering, registration_images, camera
    
    last_capture_time = 0
    capture_delay = 0.5
    frame_count = 0
    
    # Cache for detection results (for smooth playback between processed frames)
    cached_face_results = []
    cached_object_results = []
    
    # Downscale factor for processing (0.85 = 85%)
    DOWNSCALE_FACTOR = 0.85
    # Process every Nth frame (5 = process 1 frame, skip 4)
    PROCESS_EVERY_N_FRAMES = 5
    
    # Create a persistent ThreadPoolExecutor
    executor = ThreadPoolExecutor(max_workers=2)
    
    try:
        while True:
            cam = get_camera()
            
            # Check if camera is available
            if cam is None or not cam.isOpened():
                frame = create_error_frame("Camera not available")
                ret, buffer = cv2.imencode('.jpg', frame)
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                time.sleep(1)  # Wait before retrying
                camera = None  # Force camera reconnection
                continue
            
            with camera_lock:
                success, frame = cam.read()
            
            if not success or frame is None:
                frame = create_error_frame("Failed to read frame")
                ret, buffer = cv2.imencode('.jpg', frame)
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                time.sleep(0.1)
                continue
            
            frame_count += 1
            
            # Handle registration mode
            if is_registering:
                current_time = time.time()
                display_frame = frame.copy()
                
                # Auto-capture during registration
                if current_time - last_capture_time >= capture_delay and len(registration_images) < registration_target:
                    registration_images.append(frame.copy())
                    last_capture_time = current_time
                
                # Draw registration UI
                h, w = display_frame.shape[:2]
                cv2.rectangle(display_frame, (w//4, h//4), (3*w//4, 3*h//4), (0, 255, 255), 2)
                
                progress = len(registration_images)
                cv2.putText(display_frame, f"Registering: {progress}/{registration_target}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(display_frame, "Position face in the box", 
                           (w//4, h//4 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                if progress >= registration_target:
                    is_registering = False
                
                frame = display_frame
            else:
                # Normal detection mode - process every Nth frame for performance
                if face_recognizer and object_detector and frame_count % PROCESS_EVERY_N_FRAMES == 0:
                    try:
                        # Downscale frame for faster processing
                        h, w = frame.shape[:2]
                        new_w = int(w * DOWNSCALE_FACTOR)
                        new_h = int(h * DOWNSCALE_FACTOR)
                        small_frame = cv2.resize(frame, (new_w, new_h))
                        
                        # Run face and object detection in PARALLEL using threading
                        scale_factor = 1.0 / DOWNSCALE_FACTOR
                        
                        def run_face_detection():
                            """Run face detection and scale results."""
                            results = face_recognizer.detect_and_recognize(small_frame)
                            for result in results:
                                bbox = result['bbox']
                                result['bbox'] = (
                                    int(bbox[0] * scale_factor),
                                    int(bbox[1] * scale_factor),
                                    int(bbox[2] * scale_factor),
                                    int(bbox[3] * scale_factor)
                                )
                            return results
                        
                        def run_object_detection():
                            """Run object detection and scale results."""
                            results = object_detector.detect_objects(small_frame)
                            for result in results:
                                if 'bbox' in result:
                                    bbox = result['bbox']
                                    result['bbox'] = (
                                        int(bbox[0] * scale_factor),
                                        int(bbox[1] * scale_factor),
                                        int(bbox[2] * scale_factor),
                                        int(bbox[3] * scale_factor)
                                    )
                            return results
                        
                        # Execute both detections in parallel threads
                        face_future = executor.submit(run_face_detection)
                        object_future = executor.submit(run_object_detection)
                        
                        # Wait for both to complete and get results
                        cached_face_results = face_future.result()
                        cached_object_results = object_future.result()
                        
                    except Exception as e:
                        print(f"Detection error: {e}")
                
                # Draw cached results on every frame for smooth playback
                if cached_face_results:
                    frame = face_recognizer.draw_results(frame, cached_face_results)
                if cached_object_results:
                    frame = object_detector.draw_results(frame, cached_object_results)
        
            # Add timestamp
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, timestamp, (frame.shape[1] - 200, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ret:
                continue
                
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    finally:
        executor.shutdown(wait=False)
        



@app.route('/')
def index():
    """Main dashboard page."""
    persons = get_registered_persons()
    return render_template('index.html', registered_persons=persons)


@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/register/start', methods=['POST'])
def start_registration():
    """Start face registration."""
    global is_registering, registration_images
    
    if is_registering:
        return jsonify({'error': 'Registration already in progress'}), 400
    
    registration_images = []
    is_registering = True
    
    return jsonify({'status': 'started', 'target': registration_target})


@app.route('/api/register/status')
def registration_status():
    """Get registration status."""
    global is_registering, registration_images
    
    return jsonify({
        'is_registering': is_registering,
        'captured': len(registration_images),
        'target': registration_target,
        'complete': len(registration_images) >= registration_target
    })


@app.route('/api/register/save', methods=['POST'])
def save_registration():
    """Save captured faces with name."""
    global registration_images, is_registering
    
    data = request.get_json()
    name = data.get('name', '').strip()
    
    if not name:
        return jsonify({'error': 'Name is required'}), 400
    
    if not registration_images:
        return jsonify({'error': 'No images captured'}), 400
    
    # Clean name
    name = "".join(c for c in name if c.isalnum() or c in (' ', '_', '-'))
    name = name.replace(' ', '_')
    
    # Save images
    ensure_directories()
    person_dir = os.path.join(FACES_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    
    for i, img in enumerate(registration_images):
        filename = f"{name}_{i+1:03d}.jpg"
        filepath = os.path.join(person_dir, filename)
        cv2.imwrite(filepath, img)
    
    saved_count = len(registration_images)
    registration_images = []
    is_registering = False
    
    # Recompute embeddings
    if face_recognizer:
        face_recognizer.compute_embeddings()
    
    return jsonify({
        'status': 'saved',
        'name': name,
        'images_saved': saved_count
    })


@app.route('/api/register/cancel', methods=['POST'])
def cancel_registration():
    """Cancel ongoing registration."""
    global is_registering, registration_images
    
    is_registering = False
    registration_images = []
    
    return jsonify({'status': 'cancelled'})


@app.route('/api/persons')
def list_persons():
    """List all registered persons."""
    persons = get_registered_persons()
    return jsonify({'persons': persons})


@app.route('/api/recompute_embeddings', methods=['POST'])
def recompute_embeddings():
    """Recompute face embeddings."""
    if face_recognizer:
        face_recognizer.compute_embeddings()
        return jsonify({'status': 'success'})
    return jsonify({'error': 'Face recognizer not initialized'}), 500


if __name__ == '__main__':
    # Initialize models before starting server
    init_models()
    
    print("\n" + "="*60)
    print("Face Recognition & Object Detection Server")
    print("="*60)
    print("Open http://localhost:5000 in your browser")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
