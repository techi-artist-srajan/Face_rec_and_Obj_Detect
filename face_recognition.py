"""
Face Recognition Module using OpenCV YuNet + InsightFace Hybrid
Uses OpenCV YuNet for fast face detection, InsightFace for recognition only when needed.
Optimized with OpenVINO for Intel CPUs.
"""
import os
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional, Any

# Try to import InsightFace with OpenVINO support
try:
    import insightface
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("Warning: InsightFace not available")

from utils import (
    FACES_DIR, EMBEDDINGS_FILE, ensure_directories,
    save_embeddings, load_embeddings, cosine_similarity, get_registered_persons
)


class FaceRecognizer:
    """
    Hybrid face detection and recognition.
    - OpenCV YuNet: Fast face detection (runs on every processed frame)
    - InsightFace: Recognition/embedding extraction (runs only when faces detected)
    - OpenVINO: Intel CPU optimization for InsightFace
    """
    
    def __init__(self, detection_threshold: float = 0.6, recognition_threshold: float = 0.4):
        """
        Initialize the hybrid face recognizer.
        
        Args:
            detection_threshold: Minimum confidence for face detection
            recognition_threshold: Minimum similarity for face recognition
        """
        self.detection_threshold = detection_threshold
        self.recognition_threshold = recognition_threshold
        self.embeddings_db: Dict[str, List[np.ndarray]] = {}
        
        # Initialize OpenCV YuNet for fast face detection
        print("Loading OpenCV YuNet Face Detection (fast)...")
        model_path = "face_detection_yunet_2023mar.onnx"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YuNet model not found at {model_path}. Please download it.")
            
        self.face_detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=(320, 320),  # Will be updated dynamically
            score_threshold=detection_threshold,
            nms_threshold=0.3,
            top_k=5000
        )
        print("OpenCV YuNet loaded successfully!")
        
        # Initialize InsightFace with OpenVINO for recognition
        self.insightface_app = None
        if INSIGHTFACE_AVAILABLE:
            print("Loading InsightFace with OpenVINO optimization...")
            try:
                # Try OpenVINO first, fall back to CPU
                providers = ['OpenVINOExecutionProvider', 'CPUExecutionProvider']
                self.insightface_app = FaceAnalysis(
                    name='buffalo_sc',
                    providers=providers
                )
                self.insightface_app.prepare(ctx_id=0, det_size=(160, 160))  # Even smaller for embedding only
                print("InsightFace loaded with OpenVINO optimization!")
            except Exception as e:
                print(f"OpenVINO not available, falling back to CPU: {e}")
                self.insightface_app = FaceAnalysis(
                    name='buffalo_sc',
                    providers=['CPUExecutionProvider']
                )
                self.insightface_app.prepare(ctx_id=0, det_size=(160, 160))
                print("InsightFace loaded with CPU!")
        
        # Load existing embeddings
        self._load_embeddings()
    
    def _load_embeddings(self):
        """Load embeddings from file."""
        self.embeddings_db = load_embeddings()
        if self.embeddings_db:
            print(f"Loaded embeddings for {len(self.embeddings_db)} persons")
        else:
            print("No existing embeddings found")
    
    def compute_embeddings(self) -> Dict[str, List[np.ndarray]]:
        """
        Compute embeddings for all registered faces using InsightFace.
        
        Returns:
            Dictionary mapping person names to list of embeddings
        """
        if not self.insightface_app:
            print("InsightFace not available for embedding computation")
            return {}
        
        ensure_directories()
        embeddings_db = {}
        
        persons = get_registered_persons()
        if not persons:
            print("No registered persons found in faces folder")
            return embeddings_db
        
        print(f"\nComputing embeddings for {len(persons)} persons...")
        
        for person_name in persons:
            person_dir = os.path.join(FACES_DIR, person_name)
            person_embeddings = []
            
            print(f"\nProcessing: {person_name}")
            
            for filename in os.listdir(person_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    filepath = os.path.join(person_dir, filename)
                    img = cv2.imread(filepath)
                    
                    if img is None:
                        continue
                    
                    # Detect faces and get embeddings
                    faces = self.insightface_app.get(img)
                    
                    if faces:
                        # Take the first (largest) face
                        face = faces[0]
                        if hasattr(face, 'embedding') and face.embedding is not None:
                            person_embeddings.append(face.embedding)
                            print(f"  - {filename}: embedding extracted")
                        else:
                            print(f"  - {filename}: no embedding available")
                    else:
                        print(f"  - {filename}: no face detected")
            
            if person_embeddings:
                embeddings_db[person_name] = person_embeddings
                print(f"  Total embeddings for {person_name}: {len(person_embeddings)}")
            else:
                print(f"  WARNING: No embeddings computed for {person_name}")
        
        # Save embeddings
        save_embeddings(embeddings_db)
        self.embeddings_db = embeddings_db
        
        print(f"\nEmbeddings computed for {len(embeddings_db)} persons")
        return embeddings_db
    
    def recognize_face(self, embedding: np.ndarray) -> Tuple[str, float]:
        """
        Recognize a face by comparing its embedding with known embeddings.
        
        Args:
            embedding: Face embedding to match
            
        Returns:
            Tuple of (person_name, confidence) or ("Unknown", confidence)
        """
        if not self.embeddings_db:
            return "Unknown", 0.0
        
        best_match = "Unknown"
        best_similarity = 0.0
        
        for person_name, embeddings_list in self.embeddings_db.items():
            for known_embedding in embeddings_list:
                similarity = cosine_similarity(embedding, known_embedding)
                if similarity > best_similarity:
                    best_similarity = similarity
                    if similarity >= self.recognition_threshold:
                        best_match = person_name
        
        confidence = max(0, min(100, best_similarity * 100))
        return best_match, confidence
    
    def _extract_face_roi(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], padding: float = 0.2) -> Optional[np.ndarray]:
        """
        Extract face region of interest with padding for better recognition.
        
        Args:
            frame: Input frame
            bbox: Bounding box (x1, y1, x2, y2)
            padding: Padding ratio to add around the face
            
        Returns:
            Cropped face image or None if invalid
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        
        # Add padding
        face_w = x2 - x1
        face_h = y2 - y1
        pad_w = int(face_w * padding)
        pad_h = int(face_h * padding)
        
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        return frame[y1:y2, x1:x2]
    
    def detect_and_recognize(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect faces using OpenCV YuNet (fast) and recognize using InsightFace (when needed).
        
        Args:
            frame: Input image/video frame
            
        Returns:
            List of dictionaries containing:
                - bbox: (x1, y1, x2, y2)
                - name: Person name or "Unknown"
                - confidence: Recognition confidence percentage
                - det_score: Detection confidence
        """
        results = []
        h, w = frame.shape[:2]
        
        # Step 1: Fast detection with YuNet
        # Update input size if needed
        self.face_detector.setInputSize((w, h))
        
        # Detect faces
        # faces output: [x1, y1, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]
        _, faces = self.face_detector.detect(frame)
        
        if faces is None:
            return results
        
        # Step 2: For each detected face, use InsightFace for recognition
        for face in faces:
            # YuNet returns float coordinates, convert to int
            box = face[0:4].astype(int)
            x1, y1, w_box, h_box = box
            x2, y2 = x1 + w_box, y1 + h_box
            
            # Clamp to frame boundaries
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            det_score = face[-1]
            
            # Skip if detection is too low confidence
            if det_score < self.detection_threshold:
                continue
            
            name = "Unknown"
            confidence = 0.0
            
            # Step 3: Recognition using InsightFace (only when we have embeddings)
            if self.insightface_app and self.embeddings_db:
                # Extract face ROI with padding
                face_roi = self._extract_face_roi(frame, (x1, y1, x2, y2), padding=0.3)
                
                if face_roi is not None and face_roi.size > 0:
                    try:
                        # Get embedding from InsightFace
                        # Note: We need to pass detection=False if we just want embedding from crop
                        # But FaceAnalysis.get() expects full image usually.
                        # For efficiency in hybrid mode, we pass the crop.
                        faces_rec = self.insightface_app.get(face_roi)
                        if faces_rec and hasattr(faces_rec[0], 'embedding') and faces_rec[0].embedding is not None:
                            name, confidence = self.recognize_face(faces_rec[0].embedding)
                    except Exception as e:
                        # Fallback or silent fail
                        pass
            
            results.append({
                'bbox': (x1, y1, x2, y2),
                'name': name,
                'confidence': confidence,
                'det_score': float(det_score) * 100
            })
        
        return results
    
    def draw_results(self, frame: np.ndarray, results: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw recognition results on frame.
        
        Args:
            frame: Input frame
            results: Recognition results from detect_and_recognize
            
        Returns:
            Frame with drawn bounding boxes and labels
        """
        for result in results:
            bbox = result['bbox']
            name = result['name']
            confidence = result['confidence']
            
            # Color based on recognition
            if name == "Unknown":
                color = (0, 0, 255)  # Red for unknown
            else:
                color = (0, 255, 0)  # Green for recognized
            
            x1, y1, x2, y2 = bbox
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{name} ({confidence:.1f}%)"
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # Background for label
            y1_label = max(y1, label_size[1] + 10)
            cv2.rectangle(frame, (x1, y1_label - label_size[1] - 10),
                         (x1 + label_size[0] + 10, y1_label + baseline - 5),
                         color, cv2.FILLED)
            
            # Label text
            cv2.putText(frame, label, (x1 + 5, y1_label - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame


def test_recognition():
    """Test face recognition with webcam."""
    recognizer = FaceRecognizer()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("\nPress 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect and recognize faces
        results = recognizer.detect_and_recognize(frame)
        
        # Draw results
        frame = recognizer.draw_results(frame, results)
        
        # Display
        cv2.imshow("Face Recognition", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Face Recognition using OpenCV YuNet + InsightFace")
    parser.add_argument("--compute", action="store_true", 
                       help="Compute embeddings for all registered faces")
    parser.add_argument("--test", action="store_true",
                       help="Test face recognition with webcam")
    args = parser.parse_args()
    
    recognizer = FaceRecognizer()
    
    if args.compute:
        recognizer.compute_embeddings()
    elif args.test:
        test_recognition()
    else:
        print("Usage:")
        print("  python face_recognition.py --compute  # Compute embeddings")
        print("  python face_recognition.py --test     # Test with webcam")
