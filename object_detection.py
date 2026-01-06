"""
Object Detection Module using YOLOv8
Detects objects in images/video frames.
"""
import cv2
import numpy as np
from typing import List, Dict, Any
from ultralytics import YOLO


class ObjectDetector:
    """Object detection using YOLOv8."""
    
    def __init__(self, model_name: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize the object detector.
        
        Args:
            model_name: YOLOv8 model name (yolov8n.pt, yolov8s.pt, etc.)
            confidence_threshold: Minimum confidence for detection
        """
        self.confidence_threshold = confidence_threshold
        
        print(f"Loading YOLO model: {model_name}")
        self.model = YOLO(model_name)
        print("YOLO model loaded successfully!")
    
    def detect_objects(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect objects in a frame.
        
        Args:
            frame: Input image/video frame
            
        Returns:
            List of dictionaries containing:
                - bbox: (x1, y1, x2, y2)
                - label: Object class name
                - confidence: Detection confidence percentage
        """
        results = []
        
        # Run detection
        detections = self.model(frame, verbose=False)[0]
        
        for detection in detections.boxes:
            confidence = float(detection.conf[0])
            
            # Skip low confidence detections
            if confidence < self.confidence_threshold:
                continue
            
            # Get bounding box
            bbox = detection.xyxy[0].cpu().numpy().astype(int)
            
            # Get class label
            class_id = int(detection.cls[0])
            label = self.model.names[class_id]
            
            results.append({
                'bbox': tuple(bbox),
                'label': label,
                'confidence': confidence * 100
            })
        
        return results
    
    def draw_results(self, frame: np.ndarray, results: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw detection results on frame.
        
        Args:
            frame: Input frame
            results: Detection results from detect_objects
            
        Returns:
            Frame with drawn bounding boxes and labels
        """
        for result in results:
            bbox = result['bbox']
            label = result['label']
            confidence = result['confidence']
            
            x1, y1, x2, y2 = bbox
            
            # Use blue color for objects (to differentiate from face detection)
            color = (255, 165, 0)  # Orange color for objects
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            text = f"{label} ({confidence:.1f}%)"
            label_size, baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            
            # Background for label
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0] + 10, y1),
                         color, cv2.FILLED)
            
            # Label text
            cv2.putText(frame, text, (x1 + 5, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return frame


def test_detection():
    """Test object detection with webcam."""
    detector = ObjectDetector()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("\nPress 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect objects
        results = detector.detect_objects(frame)
        
        # Draw results
        frame = detector.draw_results(frame, results)
        
        # Display
        cv2.imshow("Object Detection", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Object Detection using YOLOv8")
    parser.add_argument("--test", action="store_true",
                       help="Test object detection with webcam")
    args = parser.parse_args()
    
    if args.test:
        test_detection()
    else:
        print("Usage:")
        print("  python object_detection.py --test  # Test with webcam")
