"""
Face Registration Module
Captures face images from camera and stores them for later recognition.
"""
import os
import cv2
import time
from utils import FACES_DIR, ensure_directories


def capture_faces(num_samples: int = 20, delay_between_captures: float = 0.5) -> list:
    """
    Capture face images from webcam.
    
    Args:
        num_samples: Number of face images to capture
        delay_between_captures: Delay in seconds between captures
        
    Returns:
        List of captured face images
    """
    ensure_directories()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return []
    
    # Set camera properties for better quality
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    captured_images = []
    count = 0
    last_capture_time = 0
    
    print(f"\n{'='*50}")
    print("FACE REGISTRATION")
    print(f"{'='*50}")
    print(f"Capturing {num_samples} face samples...")
    print("Please look at the camera and move your head slightly for variety.")
    print("Press 'q' to quit early, 'c' to capture manually.")
    print(f"{'='*50}\n")
    
    # Countdown before starting
    for i in range(3, 0, -1):
        ret, frame = cap.read()
        if ret:
            display_frame = frame.copy()
            cv2.putText(display_frame, f"Starting in {i}...", (200, 250), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.imshow("Face Registration", display_frame)
            cv2.waitKey(1000)
    
    while count < num_samples:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        display_frame = frame.copy()
        current_time = time.time()
        
        # Auto-capture with delay
        if current_time - last_capture_time >= delay_between_captures:
            captured_images.append(frame.copy())
            count += 1
            last_capture_time = current_time
            print(f"Captured {count}/{num_samples}")
        
        # Display progress
        progress_text = f"Captured: {count}/{num_samples}"
        cv2.putText(display_frame, progress_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Show remaining time for next capture
        time_until_next = max(0, delay_between_captures - (current_time - last_capture_time))
        cv2.putText(display_frame, f"Next capture in: {time_until_next:.1f}s", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Draw face detection area guide
        h, w = display_frame.shape[:2]
        cv2.rectangle(display_frame, (w//4, h//4), (3*w//4, 3*h//4), (0, 255, 255), 2)
        cv2.putText(display_frame, "Position face here", (w//4, h//4 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.imshow("Face Registration", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Registration cancelled by user")
            break
        elif key == ord('c'):
            # Manual capture
            captured_images.append(frame.copy())
            count += 1
            last_capture_time = current_time
            print(f"Manually captured {count}/{num_samples}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nTotal images captured: {len(captured_images)}")
    return captured_images


def save_faces(images: list, person_name: str) -> str:
    """
    Save captured face images to person's folder.
    
    Args:
        images: List of face images to save
        person_name: Name of the person
        
    Returns:
        Path to person's folder
    """
    ensure_directories()
    
    # Create person's folder
    person_dir = os.path.join(FACES_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)
    
    # Save images
    for i, img in enumerate(images):
        filename = f"{person_name}_{i+1:03d}.jpg"
        filepath = os.path.join(person_dir, filename)
        cv2.imwrite(filepath, img)
    
    print(f"Saved {len(images)} images to: {person_dir}")
    return person_dir


def register_person(num_samples: int = 20) -> bool:
    """
    Interactive face registration process.
    
    Args:
        num_samples: Number of samples to capture
        
    Returns:
        True if registration successful, False otherwise
    """
    print("\n" + "="*60)
    print("FACE REGISTRATION SYSTEM")
    print("="*60)
    
    # Capture faces
    images = capture_faces(num_samples=num_samples)
    
    if not images:
        print("No images captured. Registration failed.")
        return False
    
    # Get person's name
    print("\n" + "-"*40)
    person_name = input("Enter the person's name: ").strip()
    
    if not person_name:
        print("No name entered. Registration failed.")
        return False
    
    # Clean the name (remove special characters)
    person_name = "".join(c for c in person_name if c.isalnum() or c in (' ', '_', '-'))
    person_name = person_name.replace(' ', '_')
    
    # Save faces
    save_faces(images, person_name)
    
    print("\n" + "="*60)
    print(f"Registration complete for: {person_name}")
    print("Please run 'python face_recognition.py --compute' to update embeddings")
    print("="*60 + "\n")
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Face Registration Tool")
    parser.add_argument("--samples", type=int, default=20, 
                       help="Number of samples to capture (default: 20)")
    args = parser.parse_args()
    
    register_person(num_samples=args.samples)
