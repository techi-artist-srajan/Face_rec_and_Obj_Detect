"""
Utility functions for the face recognition application.
"""
import os
import pickle
import numpy as np
from typing import List, Tuple, Dict, Any

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, "faces")
EMBEDDINGS_DIR = os.path.join(BASE_DIR, "embeddings")
EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_DIR, "embeddings.pkl")


def ensure_directories():
    """Create necessary directories if they don't exist."""
    os.makedirs(FACES_DIR, exist_ok=True)
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)


def get_registered_persons() -> List[str]:
    """Get list of all registered person names."""
    ensure_directories()
    persons = []
    if os.path.exists(FACES_DIR):
        for name in os.listdir(FACES_DIR):
            person_dir = os.path.join(FACES_DIR, name)
            if os.path.isdir(person_dir):
                persons.append(name)
    return persons


def save_embeddings(embeddings_data: Dict[str, np.ndarray]):
    """Save face embeddings to pickle file."""
    ensure_directories()
    with open(EMBEDDINGS_FILE, 'wb') as f:
        pickle.dump(embeddings_data, f)
    print(f"Embeddings saved to {EMBEDDINGS_FILE}")


def load_embeddings() -> Dict[str, np.ndarray]:
    """Load face embeddings from pickle file."""
    if os.path.exists(EMBEDDINGS_FILE):
        with open(EMBEDDINGS_FILE, 'rb') as f:
            return pickle.load(f)
    return {}


def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """Calculate cosine similarity between two embeddings."""
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def draw_box_with_label(frame: np.ndarray, bbox: Tuple[int, int, int, int], 
                        label: str, color: Tuple[int, int, int] = (0, 255, 0),
                        thickness: int = 2) -> np.ndarray:
    """Draw a bounding box with label on frame."""
    import cv2
    x1, y1, x2, y2 = map(int, bbox)
    
    # Draw rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Draw label background
    label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y1_label = max(y1, label_size[1] + 10)
    cv2.rectangle(frame, (x1, y1_label - label_size[1] - 10), 
                  (x1 + label_size[0] + 10, y1_label + baseline - 10), 
                  color, cv2.FILLED)
    
    # Draw label text
    cv2.putText(frame, label, (x1 + 5, y1_label - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    return frame
