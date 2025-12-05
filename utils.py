"""
Face encoding utilities for the attendance system.
"""

import face_recognition
import numpy as np
import os
import pickle
from PIL import Image


CACHE_FILE = "encodings.pkl"


def load_encodings(images_path: str) -> tuple:
    """
    Load face encodings from cache or generate from images.
    
    Args:
        images_path: Path to directory containing face images
        
    Returns:
        Tuple of (encodings list, names list)
    """
    # Try loading from cache
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "rb") as f:
                data = pickle.load(f)
            print(f"Loaded {len(data['names'])} encodings from cache.")
            return data["encodings"], data["names"]
        except Exception as e:
            print(f"Cache error: {e}. Regenerating...")
            try:
                os.remove(CACHE_FILE)
            except OSError:
                pass

    known_encodings = []
    known_names = []

    if not os.path.exists(images_path):
        print(f"Warning: '{images_path}' not found.")
        return known_encodings, known_names

    print("Generating encodings from images...")
    
    for filename in os.listdir(images_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            name = os.path.splitext(filename)[0].replace("_", " ")
            image_path = os.path.join(images_path, filename)
            
            try:
                # Load image using PIL for compatibility
                pil_image = Image.open(image_path).convert('RGB')
                image = np.array(pil_image, dtype=np.uint8)
                
                encodings = face_recognition.face_encodings(image)
                
                if encodings:
                    known_encodings.append(encodings[0])
                    known_names.append(name)
                    print(f"  ✓ Encoded: {name}")
                else:
                    print(f"  ✗ No face found: {filename}")
            except Exception as e:
                print(f"  ✗ Error processing {filename}: {e}")

    # Save to cache
    if known_encodings:
        data = {"encodings": known_encodings, "names": known_names}
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(data, f)
        print(f"Saved {len(known_names)} encodings to cache.")

    return known_encodings, known_names
