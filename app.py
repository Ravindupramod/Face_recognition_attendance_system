"""
Face Recognition Attendance System
==================================
A real-time face recognition based attendance system using Streamlit and OpenCV.

Features:
- Live camera feed with face detection
- Automatic attendance marking
- Face database management via UI
- Daily attendance logs in CSV format
"""

import streamlit as st
import face_recognition
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, date
import os
from PIL import Image
from utils import load_encodings

# ============================================
# Configuration
# ============================================
FACES_DIR = "faces"
LOGS_DIR = "attendance_logs"
LOG_FILE = os.path.join(LOGS_DIR, "attendance_today.csv")

# Ensure directories exist
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# Page configuration
st.set_page_config(
    page_title="Face Recognition Attendance",
    page_icon="📹",
    layout="wide"
)


# ============================================
# Utility Functions
# ============================================
def ensure_log_file():
    """Create attendance log file if it doesn't exist."""
    if not os.path.exists(LOG_FILE):
        df = pd.DataFrame(columns=["Name", "Time", "Date"])
        df.to_csv(LOG_FILE, index=False)


def mark_attendance(name: str) -> bool:
    """
    Mark attendance for a person.
    
    Args:
        name: Name of the person
        
    Returns:
        True if attendance was marked, False if already marked today
    """
    ensure_log_file()
    
    try:
        df = pd.read_csv(LOG_FILE)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=["Name", "Time", "Date"])

    today_str = str(date.today())
    
    # Check if already marked today
    if not df.empty:
        already_present = df[(df['Name'] == name) & (df['Date'] == today_str)]
        if not already_present.empty:
            return False
    
    # Add new entry
    time_str = datetime.now().strftime('%H:%M:%S')
    new_entry = pd.DataFrame([[name, time_str, today_str]], columns=["Name", "Time", "Date"])
    df = pd.concat([df, new_entry], ignore_index=True)
    df.to_csv(LOG_FILE, index=False)
    return True


def process_frame(frame: np.ndarray) -> np.ndarray:
    """Convert OpenCV frame to format suitable for face_recognition."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    return np.array(pil_image, dtype=np.uint8)


def detect_faces(frame: np.ndarray, known_encodings: list, known_names: list) -> list:
    """
    Detect and recognize faces in a frame.
    
    Args:
        frame: Input frame from camera
        known_encodings: List of known face encodings
        known_names: List of names corresponding to encodings
        
    Returns:
        List of tuples: ((top, right, bottom, left), name)
    """
    # Resize for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_frame = process_frame(small_frame)
    
    # Detect faces
    face_locations = face_recognition.face_locations(rgb_frame, model="hog")
    
    if not face_locations:
        return []
    
    # Get face encodings
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    
    results = []
    for location, encoding in zip(face_locations, face_encodings):
        name = "Unknown"
        
        if len(known_encodings) > 0:
            matches = face_recognition.compare_faces(known_encodings, encoding, tolerance=0.6)
            distances = face_recognition.face_distance(known_encodings, encoding)
            
            if len(distances) > 0:
                best_idx = np.argmin(distances)
                if matches[best_idx] and distances[best_idx] < 0.6:
                    name = known_names[best_idx]
        
        # Scale back to original size
        top, right, bottom, left = [coord * 4 for coord in location]
        results.append(((top, right, bottom, left), name))
    
    return results


def draw_boxes(frame: np.ndarray, faces: list) -> np.ndarray:
    """Draw bounding boxes and labels on frame."""
    for (top, right, bottom, left), name in faces:
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
    return frame


# ============================================
# Sidebar - Face Management
# ============================================
st.sidebar.title("📋 Attendance System")
st.sidebar.markdown("---")
st.sidebar.subheader("➕ Add New Face")

new_name = st.sidebar.text_input("Name")
uploaded_file = st.sidebar.file_uploader("Upload Photo", type=["jpg", "jpeg", "png"])

if st.sidebar.button("💾 Save Face"):
    if not new_name:
        st.sidebar.error("Please enter a name.")
    elif uploaded_file is None:
        st.sidebar.error("Please upload an image.")
    else:
        try:
            filename = f"{new_name.replace(' ', '_')}.jpg"
            save_path = os.path.join(FACES_DIR, filename)
            
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Clear encoding cache
            if os.path.exists("encodings.pkl"):
                os.remove("encodings.pkl")
            
            st.sidebar.success(f"✅ Saved {new_name}!")
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Error: {e}")

st.sidebar.markdown("---")

if st.sidebar.button("🔄 Refresh Database"):
    if os.path.exists("encodings.pkl"):
        os.remove("encodings.pkl")
    st.rerun()

# Load face encodings
known_encodings, known_names = load_encodings(FACES_DIR)
st.sidebar.info(f"📁 {len(known_names)} faces in database")


# ============================================
# Main Area - Camera & Attendance Log
# ============================================
st.title("📹 Face Recognition Attendance")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 🎥 Live Camera")
    FRAME_WINDOW = st.image([])
    run_camera = st.checkbox("▶️ Start Camera", value=False)
    status_text = st.empty()

with col2:
    st.markdown("### 📋 Today's Attendance")
    log_placeholder = st.empty()


def update_log():
    """Update the attendance log display."""
    ensure_log_file()
    try:
        df = pd.read_csv(LOG_FILE)
        df_today = df[df['Date'] == str(date.today())]
        if not df_today.empty:
            df_today = df_today.sort_values(by="Time", ascending=False)
        log_placeholder.dataframe(df_today, use_container_width=True, hide_index=True)
    except Exception as e:
        log_placeholder.error(f"Error: {e}")


# Initial log display
update_log()

# Camera loop
if run_camera:
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("❌ Could not open camera.")
    else:
        status_text.info("🔍 Scanning for faces...")
        frame_count = 0
        
        while run_camera:
            ret, frame = cap.read()
            if not ret:
                st.error("❌ Camera read failed.")
                break
            
            frame_count += 1
            
            # Process every 5th frame
            if frame_count % 5 == 0:
                try:
                    faces = detect_faces(frame, known_encodings, known_names)
                    
                    for (location, name) in faces:
                        if name != "Unknown":
                            if mark_attendance(name):
                                status_text.success(f"✅ Marked: {name}")
                                update_log()
                    
                    frame = draw_boxes(frame, faces)
                except Exception as e:
                    pass  # Silently handle detection errors
            
            # Display
            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        cap.release()
else:
    st.info("👆 Click 'Start Camera' to begin.")
