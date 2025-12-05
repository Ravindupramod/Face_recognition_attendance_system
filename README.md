# Face Recognition Attendance System

A real-time face recognition based attendance system built with Python, Streamlit, and OpenCV.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Features

- 🎥 **Live Camera Feed** - Real-time face detection and recognition
- ✅ **Automatic Attendance** - Marks attendance when a registered face is detected
- 📁 **Easy Face Management** - Add new faces via the web interface
- 📊 **Daily Logs** - Attendance stored in CSV format
- 🔄 **Duplicate Prevention** - Prevents multiple entries for the same person per day

## Demo

1. Add faces to the database via the sidebar
2. Start the camera
3. Attendance is marked automatically when a face is recognized

## Prerequisites

- Python 3.8+
- Webcam
- CMake (required for dlib compilation)

### Installing CMake

**Windows:**
```bash
# Using pip
pip install cmake

# Or download from https://cmake.org/download/
```

**macOS:**
```bash
brew install cmake
```

**Linux:**
```bash
sudo apt-get install cmake
```

## Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/face-recognition-attendance.git
cd face-recognition-attendance
```

2. **Create virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

> **Note:** If `dlib` fails to install, you may need Visual Studio Build Tools (Windows) with C++ support.

## Usage

1. **Run the application**
```bash
streamlit run app.py
```

2. **Add faces to database**
   - Enter a name in the sidebar
   - Upload a clear photo of the person
   - Click "Save Face"
   - Click "Refresh Database"

3. **Start attendance**
   - Check "Start Camera"
   - Position yourself in front of the camera
   - Attendance is marked automatically

## Project Structure

```
├── app.py              # Main Streamlit application
├── utils.py            # Face encoding utilities
├── requirements.txt    # Python dependencies
├── faces/              # Stored face images
├── attendance_logs/    # CSV attendance records
└── encodings.pkl       # Cached face encodings
```

## How It Works

1. **Face Registration:** When you upload a photo, the system extracts a 128-dimensional face embedding using dlib's face recognition model.

2. **Face Detection:** During recognition, faces are detected using the HOG (Histogram of Oriented Gradients) model.

3. **Face Matching:** Detected faces are compared against stored embeddings using Euclidean distance. A match is found if the distance is below 0.6.

4. **Attendance Logging:** When a match is found, the person's name, time, and date are logged to a CSV file.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `dlib` installation fails | Install CMake and Visual Studio Build Tools |
| Camera not detected | Check if another app is using the camera |
| Face not recognized | Ensure good lighting and clear face visibility |
| Slow performance | The app processes every 5th frame for optimization |

## License

MIT License - feel free to use this project for personal or commercial purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
