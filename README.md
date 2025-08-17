# AI Face Recognition System

A modern, real-time face recognition web application built with Python Flask, OpenCV, and face_recognition library. This application can detect faces through a webcam, recognize known individuals, and display their names in real-time.

## Features

- 🎥 **Real-time Face Detection**: Live webcam feed with instant face detection
- 👤 **Face Recognition**: Identify known individuals from uploaded face images
- 🌐 **Web Interface**: Beautiful, responsive web UI built with modern CSS
- 📁 **Face Management**: Upload, view, and delete known faces
- ⚡ **High Performance**: Optimized processing for smooth real-time recognition
- 📱 **Responsive Design**: Works on desktop and mobile devices

## Screenshots

The application features a modern gradient design with:
- Live webcam feed showing detected faces with bounding boxes
- Upload form for adding new faces
- Management panel for known faces
- Real-time status indicators

## Installation

### Prerequisites

- Python 3.7 or higher
- Webcam access
- Windows 10/11 (tested on Windows 10)

### Step 1: Clone or Download

Download the project files to your local machine.

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: The `face_recognition` library requires Visual Studio Build Tools on Windows. If you encounter installation issues:

1. Install Visual Studio Build Tools 2019 or later
2. Or use the pre-compiled wheel: `pip install face-recognition-models`

### Step 3: Run the Application

```bash
python app.py
```

The application will start on `http://localhost:5000`

## Usage

### 1. Access the Application

Open your web browser and navigate to `http://localhost:5000`

### 2. Add Known Faces

1. Click "Choose Image" and select a clear face photo
2. Enter the person's name
3. Click "Upload Face"
4. The system will process and store the face encoding

### 3. Real-time Recognition

- The webcam will automatically start
- Known faces will be recognized and labeled with green boxes
- Unknown faces will be marked as "Unknown"

### 4. Manage Faces

- View all known faces in the "Known Faces" section
- Delete faces using the delete button
- The system automatically reloads after changes

## File Structure

```
Face Recognition/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html        # Main web interface
├── known_faces/          # Directory for storing face images
└── static/               # Static assets (if any)
```

## Technical Details

### Backend (Python/Flask)
- **Face Detection**: Uses OpenCV for real-time video capture
- **Face Recognition**: Leverages `face_recognition` library for accurate identification
- **API Endpoints**: RESTful API for face management operations
- **Real-time Processing**: Optimized frame processing for smooth performance

### Frontend (HTML/CSS/JavaScript)
- **Modern UI**: Gradient backgrounds and glass-morphism effects
- **Responsive Design**: CSS Grid layout that adapts to screen sizes
- **Interactive Elements**: Smooth animations and hover effects
- **Real-time Updates**: JavaScript for dynamic content updates

### Face Recognition Algorithm
- **Encoding**: 128-dimensional face encodings using dlib
- **Comparison**: Euclidean distance-based matching with configurable tolerance
- **Performance**: Frame skipping for optimal real-time processing

## Configuration

### Tolerance Settings

Adjust face recognition sensitivity in `app.py`:

```python
matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
```

- **Lower values (0.4-0.5)**: More strict matching, fewer false positives
- **Higher values (0.6-0.7)**: More lenient matching, better recognition rate

### Frame Processing

Control processing frequency:

```python
process_this_frame = not process_this_frame  # Process every other frame
```

## Troubleshooting

### Common Issues

1. **Webcam not working**
   - Ensure webcam permissions are granted
   - Check if another application is using the webcam
   - Try refreshing the page

2. **Face recognition not working**
   - Verify face images are clear and well-lit
   - Check if faces are properly detected in uploaded images
   - Ensure good lighting conditions

3. **Installation errors**
   - Update pip: `python -m pip install --upgrade pip`
   - Install Visual Studio Build Tools for Windows
   - Try using conda instead of pip

### Performance Optimization

- **Reduce frame size**: Modify resize factor in `process_frame()`
- **Adjust processing frequency**: Change frame skipping logic
- **Optimize image quality**: Balance between recognition accuracy and performance

## Security Considerations

- **Local Storage**: Face data is stored locally on your machine
- **No Cloud Processing**: All recognition happens locally for privacy
- **Access Control**: Consider adding authentication for production use

## Future Enhancements

- [ ] Multiple camera support
- [ ] Face emotion detection
- [ ] Attendance tracking system
- [ ] Database integration
- [ ] User authentication
- [ ] API rate limiting
- [ ] Face quality assessment

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve the application.

## License

This project is open source and available under the MIT License.

## Support

If you encounter any issues or have questions, please check the troubleshooting section or create an issue in the project repository.

---

**Enjoy using your AI Face Recognition System!** 🚀
