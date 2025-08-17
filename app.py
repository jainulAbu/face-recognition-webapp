from flask import Flask, render_template, request, jsonify, Response
import cv2
import numpy as np
import os
import json
from datetime import datetime
import base64
from PIL import Image
import io

app = Flask(__name__)

# Global variables
known_face_encodings = []
known_face_names = []
face_locations = []
face_encodings = []
face_names = []
process_this_frame = True

# Load OpenCV's pre-trained face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Create directories if they don't exist
if not os.path.exists('known_faces'):
    os.makedirs('known_faces')
if not os.path.exists('static/uploads'):
    os.makedirs('static/uploads')

def load_known_faces():
    """Load known faces from the known_faces directory"""
    global known_face_encodings, known_face_names
    
    known_face_encodings = []
    known_face_names = []
    
    print("Loading known faces...")
    
    for filename in os.listdir('known_faces'):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            # Extract name from filename (remove extension and timestamp)
            name = filename.split('_')[0] if '_' in filename else os.path.splitext(filename)[0]
            
            # Load the image and compute encoding using OpenCV
            image_path = os.path.join('known_faces', filename)
            image = cv2.imread(image_path)
            if image is not None:
                # Convert to grayscale for face detection
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                # Use safer face detection parameters
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                
                if len(faces) > 0:
                    # Use the first detected face
                    (x, y, w, h) = faces[0]
                    face_roi = gray[y:y+h, x:x+w]
                    # Resize to standard size for comparison
                    face_roi = cv2.resize(face_roi, (100, 100))
                    known_face_encodings.append(face_roi)
                    known_face_names.append(name)
                    print(f"✓ Loaded face: {name} from {filename}")
                else:
                    print(f"⚠ No face detected in {filename}")
            else:
                print(f"✗ Failed to load image: {filename}")
    
    print(f"Total loaded faces: {len(known_face_names)}")
    return len(known_face_names)

def compare_faces_improved(face1, face2):
    """Compare two face images using multiple methods for better accuracy"""
    try:
        if face1.shape != face2.shape:
            face2 = cv2.resize(face2, (face1.shape[1], face1.shape[0]))
        
        # Method 1: Histogram comparison
        hist1 = cv2.calcHist([face1], [0], None, [256], [0, 256])
        hist2 = cv2.calcHist([face2], [0], None, [256], [0, 256])
        hist_similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        
        # Method 2: Template matching
        result = cv2.matchTemplate(face1, face2, cv2.TM_CCOEFF_NORMED)
        template_similarity = np.max(result)
        
        # Method 3: Mean squared error (lower is better, so convert to similarity)
        mse = np.mean((face1.astype(float) - face2.astype(float)) ** 2)
        mse_similarity = 1.0 / (1.0 + mse / 1000.0)  # Normalize to 0-1
        
        # Combine similarities (weighted average)
        combined_similarity = (hist_similarity * 0.4 + template_similarity * 0.4 + mse_similarity * 0.2)
        
        return combined_similarity
        
    except Exception as e:
        print(f"Error comparing faces: {e}")
        return 0.0

def process_frame(frame):
    """Process a single frame for face recognition"""
    global face_locations, face_encodings, face_names, process_this_frame
    
    if process_this_frame:
        try:
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Use safer face detection parameters to avoid OpenCV errors
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            
            face_locations = []
            face_names = []
            
            for (x, y, w, h) in faces:
                face_locations.append((y, x+w, y+h, x))
                
                # Extract face ROI
                face_roi = gray[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (100, 100))
                
                # Compare with known faces
                name = "Unknown"
                best_similarity = 0.0
                
                print(f"Processing detected face...")
                print(f"Known faces count: {len(known_face_encodings)}")
                
                for i, known_face in enumerate(known_face_encodings):
                    print(f"Comparing with {known_face_names[i]}:")
                    similarity = compare_faces_improved(face_roi, known_face)
                    
                    if similarity > best_similarity:
                        best_similarity = similarity
                        if similarity > 0.15:  # Slightly higher threshold for stability
                            name = known_face_names[i]
                            print(f"✓ Best match: {name} (similarity: {similarity:.3f})")
                
                face_names.append(name)
                print(f"Final result: {name}")
            
            process_this_frame = False
            
        except Exception as e:
            print(f"Error in process_frame: {e}")
            face_locations = []
            face_names = []
            process_this_frame = False
    else:
        process_this_frame = True
    
    # Draw results on the frame
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        
        # Draw a label with a name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.6, (255, 255, 255), 1)
    
    return frame

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload_face', methods=['POST'])
def upload_face():
    """Upload a new face image"""
    try:
        print("=== Upload Request Received ===")
        print(f"Form data: {request.form}")
        print(f"Files: {request.files}")
        
        if 'image' not in request.files:
            print("✗ No image file in request")
            return jsonify({'error': 'No image file'}), 400
        
        file = request.files['image']
        name = request.form.get('name', 'Unknown')
        
        print(f"File: {file}")
        print(f"Filename: {file.filename}")
        print(f"Name: {name}")
        
        if file.filename == '':
            print("✗ No selected file")
            return jsonify({'error': 'No selected file'}), 400
        
        if file:
            # Save the image
            filename = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            filepath = os.path.join('known_faces', filename)
            
            print(f"Saving to: {filepath}")
            file.save(filepath)
            
            # Verify file was saved
            if os.path.exists(filepath):
                print(f"✓ File saved successfully: {filepath}")
                
                # Test if face can be detected in the saved image
                test_image = cv2.imread(filepath)
                if test_image is not None:
                    gray = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
                    # Use safer face detection parameters
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                    
                    if len(faces) > 0:
                        print(f"✓ Face detected in uploaded image")
                        # Reload known faces
                        loaded_count = load_known_faces()
                        return jsonify({
                            'success': True, 
                            'message': f'Face uploaded for {name}. Total faces: {loaded_count}', 
                            'filename': filename
                        })
                    else:
                        print(f"⚠ No face detected in uploaded image")
                        return jsonify({
                            'success': False, 
                            'error': 'No face detected in the uploaded image. Please upload an image with a clear face.'
                        }), 400
                else:
                    print(f"✗ Failed to read saved image")
                    return jsonify({'error': 'Failed to process saved image'}), 500
            else:
                print(f"✗ File was not saved to {filepath}")
                return jsonify({'error': 'Failed to save file'}), 500
    
    except Exception as e:
        print(f"✗ Error in upload_face: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_known_faces')
def get_known_faces():
    """Get list of known faces"""
    faces = []
    for filename in os.listdir('known_faces'):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            name = filename.split('_')[0] if '_' in filename else os.path.splitext(filename)[0]
            faces.append({'name': name, 'filename': filename})
    return jsonify(faces)

@app.route('/delete_face/<filename>')
def delete_face(filename):
    """Delete a face image"""
    try:
        filepath = os.path.join('known_faces', filename)
        if os.path.exists(filepath):
            os.remove(filepath)
            load_known_faces()
            return jsonify({'success': True, 'message': 'Face deleted'})
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/test_recognition')
def test_recognition():
    """Test face recognition manually"""
    try:
        # Check if we have known faces
        if len(known_face_encodings) == 0:
            return jsonify({'error': 'No known faces loaded'}), 400
        
        # Create a test face (you can modify this to test with actual images)
        test_face = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        
        results = []
        for i, known_face in enumerate(known_face_encodings):
            similarity = compare_faces_improved(test_face, known_face)
            results.append({
                'name': known_face_names[i],
                'similarity': float(similarity)
            })
        
        return jsonify({
            'test_face_shape': test_face.shape,
            'known_faces_count': len(known_face_encodings),
            'comparison_results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/debug_faces')
def debug_faces():
    """Debug information about loaded faces"""
    try:
        debug_info = {
            'known_faces_count': len(known_face_encodings),
            'known_face_names': known_face_names,
            'face_encodings_shapes': [enc.shape for enc in known_face_encodings] if known_face_encodings else [],
            'files_in_directory': os.listdir('known_faces') if os.path.exists('known_faces') else []
        }
        return jsonify(debug_info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    def generate():
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame for face recognition
            processed_frame = process_frame(frame)
            
            # Convert to JPEG
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        cap.release()
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Load known faces on startup
    loaded_count = load_known_faces()
    print("=== Face Recognition App Started! ===")
    print(f"✓ Loaded {loaded_count} known faces")
    print("✓ App running on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
