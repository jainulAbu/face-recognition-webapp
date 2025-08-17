import cv2
import numpy as np
import os

def test_face_recognition():
    """Test if the uploaded face can be properly recognized"""
    
    # Load the face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    if face_cascade.empty():
        print("ERROR: Could not load face cascade classifier!")
        return False
    
    print("✓ Face cascade loaded successfully")
    
    # Check if known_faces directory exists and has images
    if not os.path.exists('known_faces'):
        print("✗ known_faces directory not found")
        return False
    
    known_faces = [f for f in os.listdir('known_faces') if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    if not known_faces:
        print("✗ No face images found in known_faces directory")
        return False
    
    print(f"✓ Found {len(known_faces)} face images")
    
    # Load and test each known face
    for filename in known_faces:
        print(f"\nTesting {filename}...")
        
        image_path = os.path.join('known_faces', filename)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"✗ Failed to load {filename}")
            continue
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            print(f"✓ Face detected in {filename}")
            
            # Extract face ROI
            (x, y, w, h) = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))
            
            # Test the improved comparison function
            if len(known_faces) > 1:
                # Compare with another face if available
                other_filename = [f for f in known_faces if f != filename][0]
                other_path = os.path.join('known_faces', other_filename)
                other_image = cv2.imread(other_path)
                
                if other_image is not None:
                    other_gray = cv2.cvtColor(other_image, cv2.COLOR_BGR2GRAY)
                    other_faces = face_cascade.detectMultiScale(other_gray, 1.1, 4)
                    
                    if len(other_faces) > 0:
                        (ox, oy, ow, oh) = other_faces[0]
                        other_face_roi = other_gray[oy:oy+oh, ox:ox+ow]
                        other_face_roi = cv2.resize(other_face_roi, (100, 100))
                        
                        # Test comparison
                        similarity = compare_faces_improved(face_roi, other_face_roi)
                        print(f"  Similarity with {other_filename}: {similarity:.3f}")
            
        else:
            print(f"✗ No face detected in {filename}")
    
    return True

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

if __name__ == "__main__":
    print("=== Face Recognition Test ===")
    test_face_recognition()
    print("\n=== Test Complete ===")
