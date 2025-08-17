import cv2
import numpy as np
import os

def test_abudeen_recognition():
    """Test if Abudeen's face can be properly recognized"""
    
    # Load the face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    print("=== Testing Abudeen Face Recognition ===")
    
    # Load Abudeen's face
    abudeen_path = "known_faces/Abudeen_20250817_204901.jpg"
    if not os.path.exists(abudeen_path):
        print(f"✗ Abudeen's face not found at {abudeen_path}")
        return
    
    abudeen_image = cv2.imread(abudeen_path)
    if abudeen_image is None:
        print("✗ Failed to load Abudeen's image")
        return
    
    # Convert to grayscale and detect face
    gray = cv2.cvtColor(abudeen_image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) == 0:
        print("✗ No face detected in Abudeen's image")
        return
    
    # Extract face ROI
    (x, y, w, h) = faces[0]
    abudeen_face = gray[y:y+h, x:x+w]
    abudeen_face = cv2.resize(abudeen_face, (100, 100))
    
    print(f"✓ Abudeen's face extracted: {abudeen_face.shape}")
    
    # Now create a slightly modified version (simulating camera detection)
    # Add some noise to simulate real-world conditions
    noisy_face = abudeen_face.copy()
    noise = np.random.normal(0, 10, abudeen_face.shape).astype(np.uint8)
    noisy_face = cv2.add(abudeen_face, noise)
    
    # Test the comparison
    similarity = compare_faces_improved(abudeen_face, noisy_face)
    print(f"✓ Similarity with noisy version: {similarity:.3f}")
    
    # Test with completely different face
    random_face = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    random_similarity = compare_faces_improved(abudeen_face, random_face)
    print(f"✓ Similarity with random face: {random_similarity:.3f}")
    
    # Test threshold
    threshold = 0.1
    if similarity > threshold:
        print(f"✓ SUCCESS: Abudeen's face would be recognized (similarity: {similarity:.3f} > {threshold})")
    else:
        print(f"✗ FAILED: Abudeen's face would NOT be recognized (similarity: {similarity:.3f} <= {threshold})")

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
    test_abudeen_recognition()
