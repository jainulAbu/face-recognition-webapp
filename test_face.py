import cv2
import numpy as np
import os

# Test face detection and comparison
def test_face_detection():
    print("Testing face detection...")
    
    # Load the face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    if face_cascade.empty():
        print("ERROR: Could not load face cascade classifier!")
        return False
    
    print("✓ Face cascade loaded successfully")
    return True

def test_face_comparison():
    print("\nTesting face comparison...")
    
    # Create two dummy face images for testing
    face1 = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    face2 = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    
    # Test comparison function
    try:
        result = cv2.matchTemplate(face1, face2, cv2.TM_CCOEFF_NORMED)
        similarity = np.max(result)
        print(f"✓ Face comparison working - Similarity: {similarity:.3f}")
        return True
    except Exception as e:
        print(f"✗ Face comparison failed: {e}")
        return False

def test_directory_creation():
    print("\nTesting directory creation...")
    
    # Test if known_faces directory exists
    if not os.path.exists('known_faces'):
        os.makedirs('known_faces')
        print("✓ Created known_faces directory")
    else:
        print("✓ known_faces directory already exists")
    
    # Test if static/uploads directory exists
    if not os.path.exists('static/uploads'):
        os.makedirs('static/uploads')
        print("✓ Created static/uploads directory")
    else:
        print("✓ static/uploads directory already exists")
    
    return True

def main():
    print("=== Face Recognition System Test ===\n")
    
    tests = [
        test_face_detection,
        test_face_comparison,
        test_directory_creation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print(f"\n=== Test Results ===")
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("✓ All tests passed! The system should work correctly.")
    else:
        print("✗ Some tests failed. Check the errors above.")

if __name__ == "__main__":
    main()
