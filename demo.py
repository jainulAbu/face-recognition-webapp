#!/usr/bin/env python3
"""
Demo script for testing face recognition functionality
This script can be used to test the face recognition system without the web interface
"""

import cv2
import face_recognition
import os
import numpy as np

def test_face_recognition():
    """Test basic face recognition functionality"""
    print("🧪 Testing Face Recognition System...")
    
    # Check if known_faces directory exists
    if not os.path.exists('known_faces'):
        print("❌ 'known_faces' directory not found. Please upload some faces first.")
        return False
    
    # List known faces
    known_faces = [f for f in os.listdir('known_faces') if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    if not known_faces:
        print("❌ No face images found in 'known_faces' directory.")
        print("   Please upload some faces through the web interface first.")
        return False
    
    print(f"✅ Found {len(known_faces)} known faces:")
    for face in known_faces:
        print(f"   - {face}")
    
    # Test loading face encodings
    print("\n🔍 Testing face encoding loading...")
    known_face_encodings = []
    known_face_names = []
    
    for filename in known_faces:
        try:
            name = os.path.splitext(filename)[0]
            image_path = os.path.join('known_faces', filename)
            image = face_recognition.load_image_file(image_path)
            encoding = face_recognition.face_encodings(image)
            
            if encoding:
                known_face_encodings.append(encoding[0])
                known_face_names.append(name)
                print(f"   ✅ Loaded encoding for {name}")
            else:
                print(f"   ❌ No face detected in {filename}")
                
        except Exception as e:
            print(f"   ❌ Error loading {filename}: {e}")
    
    if not known_face_encodings:
        print("❌ No valid face encodings could be loaded.")
        return False
    
    print(f"\n✅ Successfully loaded {len(known_face_encodings)} face encodings")
    
    # Test webcam access
    print("\n📹 Testing webcam access...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Could not access webcam. Please check webcam permissions.")
        return False
    
    print("✅ Webcam access successful")
    
    # Test a few frames
    print("\n🎯 Testing face detection on webcam...")
    frames_tested = 0
    faces_detected = 0
    
    for _ in range(10):  # Test 10 frames
        ret, frame = cap.read()
        if not ret:
            continue
            
        frames_tested += 1
        
        # Resize for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = small_frame[:, :, ::-1]
        
        # Detect faces
        face_locations = face_recognition.face_locations(rgb_small_frame)
        
        if face_locations:
            faces_detected += 1
            print(f"   Frame {frames_tested}: {len(face_locations)} face(s) detected")
        else:
            print(f"   Frame {frames_tested}: No faces detected")
    
    cap.release()
    
    print(f"\n📊 Test Results:")
    print(f"   Frames tested: {frames_tested}")
    print(f"   Frames with faces: {faces_detected}")
    print(f"   Face detection rate: {(faces_detected/frames_tested)*100:.1f}%")
    
    if faces_detected > 0:
        print("✅ Face detection is working!")
    else:
        print("⚠️  No faces detected. This might be normal if no one is in front of the camera.")
    
    print("\n🎉 Face recognition system test completed!")
    print("   You can now run the web application with: python app.py")
    
    return True

def main():
    """Main function"""
    print("=" * 50)
    print("🤖 AI Face Recognition System - Demo Test")
    print("=" * 50)
    
    try:
        test_face_recognition()
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        print("   Please check your installation and try again.")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    main()
