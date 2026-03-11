#!/usr/bin/env python3
"""
Object Detector AI - Raspberry Pi 5 Version
Fixed Color Space (RGB/BGR) for OpenAI
Added: Auto-Detection, Motion Tracking & Background Healing
"""

import cv2
import base64
import os
import sys
import time
import RPi.GPIO as GPIO

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

GPIO.setup(2, GPIO.OUT)
GPIO.setup(3, GPIO.OUT)
GPIO.setup(5, GPIO.OUT)

GPIO.output(2, GPIO.LOW)
GPIO.output(3, GPIO.LOW)
GPIO.output(5, GPIO.LOW)

try:
    from picamera2 import Picamera2
except ImportError:
    print("ERROR: picamera2 is not installed.")
    sys.exit(1)

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package is not installed.")
    sys.exit(1)

from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("ERROR: OPENAI_API_KEY not found. Please check your .env file.")
    sys.exit(1)

client = OpenAI(api_key=api_key)

# Cleaned up lists: Since the AI returns uppercase, we only need uppercase here!
COMPOST = [
    "CARROT", "ORANGE", "BANANA", "AVOCADO", "RED AND YELLOW APPLE", 
    "GREEN APPLE", "RED APPLE", "TOMATO", "RED TOMATO"
]
RECYCLE = [
    "ALUMINUM FOIL", "CRUSHED ALUMINUM FOIL", "CRUMPLED ALUMINUM FOIL", "FORK"
]
TRASH = [
    "BLISTER PACK", "BLISTER PACK WITH TABLETS", "PAPER NAPKIN", "CRUMPLED TISSUE", 
    "FOLDED TISSUE PAPER", "SCREWDRIVER", "RAINBOW JUMPER WIRES", "BLACK SCREWDRIVER", 
    "ORANGE EXPO MARKER", "BLUE SCREDRIVER", "BLUE AND BLACK SCREWDRIVER", 
    "BLUE AND BLACK SCREWDRIVER.", "BLACK AND BLUE SCREW DRIVER", "JUMPER WIRES", 
    "WIRES", "RED PEN", "ORANGE MARKER", "PAPER", "PAPER TOWEL", "PAPER NAPKIN"
]

def encode_image(image):
    # Flip channels: RGB <-> BGR
    img_fixed = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    _, buffer = cv2.imencode('.jpg', img_fixed)
    return base64.b64encode(buffer).decode('utf-8')

def detect_object(frame):
    base64_image = encode_image(frame)

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an advanced computer vision assistant. "
                        "Identify the main object in this image with high precision. "
                        "Return ONLY the name of the object. "
                        "Be specific (e.g., 'Orange', 'Green Apple', 'Red Ball'). "
                        "Mention the color if relevant."
                        "If the image is empty or unclear, say 'No Object Detected'."
                    )
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "What is the main object in this picture?"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=15,
            temperature=0.2
        )

        return response.choices[0].message.content.strip().upper()

    except Exception as e:
        print(f"OpenAI API Error: {e}")
        return "ERROR"

def main():
    print("Initializing Pi Camera...")

    # Initialize Picamera2
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
    picam2.configure(config)
    picam2.start()

    # Let the camera auto-exposure settle
    time.sleep(2)

    print("=" * 50)
    print("Object Detector AI - AUTO SCAN MODE")
    print("Ensure the detection box is EMPTY right now.")
    print("Capturing background in 3 seconds...")
    time.sleep(3)
    print("Background captured! You can now place objects.")
    print("Press 'b' if you ever need to manually reset the background.")
    print("Press 'q' to quit.")
    print("=" * 50)

    # State Variables for the Auto-Scanner
    bg_roi = None                  # Stores the empty box image
    prev_gray_roi = None           # Tracks previous frame for hand motion detection
    timer_active = False           # Is the countdown running?
    api_triggered = False          # Has the API already been called for this object?
    timer_start = 0                # Time when the object was placed
    current_count = 4              # Countdown start value
    MIN_AREA = 4000                # Pixel change threshold to detect an object
    MOTION_THRESHOLD = 2000        # Pixel change threshold to detect hand movement
    current_result = ""

    try:
        while True:
            # Capture RGB frame and convert to BGR for OpenCV
            frame = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            height, width, _ = frame_bgr.shape
            
            # Define Bounding Box Coordinates
            x1 = width // 2 - 150
            y1 = height // 2 - 150
            x2 = width // 2 + 150
            y2 = height // 2 + 150

            # 1. Extract the ROI (Region of Interest) inside the green box
            roi = frame_bgr[y1:y2, x1:x2]
            
            # Convert ROI to grayscale and blur it to remove minor noise/shadows
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            gray_roi = cv2.GaussianBlur(gray_roi, (21, 21), 0)

            # 2. Set the initial background & previous frame if they don't exist
            if bg_roi is None:
                bg_roi = gray_roi.copy()
                prev_gray_roi = gray_roi.copy()
                continue

            # --- NEW: 3. Detect Hand Motion (Are you swapping objects?) ---
            motion_diff = cv2.absdiff(prev_gray_roi, gray_roi)
            _, motion_thresh = cv2.threshold(motion_diff, 25, 255, cv2.THRESH_BINARY)
            motion_pixels = cv2.countNonZero(motion_thresh)
            prev_gray_roi = gray_roi.copy() # Update for next frame

            # Draw base UI Elements
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(frame_bgr, (0, 0), (width, 80), (0, 0, 0), -1)

            if motion_pixels > MOTION_THRESHOLD:
                # Movement detected (hand in frame)! Reset the scanner instantly.
                timer_active = False
                api_triggered = False
                current_count = 4
                cv2.putText(frame_bgr, "Motion Detected! Waiting...", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
                cv2.imshow('Object Detector AI', frame_bgr)
                cv2.waitKey(1)
                continue  # Skip object detection until the motion stops

            # --- 4. Compare current box to the empty background box ---
            diff = cv2.absdiff(bg_roi, gray_roi)
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            changed_pixels = cv2.countNonZero(thresh)

            object_present = changed_pixels > MIN_AREA

            # 5. Timer & Trigger Logic
            if object_present:
                if not timer_active and not api_triggered:
                    timer_active = True
                    timer_start = time.time()
                
                if timer_active:
                    elapsed = time.time() - timer_start
                    current_count = 4 - int(elapsed)

                    if current_count > 0:
                        cv2.putText(frame_bgr, f"Scanning in: {current_count}", (400, y1-40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
                        cv2.putText(frame_bgr, "Hold Object Still...", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    
                    else:
                        # Timer hit 0. Trigger the scan!
                        timer_active = False
                        api_triggered = True
                        
                        # Show analyzing text
                        cv2.rectangle(frame_bgr, (0, 0), (width, 80), (0, 0, 0), -1)
                        cv2.putText(frame_bgr, "Analyzing Object...", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        cv2.imshow('Object Detector AI', frame_bgr)
                        cv2.waitKey(1) # Force UI update

                        # Capture the specific frame for analysis
                        analysis_frame = picam2.capture_array()
                        analysis_frame_bgr = cv2.cvtColor(analysis_frame, cv2.COLOR_RGB2BGR)

                        # Send to OpenAI
                        print("Sending to OpenAI...")
                        current_result = detect_object(analysis_frame_bgr)
                        print(f"Detected: {current_result}")
                        
                        # Fallback: If AI says the box is actually empty, reset the background automatically
                        if "NO OBJECT" in current_result or "EMPTY" in current_result:
                            bg_roi = gray_roi.copy()
                            api_triggered = False

            else:
                # No object in the box: Reset everything
                timer_active = False
                api_triggered = False
                current_count = 4
                
                # --- NEW: Dynamically adjust background to fix auto-exposure/lighting changes ---
                bg_roi = cv2.addWeighted(bg_roi, 0.95, gray_roi, 0.05, 0)
                
                cv2.putText(frame_bgr, "Place object in box", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (150, 150, 150), 2)

            # 6. Display the Results if API has been triggered and object is still in the box
            if api_triggered and object_present:
                # Strip spaces and punctuation so matching is reliable
                clean_result = current_result.strip(" .")
                
                if clean_result in COMPOST:
                    cv2.putText(frame_bgr, f"COMPOST: {clean_result}", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    GPIO.output(2, GPIO.HIGH)
                    GPIO.output(5, GPIO.LOW)
                    GPIO.output(3, GPIO.LOW)
                elif clean_result in TRASH:
                    cv2.putText(frame_bgr, f"TRASH: {clean_result}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    GPIO.output(5, GPIO.LOW)
                    GPIO.output(2, GPIO.LOW)
                    GPIO.output(3, GPIO.HIGH)
                elif clean_result in RECYCLE:
                    cv2.putText(frame_bgr, f"RECYCLE: {clean_result}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 150, 0), 2)
                    GPIO.output(2, GPIO.LOW)
                    GPIO.output(5, GPIO.HIGH)
                    GPIO.output(3, GPIO.LOW)

                else:
                    cv2.putText(frame_bgr, f"UNKNOWN: {clean_result}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            cv2.imshow('Object Detector AI', frame_bgr)

            # 7. Key Handlers
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('b'):
                print("Manually resetting background...")
                bg_roi = gray_roi.copy()

    except KeyboardInterrupt:
        print("\nShutting down...")

    finally:
        picam2.stop()
        cv2.destroyAllWindows()
        print("Camera released. Goodbye!")

if __name__ == "__main__":
    main()


