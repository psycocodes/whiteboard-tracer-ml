import cv2
import numpy as np
import asyncio
from bleak import BleakClient
import threading
import time # Imported for timestamping saved files

# =================================================================================
# --- 1. MASTER CONFIGURATION & SIMULATION SWITCH ---
# =================================================================================

# Set this to True to use your laptop's webcam and keyboard for testing.
# Set this to False to use the real ESP32-CAMs and Bluetooth marker.
USE_SIMULATED_INPUTS = True

# --- Real Hardware Addresses (Your teammate will provide these) ---
URL_X_CAM = "http://192.168.1.10:81/stream"  # IP address for the TOP camera
URL_Y_CAM = "http://192.168.1.11:81/stream"  # IP address for the SIDE camera
MARKER_ADDRESS = "A1:B2:C3:D4:E5:F6"       # Bluetooth address of the ESP32-S3 marker

# --- Bluetooth Service/Characteristic UUIDs (These must match the marker's Arduino code) ---
MARKER_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"

# --- Digital Canvas Configuration ---
CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720
canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
last_point = None

# --- Marker Color Tracking Configuration ---
LOWER_COLOR_BOUND = np.array([160, 100, 100]) # Lower HSV for a bright pink
UPPER_COLOR_BOUND = np.array([180, 255, 255]) # Upper HSV for a bright pink

# --- Calibration Values (UPDATED WITH YOUR DATA) ---
X_PIXEL_MIN = 103
X_PIXEL_MAX = 505
Y_PIXEL_MIN = 127
Y_PIXEL_MAX = 423

# Global variable to store pen status (0=up, 1=down)
pen_status = 0

# =================================================================================
# --- NEW: KALMAN FILTER FOR SMOOTHING ---
# =================================================================================
# This filter predicts the marker's next position to reduce jitter.
kalman_filter = cv2.KalmanFilter(4, 2) # 4 state vars (x, y, dx, dy), 2 measurement vars (x, y)
kalman_filter.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
kalman_filter.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
kalman_filter.processNoiseCov = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32) * 0.03

# =================================================================================
# --- 2. BLUETOOTH HANDLING (for real hardware) ---
# =================================================================================
def notification_handler(sender, data):
    """Handles data received from the BLE marker."""
    global pen_status
    pen_status = int.from_bytes(data, byteorder='little')

async def ble_listener():
    """Connects to the BLE marker and listens for notifications."""
    print(f"Attempting to connect to {MARKER_ADDRESS}...")
    try:
        async with BleakClient(MARKER_ADDRESS) as client:
            if client.is_connected:
                print(f"SUCCESS: Connected to marker at {MARK-ER_ADDRESS}")
                await client.start_notify(MARKER_CHARACTERISTIC_UUID, notification_handler)
                while client.is_connected:
                    await asyncio.sleep(1)
            else:
                print(f"FAILED to connect to {MARKER_ADDRESS}")
    except Exception as e:
        print(f"ERROR: BLE connection failed: {e}")

# =================================================================================
# --- 3. CORE COMPUTER VISION & MAPPING LOGIC ---
# =================================================================================

def map_value(value, from_min, from_max, to_min, to_max):
    """Maps a value from one range to another (your 0-1 normalization idea)."""
    if from_max == from_min: return to_min
    return to_min + (to_max - to_min) * ((value - from_min) / (from_max - from_min))

def find_marker_pixel(frame, window_name="Mask"):
    """Finds the center pixel of the colored marker in a single frame."""
    blurred_frame = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_COLOR_BOUND, UPPER_COLOR_BOUND)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    cv2.imshow(window_name, mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 50:
            M = cv2.moments(largest_contour)
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            return (cx, cy)
    return None

# =================================================================================
# --- 4. MAIN APPLICATION ---
# =================================================================================

if __name__ == "__main__":
    if USE_SIMULATED_INPUTS:
        print("--- RUNNING IN SIMULATION MODE ---")
        cap_x = cv2.VideoCapture(0)
        cap_y = cap_x
    else:
        print("--- RUNNING IN HARDWARE MODE ---")
        ble_thread = threading.Thread(target=lambda: asyncio.run(ble_listener()), daemon=True)
        ble_thread.start()
        cap_x = cv2.VideoCapture(URL_X_CAM)
        cap_y = cv2.VideoCapture(URL_Y_CAM)
    
    print("\n--- CONTROLS ---")
    print("Press 'q' to quit.")
    print("Press 'c' to clear the canvas.")
    print("Press 's' to save your drawing.") # NEW CONTROL

    while True:
        ret_x, frame_x = cap_x.read()
        if USE_SIMULATED_INPUTS:
            frame_y = frame_x
        else:
            ret_y, frame_y = cap_y.read()

        if not ret_x or (not USE_SIMULATED_INPUTS and not ret_y):
            print("ERROR: Failed to grab video frames.")
            break

        frame_x = cv2.flip(frame_x, 1)
        frame_y = cv2.flip(frame_y, 1)

        pixel_x_cam = find_marker_pixel(frame_x, "Mask X (Top Cam)")
        pixel_y_cam = find_marker_pixel(frame_y, "Mask Y (Side Cam)")

        if pixel_x_cam and pixel_y_cam:
            raw_x = pixel_x_cam[0]
            raw_y = pixel_y_cam[1]

            # --- CORRECTED: Kalman Filter Logic ---
            measurement = np.array([[np.float32(raw_x)], [np.float32(raw_y)]])
            kalman_filter.predict()
            kalman_filter.correct(measurement)
            corrected_coords = kalman_filter.statePost
            smoothed_raw_x, smoothed_raw_y = int(corrected_coords[0]), int(corrected_coords[1])
            
            final_x = int(map_value(smoothed_raw_x, X_PIXEL_MIN, X_PIXEL_MAX, 0, CANVAS_WIDTH))
            final_y = int(map_value(smoothed_raw_y, Y_PIXEL_MIN, Y_PIXEL_MAX, 0, CANVAS_HEIGHT))
            
            current_point = (final_x, final_y)

            if pen_status == 1:
                if last_point is None:
                    last_point = current_point
                cv2.line(canvas, last_point, current_point, (255, 255, 0), 4)
                last_point = current_point
            else:
                last_point = None
            
            cv2.circle(frame_x, (smoothed_raw_x, smoothed_raw_y), 10, (0, 0, 255), 2)

        cv2.imshow("X Cam View (Top)", frame_x)
        cv2.imshow("Digital Whiteboard", canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c'):
            canvas.fill(0)
            last_point = None
        
        # NEW: Save functionality
        if key == ord('s'):
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"whiteboard_capture_{timestamp}.png"
            cv2.imwrite(filename, canvas)
            print(f"Canvas saved as {filename}")

        if USE_SIMULATED_INPUTS:
            if key == ord(' '):
                pen_status = 1
            else:
                pen_status = 0

    cap_x.release()
    if not USE_SIMULATED_INPUTS: cap_y.release()
    cv2.destroyAllWindows()

