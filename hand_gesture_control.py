import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np
from collections import deque

# Initialize MediaPipe Hands with optimized settings for better recognition
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
    max_num_hands=1)

# Camera initialization with fallback
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Error: Could not open default webcam either")
        exit()

# Set camera properties for better quality
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480) 
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Gesture control parameters
gesture_cooldown = 0.75
horizontal_movement_threshold = 90  # Reduced for better detection
vertical_movement_threshold = 50
boundary_line_y = frame_height * 1.0  # Lower boundary line to increase active area
movement_history_size = 30

# Tracking variables
previous_finger_x = None 
previous_finger_y = None
start_finger_x = None
start_finger_y = None
gesture_start_time = None
last_gesture_time = time.time() - gesture_cooldown
gesture_direction = None
movement_history = deque(maxlen=movement_history_size)
gesture_count = 0
cooldown_active = False
tracking_gesture = False
is_correct_finger_pose = False
hand_disappearance_time = None  # Track when hand disappeared
hand_reappearance_time = None   # Track when hand reappeared
hand_absence_threshold = 0.3    # Time threshold to consider hand truly disappeared

# Hand prediction variables
last_known_position = None
last_movement_speed = None
lost_track_time = None
prediction_buffer = []
prediction_max_age = 0.5

# Maximum angle for gesture recognition
max_gesture_angle = 45  # Less restrictive angle

# Calibration settings
calibration_phase = True
bg_frames = []
bg_collect_count = 0
bg_model = None
bg_calibration_frames = 25  # Reduced for quicker startup

# Performance tracking
frame_count = 0
fps_start_time = time.time()
fps = 0

# Gesture visualization
gesture_path = []
max_path_length = 20

# Display settings
display_grid = False
show_landmark_indices = False
use_bg_subtraction = False  # Disabled by default for better initial recognition

# Setup Kalman filter with optimized parameters
def setup_improved_kalman():
    kalman = cv2.KalmanFilter(4, 2)
    kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kalman.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 0.95, 0], [0, 0, 0, 0.95]], np.float32)
    
    # More balanced noise parameters
    kalman.processNoiseCov = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32) * 0.03
    kalman.measurementNoiseCov = np.array([[1, 0], [0, 1]], np.float32) * 0.1
    return kalman

# Initialize Kalman filter
kalman = setup_improved_kalman()
kalman_initialized = False

# IMPROVED finger pose detection function with strict requirements for other fingers
# def check_finger_pose(hand_landmarks):
#     """
#     Enhanced finger pose detection that strictly checks if only index finger is extended
#     and all other fingers are closed.
#     """
#     # Get landmarks for finger tips and joints
#     index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
#     index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
#     index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    
#     middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
#     middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
#     middle_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    
#     ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
#     ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
#     ring_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_MCP]
    
#     pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
#     pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]
#     pinky_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_MCP]
    
#     thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
#     thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    
#     wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
    
#     # 1. Check if index finger is extended (tip is above PIP joint)
#     index_extended = index_tip.y < index_pip.y
    
#     # 2. Check that middle finger is closed (tip is below or at the same level as PIP joint)
#     middle_closed = middle_tip.y >= middle_pip.y
    
#     # 3. Check that ring finger is closed (tip is below or at the same level as PIP joint)
#     ring_closed = ring_tip.y >= ring_pip.y
    
#     # 4. Check that pinky finger is closed (tip is below or at the same level as PIP joint)
#     pinky_closed = pinky_tip.y >= pinky_pip.y
    
#     # 5. Additional check for thumb (should be closer to palm than extended)
#     # Calculate distance from thumb tip to index MCP (base of index finger)
#     thumb_index_distance = np.sqrt(
#         (thumb_tip.x - index_mcp.x)**2 + 
#         (thumb_tip.y - index_mcp.y)**2 + 
#         (thumb_tip.z - index_mcp.z)**2)
    
#     # Calculate distance from thumb IP to index MCP as reference
#     thumb_ip_index_distance = np.sqrt(
#         (thumb_ip.x - index_mcp.x)**2 + 
#         (thumb_ip.y - index_mcp.y)**2 + 
#         (thumb_ip.z - index_mcp.z)**2)
    
#     # Thumb should be tucked in, not extended outward
#     thumb_closed = thumb_index_distance < thumb_ip_index_distance * 1.2
    
#     # Combine all conditions: index extended AND all other fingers closed
#     return index_extended and middle_closed and ring_closed and pinky_closed and thumb_closed

def check_finger_pose(hand_landmarks):
    """
    More lenient finger pose detection that focuses on index finger extension
    while being more forgiving about thumb position
    """
    # Get landmarks for finger tips and joints
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_pip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]

    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
    
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]
    
    # 1. Check if index finger is extended (tip is above PIP joint)
    # Add a small tolerance (0.02) to make detection more lenient
    index_extended = index_tip.y < index_pip.y - 0.02
    
    # 2. Check that other fingers are more closed than the index finger
    # Use relative comparison instead of absolute position
    index_extension = index_pip.y - index_tip.y  # How much index finger is extended
    
    thumb_closed = (thumb_pip.y - thumb_tip.y) < index_extension * 0.5
    middle_closed = (middle_pip.y - middle_tip.y) < index_extension * 0.5
    ring_closed = (ring_pip.y - ring_tip.y) < index_extension * 0.5
    pinky_closed = (pinky_pip.y - pinky_tip.y) < index_extension * 0.5
    
    # At least two other fingers should be detected as closed
    other_fingers_closed = sum([thumb_closed, middle_closed, ring_closed, pinky_closed]) >= 4
    
    # More lenient main condition: index must be clearly extended and most other fingers closed
    return index_extended and other_fingers_closed

def get_finger_tracking_point(hand_landmarks):
    """
    Get index fingertip position for tracking, with less filtering to improve responsiveness
    """
    # Use primarily the index fingertip for more precise control
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    
    # Weight heavily on the fingertip for more precise movements
    x = index_tip.x * 0.9 + index_pip.x * 0.1
    y = index_tip.y * 0.9 + index_pip.y * 0.1
    
    return x, y

def initialize_kalman(x, y):
    """Initialize Kalman filter with current position"""
    global kalman, kalman_initialized
    kalman.statePre = np.array([[x], [y], [0], [0]], np.float32)
    kalman.statePost = np.array([[x], [y], [0], [0]], np.float32)
    kalman_initialized = True

def update_kalman_with_movement_state(kalman, x, y, movement_speed=None):
    """
    Updates Kalman filter with improved parameters for smoother tracking
    """
    global kalman_initialized
    
    if not kalman_initialized:
        initialize_kalman(x, y)
        return x, y
    
    # Adjust process noise based on movement speed if provided
    if movement_speed is not None:
        # More responsive tracking for faster movements
        process_noise_factor = min(0.1, max(0.01, movement_speed * 0.006))
        kalman.processNoiseCov = np.array([[1, 0, 0, 0], [0, 1, 0, 0], 
                                           [0, 0, 1, 0], [0, 0, 0, 1]], np.float32) * process_noise_factor
    
    # Prediction
    prediction = kalman.predict()
    
    # Correction with measurement
    measurement = np.array([[x], [y]], np.float32)
    corrected = kalman.correct(measurement)
    
    return corrected[0, 0], corrected[1, 0]

def predict_hand_position(movement_history, elapsed_time, last_movement_speed=None):
    """
    Simplified prediction algorithm for better reliability
    """
    if len(movement_history) < 3:
        return None, 0
    
    # Use fewer positions for more responsive prediction
    recent_positions = list(movement_history)[-8:]
    
    if len(recent_positions) < 2:
        return recent_positions[-1], 0
    
    # Calculate velocities
    velocities = []
    
    for i in range(1, len(recent_positions)):
        prev_x, prev_y = recent_positions[i-1]
        curr_x, curr_y = recent_positions[i]
        
        # Calculate raw velocity
        vx = curr_x - prev_x
        vy = curr_y - prev_y
        velocities.append((vx, vy))
    
    # Calculate average velocity
    avg_vx = sum(v[0] for v in velocities) / len(velocities)
    avg_vy = sum(v[1] for v in velocities) / len(velocities)
    
    # Calculate current movement speed
    current_speed = np.sqrt(avg_vx**2 + avg_vy**2)
    
    # Simple linear prediction
    last_x, last_y = recent_positions[-1]
    
    # Time factor diminishes prediction strength over time
    time_factor = max(0.1, min(1.0, 1.0 - elapsed_time * 2))
    
    predicted_x = last_x + avg_vx * time_factor
    predicted_y = last_y + avg_vy * time_factor
    
    # Constrain predictions to screen boundaries
    predicted_x = max(0, min(frame_width, predicted_x))
    predicted_y = max(0, min(frame_height, predicted_y))
    
    return (int(predicted_x), int(predicted_y)), current_speed

def apply_enhanced_background_subtraction(image, bg_model):
    """
    Simplified background subtraction with better parameters for hand detection
    """
    # Calculate absolute difference from background
    diff = cv2.absdiff(image, bg_model)
    
    # Convert to grayscale
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    
    # Apply moderate blur to reduce noise while preserving hand detail
    diff_gray = cv2.GaussianBlur(diff_gray, (5, 5), 0)
    
    # Use a fixed threshold for more consistent results
    _, motion_mask = cv2.threshold(diff_gray, 20, 255, cv2.THRESH_BINARY)
    
    # Morphological operations
    kernel = np.ones((5, 5), np.uint8)
    motion_mask = cv2.dilate(motion_mask, kernel, iterations=1)
    motion_mask = cv2.erode(motion_mask, kernel, iterations=1)
    
    # Apply the mask to the original image
    masked_image = cv2.bitwise_and(image, image, mask=motion_mask)
    
    return masked_image, motion_mask

# Function to visualize finger state (for debugging)
def draw_finger_state(image, hand_landmarks, is_correct_pose):
    """
    Draw visual indicators for each finger's state (extended or closed)
    """
    # Define finger names and corresponding tip landmarks
    fingers = [
        ("INDEX", mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.INDEX_FINGER_PIP),
        ("MIDDLE", mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP),
        ("RING", mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.RING_FINGER_PIP),
        ("PINKY", mp_hands.HandLandmark.PINKY_FINGER_TIP, mp_hands.HandLandmark.PINKY_FINGER_PIP),
        ("THUMB", mp_hands.HandLandmark.THUMB_TIP, mp_hands.HandLandmark.THUMB_IP)
    ]
    
    # Draw state for each finger
    for i, (name, tip_id, pip_id) in enumerate(fingers):
        tip = hand_landmarks.landmark[tip_id]
        pip = hand_landmarks.landmark[pip_id]
        
        # Check if finger is extended (except for thumb which uses a different method)
        if name != "THUMB":
            is_extended = tip.y < pip.y
        else:
            # For thumb, use a simplified check
            is_extended = not (hand_landmarks.landmark[tip_id].x < hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP].x)
        
        # Only display indication if we're in debug mode
        if show_landmark_indices:
            # Get position to draw text
            text_x = 10
            text_y = 210 + i * 20
            
            # Draw indicator
            status = "EXTENDED" if is_extended else "CLOSED"
            color = (0, 0, 255) if ((name == "INDEX") != is_extended) else (0, 255, 0)
            cv2.putText(image, f"{name}: {status}", (text_x, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Show whether the overall pose is correct
    if show_landmark_indices:
        cv2.putText(image, f"POSE: {'CORRECT' if is_correct_pose else 'INCORRECT'}", 
                    (10, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                    (0, 255, 0) if is_correct_pose else (0, 0, 255), 2)

# Function to reset tracking after hand disappearance
def reset_tracking_state():
    """Reset all tracking-related variables when hand disappears"""
    global tracking_gesture, start_finger_x, start_finger_y, gesture_start_time
    global movement_history, gesture_path, kalman_initialized
    
    # Reset gesture tracking
    tracking_gesture = False
    start_finger_x = None
    start_finger_y = None
    gesture_start_time = None
    
    # Clear history and path
    movement_history.clear()
    gesture_path = []
    
    # Reset Kalman filter
    kalman_initialized = False

print("Enhanced Hand Gesture PowerPoint Control")
print("------------------------------------------")
print("Show ONLY index finger extended and:")
print("  - Move RIGHT to LEFT for NEXT slide")
print("  - Move LEFT to RIGHT for PREVIOUS slide")
print("Press 'q' to quit")
print("Press 'd' to toggle debug display")
print("Press 'i' to toggle landmark indices display")
print("Press 'r' to recalibrate background")
print("Press 'b' to toggle background subtraction")
print("  - Use '+'/'-' keys to adjust maximum gesture angle")

try:
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Error: Failed to grab frame")
            break
            
        image = cv2.flip(image, 1)
        original_image = image.copy()
        
        # Calculate FPS
        frame_count += 1
        if frame_count >= 10:
            current_time = time.time()
            fps = frame_count / (current_time - fps_start_time)
            fps_start_time = current_time
            frame_count = 0
        
        # Background calibration phase
        if calibration_phase:
            if bg_collect_count < bg_calibration_frames:
                if bg_collect_count == 0:
                    print("Background calibration in progress. Please keep hands out of frame...")
                
                bg_frames.append(image)
                bg_collect_count += 1
                
                cv2.putText(image, f"Calibrating: {bg_collect_count}/{bg_calibration_frames}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow('Enhanced Hand Gesture Control', image)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            else:
                print("Calibration complete. You can now use hand gestures.")
                bg_model = np.mean(np.array(bg_frames), axis=0).astype(np.uint8)
                calibration_phase = False
                bg_frames = []
        
        # Background subtraction - only use if enabled
        process_image = image
        if use_bg_subtraction and bg_model is not None:
            masked_image, motion_mask = apply_enhanced_background_subtraction(image, bg_model)
            if np.sum(motion_mask) > 1000:  # Only use if significant motion detected
                process_image = masked_image
        
        # Draw boundary line
        cv2.line(image, (0, int(boundary_line_y)), (frame_width, int(boundary_line_y)), (0, 0, 255), 2)
        
        # Convert to RGB for MediaPipe
        image_rgb = cv2.cvtColor(process_image, cv2.COLOR_BGR2RGB)
        
        # Process the image with MediaPipe Hands - increased complexity for better detection
        results = hands.process(image_rgb)
        
        # Add UI elements
        cv2.putText(image, "Enhanced Hand Gesture Control", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(image, f"FPS: {fps:.1f}", (frame_width - 120, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display cooldown if active
        if cooldown_active:
            cooldown_remaining = max(0, gesture_cooldown - (time.time() - last_gesture_time))
            if cooldown_remaining > 0:
                cv2.putText(image, f"Cooldown: {cooldown_remaining:.1f}s", (frame_width - 200, 120), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cooldown_active = False
        
        # Display last detected gesture
        if gesture_direction and time.time() - last_gesture_time < 2:
            cv2.putText(image, f"Gesture: {gesture_direction}", (10, frame_height - 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Init tracking variables for this frame
        fingers_above_line = False
        current_finger_x = None
        current_finger_y = None
        is_correct_finger_pose = False
        hand_detected = False
        current_movement_speed = None
        current_time = time.time()
        
        # Track hand disappearance/reappearance
        if not results.multi_hand_landmarks:
            # No hands detected in this frame
            if hand_disappearance_time is None:
                hand_disappearance_time = current_time
                hand_reappearance_time = None
            
            # Check if hand has been gone long enough to reset tracking
            if hand_disappearance_time is not None and current_time - hand_disappearance_time > hand_absence_threshold:
                if tracking_gesture or len(movement_history) > 0:
                    print("Hand absent for threshold period - resetting tracking state")
                    reset_tracking_state()
        else:
            # Hand detected
            if hand_disappearance_time is not None:
                # Hand has reappeared
                if hand_reappearance_time is None:
                    hand_reappearance_time = current_time
                    
                # If hand disappeared for significant time and now reappeared, reset tracking
                if current_time - hand_reappearance_time < 0.1 and hand_disappearance_time is not None:
                    time_gone = hand_reappearance_time - hand_disappearance_time
                    if time_gone > hand_absence_threshold:
                        print(f"Hand reappeared after {time_gone:.2f}s absence - resetting tracking")
                        reset_tracking_state()
                        
                hand_disappearance_time = None
        
        # Hand landmark processing
        if results.multi_hand_landmarks:
            hand_detected = True
            lost_track_time = None
            prediction_buffer = []
            
            for hand_landmarks in results.multi_hand_landmarks:
                # Check if the hand is in the correct pose for tracking
                is_correct_finger_pose = check_finger_pose(hand_landmarks)
                
                # Draw hand landmarks
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())
                
                # Show landmark indices if enabled
                if show_landmark_indices:
                    for idx, landmark in enumerate(hand_landmarks.landmark):
                        x = int(landmark.x * image.shape[1])
                        y = int(landmark.y * image.shape[0])
                        cv2.putText(image, str(idx), (x, y), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    
                    # Display finger state indicators
                    draw_finger_state(image, hand_landmarks, is_correct_finger_pose)
                
                # Get tracking point from the index finger
                finger_x, finger_y = get_finger_tracking_point(hand_landmarks)
                raw_finger_x = int(finger_x * image.shape[1])
                raw_finger_y = int(finger_y * image.shape[0])
                
                # Calculate movement speed if we have previous positions
                if previous_finger_x is not None and previous_finger_y is not None:
                    dx = raw_finger_x - previous_finger_x
                    dy = raw_finger_y - previous_finger_y
                    current_movement_speed = np.sqrt(dx*dx + dy*dy)
                else:
                    current_movement_speed = 0
                
                # Apply Kalman filtering for smoother tracking with adaptive parameters
                smooth_x, smooth_y = update_kalman_with_movement_state(kalman, raw_finger_x, raw_finger_y, current_movement_speed)
                current_finger_x = int(smooth_x)
                current_finger_y = int(smooth_y)
                
                # Store the position for prediction if tracking is lost
                last_known_position = (current_finger_x, current_finger_y)
                last_movement_speed = current_movement_speed
                
                # Check if finger is above boundary line
                if current_finger_y < boundary_line_y:
                    fingers_above_line = True
                    
                    # Visual feedback based on hand pose
                    if is_correct_finger_pose:
                        cv2.circle(image, (current_finger_x, current_finger_y), 10, (0, 255, 0), -1)
                        cv2.putText(image, "Correct Pose!", (10, 60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    else:
                        cv2.circle(image, (current_finger_x, current_finger_y), 8, (0, 255, 255), -1)
                        cv2.putText(image, "Need only index finger", (10, 60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                else:
                    cv2.circle(image, (current_finger_x, current_finger_y), 8, (128, 128, 128), -1)
                
                # Record gesture path for visualization when in correct position
                if fingers_above_line and is_correct_finger_pose:
                    gesture_path.append((current_finger_x, current_finger_y))
                    if len(gesture_path) > max_path_length:
                        gesture_path.pop(0)
                
                # Draw the gesture path with gradient colors
                if len(gesture_path) > 1:
                    for i in range(1, len(gesture_path)):
                        thickness = 2
                        alpha = i / len(gesture_path)
                        color = (0, int(255 * alpha), int(255 * (1-alpha)))
                        cv2.line(image, gesture_path[i-1], gesture_path[i], color, thickness)
                
                # Gesture tracking logic
                if fingers_above_line and is_correct_finger_pose:
                    # Add position to movement history ONLY if hand is continuously present
                    # (don't create false connections between old and new hand positions)
                    if len(movement_history) == 0 or hand_disappearance_time is None:
                        movement_history.append((current_finger_x, current_finger_y))
                    
                    # Start tracking new gesture if not already tracking and not in cooldown
                    if not tracking_gesture and not cooldown_active and current_time - last_gesture_time > gesture_cooldown:
                        tracking_gesture = True
                        start_finger_x = current_finger_x
                        start_finger_y = current_finger_y
                        gesture_start_time = current_time
                    
                    # Tracking in progress
                    if tracking_gesture:
                        elapsed_time = current_time - gesture_start_time
                        
                        # Display tracking information
                        cv2.putText(image, f"Tracking: {elapsed_time:.1f}s", (10, 90), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # Calculate movement delta
                        delta_x = current_finger_x - start_finger_x
                        delta_y = abs(current_finger_y - start_finger_y)
                        
                        # Show movement information
                        cv2.putText(image, f"Delta X: {delta_x}", (10, 120), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(image, f"Delta Y: {delta_y}", (10, 150), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # Calculate angle between movement vector and horizontal
                        if delta_x != 0:
                            movement_angle = abs(np.degrees(np.arctan2(delta_y, abs(delta_x))))
                        else:
                            movement_angle = 90
                            
                        cv2.putText(image, f"Angle: {movement_angle:.1f}°", (10, 180), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                                
                        # Detect horizontal gesture with angle constraint
                        if abs(delta_x) > horizontal_movement_threshold and movement_angle <= max_gesture_angle:
                            # Require minimum elapsed time to avoid accidental triggers
                            if elapsed_time > 0.1:  # Reduced time for more responsive detection
                                if delta_x < 0:
                                    print("Detected: Next slide gesture")
                                    pyautogui.press('right')
                                    gesture_direction = "NEXT slide"
                                    last_gesture_time = current_time
                                    cooldown_active = True
                                    gesture_count += 1
                                else:
                                    print("Detected: Previous slide gesture")
                                    pyautogui.press('left')
                                    gesture_direction = "PREVIOUS slide"
                                    last_gesture_time = current_time
                                    cooldown_active = True
                                    gesture_count += 1
                                
                                tracking_gesture = False
                                gesture_path = []
                                movement_history.clear()  # Clear history after successful gesture
                            
                        # Cancel tracking if vertical movement too large or timeout
                        elif delta_y > vertical_movement_threshold or elapsed_time > 1.0:
                            tracking_gesture = False
                
                else:
                    # Reset tracking if pose is lost
                    if tracking_gesture:
                        # Short allowance for recovery
                        if time.time() - gesture_start_time < 0.2:
                            pass  # Keep tracking
                        else:
                            tracking_gesture = False
        else:
            # No hand detected
            hand_detected = False
            
            # Try to predict hand position if recently lost
            if last_known_position is not None:
                if lost_track_time is None:
                    lost_track_time = current_time
                
                # Calculate time since losing track
                time_since_lost = current_time - lost_track_time
                
                # Only predict if we lost track recently and were previously tracking a gesture
                if time_since_lost < prediction_max_age and tracking_gesture:
                    predicted_result, predicted_speed = predict_hand_position(
                        movement_history, time_since_lost, last_movement_speed)
                    
                    if predicted_result:
                        current_finger_x, current_finger_y = predicted_result
                        current_movement_speed = predicted_speed
                        
                        # Apply Kalman smoothing to prediction
                        smooth_x, smooth_y = update_kalman_with_movement_state(
                            kalman, current_finger_x, current_finger_y, current_movement_speed)
                        current_finger_x, current_finger_y = int(smooth_x), int(smooth_y)
                        
                        # Visualize predicted position
                        cv2.circle(image, (current_finger_x, current_finger_y), 10, (0, 0, 255), -1)
                        cv2.putText(image, "Predicted", (current_finger_x + 10, current_finger_y), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        
                        # Continue tracking path if above boundary
                        if current_finger_y < boundary_line_y:
                            gesture_path.append((current_finger_x, current_finger_y))
                            if len(gesture_path) > max_path_length:
                                gesture_path.pop(0)
                        
                        # Continue gesture tracking with prediction, but with limited capabilities
                        if tracking_gesture:
                            elapsed_time = current_time - gesture_start_time
                            # Only allow short predictions to complete a gesture
                            if elapsed_time > 0.3:  # If gesture is nearly complete
                                tracking_gesture = False
                else:
                    # Give up on prediction after timeout
                    if tracking_gesture and time.time() - lost_track_time > prediction_max_age:
                        print("Tracking lost - resetting gesture tracking")
                        tracking_gesture = False
                        gesture_path = []
                        kalman_initialized = False  # Reset Kalman filter when tracking is lost
        
        # Update previous finger position
        previous_finger_x = current_finger_x
        previous_finger_y = current_finger_y
        
        # Draw gesture path with gradient colorization
        if len(gesture_path) > 1:
            for i in range(1, len(gesture_path)):
                thickness = int(i / 5) + 1  # Progressive thickness for better visualization
                alpha = i / len(gesture_path)
                color = (0, int(255 * alpha), int(255 * (1-alpha)))
                cv2.line(image, gesture_path[i-1], gesture_path[i], color, thickness)
                
                # Draw arrow at the end of the path to indicate direction
                if i == len(gesture_path) - 1 and i > 3:
                    # Calculate direction vector
                    dir_x = gesture_path[i][0] - gesture_path[i-3][0]
                    dir_y = gesture_path[i][1] - gesture_path[i-3][1]
                    # Normalize and scale
                    length = np.sqrt(dir_x**2 + dir_y**2)
                    if length > 0:
                        dir_x = dir_x / length * 15
                        dir_y = dir_y / length * 15
                        # Draw direction arrow
                        cv2.arrowedLine(image, gesture_path[i], 
                                      (int(gesture_path[i][0] + dir_x), 
                                       int(gesture_path[i][1] + dir_y)), 
                                      (0, 200, 255), 2, tipLength=0.5)
        else:
            # Clear path after timeout if hand is not detected
            if not hand_detected and (lost_track_time is None or time.time() - lost_track_time > 0.3):
                gesture_path = []
        
        # Display hand absence/presence state when debugging is enabled
        if show_landmark_indices:
            if hand_disappearance_time is not None:
                time_gone = current_time - hand_disappearance_time
                cv2.putText(image, f"Hand absent: {time_gone:.2f}s", (10, 340), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            elif hand_reappearance_time is not None and current_time - hand_reappearance_time < 1.0:
                cv2.putText(image, f"Hand reappeared", (10, 340), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                          
            # Show history count
            cv2.putText(image, f"History points: {len(movement_history)}", (10, 370), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Create the display grid if enabled
        if display_grid and use_bg_subtraction and bg_model is not None:
            # Stack images for debug display
            top_row = np.hstack((image, masked_image))
            
            motion_mask_colored = cv2.cvtColor(motion_mask, cv2.COLOR_GRAY2BGR)
            bg_model_display = bg_model.copy()
            
            bottom_row = np.hstack((bg_model_display, motion_mask_colored))
            display = np.vstack((top_row, bottom_row))
            
            h, w = display.shape[:2]
            half_w = w // 2
            half_h = h // 2
            
            # Add labels to the grid
            cv2.putText(display, "Camera Feed", (10, 20), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(display, "Masked Image", (half_w + 10, 20), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(display, "Background Model", (10, half_h + 20), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(display, "Motion Mask", (half_w + 10, half_h + 20), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Add instruction text
            cv2.putText(display, "RIGHT to LEFT -> NEXT", (w - 230, h - 80), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(display, "LEFT to RIGHT -> PREVIOUS", (w - 250, h - 60), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Resize if needed
            if w > 1280 or h > 720:
                scale = min(1280 / w, 720 / h)
                display = cv2.resize(display, (int(w * scale), int(h * scale)))
        else:
            # Add instruction text to main display
            instruction_text = [
                "Show ONLY index finger extended",
                "RIGHT to LEFT -> NEXT slide",
                "LEFT to RIGHT -> PREVIOUS slide",
                f"Max angle: {max_gesture_angle}° (use '+'/'-')"
            ]
            
            for i, text in enumerate(instruction_text):
                y_pos = frame_height - 100 + (i * 20)
                cv2.putText(image, text, (10, y_pos), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            display = image
            
            # Display tracking quality indicator
            if hand_detected and is_correct_finger_pose and current_movement_speed is not None:
                # Adaptive quality indicator based on speed and tracking confidence
                if current_movement_speed < 10:
                    quality = "High"
                    color = (0, 255, 0)
                elif current_movement_speed < 30:
                    quality = "Medium"
                    color = (0, 255, 255)
                else:
                    quality = "Low"
                    color = (0, 165, 255)
                    
                cv2.putText(display, f"Tracking Quality: {quality}", (frame_width - 220, 60), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Display movement speed
                cv2.putText(display, f"Speed: {int(current_movement_speed)}", (frame_width - 220, 90), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Show the image
        cv2.imshow('Enhanced Hand Gesture Control', display)
        
        # Process keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('d'):
            display_grid = not display_grid
            print(f"Debug display: {'On' if display_grid else 'Off'}")
        elif key == ord('i'):
            show_landmark_indices = not show_landmark_indices
            print(f"Landmark indices: {'On' if show_landmark_indices else 'Off'}")
        elif key == ord('r'):
            print("Recalibrating background...")
            calibration_phase = True
            bg_collect_count = 0
            bg_frames = []
            kalman_initialized = False  # Reset Kalman filter on recalibration
        elif key == ord('b'):
            use_bg_subtraction = not use_bg_subtraction
            print(f"Background subtraction: {'On' if use_bg_subtraction else 'Off'}")
        elif key == ord('+') or key == ord('='):
            max_gesture_angle = min(60, max_gesture_angle + 5)
            print(f"Maximum gesture angle: {max_gesture_angle}°")
        elif key == ord('-') or key == ord('_'):
            max_gesture_angle = max(5, max_gesture_angle - 5)
            print(f"Maximum gesture angle: {max_gesture_angle}°")
        elif key == ord('k'):
            # Toggle advanced tracking features for testing
            kalman_initialized = False
            print("Reset Kalman filter")
        elif key == ord('c'):
            # Manually clear history for testing
            movement_history.clear()
            print("Manually cleared movement history")

except Exception as e:
    print(f"Error occurred: {e}")
    import traceback
    traceback.print_exc()

finally:
    hands.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Hand gesture control terminated. Detected {gesture_count} gestures.")
