import PyInstaller.__main__
import os
import site
import sys
import pkgutil

# Get mediapipe package path
mediapipe_path = None
for path in site.getsitepackages():
    if os.path.exists(os.path.join(path, 'mediapipe')):
        mediapipe_path = os.path.join(path, 'mediapipe')
        break

if not mediapipe_path:
    print("ERROR: MediaPipe package not found!")
    sys.exit(1)
    
print(f"Found MediaPipe at: {mediapipe_path}")

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Define the path to your main Python script
main_script = os.path.join(script_dir, 'hand_gesture_control.py')

# Build command
commands = [
    main_script,
    '--name=HandGestureControl',
    '--onefile',
    # '--windowed',  # Remove this if you want a console window
    f'--add-data={mediapipe_path}{os.pathsep}mediapipe',
    '--collect-all=mediapipe',
    '--collect-all=cv2',
    '--hidden-import=cv2',
    '--hidden-import=mediapipe',
    '--hidden-import=pyautogui',
    '--hidden-import=numpy',
    '--hidden-import=collections'
]

# Add icon if it exists
icon_path = os.path.join(script_dir, 'icon.ico')
if os.path.exists(icon_path):
    commands.append(f'--icon={icon_path}')

# Run PyInstaller
print("Running PyInstaller with commands:", commands)
PyInstaller.__main__.run(commands)