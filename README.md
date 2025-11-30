# Hand Gesture Control for PowerPoint

This application enables you to control PowerPoint presentations using hand gestures captured by your webcam.

## Instructions
1. Download the given files and run build_exe.py with the following command.
   ```bash
   python build_exe.py
   ```
2. After completion, go to dist folder, there you will find a exe file named "HandGestureControl.exe".
3. Run HandGestureControl.exe
4. Position yourself in front of your webcam
5. Follow the on-screen calibration instructions
6. Use these gestures to control your presentation:
   - Show ONLY your index finger and move RIGHT to LEFT to advance to the NEXT slide
   - Show ONLY your index finger and move LEFT to RIGHT to go to the PREVIOUS slide

## Keyboard Shortcuts

- Press 'q' to quit
- Press 'd' to toggle debug display
- Press 'i' to toggle landmark indices display
- Press 'r' to recalibrate background
- Press 'b' to toggle background subtraction
- Press '+'/'-' keys to adjust maximum gesture angle
- Press '['/']' keys to adjust gesture cooldown time

## Requirements

- A webcam
- Windows 7/8/10/11
- No additional software required (all dependencies are included)

## Troubleshooting

If you experience issues with camera detection:
1. Ensure your webcam is properly connected
2. Try restarting the application
3. Use the 'r' key to recalibrate

For more assistance, contact: plabondutta0@gmail.com
