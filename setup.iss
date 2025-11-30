[Setup]
AppName=Hand Gesture Control
AppVersion=1.0
DefaultDirName={pf}\HandGestureControl
DefaultGroupName=Hand Gesture Control
OutputDir=Output
OutputBaseFilename=HandGestureControl_Setup
Compression=lzma
SolidCompression=yes

[Files]
Source: "dist\HandGestureControl.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "README.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\Hand Gesture Control"; Filename: "{app}\HandGestureControl.exe"
Name: "{group}\Uninstall Hand Gesture Control"; Filename: "{uninstallexe}"
Name: "{commondesktop}\Hand Gesture Control"; Filename: "{app}\HandGestureControl.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"