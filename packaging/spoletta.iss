; Inno Setup script for the Windows installer:
;   iscc /DAppVersion=0.3.0 packaging\spoletta.iss
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{6F1E2C1A-5B57-4C0E-9D57-53504F4C4554}
AppName=Spoletta
AppVersion={#AppVersion}
AppPublisher=Spoletta
AppPublisherURL=https://github.com/fedeb95/spoletta
DefaultDirName={autopf}\Spoletta
DefaultGroupName=Spoletta
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=Spoletta-{#AppVersion}-windows-setup
SetupIconFile=icon.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
LicenseFile=..\LICENSE

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\Spoletta\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Spoletta"; Filename: "{app}\Spoletta.exe"
Name: "{autodesktop}\Spoletta"; Filename: "{app}\Spoletta.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Spoletta.exe"; Description: "{cm:LaunchProgram,Spoletta}"; Flags: nowait postinstall skipifsilent
