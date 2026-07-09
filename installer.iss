; Cliptioner Installer Script for Inno Setup
; Build the exe first with: venv_new\Scripts\python -m PyInstaller cliptioner.spec
; Then compile this with: iscc installer.iss

#define MyAppName "Cliptioner"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "Cliptioner"
#define MyAppURL "https://github.com/yeekcay/cliptioner"
#define MyAppExeName "Cliptioner.exe"

[Setup]
AppId={{B8F3A2E1-7C4D-4E9F-A1B6-3D5E8F7C9A2B}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
OutputDir=installer_output
OutputBaseFilename=Cliptioner_Setup_{#MyAppVersion}
SetupIconFile=assets\cliptioner.ico
WizardImageFile=assets\cliptioner_256.bmp
WizardSmallImageFile=assets\cliptioner_64.bmp
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesInstallIn64BitMode=x64
ArchitecturesAllowed=x64

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "dist\Cliptioner\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{commondesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
