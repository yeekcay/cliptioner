; Cliptioner installer (bootstrap edition)
; The installer ships the app plus a small launcher exe (~30 MB total).
; Python, PyTorch, WhisperX and ffmpeg are downloaded on first launch by
; setup.ps1, which keeps the installer small and updates painless.
; Build with: installer\build_installer.bat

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
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
OutputDir=..\installer_output
OutputBaseFilename=Cliptioner_Setup_{#MyAppVersion}
SetupIconFile=..\branding\cliptioner.ico
WizardImageFile=..\branding\installer-wizard.bmp,..\branding\installer-wizard@2x.bmp
WizardSmallImageFile=..\branding\installer-small.bmp,..\branding\installer-small@2x.bmp
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
ArchitecturesAllowed=x64compatible
MinVersion=10.0
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Dirs]
Name: "{app}\INPUT_VIDEOS"
Name: "{app}\OUTPUT_VIDEOS"
Name: "{app}\EXTRACTED_CLIPS"
Name: "{app}\TRANSCRIPTIONS"
Name: "{app}\BACKGROUND_VIDEOS"

[Files]
Source: "Cliptioner.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "setup.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "setup.ps1"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "tools\uv.exe"; DestDir: "{app}\installer\tools"; Flags: ignoreversion
Source: "..\*.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\.env.example"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\modules\*"; DestDir: "{app}\modules"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "*__pycache__*,*.pyc,*.pyo"
Source: "..\web\*"; DestDir: "{app}\web"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\branding\app-icon-256.png"; DestDir: "{app}\branding"; Flags: ignoreversion
Source: "..\branding\cliptioner.ico"; DestDir: "{app}\branding"; Flags: ignoreversion
Source: "..\fonts\*"; DestDir: "{app}\fonts"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName} (first launch downloads components)"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Remove the downloaded dependencies and caches. The user's own files
; (videos in INPUT_VIDEOS etc.) are left alone.
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\ffmpeg"
Type: filesandordirs; Name: "{app}\installer"
Type: filesandordirs; Name: "{app}\__pycache__"

[Code]
// After a normal (non-silent) uninstall, offer to also remove the big
// downloaded components and/or the user's own files. Both default to No;
// under /VERYSILENT nothing is asked and nothing extra is deleted.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  UserProfile: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    if MsgBox('Delete downloaded AI components too?' + #13#10 + #13#10 +
              'Removes the Hugging Face model cache (WhisperX + speaker models), ' +
              'the uv-managed Python and the uv package cache - several GB. ' +
              'Keep them if you might reinstall. Ollama and its models are never touched.',
              mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
    begin
      UserProfile := ExpandConstant('{%USERPROFILE}');
      DelTree(UserProfile + '\.cache\huggingface', True, True, True);
      DelTree(UserProfile + '\.cache\torch', True, True, True);
      DelTree(ExpandConstant('{userappdata}\uv\python'), True, True, True);
      DelTree(ExpandConstant('{localappdata}\uv\cache'), True, True, True);
    end;

    if MsgBox('Delete your files in the install folder too?' + #13#10 + #13#10 +
              'Removes everything left in the Cliptioner folder: INPUT_VIDEOS, ' +
              'OUTPUT_VIDEOS, EXTRACTED_CLIPS, TRANSCRIPTIONS and your saved keys (.env).',
              mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
    begin
      DelTree(ExpandConstant('{app}'), True, True, True);
    end;
  end;
end;
