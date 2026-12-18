; Inno Setup スクリプト（先に scripts\build_exe.ps1 で dist\KuseFont を作っておく）
; ユーザー単位インストール（管理者権限不要）

#define AppName "KuseFont"
#define AppVersion "0.1.0"

[Setup]
AppId={{6B1E3C1A-6F2D-4C7E-9A51-3F0A6B2C9D14}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=KuseFont-{#AppVersion}-setup
Compression=lzma2
SolidCompression=yes

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"

[Files]
Source: "..\dist\KuseFont\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\KuseFont.exe"
Name: "{userdesktop}\{#AppName}"; Filename: "{app}\KuseFont.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "デスクトップにアイコンを作成"; Flags: unchecked

[Run]
Filename: "{app}\KuseFont.exe"; Description: "KuseFont を起動"; Flags: nowait postinstall skipifsilent
