// Cliptioner launcher.
// On first launch it runs setup.bat (which creates the Python environment and
// downloads dependencies), then starts the app with pythonw so no console
// window stays open. Bundled ffmpeg (installed by setup.ps1) is added to PATH
// for the app process.
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

[assembly: AssemblyTitle("Cliptioner")]
[assembly: AssemblyVersion("1.1.1.0")]
[assembly: AssemblyFileVersion("1.1.1.0")]

internal static class Launcher
{
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int MessageBox(IntPtr hWnd, string text, string caption, uint type);

    [STAThread]
    private static int Main()
    {
        string appDir = AppDomain.CurrentDomain.BaseDirectory;
        if (!File.Exists(Path.Combine(appDir, "ui.py")))
        {
            MessageBox(IntPtr.Zero,
                "Cliptioner.exe is the app launcher and must be run from an installed Cliptioner folder.\n\n" +
                "To install Cliptioner, run installer_output\\Cliptioner_Setup_*.exe.\n" +
                "To run from source, use start.bat or 'python ui.py' in the project root.",
                "Cliptioner", 0x30);
            return 1;
        }
        string pythonw = Path.Combine(appDir, "venv", "Scripts", "pythonw.exe");
        // setup.ps1 writes this marker only after every step succeeds, so a
        // half-finished install triggers setup again instead of a silent fail.
        bool ready = File.Exists(Path.Combine(appDir, "venv", ".setup-ok"))
                     && File.Exists(pythonw);

        if (!ready)
        {
            string setupBat = Path.Combine(appDir, "setup.bat");
            if (!File.Exists(setupBat))
            {
                MessageBox(IntPtr.Zero,
                    "Cliptioner's setup files are missing. Please reinstall Cliptioner.",
                    "Cliptioner", 0x10);
                return 1;
            }

            Process setup = Process.Start(new ProcessStartInfo
            {
                FileName = setupBat,
                WorkingDirectory = appDir,
                UseShellExecute = true,
            });
            setup.WaitForExit();

            if (!File.Exists(pythonw) || !File.Exists(Path.Combine(appDir, "venv", ".setup-ok")))
            {
                MessageBox(IntPtr.Zero,
                    "Setup did not finish. Open the Cliptioner folder and run setup.bat to see what went wrong.",
                    "Cliptioner", 0x10);
                return 1;
            }
        }

        var info = new ProcessStartInfo
        {
            FileName = pythonw,
            Arguments = "ui.py",
            WorkingDirectory = appDir,
            UseShellExecute = false,
            CreateNoWindow = true,
        };

        string ffmpegBin = Path.Combine(appDir, "ffmpeg", "bin");
        if (Directory.Exists(ffmpegBin))
            info.EnvironmentVariables["PATH"] = ffmpegBin + ";" + info.EnvironmentVariables["PATH"];

        try
        {
            Process.Start(info);
        }
        catch (Exception ex)
        {
            MessageBox(IntPtr.Zero, "Could not start Cliptioner:\n" + ex.Message, "Cliptioner", 0x10);
            return 1;
        }
        return 0;
    }
}
