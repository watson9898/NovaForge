using System;
using System.IO;
using System.Diagnostics;
using System.Text;
using System.Reflection;
using System.Runtime.InteropServices;

[assembly: AssemblyTitle("NovaForge")]
[assembly: AssemblyProduct("NovaForge")]
[assembly: AssemblyVersion("5.0.0.0")]

class Launcher {
    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    static extern int SetCurrentProcessExplicitAppUserModelID(string id);

    static int Main() {
        SetCurrentProcessExplicitAppUserModelID("NovaForge.Terminal");
        Console.OutputEncoding = new UTF8Encoding(false);
        Console.Title = "NovaForge";
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string py = Path.Combine(root, ".venv", "Scripts", "python.exe");
        if (!File.Exists(py)) py = "python.exe";
        var options = new ProcessStartInfo(py, "-B -X utf8 -m nova_forge chat");
        options.WorkingDirectory = root;
        options.UseShellExecute = false;
        options.EnvironmentVariables["PYTHONUTF8"] = "1";
        Console.CancelKeyPress += delegate(object sender, ConsoleCancelEventArgs e) { e.Cancel = true; };
        try {
            Console.WriteLine("  NovaForge   /   Preparando o ambiente local...");
            using (var child = Process.Start(options)) {
                child.WaitForExit();
                if (child.ExitCode == 0 || child.ExitCode == 130) return 0;
            }
        } catch (Exception error) { Console.Error.WriteLine(error.Message); }
        Console.Error.WriteLine("Confira Python 3.10+ e execute python -m pip install -e .[full] na pasta do aplicativo.");
        if (!Console.IsInputRedirected) { Console.WriteLine("Enter para sair."); Console.ReadLine(); }
        return 1;
    }
}
