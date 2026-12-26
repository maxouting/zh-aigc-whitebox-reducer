using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace ZhAigcGuiLauncher
{
    static class Program
    {
        [STAThread]
        static void Main(string[] args)
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory;
            string pythonExe = FindPython(exeDir);
            string serverScript = FindServerScript(exeDir);
            string profileDir = Environment.GetEnvironmentVariable("AIGC_GUI_PROFILE");
            if (string.IsNullOrWhiteSpace(profileDir))
            {
                profileDir = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "ZhAigcDetector",
                    "profile"
                );
            }

            if (string.IsNullOrEmpty(pythonExe) || !File.Exists(pythonExe))
            {
                MessageBox.Show(
                    "未找到 Python 解释器。请将 python.exe 加入系统 PATH，或设置环境变量 AIGC_PYTHON。",
                    "中文论文 AIGC 白盒检测",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return;
            }
            if (string.IsNullOrEmpty(serverScript) || !File.Exists(serverScript))
            {
                MessageBox.Show(
                    "未找到后端服务脚本 aigc_gui_server.py。\n请确保 EXE 位于项目根目录或 scripts 目录中。",
                    "中文论文 AIGC 白盒检测",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return;
            }

            int port = GetFreeTcpPort();
            string initialFile = (args != null && args.Length > 0 && File.Exists(args[0])) ? args[0] : "";

            var argBuilder = new StringBuilder();
            argBuilder.Append("\"").Append(serverScript).Append("\" --port ").Append(port);
            if (!string.IsNullOrEmpty(initialFile))
            {
                argBuilder.Append(" --file \"").Append(initialFile).Append("\"");
            }

            var psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                Arguments = argBuilder.ToString(),
                UseShellExecute = false,
                CreateNoWindow = true,
                WindowStyle = ProcessWindowStyle.Hidden,
                WorkingDirectory = Path.GetDirectoryName(serverScript)
            };

            Process serverProc;
            try
            {
                serverProc = Process.Start(psi);
            }
            catch (Exception ex)
            {
                MessageBox.Show("启动本地检测引擎失败：\n" + ex.Message, "中文论文 AIGC 白盒检测", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }

            string url = "http://127.0.0.1:" + port + "/";
            string pingUrl = "http://127.0.0.1:" + port + "/api/status?ping=1";
            if (!WaitForServer(pingUrl, 15000, serverProc))
            {
                try { if (!serverProc.HasExited) serverProc.Kill(); } catch { }
                MessageBox.Show("本地检测服务启动超时或异常退出，请检查 Python 依赖是否安装完整。", "中文论文 AIGC 白盒检测", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }

            string edgePath = FindEdge();
            try
            {
                if (!string.IsNullOrEmpty(edgePath))
                {
                    Directory.CreateDirectory(profileDir);
                    string edgeArgs = string.Format(
                        "--app=\"{0}\" --window-size=1280,860 --user-data-dir=\"{1}\" " +
                        "--no-first-run --no-default-browser-check --no-proxy-server " +
                        "--disable-sync --disable-background-networking --disable-component-update --disable-extensions " +
                        "--disable-background-timer-throttling --disable-renderer-backgrounding --disable-backgrounding-occluded-windows " +
                        "--disable-features=msEdgeSidebarV2,msEdgeShoppingAssistant,msEdgeWallet",
                        url, profileDir
                    );
                    Process.Start(new ProcessStartInfo
                    {
                        FileName = edgePath,
                        Arguments = edgeArgs,
                        UseShellExecute = false
                    });
                }
                else
                {
                    Process.Start(new ProcessStartInfo { FileName = url, UseShellExecute = true });
                }
            }
            catch (Exception ex)
            {
                MessageBox.Show("打开桌面窗口失败：\n" + ex.Message, "中文论文 AIGC 白盒检测", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private static string FindPython(string exeDir)
        {
            string envPy = Environment.GetEnvironmentVariable("AIGC_PYTHON");
            if (!string.IsNullOrWhiteSpace(envPy) && File.Exists(envPy)) return envPy;

            string[] localCands = new[]
            {
                Path.Combine(exeDir, ".venv", "Scripts", "python.exe"),
                Path.Combine(exeDir, "venv", "Scripts", "python.exe"),
                Path.GetFullPath(Path.Combine(exeDir, "..", ".venv", "Scripts", "python.exe")),
                Path.GetFullPath(Path.Combine(exeDir, "..", "venv", "Scripts", "python.exe"))
            };
            foreach (var c in localCands)
            {
                if (File.Exists(c)) return c;
            }

            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (var dir in pathEnv.Split(Path.PathSeparator))
            {
                if (string.IsNullOrWhiteSpace(dir)) continue;
                try
                {
                    string cand = Path.Combine(dir.Trim(), "python.exe");
                    if (File.Exists(cand) && cand.IndexOf("WindowsApps", StringComparison.OrdinalIgnoreCase) < 0)
                    {
                        return cand;
                    }
                }
                catch { }
            }
            return "";
        }

        private static string FindServerScript(string exeDir)
        {
            string envScript = Environment.GetEnvironmentVariable("AIGC_GUI_SERVER");
            if (!string.IsNullOrWhiteSpace(envScript) && File.Exists(envScript)) return envScript;

            string[] candidates = new[]
            {
                Path.Combine(exeDir, "aigc_gui_server.py"),
                Path.Combine(exeDir, "scripts", "aigc_gui_server.py"),
                Path.GetFullPath(Path.Combine(exeDir, "..", "scripts", "aigc_gui_server.py"))
            };
            foreach (var c in candidates)
            {
                if (File.Exists(c)) return c;
            }
            return "";
        }

        private static int GetFreeTcpPort()
        {
            var listener = new TcpListener(IPAddress.Loopback, 0);
            listener.Start();
            int port = ((IPEndPoint)listener.LocalEndpoint).Port;
            listener.Stop();
            return port;
        }

        private static bool WaitForServer(string url, int timeoutMs, Process proc)
        {
            var sw = Stopwatch.StartNew();
            while (sw.ElapsedMilliseconds < timeoutMs)
            {
                if (proc.HasExited) return false;
                try
                {
                    var req = (HttpWebRequest)WebRequest.Create(url);
                    req.Proxy = null;
                    req.Timeout = 600;
                    using (var resp = (HttpWebResponse)req.GetResponse())
                    {
                        if (resp.StatusCode == HttpStatusCode.OK) return true;
                    }
                }
                catch { }
                Thread.Sleep(60);
            }
            return false;
        }

        private static string FindEdge()
        {
            string[] candidates = new[]
            {
                @"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                @"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
            };
            foreach (var p in candidates)
            {
                if (File.Exists(p)) return p;
            }
            return "";
        }
    }
}
