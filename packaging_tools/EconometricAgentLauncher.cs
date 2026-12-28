using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;
using Microsoft.Win32;

namespace EconometricAgentDesktop
{
    internal static class NativeJob
    {
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        public static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool SetInformationJobObject(IntPtr hJob, int JobObjectInfoClass, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

        [StructLayout(LayoutKind.Sequential)]
        public struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct IO_COUNTERS
        {
            public ulong ReadOperationCount;
            public ulong WriteOperationCount;
            public ulong OtherOperationCount;
            public ulong ReadTransferCount;
            public ulong WriteTransferCount;
            public ulong OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        public const int JobObjectExtendedLimitInformation = 9;
        public const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000;

        public static IntPtr CreateKillOnCloseJob()
        {
            IntPtr hJob = CreateJobObject(IntPtr.Zero, null);
            if (hJob == IntPtr.Zero) return IntPtr.Zero;

            JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            int len = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
            IntPtr ptr = Marshal.AllocHGlobal(len);
            try
            {
                Marshal.StructureToPtr(info, ptr, false);
                SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, ptr, (uint)len);
            }
            finally
            {
                Marshal.FreeHGlobal(ptr);
            }
            return hJob;
        }
    }

    internal static class LocalModelBridge
    {
        private static readonly object FileLock = new object();

        public static string GetLocalModelsPath()
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            return Path.Combine(Path.Combine(home, ".econ_agent"), "local_models.json");
        }

        private static string JsEscapeString(string raw)
        {
            if (raw == null) return "";
            StringBuilder sb = new StringBuilder(raw.Length + 16);
            for (int i = 0; i < raw.Length; i++)
            {
                char c = raw[i];
                if (c == '\\') sb.Append("\\\\");
                else if (c == '"') sb.Append("\\\"");
                else if (c == '\r') sb.Append("\\r");
                else if (c == '\n') sb.Append("\\n");
                else if (c == '\t') sb.Append("\\t");
                else if (c == '\u2028') sb.Append("\\u2028");
                else if (c == '\u2029') sb.Append("\\u2029");
                else sb.Append(c);
            }
            return sb.ToString();
        }

        public static string BuildStartupSyncScript()
        {
            string rawJson = "";
            try
            {
                string path = GetLocalModelsPath();
                if (File.Exists(path))
                {
                    rawJson = File.ReadAllText(path, Encoding.UTF8);
                }
            }
            catch { }

            string escaped = JsEscapeString(rawJson);
            StringBuilder js = new StringBuilder();
            js.Append("(function(){\n");
            js.Append("  try {\n");
            js.Append("    var diskRaw = \"").Append(escaped).Append("\";\n");
            js.Append("    if (diskRaw) {\n");
            js.Append("      var diskObj = JSON.parse(diskRaw);\n");
            js.Append("      var curModels = localStorage.getItem('econ_agent_models_v1');\n");
            js.Append("      var hasLocal = false;\n");
            js.Append("      if (curModels) { try { var arr = JSON.parse(curModels); hasLocal = Array.isArray(arr) && arr.length > 0; } catch(e){} }\n");
            js.Append("      if (!hasLocal && diskObj && Array.isArray(diskObj.models) && diskObj.models.length > 0) {\n");
            js.Append("        localStorage.setItem('econ_agent_models_v1', JSON.stringify(diskObj.models));\n");
            js.Append("        if (diskObj.active_model_id) {\n");
            js.Append("          localStorage.setItem('econ_agent_active_model_v1', String(diskObj.active_model_id));\n");
            js.Append("        }\n");
            js.Append("      }\n");
            js.Append("    }\n");
            js.Append("    function notifyHost() {\n");
            js.Append("      try {\n");
            js.Append("        if (!window.chrome || !window.chrome.webview) return;\n");
            js.Append("        var m = localStorage.getItem('econ_agent_models_v1') || '[]';\n");
            js.Append("        var a = localStorage.getItem('econ_agent_active_model_v1') || 'builtin';\n");
            js.Append("        var payload = JSON.stringify({type:'sync_models', active_model_id: a, models: JSON.parse(m)});\n");
            js.Append("        window.chrome.webview.postMessage(payload);\n");
            js.Append("      } catch(e) {}\n");
            js.Append("    }\n");
            js.Append("    var origSet = Storage.prototype.setItem;\n");
            js.Append("    Storage.prototype.setItem = function(k, v) {\n");
            js.Append("      origSet.apply(this, arguments);\n");
            js.Append("      if (this === window.localStorage && (k === 'econ_agent_models_v1' || k === 'econ_agent_active_model_v1')) {\n");
            js.Append("        notifyHost();\n");
            js.Append("      }\n");
            js.Append("    };\n");
            js.Append("    var origRem = Storage.prototype.removeItem;\n");
            js.Append("    Storage.prototype.removeItem = function(k) {\n");
            js.Append("      origRem.apply(this, arguments);\n");
            js.Append("      if (this === window.localStorage && (k === 'econ_agent_models_v1' || k === 'econ_agent_active_model_v1')) {\n");
            js.Append("        notifyHost();\n");
            js.Append("      }\n");
            js.Append("    };\n");
            js.Append("  } catch(e) {}\n");
            js.Append("})();");
            return js.ToString();
        }

        public static void AttachPersistence(CoreWebView2 core)
        {
            if (core == null) return;
            core.AddScriptToExecuteOnDocumentCreatedAsync(BuildStartupSyncScript());
            core.WebMessageReceived += delegate(object sender, CoreWebView2WebMessageReceivedEventArgs e)
            {
                try
                {
                    string msg = e.TryGetWebMessageAsString();
                    if (string.IsNullOrEmpty(msg) || msg.IndexOf("\"sync_models\"", StringComparison.Ordinal) < 0)
                    {
                        return;
                    }
                    // Strip the outer "type":"sync_models", wrapper or write directly (valid superset JSON with active_model_id & models)
                    string path = GetLocalModelsPath();
                    lock (FileLock)
                    {
                        string dir = Path.GetDirectoryName(path);
                        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                        File.WriteAllText(path, msg, Encoding.UTF8);
                    }
                }
                catch { }
            };
        }
    }

    internal static class BackendHelper
    {
        public static string QuoteArg(string arg)
        {
            if (string.IsNullOrEmpty(arg)) return "\"\"";
            bool needsQuotes = false;
            for (int i = 0; i < arg.Length; i++)
            {
                if (char.IsWhiteSpace(arg[i]) || arg[i] == '"') { needsQuotes = true; break; }
            }
            if (!needsQuotes) return arg;

            StringBuilder sb = new StringBuilder();
            sb.Append('"');
            int bs = 0;
            for (int i = 0; i < arg.Length; i++)
            {
                char c = arg[i];
                if (c == '\\') bs++;
                else if (c == '"') { sb.Append('\\', bs * 2 + 1); sb.Append('"'); bs = 0; }
                else { if (bs > 0) { sb.Append('\\', bs); bs = 0; } sb.Append(c); }
            }
            if (bs > 0) sb.Append('\\', bs * 2);
            sb.Append('"');
            return sb.ToString();
        }

        public static int FindFreeLoopbackPort(int preferredPort)
        {
            try
            {
                TcpListener preferred = new TcpListener(IPAddress.Loopback, preferredPort);
                preferred.Start();
                preferred.Stop();
                return preferredPort;
            }
            catch
            {
                TcpListener any = new TcpListener(IPAddress.Loopback, 0);
                any.Start();
                int port = ((IPEndPoint)any.LocalEndpoint).Port;
                any.Stop();
                return port;
            }
        }

        public static string DetectSystemProxy()
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\Internet Settings", false))
                {
                    if (key == null) return null;
                    object enabledObj = key.GetValue("ProxyEnable");
                    if (enabledObj == null || Convert.ToInt32(enabledObj) != 1) return null;

                    string server = Convert.ToString(key.GetValue("ProxyServer"));
                    if (string.IsNullOrWhiteSpace(server)) return null;
                    server = server.Trim();

                    if (server.IndexOf('=') >= 0)
                    {
                        string[] parts = server.Split(new char[] { ';' }, StringSplitOptions.RemoveEmptyEntries);
                        foreach (string p in parts)
                        {
                            if (p.StartsWith("http=", StringComparison.OrdinalIgnoreCase))
                            {
                                server = p.Substring(5).Trim();
                                break;
                            }
                            if (p.StartsWith("https=", StringComparison.OrdinalIgnoreCase))
                            {
                                server = p.Substring(6).Trim();
                                break;
                            }
                        }
                    }

                    if (!server.StartsWith("http://", StringComparison.OrdinalIgnoreCase) &&
                        !server.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
                    {
                        server = "http://" + server;
                    }
                    return server;
                }
            }
            catch
            {
                return null;
            }
        }

        public static ProcessStartInfo CreatePythonStartInfo(string appDir, string arguments, bool noWindow)
        {
            string pyDir = Path.Combine(appDir, @"_runtime\python");
            string pyExe = Path.Combine(pyDir, "python.exe");
            string scriptsDir = Path.Combine(pyDir, "Scripts");
            string nodeDir = Path.Combine(appDir, @"_runtime\node");

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = pyExe;
            psi.Arguments = arguments;
            psi.WorkingDirectory = appDir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = noWindow;

            psi.EnvironmentVariables.Remove("PYTHONHOME");
            psi.EnvironmentVariables.Remove("PYTHONPATH");
            psi.EnvironmentVariables.Remove("PYTHONSTARTUP");
            psi.EnvironmentVariables.Remove("VIRTUAL_ENV");
            psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            psi.EnvironmentVariables["MPLBACKEND"] = "Agg";
            psi.EnvironmentVariables["ECON_AUTO_BROWSER"] = "0";
            psi.EnvironmentVariables["ECON_AGENT_NO_PAUSE"] = "1";

            string oldPath = Environment.GetEnvironmentVariable("PATH") ?? "";
            StringBuilder pb = new StringBuilder();
            pb.Append(pyDir).Append(';');
            if (Directory.Exists(scriptsDir)) pb.Append(scriptsDir).Append(';');
            if (Directory.Exists(nodeDir)) pb.Append(nodeDir).Append(';');
            pb.Append(oldPath);
            psi.EnvironmentVariables["PATH"] = pb.ToString();

            if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("HTTP_PROXY")))
            {
                string proxy = DetectSystemProxy();
                if (!string.IsNullOrEmpty(proxy))
                {
                    psi.EnvironmentVariables["HTTP_PROXY"] = proxy;
                    psi.EnvironmentVariables["HTTPS_PROXY"] = proxy;
                    psi.EnvironmentVariables["NODE_USE_ENV_PROXY"] = "1";
                    psi.EnvironmentVariables["NO_PROXY"] = "localhost,127.0.0.1";
                }
            }

            return psi;
        }
    }

    internal sealed class ChildBrowserForm : Form
    {
        private readonly WebView2 _webView;
        private readonly CoreWebView2Environment _env;
        private readonly string _targetUrl;
        private readonly string _localOriginPrefix;

        public ChildBrowserForm(CoreWebView2Environment env, string targetUrl, string localOriginPrefix, Icon appIcon)
        {
            _env = env;
            _targetUrl = targetUrl;
            _localOriginPrefix = localOriginPrefix;

            AutoScaleDimensions = new SizeF(96F, 96F);
            AutoScaleMode = AutoScaleMode.Dpi;

            Text = "Econometric Agent v0.13.0";
            if (appIcon != null) Icon = appIcon;

            Rectangle wa = Screen.PrimaryScreen.WorkingArea;
            int w = Math.Min(1340, (int)(wa.Width * 0.90));
            int h = Math.Min(860, (int)(wa.Height * 0.90));
            Size = new Size(w, h);
            MinimumSize = new Size(880, 580);
            StartPosition = FormStartPosition.CenterParent;
            BackColor = Color.White;

            _webView = new WebView2();
            _webView.Dock = DockStyle.Fill;
            _webView.DefaultBackgroundColor = Color.White;
            Controls.Add(_webView);

            Shown += OnShownAsync;
            FormClosed += delegate
            {
                try { _webView.Dispose(); } catch { }
            };
        }

        private async void OnShownAsync(object sender, EventArgs e)
        {
            try
            {
                await _webView.EnsureCoreWebView2Async(_env);
                _webView.CoreWebView2.Settings.AreDevToolsEnabled = true;
                _webView.CoreWebView2.Settings.IsStatusBarEnabled = false;
                LocalModelBridge.AttachPersistence(_webView.CoreWebView2);
                _webView.CoreWebView2.DocumentTitleChanged += delegate
                {
                    string t = _webView.CoreWebView2.DocumentTitle;
                    if (!string.IsNullOrWhiteSpace(t)) Text = t + " — Econometric Agent";
                };
                _webView.CoreWebView2.NewWindowRequested += OnNewWindowRequested;
                _webView.CoreWebView2.Navigate(_targetUrl);
            }
            catch (Exception ex)
            {
                MessageBox.Show("加载子窗口失败:\r\n" + ex.Message, "Econometric Agent", MessageBoxButtons.OK, MessageBoxIcon.Error);
                Close();
            }
        }

        private void OnNewWindowRequested(object sender, CoreWebView2NewWindowRequestedEventArgs e)
        {
            e.Handled = true;
            string uri = e.Uri ?? "";
            if (uri.StartsWith(_localOriginPrefix, StringComparison.OrdinalIgnoreCase))
            {
                ChildBrowserForm child = new ChildBrowserForm(_env, uri, _localOriginPrefix, Icon);
                child.Show(this);
            }
            else if (uri.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
                     uri.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            {
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo(uri);
                    psi.UseShellExecute = true;
                    Process.Start(psi);
                }
                catch { }
            }
        }
    }

    internal sealed class MainAppForm : Form
    {
        private readonly string _appDir;
        private readonly string _selfTestOutFile;
        private readonly IntPtr _hJob;
        private Process _backendProc;
        private int _port;
        private string _baseUrl;
        private CoreWebView2Environment _webEnv;
        private readonly WebView2 _webView;
        private readonly Control _topBar;
        private Button _btnReloadRef;
        private Button _btnFolderRef;
        private Button _btnUninstallRef;
        private readonly Panel _splashPanel;
        private readonly Label _statusLabel;
        private readonly ProgressBar _progressBar;
        private readonly TextBox _errorBox;
        private readonly List<string> _logRing = new List<string>();
        private readonly object _logLock = new object();
        private bool _closing;

        public int SelfTestExitCode = 0;

        public MainAppForm(string appDir, IntPtr hJob, string selfTestOutFile)
        {
            _appDir = appDir;
            _hJob = hJob;
            _selfTestOutFile = selfTestOutFile;

            AutoScaleDimensions = new SizeF(96F, 96F);
            AutoScaleMode = AutoScaleMode.Dpi;

            Text = "Econometric Agent v0.13.0";
            try
            {
                string exePath = Process.GetCurrentProcess().MainModule.FileName;
                Icon ico = Icon.ExtractAssociatedIcon(exePath);
                if (ico != null) Icon = ico;
            }
            catch { }

            Rectangle wa = Screen.PrimaryScreen.WorkingArea;
            int w = Math.Min(1460, (int)(wa.Width * 0.92));
            int h = Math.Min(920, (int)(wa.Height * 0.92));
            Size = new Size(w, h);
            MinimumSize = new Size(960, 620);
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(15, 23, 42);

            _topBar = BuildTopToolbar();

            _webView = new WebView2();
            _webView.Dock = DockStyle.Fill;
            _webView.DefaultBackgroundColor = Color.White;
            _webView.Visible = false;

            _splashPanel = new Panel();
            _splashPanel.Dock = DockStyle.Fill;
            _splashPanel.BackColor = Color.FromArgb(15, 23, 42);

            TableLayoutPanel centerCard = new TableLayoutPanel();
            centerCard.AutoSize = true;
            centerCard.AutoSizeMode = AutoSizeMode.GrowAndShrink;
            centerCard.MinimumSize = new Size(520, 180);
            centerCard.MaximumSize = new Size(680, 420);
            centerCard.ColumnCount = 1;
            centerCard.RowCount = 4;
            centerCard.Padding = new Padding(32, 28, 32, 28);
            centerCard.BackColor = Color.FromArgb(24, 35, 62);

            Label titleLbl = new Label();
            titleLbl.AutoSize = true;
            titleLbl.Margin = new Padding(0, 0, 0, 12);
            titleLbl.Font = new Font("Microsoft YaHei UI", 16f, FontStyle.Bold);
            titleLbl.ForeColor = Color.FromArgb(241, 245, 249);
            titleLbl.Text = "Econometric Agent v0.13.0";
            centerCard.Controls.Add(titleLbl, 0, 0);

            _statusLabel = new Label();
            _statusLabel.AutoSize = true;
            _statusLabel.Margin = new Padding(0, 0, 0, 14);
            _statusLabel.Font = new Font("Microsoft YaHei UI", 9.5f, FontStyle.Regular);
            _statusLabel.ForeColor = Color.FromArgb(148, 163, 184);
            _statusLabel.Text = "正在启动本地金融计量研究引擎，请稍候...";
            centerCard.Controls.Add(_statusLabel, 0, 1);

            _progressBar = new ProgressBar();
            _progressBar.Dock = DockStyle.Fill;
            _progressBar.Height = 20;
            _progressBar.MinimumSize = new Size(456, 20);
            _progressBar.Style = ProgressBarStyle.Marquee;
            _progressBar.MarqueeAnimationSpeed = 28;
            centerCard.Controls.Add(_progressBar, 0, 2);

            _errorBox = new TextBox();
            _errorBox.Dock = DockStyle.Fill;
            _errorBox.Height = 96;
            _errorBox.Margin = new Padding(0, 12, 0, 0);
            _errorBox.Multiline = true;
            _errorBox.ReadOnly = true;
            _errorBox.ScrollBars = ScrollBars.Vertical;
            _errorBox.BackColor = Color.FromArgb(15, 23, 42);
            _errorBox.ForeColor = Color.FromArgb(248, 113, 113);
            _errorBox.BorderStyle = BorderStyle.FixedSingle;
            _errorBox.Font = new Font("Consolas", 8.5f, FontStyle.Regular);
            _errorBox.Visible = false;
            centerCard.Controls.Add(_errorBox, 0, 3);

            _splashPanel.Controls.Add(centerCard);
            EventHandler recenter = delegate
            {
                centerCard.Location = new Point(
                    Math.Max(0, (_splashPanel.ClientSize.Width - centerCard.Width) / 2),
                    Math.Max(0, (_splashPanel.ClientSize.Height - centerCard.Height) / 2)
                );
            };
            _splashPanel.Resize += recenter;
            centerCard.SizeChanged += recenter;

            Controls.Add(_webView);
            Controls.Add(_splashPanel);
            Controls.Add(_topBar);
            _topBar.SendToBack();
            _webView.BringToFront();
            _splashPanel.BringToFront();

            Shown += OnMainShownAsync;
            FormClosing += OnMainFormClosing;
        }

        private Button MakeToolbarButton(string text, Color backColor, Color foreColor, Color borderColor)
        {
            Button btn = new Button();
            btn.AutoSize = true;
            btn.AutoSizeMode = AutoSizeMode.GrowAndShrink;
            btn.Padding = new Padding(10, 3, 10, 3);
            btn.Margin = new Padding(8, 0, 0, 0);
            btn.FlatStyle = FlatStyle.Flat;
            btn.FlatAppearance.BorderSize = 1;
            btn.FlatAppearance.BorderColor = borderColor;
            btn.BackColor = backColor;
            btn.ForeColor = foreColor;
            btn.Font = new Font("Microsoft YaHei UI", 9f, FontStyle.Regular);
            btn.UseCompatibleTextRendering = false;
            btn.TextAlign = ContentAlignment.MiddleCenter;
            btn.Cursor = Cursors.Hand;
            btn.Text = text;
            return btn;
        }

        private Control BuildTopToolbar()
        {
            TableLayoutPanel bar = new TableLayoutPanel();
            bar.Dock = DockStyle.Top;
            bar.AutoSize = true;
            bar.AutoSizeMode = AutoSizeMode.GrowAndShrink;
            bar.ColumnCount = 2;
            bar.RowCount = 1;
            bar.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100F));
            bar.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            bar.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            bar.Padding = new Padding(14, 6, 12, 6);
            bar.BackColor = Color.FromArgb(11, 18, 33);

            Label brand = new Label();
            brand.AutoSize = true;
            brand.Anchor = AnchorStyles.Left;
            brand.Margin = new Padding(0);
            brand.Font = new Font("Microsoft YaHei UI", 9f, FontStyle.Regular);
            brand.ForeColor = Color.FromArgb(148, 163, 184);
            brand.Text = "Econometric Agent v0.13.0 · 本地独立桌面应用";
            bar.Controls.Add(brand, 0, 0);

            FlowLayoutPanel rightFlow = new FlowLayoutPanel();
            rightFlow.AutoSize = true;
            rightFlow.AutoSizeMode = AutoSizeMode.GrowAndShrink;
            rightFlow.Anchor = AnchorStyles.Right;
            rightFlow.FlowDirection = FlowDirection.LeftToRight;
            rightFlow.WrapContents = false;
            rightFlow.Margin = new Padding(0);
            rightFlow.Padding = new Padding(0);
            rightFlow.BackColor = Color.Transparent;

            _btnReloadRef = MakeToolbarButton("刷新界面", Color.FromArgb(24, 35, 62), Color.FromArgb(226, 232, 240), Color.FromArgb(51, 65, 85));
            _btnReloadRef.Click += delegate
            {
                try { if (_webView != null && _webView.CoreWebView2 != null) _webView.CoreWebView2.Reload(); } catch { }
            };

            _btnFolderRef = MakeToolbarButton("程序目录", Color.FromArgb(24, 35, 62), Color.FromArgb(226, 232, 240), Color.FromArgb(51, 65, 85));
            _btnFolderRef.Click += delegate
            {
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo("explorer.exe", BackendHelper.QuoteArg(_appDir));
                    psi.UseShellExecute = true;
                    Process.Start(psi);
                }
                catch { }
            };

            _btnUninstallRef = MakeToolbarButton("卸载应用", Color.FromArgb(69, 26, 35), Color.FromArgb(252, 165, 165), Color.FromArgb(127, 29, 29));
            _btnUninstallRef.Click += OnUninstallButtonClick;

            rightFlow.Controls.Add(_btnReloadRef);
            rightFlow.Controls.Add(_btnFolderRef);
            rightFlow.Controls.Add(_btnUninstallRef);
            bar.Controls.Add(rightFlow, 1, 0);
            return bar;
        }

        private void OnUninstallButtonClick(object sender, EventArgs e)
        {
            string uninstExe = Path.Combine(_appDir, "Uninstall.exe");
            if (!File.Exists(uninstExe))
            {
                MessageBox.Show(this, "未找到卸载程序:\r\n" + uninstExe, "卸载提示", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            DialogResult dr = MessageBox.Show(
                this,
                "即将关闭当前应用窗口并打开「Econometric Agent 卸载向导」。\r\n是否继续？",
                "卸载 Econometric Agent",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Question
            );
            if (dr != DialogResult.Yes) return;

            try
            {
                int myPid = Process.GetCurrentProcess().Id;
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = uninstExe;
                psi.Arguments = "--parent-pid " + myPid;
                psi.WorkingDirectory = Path.GetTempPath();
                psi.UseShellExecute = false;
                Process.Start(psi);
                Close();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "启动卸载向导失败:\r\n" + ex.Message, "错误", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void AppendLog(string line)
        {
            if (string.IsNullOrEmpty(line)) return;
            lock (_logLock)
            {
                _logRing.Add(line);
                if (_logRing.Count > 80) _logRing.RemoveAt(0);
            }
        }

        private string GetRecentLogs()
        {
            lock (_logLock)
            {
                return string.Join("\r\n", _logRing.ToArray());
            }
        }

        private void ShowStartupError(string title, string detail)
        {
            _progressBar.Style = ProgressBarStyle.Continuous;
            _progressBar.Value = 0;
            _statusLabel.ForeColor = Color.FromArgb(248, 113, 113);
            _statusLabel.Text = title;
            _errorBox.Text = detail;
            _errorBox.Visible = true;
        }

        private string GetWebViewUserDataDir()
        {
            // During automated self-test, isolate temporary WebView2 profile so user's persistent profile is untouched
            if (!string.IsNullOrEmpty(_selfTestOutFile))
            {
                string tmp = Path.Combine(Path.GetTempPath(), "EconometricAgent_SelfTest_WV2");
                Directory.CreateDirectory(tmp);
                return tmp;
            }

            // Store persistent WebView2 profile in %LOCALAPPDATA% so upgrading/rebuilding the app folder never wipes localStorage
            string persistent = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "EconometricAgent_v0.13.0",
                "WebView2Data"
            );
            try
            {
                Directory.CreateDirectory(persistent);
                return persistent;
            }
            catch
            {
                string localFallback = Path.Combine(_appDir, ".webview_data");
                Directory.CreateDirectory(localFallback);
                return localFallback;
            }
        }

        private void StartBackendServer()
        {
            _port = BackendHelper.FindFreeLoopbackPort(8765);
            _baseUrl = "http://127.0.0.1:" + _port;

            string args = "-m econ_agent serve --host 127.0.0.1 --port " + _port +
                          " --project-root " + BackendHelper.QuoteArg(_appDir);
            ProcessStartInfo psi = BackendHelper.CreatePythonStartInfo(_appDir, args, true);
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;

            _backendProc = new Process();
            _backendProc.StartInfo = psi;
            _backendProc.OutputDataReceived += delegate(object s, DataReceivedEventArgs e) { AppendLog(e.Data); };
            _backendProc.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e) { AppendLog(e.Data); };
            _backendProc.Start();

            if (_hJob != IntPtr.Zero)
            {
                try { NativeJob.AssignProcessToJobObject(_hJob, _backendProc.Handle); } catch { }
            }

            _backendProc.BeginOutputReadLine();
            _backendProc.BeginErrorReadLine();
        }

        private Task<bool> WaitForBackendHealthyAsync(int timeoutMs)
        {
            return Task.Run(delegate
            {
                Stopwatch sw = Stopwatch.StartNew();
                string healthUrl = _baseUrl + "/api/health";
                while (sw.ElapsedMilliseconds < timeoutMs && !_closing)
                {
                    if (_backendProc != null && _backendProc.HasExited)
                    {
                        return false;
                    }
                    try
                    {
                        HttpWebRequest req = (HttpWebRequest)WebRequest.Create(healthUrl);
                        req.Method = "GET";
                        req.Timeout = 1000;
                        req.ReadWriteTimeout = 1000;
                        req.Proxy = null;
                        using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                        {
                            if ((int)resp.StatusCode == 200)
                            {
                                return true;
                            }
                        }
                    }
                    catch { }
                    Thread.Sleep(150);
                }
                return false;
            });
        }

        private async void OnMainShownAsync(object sender, EventArgs e)
        {
            try
            {
                StartBackendServer();
            }
            catch (Exception ex)
            {
                ShowStartupError("启动内嵌计量引擎失败", ex.ToString());
                FailSelfTestIfActive("backend_start_exception: " + ex.Message);
                return;
            }

            // First launch imports the newly extracted scientific runtime. Polling
            // still returns as soon as the backend is ready or the process exits.
            Task<bool> healthTask = WaitForBackendHealthyAsync(180000);

            try
            {
                string userDataDir = GetWebViewUserDataDir();
                _webEnv = await CoreWebView2Environment.CreateAsync(null, userDataDir, null);
                await _webView.EnsureCoreWebView2Async(_webEnv);
                _webView.CoreWebView2.Settings.AreDevToolsEnabled = true;
                _webView.CoreWebView2.Settings.IsStatusBarEnabled = false;
                LocalModelBridge.AttachPersistence(_webView.CoreWebView2);
                _webView.CoreWebView2.NewWindowRequested += OnNewWindowRequested;
                _webView.CoreWebView2.NavigationCompleted += OnInitialNavigationCompleted;
            }
            catch (WebView2RuntimeNotFoundException)
            {
                string msg = "当前系统缺少 Microsoft Edge WebView2 桌面运行时组件。\r\n是否打开微软官方下载页进行安装（约 2 MB）？";
                ShowStartupError("缺少 Windows WebView2 桌面渲染组件", msg);
                FailSelfTestIfActive("webview2_runtime_not_found");
                if (string.IsNullOrEmpty(_selfTestOutFile))
                {
                    if (MessageBox.Show(this, msg, "Econometric Agent", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) == DialogResult.Yes)
                    {
                        try
                        {
                            ProcessStartInfo psi = new ProcessStartInfo("https://go.microsoft.com/fwlink/p/?LinkId=2124703");
                            psi.UseShellExecute = true;
                            Process.Start(psi);
                        }
                        catch { }
                    }
                }
                return;
            }
            catch (Exception ex)
            {
                ShowStartupError("初始化桌面窗口组件失败", ex.ToString());
                FailSelfTestIfActive("webview2_init_exception: " + ex.Message);
                return;
            }

            bool healthy = await healthTask;
            if (_closing) return;

            if (!healthy)
            {
                ShowStartupError("计量引擎服务未能就绪", GetRecentLogs());
                FailSelfTestIfActive("backend_unhealthy: " + GetRecentLogs());
                return;
            }

            _statusLabel.Text = "正在加载工作台界面...";
            _webView.CoreWebView2.Navigate(_baseUrl + "/");
        }

        private async void OnInitialNavigationCompleted(object sender, CoreWebView2NavigationCompletedEventArgs e)
        {
            _webView.CoreWebView2.NavigationCompleted -= OnInitialNavigationCompleted;

            if (!e.IsSuccess)
            {
                ShowStartupError("加载本地工作台界面失败 (" + e.WebErrorStatus + ")", GetRecentLogs());
                FailSelfTestIfActive("navigation_failed: " + e.WebErrorStatus);
                return;
            }

            _webView.Visible = true;
            _splashPanel.Visible = false;
            _webView.Focus();

            if (!string.IsNullOrEmpty(_selfTestOutFile))
            {
                try
                {
                    await Task.Delay(600);
                    Size reqSz = TextRenderer.MeasureText(_btnUninstallRef.Text, _btnUninstallRef.Font);
                    string btnMetrics = string.Format("btn={0}x{1}_text={2}x{3}_barH={4}",
                        _btnUninstallRef.Width, _btnUninstallRef.Height, reqSz.Width, reqSz.Height, _topBar.Height);
                    string domProbe = await _webView.CoreWebView2.ExecuteScriptAsync(
                        "JSON.stringify({title: document.title, activeModel: localStorage.getItem('econ_agent_active_model_v1'), modelsCount: JSON.parse(localStorage.getItem('econ_agent_models_v1')||'[]').length})"
                    );
                    File.WriteAllText(_selfTestOutFile, "OK|" + _baseUrl + "|" + btnMetrics + "|" + domProbe, Encoding.UTF8);
                    SelfTestExitCode = 0;
                }
                catch (Exception ex)
                {
                    FailSelfTestIfActive("dom_probe_failed: " + ex.Message);
                    return;
                }
                Close();
            }
        }

        private void FailSelfTestIfActive(string err)
        {
            if (!string.IsNullOrEmpty(_selfTestOutFile))
            {
                try { File.WriteAllText(_selfTestOutFile, "ERR|" + err, Encoding.UTF8); } catch { }
                SelfTestExitCode = 2;
                Close();
            }
        }

        private void OnNewWindowRequested(object sender, CoreWebView2NewWindowRequestedEventArgs e)
        {
            e.Handled = true;
            string uri = e.Uri ?? "";
            if (uri.StartsWith(_baseUrl, StringComparison.OrdinalIgnoreCase))
            {
                ChildBrowserForm child = new ChildBrowserForm(_webEnv, uri, _baseUrl, Icon);
                child.Show(this);
            }
            else if (uri.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
                     uri.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            {
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo(uri);
                    psi.UseShellExecute = true;
                    Process.Start(psi);
                }
                catch { }
            }
        }

        private void OnMainFormClosing(object sender, FormClosingEventArgs e)
        {
            _closing = true;
            try
            {
                if (_webView != null) _webView.Dispose();
            }
            catch { }

            try
            {
                if (_backendProc != null && !_backendProc.HasExited)
                {
                    _backendProc.Kill();
                    _backendProc.WaitForExit(2000);
                }
            }
            catch { }
        }
    }

    internal static class Program
    {
        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        [STAThread]
        public static int Main(string[] args)
        {
            string exePath = Process.GetCurrentProcess().MainModule.FileName;
            string appDir = Path.GetDirectoryName(exePath);
            string pyExe = Path.Combine(appDir, @"_runtime\python\python.exe");

            if (!File.Exists(pyExe))
            {
                MessageBox.Show(
                    "未找到内嵌 Python 运行环境:\r\n" + pyExe + "\r\n\r\n请确保程序目录完整，不要单独移动 EconometricAgent.exe。",
                    "Econometric Agent 启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            Directory.SetCurrentDirectory(appDir);

            if (args != null && args.Length > 0 && args[0] == "--cli")
            {
                List<string> cliArgs = new List<string>();
                cliArgs.Add("-m");
                cliArgs.Add("econ_agent");
                for (int i = 1; i < args.Length; i++)
                {
                    cliArgs.Add(BackendHelper.QuoteArg(args[i]));
                }
                ProcessStartInfo psi = BackendHelper.CreatePythonStartInfo(appDir, string.Join(" ", cliArgs.ToArray()), false);
                using (Process p = Process.Start(psi))
                {
                    p.WaitForExit();
                    return p.ExitCode;
                }
            }

            string selfTestOutFile = null;
            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    if (args[i] == "--self-test-desktop" && i + 1 < args.Length)
                    {
                        selfTestOutFile = Path.GetFullPath(args[++i]);
                    }
                }
            }

            try { SetProcessDPIAware(); } catch { }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            IntPtr hJob = NativeJob.CreateKillOnCloseJob();
            using (MainAppForm mainForm = new MainAppForm(appDir, hJob, selfTestOutFile))
            {
                Application.Run(mainForm);
                return mainForm.SelfTestExitCode;
            }
        }
    }
}
