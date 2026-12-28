using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

namespace EconometricAgentUninstaller
{
    internal sealed class UninstallForm : Form
    {
        private readonly string _appDir;
        private readonly string _installerExe;
        private readonly string _apiConfigDir;
        private readonly CheckBox _chkDeleteUserData;
        private readonly CheckBox _chkDeleteApiConfig;
        private readonly CheckBox _chkDeleteInstaller;
        private readonly Button _btnUninstall;
        private readonly Button _btnCancel;
        private readonly Label _statusLabel;
        private readonly ProgressBar _bar;

        public UninstallForm(string appDir, string installerExe, string apiConfigDir)
        {
            _appDir = appDir;
            _installerExe = installerExe;
            _apiConfigDir = apiConfigDir;

            AutoScaleDimensions = new SizeF(96F, 96F);
            AutoScaleMode = AutoScaleMode.Dpi;

            Text = "卸载 Econometric Agent v0.13.0";
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            ClientSize = new Size(540, 315);
            BackColor = Color.White;
            Font = new Font("Microsoft YaHei UI", 9.5f, FontStyle.Regular);

            try
            {
                string selfExe = Process.GetCurrentProcess().MainModule.FileName;
                Icon ico = Icon.ExtractAssociatedIcon(selfExe);
                if (ico != null) Icon = ico;
            }
            catch { }

            Panel header = new Panel();
            header.Location = new Point(0, 0);
            header.Size = new Size(540, 68);
            header.BackColor = Color.FromArgb(15, 23, 42);

            Label title = new Label();
            title.AutoSize = false;
            title.Location = new Point(22, 12);
            title.Size = new Size(496, 26);
            title.Font = new Font("Microsoft YaHei UI", 12.5f, FontStyle.Bold);
            title.ForeColor = Color.White;
            title.Text = "卸载 Econometric Agent v0.13.0";
            header.Controls.Add(title);

            Label sub = new Label();
            sub.AutoSize = false;
            sub.Location = new Point(24, 40);
            sub.Size = new Size(496, 22);
            sub.Font = new Font("Microsoft YaHei UI", 8.5f, FontStyle.Regular);
            sub.ForeColor = Color.FromArgb(148, 163, 184);
            sub.Text = "将从当前设备移除桌面程序与内嵌 Python/Node 运行环境";
            header.Controls.Add(sub);
            Controls.Add(header);

            Label pathLbl = new Label();
            pathLbl.AutoSize = false;
            pathLbl.Location = new Point(22, 80);
            pathLbl.Size = new Size(496, 38);
            pathLbl.ForeColor = Color.FromArgb(51, 65, 85);
            pathLbl.Text = "程序目录：\r\n" + _appDir;
            Controls.Add(pathLbl);

            _chkDeleteUserData = new CheckBox();
            _chkDeleteUserData.Location = new Point(24, 126);
            _chkDeleteUserData.Size = new Size(492, 26);
            _chkDeleteUserData.Checked = true;
            _chkDeleteUserData.Text = "一并删除研究案例与运行记录（cases / hub_runs）";
            Controls.Add(_chkDeleteUserData);

            _chkDeleteApiConfig = new CheckBox();
            _chkDeleteApiConfig.Location = new Point(24, 156);
            _chkDeleteApiConfig.Size = new Size(492, 26);
            _chkDeleteApiConfig.Checked = false;
            _chkDeleteApiConfig.Enabled = Directory.Exists(_apiConfigDir);
            _chkDeleteApiConfig.Text = "同时清除本机保存的大模型 API 配置（~/.econ_agent）";
            Controls.Add(_chkDeleteApiConfig);

            _chkDeleteInstaller = new CheckBox();
            _chkDeleteInstaller.Location = new Point(24, 186);
            _chkDeleteInstaller.Size = new Size(492, 26);
            _chkDeleteInstaller.Checked = false;
            bool hasInstaller = !string.IsNullOrEmpty(_installerExe) && File.Exists(_installerExe);
            _chkDeleteInstaller.Enabled = hasInstaller;
            _chkDeleteInstaller.Text = hasInstaller
                ? ("同时删除同级单文件安装包（" + Path.GetFileName(_installerExe) + "）")
                : "同时删除同级单文件安装包（未检测到同级安装包）";
            Controls.Add(_chkDeleteInstaller);

            _bar = new ProgressBar();
            _bar.Location = new Point(22, 222);
            _bar.Size = new Size(496, 18);
            _bar.Style = ProgressBarStyle.Marquee;
            _bar.Visible = false;
            Controls.Add(_bar);

            _statusLabel = new Label();
            _statusLabel.AutoSize = false;
            _statusLabel.Location = new Point(22, 244);
            _statusLabel.Size = new Size(496, 20);
            _statusLabel.ForeColor = Color.FromArgb(100, 116, 139);
            _statusLabel.Text = "";
            Controls.Add(_statusLabel);

            _btnUninstall = new Button();
            _btnUninstall.Location = new Point(310, 268);
            _btnUninstall.Size = new Size(104, 34);
            _btnUninstall.BackColor = Color.FromArgb(220, 38, 38);
            _btnUninstall.ForeColor = Color.White;
            _btnUninstall.FlatStyle = FlatStyle.Flat;
            _btnUninstall.FlatAppearance.BorderSize = 0;
            _btnUninstall.Text = "立即卸载";
            _btnUninstall.Click += OnUninstallClick;
            Controls.Add(_btnUninstall);

            _btnCancel = new Button();
            _btnCancel.Location = new Point(424, 268);
            _btnCancel.Size = new Size(94, 34);
            _btnCancel.Text = "取消";
            _btnCancel.Click += delegate { Close(); };
            Controls.Add(_btnCancel);
        }

        private void OnUninstallClick(object sender, EventArgs e)
        {
            _btnUninstall.Enabled = false;
            _btnCancel.Enabled = false;
            _chkDeleteUserData.Enabled = false;
            _chkDeleteApiConfig.Enabled = false;
            _chkDeleteInstaller.Enabled = false;
            _bar.Visible = true;
            _statusLabel.Text = "正在停止相关进程并清理程序文件，请稍候...";

            bool delUser = _chkDeleteUserData.Checked;
            bool delApi = _chkDeleteApiConfig.Checked;
            bool delInst = _chkDeleteInstaller.Checked;

            Thread worker = new Thread(delegate()
            {
                string err = null;
                try
                {
                    Program.PerformUninstall(_appDir, delUser, delApi ? _apiConfigDir : null, delInst ? _installerExe : null);
                }
                catch (Exception ex)
                {
                    err = ex.Message;
                }

                try
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        _bar.Visible = false;
                        if (err != null)
                        {
                            MessageBox.Show(this, "卸载过程中遇到问题:\r\n" + err, "Econometric Agent 卸载", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                        }
                        else
                        {
                            MessageBox.Show(this, "Econometric Agent 已卸载完成！", "卸载成功", MessageBoxButtons.OK, MessageBoxIcon.Information);
                        }
                        Close();
                    });
                }
                catch { }
            });
            worker.IsBackground = true;
            worker.Start();
        }
    }

    internal static class Program
    {
        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        public const string UNINSTALL_REG_KEY = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\EconometricAgent_v0.13.0";

        private static void StopProcessesInDirectory(string appDir, int waitParentPid)
        {
            int selfPid = Process.GetCurrentProcess().Id;
            string prefix = Path.GetFullPath(appDir).TrimEnd('\\') + "\\";

            if (waitParentPid > 0 && waitParentPid != selfPid)
            {
                try
                {
                    Process parent = Process.GetProcessById(waitParentPid);
                    if (!parent.HasExited) parent.WaitForExit(3000);
                }
                catch { }
            }

            string[] targetNames = new string[] { "EconometricAgent", "python", "node" };
            for (int pass = 0; pass < 2; pass++)
            {
                foreach (string name in targetNames)
                {
                    Process[] procs = Process.GetProcessesByName(name);
                    foreach (Process p in procs)
                    {
                        if (p.Id == selfPid) continue;
                        try
                        {
                            string modPath = p.MainModule.FileName;
                            if (!string.IsNullOrEmpty(modPath) &&
                                modPath.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                            {
                                p.Kill();
                                p.WaitForExit(2000);
                            }
                        }
                        catch { }
                    }
                }
                Thread.Sleep(500);
            }
        }

        private static void RemoveRegistryEntry(string appDir)
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(UNINSTALL_REG_KEY, false))
                {
                    if (key == null) return;
                    string loc = Convert.ToString(key.GetValue("InstallLocation") ?? "");
                    if (string.IsNullOrEmpty(loc) ||
                        string.Equals(Path.GetFullPath(loc).TrimEnd('\\'), Path.GetFullPath(appDir).TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
                    {
                        key.Close();
                        Registry.CurrentUser.DeleteSubKeyTree(UNINSTALL_REG_KEY, false);
                    }
                }
            }
            catch { }
        }

        private static void ClearReadOnlyAttributes(DirectoryInfo dir)
        {
            try
            {
                foreach (FileInfo f in dir.GetFiles("*", SearchOption.AllDirectories))
                {
                    try
                    {
                        if ((f.Attributes & FileAttributes.ReadOnly) != 0)
                        {
                            f.Attributes = FileAttributes.Normal;
                        }
                    }
                    catch { }
                }
            }
            catch { }
        }

        public static void PerformUninstall(string appDir, bool deleteUserData, string apiConfigDirToDelete, string installerExeToDelete)
        {
            string selfExe = Path.GetFullPath(Process.GetCurrentProcess().MainModule.FileName);
            StopProcessesInDirectory(appDir, 0);
            RemoveRegistryEntry(appDir);

            // Clean fallback LocalAppData WebView2 cache if created
            string fallbackWv = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "EconometricAgent_v0.13.0"
            );
            if (Directory.Exists(fallbackWv) &&
                !string.Equals(Path.GetFullPath(fallbackWv).TrimEnd('\\'), Path.GetFullPath(appDir).TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
            {
                try { Directory.Delete(fallbackWv, true); } catch { }
            }

            if (!string.IsNullOrEmpty(apiConfigDirToDelete) && Directory.Exists(apiConfigDirToDelete))
            {
                try { Directory.Delete(apiConfigDirToDelete, true); } catch { }
            }

            DirectoryInfo rootInfo = new DirectoryInfo(appDir);
            ClearReadOnlyAttributes(rootInfo);

            // Delete sub-items first, skipping Uninstall.exe (and skipping cases/hub_runs if user opted to keep them)
            foreach (DirectoryInfo sub in rootInfo.GetDirectories())
            {
                if (!deleteUserData &&
                    (string.Equals(sub.Name, "cases", StringComparison.OrdinalIgnoreCase) ||
                     string.Equals(sub.Name, "hub_runs", StringComparison.OrdinalIgnoreCase)))
                {
                    continue;
                }
                for (int retry = 0; retry < 4; retry++)
                {
                    try
                    {
                        sub.Delete(true);
                        break;
                    }
                    catch
                    {
                        Thread.Sleep(400);
                    }
                }
            }

            foreach (FileInfo file in rootInfo.GetFiles())
            {
                if (string.Equals(file.FullName, selfExe, StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }
                try { file.Delete(); } catch { }
            }

            if (!string.IsNullOrEmpty(installerExeToDelete) && File.Exists(installerExeToDelete))
            {
                try { File.Delete(installerExeToDelete); } catch { }
            }

            // Schedule asynchronous self-deletion after Uninstall.exe process exits
            string tempDir = Path.GetTempPath();
            StringBuilder cmd = new StringBuilder();
            cmd.Append("/c ping 127.0.0.1 -n 3 >nul ");
            if (deleteUserData)
            {
                cmd.Append("& rmdir /s /q \"").Append(appDir.TrimEnd('\\')).Append("\" ");
            }
            else
            {
                cmd.Append("& del /f /q \"").Append(selfExe).Append("\" ");
            }
            if (!string.IsNullOrEmpty(installerExeToDelete))
            {
                cmd.Append("& if exist \"").Append(installerExeToDelete).Append("\" del /f /q \"").Append(installerExeToDelete).Append("\"");
            }

            ProcessStartInfo cleanupPsi = new ProcessStartInfo();
            cleanupPsi.FileName = "cmd.exe";
            cleanupPsi.Arguments = cmd.ToString();
            cleanupPsi.WorkingDirectory = tempDir;
            cleanupPsi.UseShellExecute = false;
            cleanupPsi.CreateNoWindow = true;
            Process.Start(cleanupPsi);
        }

        [STAThread]
        public static int Main(string[] args)
        {
            try { SetProcessDPIAware(); } catch { }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            string selfExe = Process.GetCurrentProcess().MainModule.FileName;
            string appDir = Path.GetDirectoryName(selfExe);

            // Safety guard: verify this folder is actually an EconometricAgent app folder
            bool validAppDir = File.Exists(Path.Combine(appDir, "EconometricAgent.exe")) ||
                               Directory.Exists(Path.Combine(appDir, "_runtime")) ||
                               File.Exists(Path.Combine(appDir, ".bundle_stamp"));
            if (!validAppDir)
            {
                MessageBox.Show(
                    "安全保护：未在当前目录检测到 Econometric Agent 组件，已中止卸载操作。\r\n当前目录：" + appDir,
                    "卸载保护",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Warning
                );
                return 1;
            }

            bool silent = false;
            int parentPid = 0;
            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    if (args[i] == "--silent") silent = true;
                    else if (args[i] == "--parent-pid" && i + 1 < args.Length)
                    {
                        int.TryParse(args[++i], out parentPid);
                    }
                }
            }

            if (parentPid > 0)
            {
                StopProcessesInDirectory(appDir, parentPid);
            }

            string parentDir = Path.GetDirectoryName(appDir.TrimEnd('\\'));
            string siblingInstaller = null;
            if (!string.IsNullOrEmpty(parentDir))
            {
                string candidate = Path.Combine(parentDir, "EconometricAgent_v0.13.0.exe");
                if (File.Exists(candidate)) siblingInstaller = candidate;
            }

            string userHome = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string apiConfigDir = Path.Combine(userHome, ".econ_agent");

            if (silent)
            {
                PerformUninstall(appDir, true, null, null);
                return 0;
            }

            using (UninstallForm form = new UninstallForm(appDir, siblingInstaller, apiConfigDir))
            {
                Application.Run(form);
            }
            return 0;
        }
    }
}
