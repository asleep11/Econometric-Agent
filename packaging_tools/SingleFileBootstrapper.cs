using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace EconometricAgentBootstrapper
{
    internal sealed class SliceStream : Stream
    {
        private readonly Stream _inner;
        private readonly long _offset;
        private readonly long _length;
        private long _pos;

        public SliceStream(Stream inner, long offset, long length)
        {
            _inner = inner;
            _offset = offset;
            _length = length;
            _pos = 0;
            _inner.Position = _offset;
        }

        public override bool CanRead { get { return true; } }
        public override bool CanSeek { get { return true; } }
        public override bool CanWrite { get { return false; } }
        public override long Length { get { return _length; } }

        public override long Position
        {
            get { return _pos; }
            set
            {
                if (value < 0 || value > _length) throw new ArgumentOutOfRangeException("value");
                _pos = value;
                _inner.Position = _offset + _pos;
            }
        }

        public override int Read(byte[] buffer, int offset, int count)
        {
            long remaining = _length - _pos;
            if (remaining <= 0) return 0;
            if (count > remaining) count = (int)remaining;
            if (_inner.Position != _offset + _pos) _inner.Position = _offset + _pos;
            int read = _inner.Read(buffer, offset, count);
            _pos += read;
            return read;
        }

        public override long Seek(long offset, SeekOrigin origin)
        {
            long target = _pos;
            if (origin == SeekOrigin.Begin) target = offset;
            else if (origin == SeekOrigin.Current) target = _pos + offset;
            else if (origin == SeekOrigin.End) target = _length + offset;
            Position = target;
            return _pos;
        }

        public override void Flush() { }
        public override void SetLength(long value) { throw new NotSupportedException(); }
        public override void Write(byte[] buffer, int offset, int count) { throw new NotSupportedException(); }
    }

    internal sealed class ExtractForm : Form
    {
        private readonly Label _titleLabel;
        private readonly Label _detailLabel;
        private readonly ProgressBar _bar;
        private readonly string _exePath;
        private readonly long _zipOffset;
        private readonly long _zipLength;
        private readonly string _buildId;
        private readonly string _targetDir;
        public Exception ExtractError;
        public bool CancelledByUser;
        private volatile bool _cancelRequested;
        private bool _completed;

        public ExtractForm(string exePath, long zipOffset, long zipLength, string buildId, string targetDir)
        {
            _exePath = exePath;
            _zipOffset = zipOffset;
            _zipLength = zipLength;
            _buildId = buildId;
            _targetDir = targetDir;

            AutoScaleDimensions = new SizeF(96F, 96F);
            AutoScaleMode = AutoScaleMode.Dpi;

            Text = "Econometric Agent v0.13.0 - 首次启动环境准备";
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            ClientSize = new Size(540, 162);
            BackColor = Color.White;
            Font = new Font("Microsoft YaHei UI", 9.5f, FontStyle.Regular);

            _titleLabel = new Label();
            _titleLabel.AutoSize = false;
            _titleLabel.Location = new Point(22, 16);
            _titleLabel.Size = new Size(496, 54);
            _titleLabel.Text = "正在首次释放免安装金融计量运行环境，请稍候...\r\n（仅首次点击时需要约 15–30 秒，后续启动直接秒开；点右上角 × 可取消并清理）";
            Controls.Add(_titleLabel);

            _bar = new ProgressBar();
            _bar.Location = new Point(22, 76);
            _bar.Size = new Size(496, 24);
            _bar.Minimum = 0;
            _bar.Maximum = 1000;
            _bar.Value = 0;
            Controls.Add(_bar);

            _detailLabel = new Label();
            _detailLabel.AutoSize = false;
            _detailLabel.Location = new Point(22, 108);
            _detailLabel.Size = new Size(496, 28);
            _detailLabel.ForeColor = Color.FromArgb(90, 96, 108);
            _detailLabel.Text = "准备解包...";
            Controls.Add(_detailLabel);

            FormClosing += delegate(object s, FormClosingEventArgs e)
            {
                if (!_completed && e.CloseReason == CloseReason.UserClosing)
                {
                    e.Cancel = true;
                    DialogResult dr = MessageBox.Show(
                        this,
                        "正在释放运行环境，确定要取消启动并自动清理已释放的临时文件吗？",
                        "取消初始化",
                        MessageBoxButtons.YesNo,
                        MessageBoxIcon.Question
                    );
                    if (dr == DialogResult.Yes)
                    {
                        _cancelRequested = true;
                        _detailLabel.Text = "正在取消并清理已释放的临时文件...";
                    }
                }
            };

            Shown += delegate
            {
                Thread worker = new Thread(RunExtraction);
                worker.IsBackground = true;
                worker.Start();
            };
        }

        private void UpdateProgress(int permille, string text)
        {
            if (IsDisposed) return;
            try
            {
                BeginInvoke((MethodInvoker)delegate
                {
                    if (IsDisposed) return;
                    if (permille < 0) permille = 0;
                    if (permille > 1000) permille = 1000;
                    _bar.Value = permille;
                    _detailLabel.Text = text;
                });
            }
            catch { }
        }

        private void RunExtraction()
        {
            try
            {
                Program.ExtractPayload(_exePath, _zipOffset, _zipLength, _buildId, _targetDir, UpdateProgress, delegate { return _cancelRequested; });
                if (_cancelRequested)
                {
                    CancelledByUser = true;
                    try { if (Directory.Exists(_targetDir)) Directory.Delete(_targetDir, true); } catch { }
                }
            }
            catch (Exception ex)
            {
                if (_cancelRequested)
                {
                    CancelledByUser = true;
                    try { if (Directory.Exists(_targetDir)) Directory.Delete(_targetDir, true); } catch { }
                }
                else
                {
                    ExtractError = ex;
                }
            }
            finally
            {
                _completed = true;
                try
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        if (CancelledByUser) DialogResult = DialogResult.Cancel;
                        else DialogResult = (ExtractError == null) ? DialogResult.OK : DialogResult.Abort;
                        Close();
                    });
                }
                catch { }
            }
        }
    }

    internal static class Program
    {
        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        private const string MAGIC = "ECAG0130";

        private static string QuoteArg(string arg)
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

        private static bool IsDirectoryWritable(string dir)
        {
            try
            {
                string probe = Path.Combine(dir, ".econ_write_test_" + Guid.NewGuid().ToString("N") + ".tmp");
                File.WriteAllText(probe, "ok");
                File.Delete(probe);
                return true;
            }
            catch
            {
                return false;
            }
        }

        private static string ChooseTargetDirectory(string exeDir)
        {
            string tempRoot = Path.GetFullPath(Path.GetTempPath()).TrimEnd('\\');
            string fullExeDir = Path.GetFullPath(exeDir).TrimEnd('\\');
            bool inTempZipPreview = fullExeDir.StartsWith(tempRoot, StringComparison.OrdinalIgnoreCase) &&
                                    (fullExeDir.IndexOf("Temp", StringComparison.OrdinalIgnoreCase) >= 0) &&
                                    (fullExeDir.IndexOf(".zip", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                     fullExeDir.IndexOf("Rar$", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                     fullExeDir.IndexOf("7zO", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                     fullExeDir.IndexOf("360zip", StringComparison.OrdinalIgnoreCase) >= 0);

            if (!inTempZipPreview && IsDirectoryWritable(exeDir))
            {
                return Path.Combine(exeDir, "EconometricAgent_Data");
            }
            string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            return Path.Combine(localApp, "EconometricAgent_v0.13.0");
        }

        private static bool ReadTrailer(string exePath, out long zipOffset, out long zipLength, out string buildId)
        {
            zipOffset = 0;
            zipLength = 0;
            buildId = null;

            using (FileStream fs = new FileStream(exePath, FileMode.Open, FileAccess.Read, FileShare.Read))
            {
                // Trailer layout (40 bytes): [16-byte ASCII buildId][Int64 zipOffset][Int64 zipLength][8-byte ASCII MAGIC]
                if (fs.Length < 40) return false;
                fs.Position = fs.Length - 40;
                byte[] trailer = new byte[40];
                int read = 0;
                while (read < 40)
                {
                    int n = fs.Read(trailer, read, 40 - read);
                    if (n <= 0) return false;
                    read += n;
                }

                string magic = Encoding.ASCII.GetString(trailer, 32, 8);
                if (magic != MAGIC) return false;

                buildId = Encoding.ASCII.GetString(trailer, 0, 16).Trim();
                zipOffset = BitConverter.ToInt64(trailer, 16);
                zipLength = BitConverter.ToInt64(trailer, 24);
                if (zipOffset <= 0 || zipLength <= 0 || zipOffset + zipLength + 40 > fs.Length) return false;
                return true;
            }
        }

        public static void RegisterWindowsUninstaller(string targetDir)
        {
            try
            {
                string uninstExe = Path.Combine(targetDir, "Uninstall.exe");
                string mainExe = Path.Combine(targetDir, "EconometricAgent.exe");
                if (!File.Exists(uninstExe)) return;

                using (Microsoft.Win32.RegistryKey key = Microsoft.Win32.Registry.CurrentUser.CreateSubKey(
                    @"Software\Microsoft\Windows\CurrentVersion\Uninstall\EconometricAgent_v0.13.0"))
                {
                    if (key == null) return;
                    key.SetValue("DisplayName", "Econometric Agent v0.13.0");
                    key.SetValue("DisplayVersion", "0.13.0");
                    key.SetValue("Publisher", "Econometric Agent");
                    key.SetValue("InstallLocation", targetDir);
                    key.SetValue("DisplayIcon", mainExe);
                    key.SetValue("UninstallString", "\"" + uninstExe + "\"");
                    key.SetValue("NoModify", 1, Microsoft.Win32.RegistryValueKind.DWord);
                    key.SetValue("NoRepair", 1, Microsoft.Win32.RegistryValueKind.DWord);
                }
            }
            catch { }
        }

        public static void ExtractPayload(string exePath, long zipOffset, long zipLength, string buildId, string targetDir, Action<int, string> onProgress, Func<bool> isCancelled)
        {
            Directory.CreateDirectory(targetDir);
            string fullTargetRoot = Path.GetFullPath(targetDir);
            if (!fullTargetRoot.EndsWith("\\")) fullTargetRoot += "\\";

            using (FileStream fs = new FileStream(exePath, FileMode.Open, FileAccess.Read, FileShare.Read))
            using (SliceStream slice = new SliceStream(fs, zipOffset, zipLength))
            using (ZipArchive archive = new ZipArchive(slice, ZipArchiveMode.Read, false, Encoding.UTF8))
            {
                int total = archive.Entries.Count;
                byte[] buffer = new byte[65536];
                long lastTick = 0;

                for (int i = 0; i < total; i++)
                {
                    if (isCancelled != null && isCancelled())
                    {
                        return;
                    }
                    ZipArchiveEntry entry = archive.Entries[i];
                    string relPath = entry.FullName.Replace('/', '\\');
                    if (string.IsNullOrEmpty(relPath)) continue;

                    string destPath = Path.GetFullPath(Path.Combine(targetDir, relPath));
                    if (!destPath.StartsWith(fullTargetRoot, StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }

                    if (entry.FullName.EndsWith("/") || entry.FullName.EndsWith("\\"))
                    {
                        Directory.CreateDirectory(destPath);
                        continue;
                    }

                    string parentDir = Path.GetDirectoryName(destPath);
                    if (!string.IsNullOrEmpty(parentDir))
                    {
                        Directory.CreateDirectory(parentDir);
                    }

                    // Preserve any user-created cases/ or hub_runs/ files if re-extracting
                    bool isUserData = relPath.StartsWith(@"cases\", StringComparison.OrdinalIgnoreCase) ||
                                      relPath.StartsWith(@"hub_runs\", StringComparison.OrdinalIgnoreCase) ||
                                      relPath.StartsWith(@"config\", StringComparison.OrdinalIgnoreCase);
                    if (isUserData && File.Exists(destPath))
                    {
                        continue;
                    }

                    using (Stream inStream = entry.Open())
                    using (FileStream outStream = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None))
                    {
                        int n;
                        while ((n = inStream.Read(buffer, 0, buffer.Length)) > 0)
                        {
                            outStream.Write(buffer, 0, n);
                        }
                    }

                    long now = Environment.TickCount;
                    if (onProgress != null && (now - lastTick >= 50 || i == total - 1))
                    {
                        lastTick = now;
                        int permille = total > 0 ? (int)(((long)(i + 1) * 1000L) / total) : 1000;
                        int pct = permille / 10;
                        onProgress(permille, string.Format("正在释放组件 ({0}%) : {1} / {2} 个文件", pct, i + 1, total));
                    }
                }
            }

            File.WriteAllText(Path.Combine(targetDir, ".bundle_stamp"), buildId, Encoding.ASCII);
        }

        [STAThread]
        public static int Main(string[] args)
        {
            try { SetProcessDPIAware(); } catch { }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            string exePath = Process.GetCurrentProcess().MainModule.FileName;
            string exeDir = Path.GetDirectoryName(exePath);

            bool extractOnly = false;
            string customTargetDir = null;
            List<string> forwardArgs = new List<string>();
            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    if (args[i] == "--extract-only")
                    {
                        extractOnly = true;
                    }
                    else if (args[i] == "--extract-to" && i + 1 < args.Length)
                    {
                        customTargetDir = args[++i];
                    }
                    else
                    {
                        forwardArgs.Add(args[i]);
                    }
                }
            }

            long zipOffset, zipLength;
            string buildId;
            if (!ReadTrailer(exePath, out zipOffset, out zipLength, out buildId))
            {
                MessageBox.Show("安装包数据校验失败（未找到内嵌运行库载荷），请重新获取完整的 .exe 文件。",
                    "Econometric Agent", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }

            // If sitting directly next to an already-unpacked EconometricAgent\ folder (e.g. in release\), launch it directly without duplicating extraction
            if (!extractOnly && string.IsNullOrEmpty(customTargetDir))
            {
                string preUnpackedExe = Path.Combine(exeDir, @"EconometricAgent\EconometricAgent.exe");
                string preUnpackedPy = Path.Combine(exeDir, @"EconometricAgent\_runtime\python\python.exe");
                if (File.Exists(preUnpackedExe) && File.Exists(preUnpackedPy))
                {
                    ProcessStartInfo prePsi = new ProcessStartInfo();
                    prePsi.FileName = preUnpackedExe;
                    prePsi.WorkingDirectory = Path.Combine(exeDir, "EconometricAgent");
                    prePsi.UseShellExecute = false;
                    if (forwardArgs.Count > 0)
                    {
                        string[] q = new string[forwardArgs.Count];
                        for (int i = 0; i < forwardArgs.Count; i++) q[i] = QuoteArg(forwardArgs[i]);
                        prePsi.Arguments = string.Join(" ", q);
                    }
                    Process.Start(prePsi);
                    return 0;
                }
            }

            string targetDir = string.IsNullOrEmpty(customTargetDir) ? ChooseTargetDirectory(exeDir) : Path.GetFullPath(customTargetDir);
            string stampFile = Path.Combine(targetDir, ".bundle_stamp");
            string innerExe = Path.Combine(targetDir, "EconometricAgent.exe");
            string innerPy = Path.Combine(targetDir, @"_runtime\python\python.exe");

            bool alreadyReady = File.Exists(stampFile) &&
                                File.Exists(innerExe) &&
                                File.Exists(innerPy) &&
                                string.Equals(File.ReadAllText(stampFile, Encoding.ASCII).Trim(), buildId, StringComparison.Ordinal);

            if (!alreadyReady)
            {
                if (extractOnly || Environment.GetEnvironmentVariable("ECON_HEADLESS_EXTRACT") == "1")
                {
                    try
                    {
                        ExtractPayload(exePath, zipOffset, zipLength, buildId, targetDir, null, null);
                    }
                    catch (Exception ex)
                    {
                        Console.Error.WriteLine("Extract failed: " + ex);
                        return 1;
                    }
                }
                else
                {
                    using (ExtractForm form = new ExtractForm(exePath, zipOffset, zipLength, buildId, targetDir))
                    {
                        DialogResult dr = form.ShowDialog();
                        if (form.CancelledByUser || dr == DialogResult.Cancel)
                        {
                            return 0;
                        }
                        if (dr != DialogResult.OK || form.ExtractError != null)
                        {
                            string err = form.ExtractError != null ? form.ExtractError.Message : "释放中断";
                            MessageBox.Show("初始化运行环境失败:\r\n" + err, "Econometric Agent", MessageBoxButtons.OK, MessageBoxIcon.Error);
                            return 1;
                        }
                    }
                    RegisterWindowsUninstaller(targetDir);
                }
            }

            if (extractOnly)
            {
                return 0;
            }

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = innerExe;
            psi.WorkingDirectory = targetDir;
            psi.UseShellExecute = false;
            if (forwardArgs.Count > 0)
            {
                string[] quoted = new string[forwardArgs.Count];
                for (int i = 0; i < forwardArgs.Count; i++) quoted[i] = QuoteArg(forwardArgs[i]);
                psi.Arguments = string.Join(" ", quoted);
            }

            try
            {
                Process.Start(psi);
                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show("启动 EconometricAgent.exe 失败:\r\n" + ex.Message, "Econometric Agent", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
        }
    }
}
