//! Makes sure the engine's log output has a visible console window.

/// On Windows: if the process has no console window, or the one it inherited is hidden
/// (e.g. launched from a tool or launcher with a hidden console), open a fresh visible one.
/// If stdout is redirected to a file or pipe, the redirect is left untouched.
#[cfg(windows)]
pub fn ensure_visible(title: &str) {
    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_DISK, FILE_TYPE_PIPE, GetFileType};
    use windows_sys::Win32::System::Console::{
        AllocConsole, FreeConsole, GetConsoleWindow, GetStdHandle, STD_OUTPUT_HANDLE,
        SetConsoleTitleW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::IsWindowVisible;

    unsafe {
        let out = GetStdHandle(STD_OUTPUT_HANDLE);
        let out_type = GetFileType(out);
        if out_type == FILE_TYPE_DISK || out_type == FILE_TYPE_PIPE {
            return; // output is being captured; don't steal it
        }

        let hwnd = GetConsoleWindow();
        if hwnd.is_null() || IsWindowVisible(hwnd) == 0 {
            FreeConsole();
            AllocConsole();
        }

        let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        SetConsoleTitleW(wide.as_ptr());
    }
}

/// On Linux: when the game was started without a terminal (from the desktop or a file manager), its log would go nowhere.
/// It starts itself again inside a terminal emulator (the first one found: Konsole, Ptyxis, GNOME Terminal, ...), which is
/// kept open after the game ends so the log can be read, and this process exits. If stdout is a terminal, or redirected to a
/// file or pipe, nothing changes. NANO_NO_CONSOLE=1 turns this off.
#[cfg(target_os = "linux")]
pub fn ensure_visible(title: &str) {
    use std::io::IsTerminal;
    use std::os::unix::fs::FileTypeExt;
    use std::process::Command;

    const MARK: &str = "NANO_IN_CONSOLE";
    if std::io::stdout().is_terminal() || std::env::var_os(MARK).is_some() || std::env::var_os("NANO_NO_CONSOLE").is_some() {
        return;
    }
    if let Ok(meta) = std::fs::metadata("/proc/self/fd/1") {
        let kind = meta.file_type();
        if kind.is_file() || kind.is_fifo() {
            return; // output is being captured; don't steal it
        }
    }
    let Ok(exe) = std::env::current_exe() else { return };
    let args: Vec<String> = std::env::args().skip(1).collect();
    // (terminal, the arguments before the command)
    let terminals: [(&str, Vec<&str>); 6] = [
        ("konsole", vec![]), // its arguments carry the title, below
        ("ptyxis", vec!["--"]),
        ("gnome-terminal", vec!["--wait", "--"]),
        ("xfce4-terminal", vec!["--hold", "-x"]),
        ("alacritty", vec!["--hold", "-e"]),
        ("xterm", vec!["-hold", "-e"]),
    ];
    for (terminal, before) in terminals {
        let mut command = Command::new(terminal);
        if terminal == "konsole" {
            command.args(["--hold", "-p", &format!("tabtitle={title}"), "-e"]);
        } else {
            command.args(&before);
        }
        command.arg(&exe).args(&args).env(MARK, "1");
        if command.spawn().is_ok() {
            std::process::exit(0);
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn ensure_visible(_title: &str) {}
