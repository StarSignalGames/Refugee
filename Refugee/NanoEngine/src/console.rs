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

#[cfg(not(windows))]
pub fn ensure_visible(_title: &str) {}
