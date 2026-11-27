use crate::voice_config::{get_preset_def, HotkeyPresetDef};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyAction {
    Dictate,
    Edit,
}

#[derive(Debug, Clone)]
pub struct HotkeyEvent {
    pub action: HotkeyAction,
    pub foreground_hwnd: isize,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HotkeyBindingStatus {
    pub preset_id: String,
    pub dictate_ok: bool,
    pub edit_ok: bool,
    pub warnings: Vec<String>,
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::{copy_nonoverlapping, null_mut};
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, GlobalFree, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM,
    };
    use windows_sys::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, GetClipboardData, GetClipboardSequenceNumber,
        OpenClipboard, SetClipboardData,
    };
    use windows_sys::Win32::System::Memory::{
        GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE,
    };
    use windows_sys::Win32::System::Threading::{
        AttachThreadInput, GetCurrentThreadId, OpenProcess, QueryFullProcessImageNameW,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        keybd_event, GetAsyncKeyState, RegisterHotKey, SendInput, UnregisterHotKey, INPUT, INPUT_0,
        INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, VK_A, VK_C, VK_CONTROL,
        VK_D, VK_E, VK_F10, VK_F9, VK_LBUTTON, VK_MENU, VK_RBUTTON, VK_RETURN, VK_SHIFT, VK_SPACE,
        VK_TAB, VK_V, VK_X, VK_Z,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, CallWindowProcW, GetCursorPos, GetForegroundWindow, GetMessageW,
        GetSystemMetrics, GetWindowLongPtrW, GetWindowRect, GetWindowThreadProcessId, IsIconic,
        IsWindow, PostThreadMessageW, SetForegroundWindow, SetWindowLongPtrW, SetWindowPos,
        ShowWindow, GWL_EXSTYLE, GWLP_WNDPROC, HWND_TOPMOST, MA_NOACTIVATE, MSG, SM_CXSCREEN,
        SM_CYSCREEN, SWP_ASYNCWINDOWPOS, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
        SW_HIDE, SW_RESTORE, SW_SHOWNOACTIVATE, WM_HOTKEY, WM_MOUSEACTIVATE, WM_QUIT,
        WS_EX_APPWINDOW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
        WS_EX_TRANSPARENT,
    };

    const CF_UNICODETEXT: u32 = 13;
    const WM_REBIND_HOTKEYS: u32 = 0x8001;

    static ORIG_WNDPROCS: OnceLock<Mutex<HashMap<isize, isize>>> = OnceLock::new();

    fn wndproc_map() -> &'static Mutex<HashMap<isize, isize>> {
        ORIG_WNDPROCS.get_or_init(|| Mutex::new(HashMap::new()))
    }

    unsafe extern "system" fn noactivate_wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_MOUSEACTIVATE {
            return MA_NOACTIVATE as LRESULT;
        }
        let orig = {
            let map = wndproc_map().lock().ok();
            map.and_then(|m| m.get(&(hwnd as isize)).copied())
        };
        if let Some(prev) = orig {
            let prev_fn: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT =
                std::mem::transmute(prev);
            return CallWindowProcW(Some(prev_fn), hwnd, msg, wparam, lparam);
        }
        0
    }

    pub fn apply_noactivate_toolwindow_styles(hwnd: isize) {
        if hwnd == 0 {
            return;
        }
        unsafe {
            let h = hwnd as HWND;
            let ex_style = GetWindowLongPtrW(h, GWL_EXSTYLE) as u32;
            let new_style = (ex_style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST)
                & !WS_EX_APPWINDOW;
            SetWindowLongPtrW(h, GWL_EXSTYLE, new_style as isize);
            SetWindowPos(
                h,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            );
        }
    }

    pub fn set_window_click_through(hwnd: isize, passthrough: bool) {
        if hwnd == 0 {
            return;
        }
        unsafe {
            let h = hwnd as HWND;
            let ex_style = GetWindowLongPtrW(h, GWL_EXSTYLE) as u32;
            let base = (ex_style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST)
                & !WS_EX_APPWINDOW;
            let new_style = if passthrough {
                base | WS_EX_LAYERED | WS_EX_TRANSPARENT
            } else {
                base & !(WS_EX_LAYERED | WS_EX_TRANSPARENT)
            };
            if new_style != ex_style {
                SetWindowLongPtrW(h, GWL_EXSTYLE, new_style as isize);
                SetWindowPos(
                    h,
                    HWND_TOPMOST,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE
                        | SWP_NOSIZE
                        | SWP_NOACTIVATE
                        | SWP_FRAMECHANGED
                        | SWP_ASYNCWINDOWPOS,
                );
            }
        }
    }

    pub fn install_noactivate_subclass(hwnd: isize) {
        if hwnd == 0 {
            return;
        }
        let Ok(mut map) = wndproc_map().lock() else {
            return;
        };
        if map.contains_key(&hwnd) {
            return;
        }
        unsafe {
            let prev = SetWindowLongPtrW(
                hwnd as HWND,
                GWLP_WNDPROC,
                noactivate_wndproc as *const () as isize,
            );
            if prev != 0 {
                map.insert(hwnd, prev);
            }
        }
    }

    pub fn show_window_noactivate(hwnd: isize) {
        if hwnd == 0 {
            return;
        }
        unsafe {
            let h = hwnd as HWND;
            apply_noactivate_toolwindow_styles(hwnd);
            ShowWindow(h, SW_SHOWNOACTIVATE);
            SetWindowPos(
                h,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
    }

    pub fn hide_window(hwnd: isize) {
        if hwnd == 0 {
            return;
        }
        unsafe {
            ShowWindow(hwnd as HWND, SW_HIDE);
        }
    }

    pub fn move_window_noactivate(hwnd: isize, x: i32, y: i32) {
        if hwnd == 0 {
            return;
        }
        unsafe {
            SetWindowPos(
                hwnd as HWND,
                HWND_TOPMOST,
                x,
                y,
                0,
                0,
                SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
    }

    pub fn reassert_topmost(hwnd: isize) {
        if hwnd == 0 {
            return;
        }
        unsafe {
            SetWindowPos(
                hwnd as HWND,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
    }

    pub fn get_screen_size() -> (i32, i32) {
        unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) }
    }

    pub fn get_cursor_pos() -> (i32, i32) {
        unsafe {
            let mut pt: POINT = zeroed();
            if GetCursorPos(&mut pt) != 0 {
                (pt.x, pt.y)
            } else {
                (0, 0)
            }
        }
    }

    pub fn get_window_origin(hwnd: isize) -> Option<(i32, i32)> {
        get_window_bounds(hwnd).map(|(l, t, _, _)| (l, t))
    }

    pub fn get_window_bounds(hwnd: isize) -> Option<(i32, i32, i32, i32)> {
        if hwnd == 0 {
            return None;
        }
        unsafe {
            let mut rect: RECT = zeroed();
            if GetWindowRect(hwnd as HWND, &mut rect) != 0 {
                Some((rect.left, rect.top, rect.right, rect.bottom))
            } else {
                None
            }
        }
    }

    pub fn is_any_mouse_button_down() -> bool {
        unsafe {
            ((GetAsyncKeyState(VK_LBUTTON as i32) as u16 & 0x8000) != 0)
                || ((GetAsyncKeyState(VK_RBUTTON as i32) as u16 & 0x8000) != 0)
        }
    }

    pub fn get_foreground_hwnd() -> isize {
        unsafe { GetForegroundWindow() as isize }
    }

    pub fn is_valid_window(hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        unsafe { IsWindow(hwnd as HWND) != 0 }
    }

    pub fn get_process_name_for_hwnd(hwnd: isize) -> String {
        if hwnd == 0 {
            return String::new();
        }
        unsafe {
            let mut pid: u32 = 0;
            GetWindowThreadProcessId(hwnd as HWND, &mut pid);
            if pid == 0 {
                return String::new();
            }
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return String::new();
            }
            let mut buf = [0u16; 512];
            let mut len = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len);
            CloseHandle(handle);
            if ok == 0 || len == 0 {
                return String::new();
            }
            let full = String::from_utf16_lossy(&buf[..len as usize]);
            full.rsplit(['\\', '/'])
                .next()
                .unwrap_or("")
                .to_ascii_lowercase()
        }
    }

    pub fn bring_hwnd_to_foreground(hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        unsafe {
            let h = hwnd as HWND;
            if IsWindow(h) == 0 {
                return false;
            }
            if GetForegroundWindow() as isize == hwnd {
                return true;
            }
            if IsIconic(h) != 0 {
                ShowWindow(h, SW_RESTORE);
                std::thread::sleep(Duration::from_millis(80));
            }

            let fg_hwnd = GetForegroundWindow();
            let curr_tid = GetCurrentThreadId();
            let fg_tid = if !fg_hwnd.is_null() {
                GetWindowThreadProcessId(fg_hwnd, null_mut())
            } else {
                0
            };
            let target_tid = GetWindowThreadProcessId(h, null_mut());

            let attached_fg = fg_tid != 0
                && fg_tid != curr_tid
                && AttachThreadInput(curr_tid, fg_tid, 1) != 0;
            let attached_target = target_tid != 0
                && target_tid != curr_tid
                && target_tid != fg_tid
                && AttachThreadInput(curr_tid, target_tid, 1) != 0;

            BringWindowToTop(h);
            SetForegroundWindow(h);

            if attached_target {
                AttachThreadInput(curr_tid, target_tid, 0);
            }
            if attached_fg {
                AttachThreadInput(curr_tid, fg_tid, 0);
            }

            if GetForegroundWindow() as isize != hwnd {
                keybd_event(VK_MENU as u8, 0, 0, 0);
                keybd_event(VK_MENU as u8, 0, KEYEVENTF_KEYUP, 0);
                BringWindowToTop(h);
                SetForegroundWindow(h);
            }

            std::thread::sleep(Duration::from_millis(90));
            GetForegroundWindow() as isize == hwnd
        }
    }

    pub fn wait_modifiers_released(timeout_ms: u64) {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let vks = [
            VK_CONTROL as i32,
            VK_MENU as i32,
            VK_SHIFT as i32,
            VK_SPACE as i32,
            VK_A as i32,
            VK_D as i32,
            VK_E as i32,
            VK_X as i32,
            VK_Z as i32,
            VK_F9 as i32,
            VK_F10 as i32,
        ];
        while Instant::now() < deadline {
            let any_down = unsafe {
                vks.iter()
                    .any(|&vk| (GetAsyncKeyState(vk) as u16 & 0x8000) != 0)
            };
            if !any_down {
                return;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
    }

    fn make_key_input(vk: u16, scan: u16, flags: u32) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: scan,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    pub fn send_ctrl_combo(vk_letter: u16) {
        let events = [
            make_key_input(VK_CONTROL, 0, 0),
            make_key_input(vk_letter, 0, 0),
            make_key_input(vk_letter, 0, KEYEVENTF_KEYUP),
            make_key_input(VK_CONTROL, 0, KEYEVENTF_KEYUP),
        ];
        unsafe {
            SendInput(
                events.len() as u32,
                events.as_ptr(),
                size_of::<INPUT>() as i32,
            );
        }
    }

    pub fn send_unicode_via_sendinput(text: &str) -> bool {
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        let mut events = Vec::with_capacity(normalized.len() * 2);
        for ch in normalized.chars() {
            if ch == '\n' {
                events.push(make_key_input(VK_RETURN, 0, 0));
                events.push(make_key_input(VK_RETURN, 0, KEYEVENTF_KEYUP));
            } else if ch == '\t' {
                events.push(make_key_input(VK_TAB, 0, 0));
                events.push(make_key_input(VK_TAB, 0, KEYEVENTF_KEYUP));
            } else {
                let mut utf16 = [0u16; 2];
                for unit in ch.encode_utf16(&mut utf16) {
                    events.push(make_key_input(0, *unit, KEYEVENTF_UNICODE));
                    events.push(make_key_input(0, *unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP));
                }
            }
        }
        if events.is_empty() {
            return true;
        }
        unsafe {
            let sent = SendInput(
                events.len() as u32,
                events.as_ptr(),
                size_of::<INPUT>() as i32,
            );
            sent == events.len() as u32
        }
    }

    fn open_clipboard_with_retry() -> bool {
        for _ in 0..6 {
            unsafe {
                if OpenClipboard(null_mut()) != 0 {
                    return true;
                }
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        false
    }

    pub fn get_clipboard_text() -> Option<String> {
        if !open_clipboard_with_retry() {
            return None;
        }
        let result = unsafe {
            let handle = GetClipboardData(CF_UNICODETEXT);
            if handle.is_null() {
                None
            } else {
                let ptr = GlobalLock(handle) as *const u16;
                if ptr.is_null() {
                    None
                } else {
                    let mut len = 0usize;
                    while *ptr.add(len) != 0 {
                        len += 1;
                    }
                    let slice = std::slice::from_raw_parts(ptr, len);
                    let s = String::from_utf16_lossy(slice);
                    GlobalUnlock(handle);
                    Some(s)
                }
            }
        };
        unsafe {
            CloseClipboard();
        }
        result
    }

    pub fn set_clipboard_text(text: &str) -> bool {
        if !open_clipboard_with_retry() {
            return false;
        }
        let ok = unsafe {
            EmptyClipboard();
            let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
            let bytes = wide.len() * size_of::<u16>();
            let hmem = GlobalAlloc(GMEM_MOVEABLE, bytes);
            if hmem.is_null() {
                false
            } else {
                let dst = GlobalLock(hmem) as *mut u16;
                if dst.is_null() {
                    GlobalFree(hmem);
                    false
                } else {
                    copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
                    GlobalUnlock(hmem);
                    if SetClipboardData(CF_UNICODETEXT, hmem as *mut c_void).is_null() {
                        GlobalFree(hmem);
                        false
                    } else {
                        // Windows assume posse do handle após SetClipboardData bem-sucedido
                        true
                    }
                }
            }
        };
        unsafe {
            CloseClipboard();
        }
        ok
    }

    /// Copia silenciosamente a seleção atual da janela alvo via Ctrl+C,
    /// restaurando o clipboard anterior em seguida.
    pub fn silent_copy_selection(target_hwnd: isize) -> String {
        if target_hwnd != 0 {
            bring_hwnd_to_foreground(target_hwnd);
        }
        wait_modifiers_released(600);

        let before_clip = get_clipboard_text();
        let before_text = before_clip.clone().unwrap_or_default();
        let seq_before = unsafe { GetClipboardSequenceNumber() };

        send_ctrl_combo(VK_C);

        let deadline = Instant::now() + Duration::from_millis(260);
        let mut copied = false;
        while Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(30));
            let seq_now = unsafe { GetClipboardSequenceNumber() };
            if seq_now != seq_before {
                copied = true;
                break;
            }
            if let Some(now_text) = get_clipboard_text() {
                if now_text != before_text {
                    copied = true;
                    break;
                }
            }
        }

        let after_text = get_clipboard_text().unwrap_or_default();
        if copied && !after_text.is_empty() {
            if let Some(prev) = before_clip {
                let _ = set_clipboard_text(&prev);
            }
            return after_text;
        }

        if !copied && after_text != before_text {
            if let Some(prev) = before_clip {
                let _ = set_clipboard_text(&prev);
            }
        }
        String::new()
    }

    /// Injeta o texto na janela alvo preservando a área de transferência do usuário.
    pub fn inject_text_into_window(target_hwnd: isize, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        if target_hwnd != 0 {
            bring_hwnd_to_foreground(target_hwnd);
        }
        wait_modifiers_released(450);

        let proc_name = get_process_name_for_hwnd(target_hwnd);
        if matches!(proc_name.as_str(), "conhost.exe" | "cmd.exe") {
            return send_unicode_via_sendinput(text);
        }

        let previous_clip = get_clipboard_text();
        if set_clipboard_text(text) {
            std::thread::sleep(Duration::from_millis(50));
            send_ctrl_combo(VK_V);
            std::thread::sleep(Duration::from_millis(250));
            if let Some(prev) = previous_clip {
                let _ = set_clipboard_text(&prev);
            }
            return true;
        }

        send_unicode_via_sendinput(text)
    }

    pub struct HotkeyController {
        thread_id: Arc<AtomicU32>,
        desired: Arc<Mutex<(String, bool)>>,
        status: Arc<Mutex<HotkeyBindingStatus>>,
    }

    impl HotkeyController {
        pub fn start<F>(initial_preset: String, enabled: bool, on_event: F) -> Self
        where
            F: Fn(HotkeyEvent) + Send + 'static,
        {
            let thread_id = Arc::new(AtomicU32::new(0));
            let desired = Arc::new(Mutex::new((initial_preset.clone(), enabled)));
            let status = Arc::new(Mutex::new(HotkeyBindingStatus {
                preset_id: initial_preset,
                ..Default::default()
            }));

            let tid_clone = Arc::clone(&thread_id);
            let desired_clone = Arc::clone(&desired);
            let status_clone = Arc::clone(&status);

            let _ = std::thread::Builder::new()
                .name("caleb-win32-hotkeys".to_string())
                .spawn(move || unsafe {
                    let current_tid = GetCurrentThreadId();
                    tid_clone.store(current_tid, Ordering::SeqCst);

                    let mut registered_ids: Vec<i32> = Vec::new();

                    let apply_bindings = |reg: &mut Vec<i32>| {
                        for id in reg.drain(..) {
                            UnregisterHotKey(null_mut(), id);
                        }
                        let (preset_id, is_enabled) = desired_clone
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_else(|_| ("ctrl_shift_xd".to_string(), true));

                        let preset: &HotkeyPresetDef = get_preset_def(&preset_id);
                        let mut bind_status = HotkeyBindingStatus {
                            preset_id: preset.info.id.to_string(),
                            dictate_ok: false,
                            edit_ok: false,
                            warnings: Vec::new(),
                        };

                        if is_enabled {
                            let ok1 = RegisterHotKey(
                                null_mut(),
                                1,
                                preset.dictate.modifiers,
                                preset.dictate.vk,
                            );
                            if ok1 != 0 {
                                reg.push(1);
                                bind_status.dictate_ok = true;
                            } else {
                                let err = GetLastError();
                                bind_status.warnings.push(format!(
                                    "Não foi possível registrar {} (erro Win32 {err} — já em uso?).",
                                    preset.info.dictate_label
                                ));
                            }

                            let ok2 = RegisterHotKey(
                                null_mut(),
                                2,
                                preset.edit.modifiers,
                                preset.edit.vk,
                            );
                            if ok2 != 0 {
                                reg.push(2);
                                bind_status.edit_ok = true;
                            } else {
                                let err = GetLastError();
                                bind_status.warnings.push(format!(
                                    "Não foi possível registrar {} (erro Win32 {err} — já em uso?).",
                                    preset.info.edit_label
                                ));
                            }
                        }

                        if let Ok(mut st) = status_clone.lock() {
                            *st = bind_status;
                        }
                    };

                    apply_bindings(&mut registered_ids);

                    let mut msg: MSG = zeroed();
                    loop {
                        let res = GetMessageW(&mut msg, null_mut(), 0, 0);
                        if res <= 0 {
                            break;
                        }
                        if msg.message == WM_HOTKEY {
                            let fg = GetForegroundWindow() as isize;
                            let id = msg.wParam as i32;
                            if id == 1 {
                                on_event(HotkeyEvent {
                                    action: HotkeyAction::Dictate,
                                    foreground_hwnd: fg,
                                });
                            } else if id == 2 {
                                on_event(HotkeyEvent {
                                    action: HotkeyAction::Edit,
                                    foreground_hwnd: fg,
                                });
                            }
                        } else if msg.message == WM_REBIND_HOTKEYS {
                            apply_bindings(&mut registered_ids);
                        }
                    }

                    for id in registered_ids.drain(..) {
                        UnregisterHotKey(null_mut(), id);
                    }
                    tid_clone.store(0, Ordering::SeqCst);
                });

            Self {
                thread_id,
                desired,
                status,
            }
        }

        pub fn rebind(&self, preset_id: String, enabled: bool) {
            if let Ok(mut g) = self.desired.lock() {
                *g = (preset_id, enabled);
            }
            let tid = self.thread_id.load(Ordering::SeqCst);
            if tid != 0 {
                unsafe {
                    PostThreadMessageW(tid, WM_REBIND_HOTKEYS, 0, 0);
                }
            }
        }

        pub fn status(&self) -> HotkeyBindingStatus {
            self.status
                .lock()
                .map(|s| s.clone())
                .unwrap_or_default()
        }

        pub fn stop(&self) {
            let tid = self.thread_id.load(Ordering::SeqCst);
            if tid != 0 {
                unsafe {
                    PostThreadMessageW(tid, WM_QUIT, 0, 0);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;

    pub fn apply_noactivate_toolwindow_styles(_hwnd: isize) {}
    pub fn set_window_click_through(_hwnd: isize, _passthrough: bool) {}
    pub fn install_noactivate_subclass(_hwnd: isize) {}
    pub fn show_window_noactivate(_hwnd: isize) {}
    pub fn hide_window(_hwnd: isize) {}
    pub fn move_window_noactivate(_hwnd: isize, _x: i32, _y: i32) {}
    pub fn reassert_topmost(_hwnd: isize) {}
    pub fn get_screen_size() -> (i32, i32) {
        (1920, 1080)
    }
    pub fn get_cursor_pos() -> (i32, i32) {
        (0, 0)
    }
    pub fn get_window_origin(_hwnd: isize) -> Option<(i32, i32)> {
        None
    }
    pub fn get_window_bounds(_hwnd: isize) -> Option<(i32, i32, i32, i32)> {
        None
    }
    pub fn is_any_mouse_button_down() -> bool {
        false
    }
    pub fn get_foreground_hwnd() -> isize {
        0
    }
    pub fn is_valid_window(_hwnd: isize) -> bool {
        false
    }
    pub fn bring_hwnd_to_foreground(_hwnd: isize) -> bool {
        false
    }
    pub fn silent_copy_selection(_target_hwnd: isize) -> String {
        String::new()
    }
    pub fn inject_text_into_window(_target_hwnd: isize, _text: &str) -> bool {
        false
    }

    pub struct HotkeyController;
    impl HotkeyController {
        pub fn start<F>(_initial_preset: String, _enabled: bool, _on_event: F) -> Self
        where
            F: Fn(HotkeyEvent) + Send + 'static,
        {
            Self
        }
        pub fn rebind(&self, _preset_id: String, _enabled: bool) {}
        pub fn status(&self) -> HotkeyBindingStatus {
            HotkeyBindingStatus::default()
        }
        pub fn stop(&self) {}
    }
}

pub use imp::*;
