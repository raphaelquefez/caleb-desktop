use crate::config::KOBOLD_PORT;
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::null_mut;
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    struct JobHandle(HANDLE);
    unsafe impl Send for JobHandle {}
    unsafe impl Sync for JobHandle {}

    impl Drop for JobHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    static GLOBAL_JOB: OnceLock<Option<JobHandle>> = OnceLock::new();

    fn get_or_create_job() -> Option<HANDLE> {
        let holder = GLOBAL_JOB.get_or_init(|| unsafe {
            let job = CreateJobObjectW(null_mut(), null_mut());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &mut info as *mut _ as *mut c_void,
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            Some(JobHandle(job))
        });
        holder.as_ref().map(|h| h.0)
    }

    pub fn assign_process_handle(raw_handle: *mut c_void) -> bool {
        let Some(job) = get_or_create_job() else {
            return false;
        };
        unsafe { AssignProcessToJobObject(job, raw_handle as HANDLE) != 0 }
    }
}

#[cfg(windows)]
pub fn assign_child_to_job(child: &tokio::process::Child) -> bool {
    match child.raw_handle() {
        Some(handle) => win_job::assign_process_handle(handle),
        None => false,
    }
}

#[cfg(not(windows))]
pub fn assign_child_to_job(_child: &tokio::process::Child) -> bool {
    false
}

#[cfg(windows)]
pub fn run_hidden_std_command(program: &str, args: &[&str]) -> std::io::Result<std::process::Output> {
    use std::os::windows::process::CommandExt;
    std::process::Command::new(program)
        .args(args)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
}

#[cfg(not(windows))]
pub fn run_hidden_std_command(program: &str, args: &[&str]) -> std::io::Result<std::process::Output> {
    std::process::Command::new(program).args(args).output()
}

pub fn list_caleb_pids() -> Vec<u32> {
    #[cfg(windows)]
    {
        let Ok(out) = run_hidden_std_command(
            "tasklist",
            &["/FI", "IMAGENAME eq CALEB.exe", "/FO", "CSV", "/NH"],
        ) else {
            return Vec::new();
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut pids = Vec::new();
        for line in stdout.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || !trimmed.starts_with('"') {
                continue;
            }
            let cols: Vec<&str> = trimmed
                .split("\",\"")
                .map(|c| c.trim_matches('"').trim())
                .collect();
            if cols.len() >= 2 && cols[0].eq_ignore_ascii_case("CALEB.exe") {
                if let Ok(pid) = cols[1].parse::<u32>() {
                    if pid > 0 {
                        pids.push(pid);
                    }
                }
            }
        }
        pids
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

pub fn find_listening_pid_on_port(port: u16) -> Option<u32> {
    #[cfg(windows)]
    {
        let Ok(out) = run_hidden_std_command("netstat", &["-ano"]) else {
            return None;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let needle = format!(":{port}");
        for line in stdout.lines() {
            if line.contains(&needle) && line.contains("LISTENING") {
                if let Some(last) = line.split_whitespace().last() {
                    if let Ok(pid) = last.parse::<u32>() {
                        if pid > 0 {
                            return Some(pid);
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(not(windows))]
    {
        let _ = port;
        None
    }
}

pub fn kill_pid_tree_blocking(pid: u32) {
    #[cfg(windows)]
    {
        let pid_str = pid.to_string();
        let _ = run_hidden_std_command("taskkill", &["/PID", &pid_str, "/T", "/F"]);
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
    }
}

pub fn kill_caleb_by_image_blocking() {
    #[cfg(windows)]
    {
        let _ = run_hidden_std_command("taskkill", &["/IM", "CALEB.exe", "/T", "/F"]);
    }
}

pub fn cleanup_all_caleb_blocking(tracked_pid: Option<u32>) -> Vec<u32> {
    let mut targets = BTreeSet::new();
    if let Some(pid) = tracked_pid {
        if pid > 0 {
            targets.insert(pid);
        }
    }
    if let Some(port_pid) = find_listening_pid_on_port(KOBOLD_PORT) {
        targets.insert(port_pid);
    }
    for pid in list_caleb_pids() {
        targets.insert(pid);
    }

    let killed: Vec<u32> = targets.iter().copied().collect();
    for pid in &killed {
        kill_pid_tree_blocking(*pid);
    }

    if !list_caleb_pids().is_empty() {
        kill_caleb_by_image_blocking();
    }

    // Aguarda até 2.5s para garantir que a porta 5001 e a VRAM sejam totalmente liberadas
    let deadline = Instant::now() + Duration::from_millis(2500);
    while Instant::now() < deadline {
        let remaining = list_caleb_pids();
        let listening = find_listening_pid_on_port(KOBOLD_PORT);
        if remaining.is_empty() && listening.is_none() {
            break;
        }
        if let Some(pid) = listening {
            kill_pid_tree_blocking(pid);
        }
        if !remaining.is_empty() {
            kill_caleb_by_image_blocking();
        }
        std::thread::sleep(Duration::from_millis(120));
    }

    killed
}
