use crate::process_guard::CREATE_NO_WINDOW;
use serde::Serialize;
use std::collections::HashMap;
use std::time::Duration;
use tokio::process::Command;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VramStatus {
    pub available: bool,
    pub gpu_name: String,
    pub used_mb: u64,
    pub total_mb: u64,
    pub free_mb: u64,
    pub percent: u8,
    pub gpu_util_percent: u8,
    pub gpu_temp_c: Option<u32>,
    pub caleb_vram_mb: u64,
    pub caleb_pids: Vec<u32>,
    pub error: Option<String>,
}

pub async fn query_vram_status(tracked_pid: Option<u32>) -> VramStatus {
    let caleb_pids: Vec<u32> = tracked_pid
        .filter(|&pid| pid > 0)
        .into_iter()
        .collect();

    let (gpu_res, apps_res) = if caleb_pids.is_empty() {
        (run_nvidia_smi_gpu().await, HashMap::new())
    } else {
        tokio::join!(run_nvidia_smi_gpu(), run_nvidia_smi_compute_apps())
    };

    let caleb_vram_mb: u64 = caleb_pids
        .iter()
        .map(|pid| apps_res.get(pid).copied().unwrap_or(0))
        .sum();

    match gpu_res {
        Ok((gpu_name, used_mb, total_mb, free_mb, gpu_util_percent, gpu_temp_c)) => {
            let percent = if total_mb > 0 {
                ((used_mb as f64 / total_mb as f64) * 100.0)
                    .round()
                    .clamp(0.0, 100.0) as u8
            } else {
                0
            };
            VramStatus {
                available: true,
                gpu_name,
                used_mb,
                total_mb,
                free_mb,
                percent,
                gpu_util_percent,
                gpu_temp_c,
                caleb_vram_mb,
                caleb_pids,
                error: None,
            }
        }
        Err(err) => VramStatus {
            available: false,
            gpu_name: "GPU indisponível".to_string(),
            used_mb: 0,
            total_mb: 0,
            free_mb: 0,
            percent: 0,
            gpu_util_percent: 0,
            gpu_temp_c: None,
            caleb_vram_mb,
            caleb_pids,
            error: Some(err),
        },
    }
}

async fn run_nvidia_smi_gpu() -> Result<(String, u64, u64, u64, u8, Option<u32>), String> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = tokio::time::timeout(Duration::from_secs(4), cmd.output())
        .await
        .map_err(|_| "Timeout ao executar nvidia-smi".to_string())?
        .map_err(|e| format!("Falha ao executar nvidia-smi: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("nvidia-smi retornou status {}", output.status)
        } else {
            stderr
        });
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let first_line = stdout
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .ok_or_else(|| "Saída vazia do nvidia-smi".to_string())?;

    let parts: Vec<&str> = first_line.split(',').map(str::trim).collect();
    if parts.len() < 4 {
        return Err(format!("Formato inesperado do nvidia-smi: {first_line}"));
    }

    let gpu_name = parts[0].to_string();
    let used_mb = parts[1].parse::<f64>().unwrap_or(0.0).round().max(0.0) as u64;
    let total_mb = parts[2].parse::<f64>().unwrap_or(0.0).round().max(0.0) as u64;
    let free_mb = parts[3].parse::<f64>().unwrap_or(0.0).round().max(0.0) as u64;
    let gpu_util_percent = parts
        .get(4)
        .and_then(|s| s.parse::<f64>().ok())
        .map(|v| v.round().clamp(0.0, 100.0) as u8)
        .unwrap_or(0);
    let gpu_temp_c = parts
        .get(5)
        .and_then(|s| s.parse::<f64>().ok())
        .map(|v| v.round().max(0.0) as u32);

    Ok((
        gpu_name,
        used_mb,
        total_mb,
        free_mb,
        gpu_util_percent,
        gpu_temp_c,
    ))
}

async fn run_nvidia_smi_compute_apps() -> HashMap<u32, u64> {
    let mut map = HashMap::new();
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let Ok(Ok(output)) = tokio::time::timeout(Duration::from_secs(3), cmd.output()).await else {
        return map;
    };
    if !output.status.success() {
        return map;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 2 {
            continue;
        }
        if let (Ok(pid), Ok(mem)) = (parts[0].parse::<u32>(), parts[1].parse::<f64>()) {
            if pid > 0 && mem >= 0.0 {
                *map.entry(pid).or_insert(0) += mem.round() as u64;
            }
        }
    }
    map
}
