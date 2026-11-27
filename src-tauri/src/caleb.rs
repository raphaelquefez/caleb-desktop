use crate::config::{build_cli_args, LlmLaunchConfig, KOBOLD_HOST, KOBOLD_PORT};
use crate::kcpps::{list_profiles, KcppsProfileEntry};
use crate::paths::{extract_basename, AppPaths};
use crate::process_guard::{
    assign_child_to_job, cleanup_all_caleb_blocking, find_listening_pid_on_port, CREATE_NO_WINDOW,
};
use serde::Serialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

const MAX_RECENT_LOGS: usize = 150;

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct LogPerfMetrics {
    pub ctx_used: Option<u32>,
    pub ctx_max: Option<u32>,
    pub tokens_generated: Option<u32>,
    pub prompt_tps: Option<f64>,
    pub eval_tps: Option<f64>,
    pub total_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LlmStatus {
    pub online: bool,
    pub starting: bool,
    pub pid: Option<u32>,
    pub router_mode: bool,
    pub active_model: String,
    pub active_profile: Option<String>,
    pub router_models: Vec<String>,
    pub context_used: u32,
    pub context_max: u32,
    pub perf: Option<LogPerfMetrics>,
    pub active_config: Option<LlmLaunchConfig>,
    pub active_args: Vec<String>,
    pub recent_logs: Vec<String>,
    pub last_start_ms: Option<u64>,
    pub endpoint_url: String,
}

struct RuntimeState {
    child: Option<Child>,
    pid: Option<u32>,
    is_online: bool,
    is_starting: bool,
    shutdown_requested: bool,
    active_config: Option<LlmLaunchConfig>,
    active_args: Vec<String>,
    reported_model: String,
    router_models: Vec<String>,
    last_log_perf: Option<LogPerfMetrics>,
    recent_logs: VecDeque<String>,
    last_start_ms: Option<u64>,
    cached_profiles: Vec<KcppsProfileEntry>,
}

impl Default for RuntimeState {
    fn default() -> Self {
        Self {
            child: None,
            pid: None,
            is_online: false,
            is_starting: false,
            shutdown_requested: false,
            active_config: None,
            active_args: Vec::new(),
            reported_model: String::new(),
            router_models: Vec::new(),
            last_log_perf: None,
            recent_logs: VecDeque::with_capacity(MAX_RECENT_LOGS),
            last_start_ms: None,
            cached_profiles: Vec::new(),
        }
    }
}

pub struct CalebManager {
    state: Mutex<RuntimeState>,
    http: reqwest::Client,
}

impl CalebManager {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(1400))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let initial_profiles = AppPaths::resolve()
            .ok()
            .and_then(|p| list_profiles(&p).ok())
            .unwrap_or_default();
        let mut initial_state = RuntimeState::default();
        initial_state.cached_profiles = initial_profiles;
        Self {
            state: Mutex::new(initial_state),
            http,
        }
    }

    pub async fn reload_profiles_cache(&self) -> Result<Vec<KcppsProfileEntry>, String> {
        let paths = AppPaths::resolve()?;
        let profiles = list_profiles(&paths)?;
        let mut guard = self.state.lock().await;
        guard.cached_profiles = profiles.clone();
        guard.router_models.clear();
        Ok(profiles)
    }

    pub async fn tracked_pid(&self) -> Option<u32> {
        let mut guard = self.state.lock().await;
        if let Some(ref mut c) = guard.child {
            if let Ok(Some(_)) = c.try_wait() {
                guard.child = None;
                guard.pid = None;
                guard.is_online = false;
                guard.is_starting = false;
                guard.reported_model.clear();
                guard.router_models.clear();
            }
        }
        guard.pid
    }

    pub async fn start_llm(
        self: &Arc<Self>,
        config: LlmLaunchConfig,
        app: Option<AppHandle>,
    ) -> Result<LlmStatus, String> {
        let paths = AppPaths::resolve()?;
        let args = build_cli_args(&config, &paths, true)?;

        let (old_child, old_pid) = {
            let mut guard = self.state.lock().await;
            if guard.is_starting {
                return Err("O motor CALEB.exe já está iniciando. Aguarde.".to_string());
            }
            guard.is_starting = true;
            guard.is_online = false;
            guard.shutdown_requested = false;
            guard.recent_logs.clear();
            guard.last_log_perf = None;
            guard.last_start_ms = None;
            guard.reported_model.clear();
            guard.router_models.clear();
            (guard.child.take(), guard.pid.take())
        };

        if let Some(mut c) = old_child {
            let _ = c.kill().await;
        }
        let _ = tokio::task::spawn_blocking(move || cleanup_all_caleb_blocking(old_pid)).await;

        let mut cmd = Command::new(&paths.caleb_exe);
        cmd.args(&args)
            .current_dir(&paths.root)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let mut guard = self.state.lock().await;
                guard.is_starting = false;
                guard.is_online = false;
                return Err(format!("Falha ao executar CALEB.exe: {e}"));
            }
        };

        let _job_ok = assign_child_to_job(&child);
        let child_pid = child.id();

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        {
            let mut guard = self.state.lock().await;
            guard.child = Some(child);
            guard.pid = child_pid;
            guard.active_config = Some(config.clone());
            guard.active_args = args.clone();
            push_log(
                &mut guard.recent_logs,
                &format!(
                    "[CALEB] Iniciando PID {:?} -> CALEB.exe {}",
                    child_pid,
                    args.join(" ")
                ),
            );
        }

        if let Some(ref handle) = app {
            let _ = handle.emit("caleb://status", self.get_status().await);
        }

        if let Some(out) = stdout {
            let mgr = Arc::clone(self);
            let app_clone = app.clone();
            tokio::spawn(async move {
                pump_stream_logs(mgr, app_clone, out, "stdout").await;
            });
        }
        if let Some(err) = stderr {
            let mgr = Arc::clone(self);
            let app_clone = app.clone();
            tokio::spawn(async move {
                pump_stream_logs(mgr, app_clone, err, "stderr").await;
            });
        }

        let start_instant = Instant::now();
        let deadline = start_instant + Duration::from_secs(180);
        let base_url = format!("http://{KOBOLD_HOST}:{KOBOLD_PORT}");
        let model_url = format!("{base_url}/api/v1/model");

        loop {
            if Instant::now() >= deadline {
                self.abort_failed_start().await;
                return Err(
                    "Timeout (180s) aguardando CALEB.exe responder na porta 5001.".to_string(),
                );
            }

            {
                let mut guard = self.state.lock().await;
                if guard.shutdown_requested {
                    guard.is_starting = false;
                    guard.is_online = false;
                    return Err("Inicialização cancelada pelo usuário.".to_string());
                }
                if let Some(ref mut c) = guard.child {
                    match c.try_wait() {
                        Ok(Some(exit_status)) => {
                            let tail: Vec<String> = guard
                                .recent_logs
                                .iter()
                                .rev()
                                .take(8)
                                .cloned()
                                .collect::<Vec<_>>()
                                .into_iter()
                                .rev()
                                .collect();
                            guard.child = None;
                            guard.pid = None;
                            guard.is_starting = false;
                            guard.is_online = false;
                            guard.active_config = None;
                            guard.reported_model.clear();
                            guard.router_models.clear();
                            return Err(format!(
                                "CALEB.exe encerrou prematuramente ({exit_status}). Últimos logs:\n{}",
                                tail.join("\n")
                            ));
                        }
                        Ok(None) => {}
                        Err(_) => {}
                    }
                }
            }

            if let Ok(resp) = self.http.get(&model_url).send().await {
                if resp.status().is_success() {
                    let elapsed = start_instant.elapsed().as_millis() as u64;
                    let reported_model = resp
                        .json::<Value>()
                        .await
                        .ok()
                        .and_then(|v| v.get("result").and_then(Value::as_str).map(extract_basename))
                        .unwrap_or_default();

                    let router_models = if config.router_mode {
                        self.fetch_router_models_once(&base_url).await
                    } else {
                        Vec::new()
                    };

                    let mut guard = self.state.lock().await;
                    guard.is_starting = false;
                    guard.is_online = true;
                    guard.last_start_ms = Some(elapsed);
                    guard.reported_model = reported_model;
                    guard.router_models = router_models;
                    if guard.pid.is_none() {
                        guard.pid = find_listening_pid_on_port(KOBOLD_PORT);
                    }
                    break;
                }
            }

            tokio::time::sleep(Duration::from_millis(400)).await;
        }

        let status = self.get_status().await;
        if let Some(ref handle) = app {
            let _ = handle.emit("caleb://status", &status);
        }
        Ok(status)
    }

    async fn fetch_router_models_once(&self, base_url: &str) -> Vec<String> {
        let url = format!("{base_url}/v1/models");
        let Ok(resp) = self.http.get(url).send().await else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }
        let Ok(val) = resp.json::<Value>().await else {
            return Vec::new();
        };
        val.get("data")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        item.get("id")
                            .and_then(Value::as_str)
                            .map(|s| s.trim().to_string())
                    })
                    .filter(|s| {
                        !s.is_empty()
                            && !matches!(
                                s.as_str(),
                                "initial_model" | "unload_model" | "inactive"
                            )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    async fn abort_failed_start(&self) {
        let (child, pid) = {
            let mut guard = self.state.lock().await;
            guard.is_starting = false;
            guard.is_online = false;
            guard.active_config = None;
            guard.reported_model.clear();
            guard.router_models.clear();
            (guard.child.take(), guard.pid.take())
        };
        if let Some(mut c) = child {
            let _ = c.kill().await;
        }
        let _ = tokio::task::spawn_blocking(move || cleanup_all_caleb_blocking(pid)).await;
    }

    pub async fn stop_llm(&self, app: Option<AppHandle>) -> LlmStatus {
        let (child, pid) = {
            let mut guard = self.state.lock().await;
            guard.shutdown_requested = true;
            guard.is_starting = false;
            guard.is_online = false;
            guard.active_config = None;
            guard.active_args.clear();
            guard.reported_model.clear();
            guard.router_models.clear();
            guard.last_log_perf = None;
            guard.last_start_ms = None;
            (guard.child.take(), guard.pid.take())
        };

        if let Some(mut c) = child {
            let _ = c.kill().await;
        }
        let _ = tokio::task::spawn_blocking(move || cleanup_all_caleb_blocking(pid)).await;

        let status = self.get_status().await;
        if let Some(ref handle) = app {
            let _ = handle.emit("caleb://status", &status);
        }
        status
    }

    pub fn stop_blocking_on_exit(&self) {
        if let Ok(mut guard) = self.state.try_lock() {
            guard.shutdown_requested = true;
            guard.is_starting = false;
            guard.is_online = false;
            let pid = guard.pid.take().or_else(|| guard.child.as_ref().and_then(|c| c.id()));
            if let Some(mut c) = guard.child.take() {
                let _ = c.start_kill();
            }
            cleanup_all_caleb_blocking(pid);
        } else {
            cleanup_all_caleb_blocking(None);
        }
    }

    /// Retorna telemetria do CALEB diretamente da memória (sem chamadas HTTP e sem ler Perfis_Kcpps do disco).
    pub async fn get_status(&self) -> LlmStatus {
        let mut guard = self.state.lock().await;
        if let Some(ref mut c) = guard.child {
            if let Ok(Some(_)) = c.try_wait() {
                guard.child = None;
                guard.pid = None;
                guard.is_online = false;
                guard.is_starting = false;
                guard.reported_model.clear();
                guard.router_models.clear();
            }
        } else {
            guard.is_online = false;
        }

        let online = guard.is_online;
        let starting = guard.is_starting;
        let pid = guard.pid;
        let active_config = guard.active_config.clone();
        let active_args = guard.active_args.clone();
        let last_log_perf = guard.last_log_perf.clone();
        let recent_logs: Vec<String> = guard.recent_logs.iter().cloned().collect();
        let last_start_ms = guard.last_start_ms;
        let reported_model = guard.reported_model.clone();

        let router_mode = active_config.as_ref().map(|c| c.router_mode).unwrap_or(false);
        let router_models = if router_mode {
            if !guard.router_models.is_empty() {
                guard.router_models.clone()
            } else {
                guard
                    .cached_profiles
                    .iter()
                    .map(|p| p.filename.clone())
                    .collect()
            }
        } else {
            Vec::new()
        };

        let matched_profile =
            resolve_active_profile(&reported_model, &active_config, &guard.cached_profiles)
                .cloned();
        drop(guard);

        let active_model = if !reported_model.is_empty()
            && !matches!(
                reported_model.to_ascii_lowercase().as_str(),
                "read only" | "inactive"
            )
        {
            reported_model
        } else if let Some(ref cfg) = active_config {
            if cfg.router_mode {
                cfg.base_config
                    .clone()
                    .unwrap_or_else(|| "Router Mode (sob demanda)".to_string())
            } else {
                cfg.model_file.clone()
            }
        } else {
            String::new()
        };

        let log_ctx_max = last_log_perf
            .as_ref()
            .and_then(|p| p.ctx_max)
            .filter(|&v| v > 0);
        let profile_ctx = matched_profile
            .as_ref()
            .map(|p| p.context_size)
            .filter(|&v| v > 0);
        let config_ctx = active_config
            .as_ref()
            .map(|c| c.context_size)
            .filter(|&v| v > 0);

        let context_max = if online || starting {
            if router_mode {
                log_ctx_max.or(profile_ctx).or(config_ctx).unwrap_or(0)
            } else {
                log_ctx_max.or(config_ctx).or(profile_ctx).unwrap_or(0)
            }
        } else {
            0
        };

        let context_used = if online {
            last_log_perf
                .as_ref()
                .and_then(|p| p.ctx_used)
                .unwrap_or(0)
        } else {
            0
        };

        let perf = if online {
            build_perf_metrics(last_log_perf, context_used, context_max)
        } else {
            None
        };

        let base_url = format!("http://{KOBOLD_HOST}:{KOBOLD_PORT}");

        LlmStatus {
            online,
            starting,
            pid,
            router_mode,
            active_model,
            active_profile: matched_profile
                .as_ref()
                .map(|p| p.filename.clone())
                .or_else(|| active_config.as_ref().and_then(|c| c.profile_name.clone())),
            router_models,
            context_used,
            context_max,
            perf,
            active_config,
            active_args,
            recent_logs,
            last_start_ms,
            endpoint_url: base_url,
        }
    }
}

fn resolve_active_profile<'a>(
    reported_model: &str,
    active_config: &Option<LlmLaunchConfig>,
    profiles: &'a [KcppsProfileEntry],
) -> Option<&'a KcppsProfileEntry> {
    if let Some(cfg) = active_config {
        if let Some(ref prof_name) = cfg.profile_name {
            if let Some(found) = profiles
                .iter()
                .find(|p| p.filename.eq_ignore_ascii_case(prof_name))
            {
                return Some(found);
            }
        }
        if cfg.router_mode {
            if let Some(ref base) = cfg.base_config {
                if let Some(found) = profiles
                    .iter()
                    .find(|p| p.filename.eq_ignore_ascii_case(base))
                {
                    return Some(found);
                }
            }
        }
    }
    if !reported_model.is_empty() {
        let clean = reported_model.trim().to_ascii_lowercase();
        let clean_no_ext = clean.strip_suffix(".gguf").unwrap_or(&clean);
        return profiles.iter().find(|p| {
            let m = p.model_file.to_ascii_lowercase();
            let f = p.filename.to_ascii_lowercase();
            let f_no_ext = f.strip_suffix(".kcpps").unwrap_or(&f);
            m == clean || f == clean || f_no_ext == clean_no_ext || m.contains(clean_no_ext)
        });
    }
    None
}

fn build_perf_metrics(
    from_logs: Option<LogPerfMetrics>,
    ctx_used: u32,
    ctx_max: u32,
) -> Option<LogPerfMetrics> {
    let mut metrics = from_logs.unwrap_or_default();
    if metrics.ctx_used.is_none() && ctx_used > 0 {
        metrics.ctx_used = Some(ctx_used);
    }
    if metrics.ctx_max.is_none() && ctx_max > 0 {
        metrics.ctx_max = Some(ctx_max);
    }

    if metrics.ctx_used.is_some()
        || metrics.eval_tps.is_some()
        || metrics.prompt_tps.is_some()
        || metrics.tokens_generated.is_some()
    {
        Some(metrics)
    } else {
        None
    }
}

fn push_log(buf: &mut VecDeque<String>, line: &str) {
    if buf.len() >= MAX_RECENT_LOGS {
        buf.pop_front();
    }
    buf.push_back(line.to_string());
}

async fn pump_stream_logs<R>(
    mgr: Arc<CalebManager>,
    app: Option<AppHandle>,
    reader: R,
    stream_name: &str,
) where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut lines = BufReader::new(reader).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let formatted = if stream_name == "stderr" {
            trimmed.to_string()
        } else {
            trimmed.to_string()
        };

        let parsed_perf = parse_kobold_summary_line(trimmed);
        {
            let mut guard = mgr.state.lock().await;
            push_log(&mut guard.recent_logs, &formatted);
            if let Some(perf) = parsed_perf {
                guard.last_log_perf = Some(perf);
            }
        }

        if let Some(ref handle) = app {
            let _ = handle.emit("caleb://log", &formatted);
        }
    }
}

/// Extrai métricas da linha padrão de resumo do KoboldCpp:
/// `CtxLimit: 312/16384, Amt: 145/2048, Init: 0.01s, Process: 0.42s (1.3ms/T = 742.8T/s), Generate: 5.12s (35.3ms/T = 28.32T/s), Total: 5.54s`
pub fn parse_kobold_summary_line(line: &str) -> Option<LogPerfMetrics> {
    if !line.contains("CtxLimit:") && !line.contains("Generate:") {
        return None;
    }

    let (ctx_used, ctx_max) = parse_ratio_after(line, "CtxLimit:");
    let (tokens_generated, _) = parse_ratio_after(line, "Amt:");
    let prompt_tps = parse_tps_after(line, "Process:");
    let eval_tps = parse_tps_after(line, "Generate:");
    let total_sec = parse_seconds_after(line, "Total:");

    if ctx_used.is_none() && eval_tps.is_none() && prompt_tps.is_none() {
        return None;
    }

    Some(LogPerfMetrics {
        ctx_used,
        ctx_max,
        tokens_generated,
        prompt_tps,
        eval_tps,
        total_sec,
    })
}

fn parse_ratio_after(line: &str, marker: &str) -> (Option<u32>, Option<u32>) {
    let Some(idx) = line.find(marker) else {
        return (None, None);
    };
    let rest = line[idx + marker.len()..].trim_start();
    let token = rest.split(|c: char| c == ',' || c.is_whitespace()).next().unwrap_or("");
    let mut parts = token.split('/');
    let first = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
    let second = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
    (first, second)
}

fn parse_tps_after(line: &str, marker: &str) -> Option<f64> {
    let idx = line.find(marker)?;
    let rest = &line[idx + marker.len()..];
    let eq_idx = rest.find('=')?;
    let after_eq = rest[eq_idx + 1..].trim_start();
    let num_str: String = after_eq
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    num_str.parse::<f64>().ok()
}

fn parse_seconds_after(line: &str, marker: &str) -> Option<f64> {
    let idx = line.find(marker)?;
    let rest = line[idx + marker.len()..].trim_start();
    let num_str: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    num_str.parse::<f64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_kobold_summary_line() {
        let line = "CtxLimit: 418/16384, Amt: 92/2048, Init: 0.01s, Process: 0.31s (1.2ms/T = 820.5T/s), Generate: 3.10s (33.7ms/T = 29.68T/s), Total: 3.41s";
        let parsed = parse_kobold_summary_line(line).unwrap();
        assert_eq!(parsed.ctx_used, Some(418));
        assert_eq!(parsed.ctx_max, Some(16384));
        assert_eq!(parsed.tokens_generated, Some(92));
        assert_eq!(parsed.prompt_tps, Some(820.5));
        assert_eq!(parsed.eval_tps, Some(29.68));
        assert_eq!(parsed.total_sec, Some(3.41));
    }
}
