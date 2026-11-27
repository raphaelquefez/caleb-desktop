use crate::audio_capture::{list_input_devices, ActiveRecording, AudioInputDevice, MIN_AUDIO_SEC};
use crate::caleb::CalebManager;
use crate::mascote_mask::is_sprite_pixel_opaque;
use crate::voice_config::{
    get_preset_def, list_hotkey_presets, load_voice_config, normalize_preset_id, save_voice_config,
    HotkeyPresetInfo, VoiceConfig,
};
use crate::voice_engines::{
    call_llm_edit_selection, resolve_active_llm_model, synthesize_kokoro_oneshot, TtsResult,
    WhisperWorkerManager, WhisperWorkerStatus,
};
use crate::win32_bridge::{
    apply_noactivate_toolwindow_styles, get_cursor_pos, get_foreground_hwnd, get_screen_size,
    get_window_bounds, get_window_origin, hide_window, inject_text_into_window,
    install_noactivate_subclass, is_any_mouse_button_down, is_valid_window, move_window_noactivate,
    reassert_topmost, set_window_click_through, show_window_noactivate, silent_copy_selection,
    HotkeyAction, HotkeyBindingStatus, HotkeyController, HotkeyEvent,
};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use tokio::sync::Mutex as AsyncMutex;

pub const MASCOTE_WIDTH: i32 = 228;
pub const MASCOTE_HEIGHT: i32 = 162;
const SPRITE_SIZE_LOGICAL: f32 = 112.0;
const SPRITE_OFFSET_X: f32 = (MASCOTE_WIDTH as f32 - SPRITE_SIZE_LOGICAL) * 0.5;
const SPRITE_OFFSET_Y: f32 = (MASCOTE_HEIGHT as f32 - 2.0) - SPRITE_SIZE_LOGICAL;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum RecordingKind {
    Dictate,
    Edit,
    Chat,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MascoteVisualState {
    pub state: String,
    pub bubble_text: String,
    pub recording_kind: Option<RecordingKind>,
    pub busy: bool,
    pub visible: bool,
    pub enabled: bool,
    pub default_mode: String,
    pub hotkey_preset: String,
    pub dictate_label: String,
    pub edit_label: String,
    pub last_transcript: Option<String>,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceRuntimeStatus {
    pub config: VoiceConfig,
    pub visual: MascoteVisualState,
    pub hotkey_status: HotkeyBindingStatus,
    pub whisper_worker: WhisperWorkerStatus,
    pub presets: Vec<HotkeyPresetInfo>,
    pub microphones: Vec<AudioInputDevice>,
}

struct RecordingSession {
    kind: RecordingKind,
    target_hwnd: isize,
    selected_text: String,
    recorder: ActiveRecording,
}

struct DragState {
    active: bool,
    cursor_start: (i32, i32),
    win_start: (i32, i32),
    last_x: i32,
}

impl Default for DragState {
    fn default() -> Self {
        Self {
            active: false,
            cursor_start: (0, 0),
            win_start: (0, 0),
            last_x: 0,
        }
    }
}

pub struct VoiceMascoteManager {
    config: StdMutex<VoiceConfig>,
    visual: StdMutex<MascoteVisualState>,
    recording: StdMutex<Option<RecordingSession>>,
    drag: StdMutex<DragState>,
    hotkeys: StdMutex<Option<HotkeyController>>,
    whisper_worker: Arc<WhisperWorkerManager>,
    processing: AtomicBool,
    tts_busy: AtomicBool,
    shutdown: AtomicBool,
    click_through: AtomicBool,
    sleepy_hint: AtomicBool,
    mascote_hwnd: AtomicIsize,
    last_external_hwnd: AtomicIsize,
    state_gen: AtomicU64,
    chat_finish_lock: AsyncMutex<()>,
    caleb: Arc<CalebManager>,
}

impl VoiceMascoteManager {
    pub fn new(caleb: Arc<CalebManager>) -> Self {
        let cfg = load_voice_config();
        let preset = get_preset_def(&cfg.hotkey_preset);
        let visual = MascoteVisualState {
            state: "idle".to_string(),
            bubble_text: String::new(),
            recording_kind: None,
            busy: false,
            visible: cfg.mascote_enabled && cfg.mascote_visible,
            enabled: cfg.mascote_enabled,
            default_mode: "dictate".to_string(),
            hotkey_preset: cfg.hotkey_preset.clone(),
            dictate_label: preset.info.dictate_label.to_string(),
            edit_label: preset.info.edit_label.to_string(),
            last_transcript: None,
            last_error: None,
        };
        let whisper_worker = Arc::new(WhisperWorkerManager::new(cfg.whisper_keep_loaded));

        Self {
            config: StdMutex::new(cfg),
            visual: StdMutex::new(visual),
            recording: StdMutex::new(None),
            drag: StdMutex::new(DragState::default()),
            hotkeys: StdMutex::new(None),
            whisper_worker,
            processing: AtomicBool::new(false),
            tts_busy: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            click_through: AtomicBool::new(true),
            sleepy_hint: AtomicBool::new(false),
            mascote_hwnd: AtomicIsize::new(0),
            last_external_hwnd: AtomicIsize::new(0),
            state_gen: AtomicU64::new(1),
            chat_finish_lock: AsyncMutex::new(()),
            caleb,
        }
    }

    pub fn initialize_window_and_hooks(self: &Arc<Self>, app: &AppHandle) {
        let cfg = self.get_config();

        // Configura HWND da janela mascote (WS_EX_NOACTIVATE + WS_EX_TOOLWINDOW + WS_EX_TOPMOST)
        if let Some(win) = app.get_webview_window("mascote") {
            #[cfg(windows)]
            if let Ok(hwnd) = win.hwnd() {
                let raw = hwnd.0 as isize;
                self.mascote_hwnd.store(raw, Ordering::SeqCst);
                apply_noactivate_toolwindow_styles(raw);
                set_window_click_through(raw, true);
                self.click_through.store(true, Ordering::SeqCst);
                install_noactivate_subclass(raw);

                let (init_x, init_y) = resolve_initial_position(&cfg);
                move_window_noactivate(raw, init_x, init_y);

                if cfg.mascote_enabled && cfg.mascote_visible {
                    show_window_noactivate(raw);
                } else {
                    hide_window(raw);
                }
            }
        }

        // Inicia listener nativo Win32 RegisterHotKey
        let mgr_hk = Arc::clone(self);
        let app_hk = app.clone();
        let controller = HotkeyController::start(
            cfg.hotkey_preset.clone(),
            cfg.global_hotkeys_enabled,
            move |ev: HotkeyEvent| {
                let mgr = Arc::clone(&mgr_hk);
                let app_handle = app_hk.clone();
                tauri::async_runtime::spawn(async move {
                    mgr.handle_global_trigger(&app_handle, ev.action, ev.foreground_hwnd)
                        .await;
                });
            },
        );
        if let Ok(mut hk) = self.hotkeys.lock() {
            *hk = Some(controller);
        }

        // Pré-carrega o worker Whisper na memória se o toggle estiver habilitado
        if cfg.whisper_keep_loaded {
            self.spawn_whisper_worker_sync(
                app,
                true,
                cfg.whisper_model.clone(),
                cfg.whisper_device.clone(),
            );
        }

        // Watcher leve de janela externa + reassert topmost + hit-test pixel-a-pixel do Hangai
        let mgr_watch = Arc::clone(self);
        std::thread::Builder::new()
            .name("caleb-mascote-watcher".to_string())
            .spawn(move || {
                let mut last_topmost = Instant::now();
                let mut last_fg_poll = Instant::now();
                while !mgr_watch.shutdown.load(Ordering::Relaxed) {
                    let m_hwnd = mgr_watch.mascote_hwnd.load(Ordering::Relaxed);
                    let should_show = mgr_watch
                        .config
                        .lock()
                        .map(|c| c.mascote_enabled && c.mascote_visible)
                        .unwrap_or(false);

                    let cursor_near = if should_show && m_hwnd != 0 {
                        mgr_watch.sync_cursor_hit_test(m_hwnd)
                    } else {
                        false
                    };

                    if last_fg_poll.elapsed() >= Duration::from_millis(420) {
                        last_fg_poll = Instant::now();
                        let fg = get_foreground_hwnd();
                        let prev_ext = mgr_watch.last_external_hwnd.load(Ordering::Relaxed);
                        let fg_changed = fg != 0 && fg != m_hwnd && fg != prev_ext;
                        if fg != 0 && fg != m_hwnd {
                            mgr_watch.last_external_hwnd.store(fg, Ordering::Relaxed);
                        }

                        if should_show
                            && m_hwnd != 0
                            && (fg_changed || last_topmost.elapsed() >= Duration::from_secs(2))
                        {
                            reassert_topmost(m_hwnd);
                            last_topmost = Instant::now();
                        }
                    }

                    let sleep_ms = if cursor_near { 16 } else { 32 };
                    std::thread::sleep(Duration::from_millis(sleep_ms));
                }
            })
            .ok();

        // Emite estado inicial e saudação wave se visível
        if cfg.mascote_enabled && cfg.mascote_visible {
            self.set_visual_state(app, "wave", "", 1500);
        } else {
            self.emit_visual(app);
        }
    }

    fn spawn_whisper_worker_sync(
        self: &Arc<Self>,
        app: &AppHandle,
        keep_loaded: bool,
        model: String,
        device: String,
    ) {
        if !keep_loaded {
            self.whisper_worker.stop_blocking();
            self.emit_visual(app);
            return;
        }
        let mgr = Arc::clone(self);
        let app_clone = app.clone();
        tauri::async_runtime::spawn(async move {
            let mgr_emit = Arc::clone(&mgr);
            let app_emit = app_clone.clone();
            mgr.whisper_worker
                .sync_config(true, &model, &device, move || {
                    mgr_emit.emit_visual(&app_emit);
                })
                .await;
        });
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Ok(mut rec) = self.recording.lock() {
            if let Some(session) = rec.take() {
                session.recorder.cancel();
            }
        }
        self.whisper_worker.stop_blocking();
        if let Ok(mut hk) = self.hotkeys.lock() {
            if let Some(ctrl) = hk.take() {
                ctrl.stop();
            }
        }
    }

    pub fn get_config(&self) -> VoiceConfig {
        self.config
            .lock()
            .map(|c| c.clone())
            .unwrap_or_default()
    }

    pub fn get_visual(&self) -> MascoteVisualState {
        self.visual
            .lock()
            .map(|v| v.clone())
            .unwrap_or_else(|_| MascoteVisualState {
                state: "idle".to_string(),
                bubble_text: String::new(),
                recording_kind: None,
                busy: false,
                visible: true,
                enabled: true,
                default_mode: "dictate".to_string(),
                hotkey_preset: "ctrl_shift_xd".to_string(),
                dictate_label: "Ctrl+Shift+X".to_string(),
                edit_label: "Ctrl+Shift+D".to_string(),
                last_transcript: None,
                last_error: None,
            })
    }

    pub fn get_hotkey_status(&self) -> HotkeyBindingStatus {
        self.hotkeys
            .lock()
            .ok()
            .and_then(|h| h.as_ref().map(|c| c.status()))
            .unwrap_or_default()
    }

    pub fn get_runtime_status(&self) -> VoiceRuntimeStatus {
        VoiceRuntimeStatus {
            config: self.get_config(),
            visual: self.get_visual(),
            hotkey_status: self.get_hotkey_status(),
            whisper_worker: self.whisper_worker.get_status(),
            presets: list_hotkey_presets(),
            microphones: list_input_devices(),
        }
    }

    pub fn is_recording(&self) -> bool {
        self.recording
            .lock()
            .map(|r| r.is_some())
            .unwrap_or(false)
    }

    pub fn update_config(
        self: &Arc<Self>,
        app: &AppHandle,
        next_raw: VoiceConfig,
    ) -> Result<VoiceRuntimeStatus, String> {
        let next = next_raw.normalized();
        let prev = self.get_config();

        if let Ok(mut cfg) = self.config.lock() {
            *cfg = next.clone();
        }
        let _ = save_voice_config(&next);

        // Atualiza visibilidade nativa do Hangai sem roubar foco
        let should_show = next.mascote_enabled && next.mascote_visible;
        let was_shown = prev.mascote_enabled && prev.mascote_visible;
        let m_hwnd = self.mascote_hwnd.load(Ordering::Relaxed);

        if m_hwnd != 0 {
            if should_show && !was_shown {
                show_window_noactivate(m_hwnd);
            } else if !should_show && was_shown {
                hide_window(m_hwnd);
            }
        } else if let Some(win) = app.get_webview_window("mascote") {
            if should_show {
                let _ = win.show();
            } else {
                let _ = win.hide();
            }
        }

        // Rebind de atalhos globais se mudou preset ou enable
        if prev.hotkey_preset != next.hotkey_preset
            || prev.global_hotkeys_enabled != next.global_hotkeys_enabled
        {
            if let Ok(hk) = self.hotkeys.lock() {
                if let Some(ref ctrl) = *hk {
                    ctrl.rebind(next.hotkey_preset.clone(), next.global_hotkeys_enabled);
                }
            }
            // Pequena pausa para a thread Win32 processar WM_REBIND_HOTKEYS e atualizar status
            std::thread::sleep(Duration::from_millis(45));
        }

        // Sincroniza worker residente do Whisper se mudou o toggle, modelo ou device
        let worker_cfg_changed = prev.whisper_keep_loaded != next.whisper_keep_loaded
            || prev.whisper_model != next.whisper_model
            || prev.whisper_device != next.whisper_device;
        if worker_cfg_changed {
            self.spawn_whisper_worker_sync(
                app,
                next.whisper_keep_loaded,
                next.whisper_model.clone(),
                next.whisper_device.clone(),
            );
        }

        let preset = get_preset_def(&next.hotkey_preset);
        if let Ok(mut vis) = self.visual.lock() {
            vis.visible = should_show;
            vis.enabled = next.mascote_enabled;
            vis.default_mode = "dictate".to_string();
            vis.hotkey_preset = next.hotkey_preset.clone();
            vis.dictate_label = preset.info.dictate_label.to_string();
            vis.edit_label = preset.info.edit_label.to_string();
        }

        if should_show && !was_shown {
            self.set_visual_state(app, "wave", "", 1300);
        } else {
            self.emit_visual(app);
        }

        let _ = app.emit("voice://config", &next);
        let status = self.get_runtime_status();
        let _ = app.emit("voice://status", &status);
        crate::tray::refresh_tray_menu(app, self);
        Ok(status)
    }

    pub fn set_mascote_visible(self: &Arc<Self>, app: &AppHandle, visible: bool) -> VoiceRuntimeStatus {
        let mut cfg = self.get_config();
        if visible {
            cfg.mascote_enabled = true;
            cfg.mascote_visible = true;
        } else {
            cfg.mascote_visible = false;
        }
        self.update_config(app, cfg)
            .unwrap_or_else(|_| self.get_runtime_status())
    }

    pub fn set_hotkey_preset(self: &Arc<Self>, app: &AppHandle, preset_id: &str) -> VoiceRuntimeStatus {
        let mut cfg = self.get_config();
        cfg.hotkey_preset = normalize_preset_id(preset_id).to_string();
        self.update_config(app, cfg)
            .unwrap_or_else(|_| self.get_runtime_status())
    }

    pub fn set_sleepy_hint(&self, sleepy: bool) {
        self.sleepy_hint.store(sleepy, Ordering::Relaxed);
    }

    fn sync_cursor_hit_test(&self, m_hwnd: isize) -> bool {
        let is_dragging = self.drag.lock().map(|d| d.active).unwrap_or(false);
        if is_dragging {
            if self.click_through.swap(false, Ordering::SeqCst) {
                set_window_click_through(m_hwnd, false);
            }
            return true;
        }

        // Nunca alterna click-through com botão do mouse pressionado:
        // protege tanto o arrasto/clique no Hangai quanto seleções de texto em janelas atrás dele.
        if is_any_mouse_button_down() {
            return true;
        }

        let Some((left, top, right, bottom)) = get_window_bounds(m_hwnd) else {
            return false;
        };
        let (cx, cy) = get_cursor_pos();

        let near = cx >= left - 32 && cx < right + 32 && cy >= top - 32 && cy < bottom + 32;
        let inside = cx >= left && cx < right && cy >= top && cy < bottom;

        if !inside {
            if !self.click_through.swap(true, Ordering::SeqCst) {
                set_window_click_through(m_hwnd, true);
            }
            return near;
        }

        let win_w = (right - left).max(1) as f32;
        let win_h = (bottom - top).max(1) as f32;
        let lx = (cx - left) as f32 * (MASCOTE_WIDTH as f32 / win_w);
        let ly = (cy - top) as f32 * (MASCOTE_HEIGHT as f32 / win_h);
        let sx = (lx - SPRITE_OFFSET_X).floor() as i32;
        let sy = (ly - SPRITE_OFFSET_Y).floor() as i32;

        let state = self
            .visual
            .lock()
            .map(|v| v.state.clone())
            .unwrap_or_else(|_| "idle".to_string());
        let effective_state = if state == "idle" && self.sleepy_hint.load(Ordering::Relaxed) {
            "sleepy"
        } else {
            state.as_str()
        };

        let over_sprite = is_sprite_pixel_opaque(effective_state, sx, sy);
        let want_passthrough = !over_sprite;
        if self.click_through.swap(want_passthrough, Ordering::SeqCst) != want_passthrough {
            set_window_click_through(m_hwnd, want_passthrough);
        }
        true
    }

    pub fn trigger_wave(self: &Arc<Self>, app: &AppHandle) {
        if self.is_recording() || self.processing.load(Ordering::Relaxed) {
            return;
        }
        self.set_visual_state(app, "wave", "", 1500);
    }

    // ------------------------------------------------------------------------
    // ARRASTO NATIVO SEM ROUBAR FOCO (PIXELS FÍSICOS WIN32)
    // ------------------------------------------------------------------------
    pub fn drag_start(&self) {
        let m_hwnd = self.mascote_hwnd.load(Ordering::Relaxed);
        if m_hwnd != 0 && self.click_through.swap(false, Ordering::SeqCst) {
            set_window_click_through(m_hwnd, false);
        }
        let cursor = get_cursor_pos();
        let win_origin = get_window_origin(m_hwnd).unwrap_or((100, 100));
        if let Ok(mut d) = self.drag.lock() {
            d.active = true;
            d.cursor_start = cursor;
            d.win_start = win_origin;
            d.last_x = cursor.0;
        }
    }

    pub fn drag_update(&self, app: &AppHandle) -> bool {
        let m_hwnd = self.mascote_hwnd.load(Ordering::Relaxed);
        if m_hwnd == 0 {
            return false;
        }
        let cursor = get_cursor_pos();
        let (moved, new_x, new_y, step_dx) = {
            let Ok(mut d) = self.drag.lock() else {
                return false;
            };
            if !d.active {
                return false;
            }
            let dx_total = cursor.0 - d.cursor_start.0;
            let dy_total = cursor.1 - d.cursor_start.1;
            let moved = dx_total.abs() > 5 || dy_total.abs() > 5;
            let step_dx = cursor.0 - d.last_x;
            d.last_x = cursor.0;
            (moved, d.win_start.0 + dx_total, d.win_start.1 + dy_total, step_dx)
        };

        if moved {
            move_window_noactivate(m_hwnd, new_x, new_y);
            if !self.is_recording() && !self.processing.load(Ordering::Relaxed) {
                let run_state = if step_dx >= 0 { "run_right" } else { "run_left" };
                let changed = self
                    .visual
                    .lock()
                    .map(|mut v| {
                        if matches!(
                            v.state.as_str(),
                            "idle" | "sleepy" | "wave" | "run_right" | "run_left"
                        ) && v.state != run_state
                        {
                            v.state = run_state.to_string();
                            v.bubble_text.clear();
                            true
                        } else {
                            false
                        }
                    })
                    .unwrap_or(false);
                if changed {
                    self.emit_visual(app);
                }
            }
        }
        moved
    }

    pub fn drag_end(self: &Arc<Self>, app: &AppHandle) {
        let was_active = self
            .drag
            .lock()
            .map(|mut d| {
                let a = d.active;
                d.active = false;
                a
            })
            .unwrap_or(false);

        if !was_active {
            return;
        }

        let m_hwnd = self.mascote_hwnd.load(Ordering::Relaxed);
        if let Some((x, y)) = get_window_origin(m_hwnd) {
            if let Ok(mut cfg) = self.config.lock() {
                cfg.mascote_x = Some(x);
                cfg.mascote_y = Some(y);
                let _ = save_voice_config(&cfg);
            }
        }

        let should_idle = self
            .visual
            .lock()
            .map(|v| matches!(v.state.as_str(), "run_right" | "run_left"))
            .unwrap_or(false);
        if should_idle {
            self.set_visual_state(app, "idle", "", 0);
        }
    }

    // ------------------------------------------------------------------------
    // FLUXO DE GRAVAÇÃO, DITADO GLOBAL, EDIÇÃO IA E CHAT
    // ------------------------------------------------------------------------
    fn resolve_target_hwnd(&self, candidate: isize) -> isize {
        let m_hwnd = self.mascote_hwnd.load(Ordering::Relaxed);
        if candidate != 0 && candidate != m_hwnd && is_valid_window(candidate) {
            self.last_external_hwnd.store(candidate, Ordering::Relaxed);
            return candidate;
        }
        let fg = get_foreground_hwnd();
        if fg != 0 && fg != m_hwnd && is_valid_window(fg) {
            self.last_external_hwnd.store(fg, Ordering::Relaxed);
            return fg;
        }
        let cached = self.last_external_hwnd.load(Ordering::Relaxed);
        if is_valid_window(cached) {
            cached
        } else {
            0
        }
    }

    pub async fn handle_mascote_click(self: &Arc<Self>, app: &AppHandle) {
        if self.is_recording() {
            self.finish_active_recording(app).await;
            return;
        }
        let target = self.resolve_target_hwnd(0);
        self.handle_global_trigger(app, HotkeyAction::Dictate, target)
            .await;
    }

    pub async fn handle_global_trigger(
        self: &Arc<Self>,
        app: &AppHandle,
        action: HotkeyAction,
        fg_hwnd: isize,
    ) {
        // Se já estiver gravando, qualquer atalho finaliza e processa
        if self.is_recording() {
            self.finish_active_recording(app).await;
            return;
        }

        if self.processing.load(Ordering::SeqCst) {
            return;
        }

        let target_hwnd = self.resolve_target_hwnd(fg_hwnd);

        match action {
            HotkeyAction::Dictate => {
                if let Err(err) =
                    self.start_recording_internal(app, RecordingKind::Dictate, target_hwnd, String::new())
                {
                    self.set_error_state(app, &err, 2600);
                }
            }
            HotkeyAction::Edit => {
                // Pré-checagem rápida do motor CALEB.exe (:5001) antes de fazer o usuário falar
                if let Err(err) = resolve_active_llm_model(&self.caleb).await {
                    self.set_error_state(app, &err, 2800);
                    return;
                }

                self.processing.store(true, Ordering::SeqCst);
                self.set_visual_state(app, "analyzing", "Lendo seleção...", 0);

                let selected = tokio::task::spawn_blocking(move || silent_copy_selection(target_hwnd))
                    .await
                    .unwrap_or_default();

                self.processing.store(false, Ordering::SeqCst);

                if let Err(err) =
                    self.start_recording_internal(app, RecordingKind::Edit, target_hwnd, selected)
                {
                    self.set_error_state(app, &err, 2600);
                }
            }
        }
    }

    pub async fn start_chat_recording(self: &Arc<Self>, app: &AppHandle) -> Result<(), String> {
        if self.is_recording() {
            return Err("Já existe uma gravação de áudio em andamento.".to_string());
        }
        if self.processing.load(Ordering::SeqCst) {
            return Err("Aguarde a transcrição anterior terminar.".to_string());
        }
        self.start_recording_internal(app, RecordingKind::Chat, 0, String::new())
    }

    pub async fn stop_chat_recording_and_transcribe(
        self: &Arc<Self>,
        app: &AppHandle,
    ) -> Result<String, String> {
        let _guard = self.chat_finish_lock.lock().await;
        let session = {
            let mut rec = self
                .recording
                .lock()
                .map_err(|_| "Falha interna ao acessar gravador.".to_string())?;
            match rec.as_ref().map(|s| s.kind) {
                Some(RecordingKind::Chat) => rec.take(),
                Some(_) => {
                    return Err("A gravação ativa pertence ao ditado global, não ao Chat.".to_string())
                }
                None => return Ok(String::new()),
            }
        };

        let Some(session) = session else {
            return Ok(String::new());
        };

        self.processing.store(true, Ordering::SeqCst);
        let _ = app.emit("voice://level", 0.0f32);
        crate::tray::refresh_tray_menu(app, self);

        let recorded = tokio::task::spawn_blocking(move || session.recorder.stop_and_save_wav())
            .await
            .map_err(|e| format!("Falha ao finalizar captura de áudio: {e}"))?;

        let wav = match recorded {
            Ok(w) => w,
            Err(e) => {
                self.processing.store(false, Ordering::SeqCst);
                self.set_error_state(app, &e, 2400);
                return Err(e);
            }
        };

        if wav.duration_sec < MIN_AUDIO_SEC {
            let _ = std::fs::remove_file(&wav.path);
            self.processing.store(false, Ordering::SeqCst);
            self.set_error_state(app, "Áudio muito curto", 1800);
            return Err("Áudio muito curto para transcrever.".to_string());
        }

        let cfg = self.get_config();
        self.set_visual_state(app, "thinking", "Transcrevendo...", 0);

        let mgr_emit = Arc::clone(self);
        let app_emit = app.clone();
        let stt_res = self
            .whisper_worker
            .transcribe(
                &wav.path,
                &cfg.whisper_model,
                &cfg.whisper_device,
                cfg.whisper_keep_loaded,
                move || mgr_emit.emit_visual(&app_emit),
            )
            .await;
        self.processing.store(false, Ordering::SeqCst);

        match stt_res {
            Ok(res) => {
                if res.text.trim().is_empty() {
                    self.set_error_state(app, "Nenhuma fala detectada", 2000);
                    return Ok(String::new());
                }
                self.record_transcript(app, res.text.clone());
                self.set_visual_state(app, "done", "", 1200);
                let _ = app.emit("voice://chat-transcript", &res.text);
                Ok(res.text)
            }
            Err(err) => {
                self.set_error_state(app, &err, 2800);
                Err(err)
            }
        }
    }

    pub fn cancel_recording(self: &Arc<Self>, app: &AppHandle) {
        if let Ok(mut rec) = self.recording.lock() {
            if let Some(session) = rec.take() {
                session.recorder.cancel();
            }
        }
        let _ = app.emit("voice://level", 0.0f32);
        self.set_visual_state(app, "idle", "", 0);
        crate::tray::refresh_tray_menu(app, self);
    }

    fn start_recording_internal(
        self: &Arc<Self>,
        app: &AppHandle,
        kind: RecordingKind,
        target_hwnd: isize,
        selected_text: String,
    ) -> Result<(), String> {
        let cfg = self.get_config();
        let auto_stop = kind == RecordingKind::Edit;

        let app_lvl = app.clone();
        let mgr_stop = Arc::clone(self);
        let app_stop = app.clone();

        let recorder = ActiveRecording::start(
            cfg.mic_device.clone(),
            auto_stop,
            move |level| {
                let _ = app_lvl.emit("voice://level", level);
            },
            move || {
                let mgr = Arc::clone(&mgr_stop);
                let app_h = app_stop.clone();
                tauri::async_runtime::spawn(async move {
                    if kind == RecordingKind::Chat {
                        let _ = mgr.stop_chat_recording_and_transcribe(&app_h).await;
                    } else {
                        mgr.finish_active_recording(&app_h).await;
                    }
                });
            },
        )?;

        if let Ok(mut rec) = self.recording.lock() {
            *rec = Some(RecordingSession {
                kind,
                target_hwnd,
                selected_text,
                recorder,
            });
        }

        let bubble = match kind {
            RecordingKind::Dictate => "Ouvindo...",
            RecordingKind::Edit => "Fale a instrução...",
            RecordingKind::Chat => "Ouvindo (Chat)...",
        };
        if let Ok(mut vis) = self.visual.lock() {
            vis.recording_kind = Some(kind);
            vis.last_error = None;
        }
        self.set_visual_state(app, "listening", bubble, 0);
        crate::tray::refresh_tray_menu(app, self);
        Ok(())
    }

    pub async fn finish_active_recording(self: &Arc<Self>, app: &AppHandle) {
        let session = {
            let Ok(mut rec) = self.recording.lock() else {
                return;
            };
            rec.take()
        };

        let Some(session) = session else {
            return;
        };

        if session.kind == RecordingKind::Chat {
            // Reinsere e delega ao caminho dedicado do Chat para emitir `voice://chat-transcript`
            if let Ok(mut rec) = self.recording.lock() {
                *rec = Some(session);
            }
            let _ = self.stop_chat_recording_and_transcribe(app).await;
            return;
        }

        self.processing.store(true, Ordering::SeqCst);
        let _ = app.emit("voice://level", 0.0f32);
        if let Ok(mut vis) = self.visual.lock() {
            vis.recording_kind = None;
            vis.busy = true;
        }
        crate::tray::refresh_tray_menu(app, self);

        let kind = session.kind;
        let target_hwnd = session.target_hwnd;
        let selected_text = session.selected_text;
        let recorder = session.recorder;

        let wav_res = tokio::task::spawn_blocking(move || recorder.stop_and_save_wav())
            .await
            .map_err(|e| format!("Falha ao encerrar gravação: {e}"))
            .and_then(|r| r);

        let wav = match wav_res {
            Ok(w) => w,
            Err(err) => {
                self.processing.store(false, Ordering::SeqCst);
                self.set_error_state(app, &err, 2400);
                return;
            }
        };

        if wav.duration_sec < MIN_AUDIO_SEC {
            let _ = std::fs::remove_file(&wav.path);
            self.processing.store(false, Ordering::SeqCst);
            self.set_error_state(app, "Áudio muito curto", 1800);
            return;
        }

        let cfg = self.get_config();
        self.set_visual_state(app, "thinking", "Transcrevendo...", 0);

        match kind {
            RecordingKind::Dictate => {
                let mgr_emit = Arc::clone(self);
                let app_emit = app.clone();
                match self
                    .whisper_worker
                    .transcribe(
                        &wav.path,
                        &cfg.whisper_model,
                        &cfg.whisper_device,
                        cfg.whisper_keep_loaded,
                        move || mgr_emit.emit_visual(&app_emit),
                    )
                    .await
                {
                    Ok(stt) => {
                        let clean = stt.text.trim();
                        if clean.is_empty() {
                            self.processing.store(false, Ordering::SeqCst);
                            self.set_error_state(app, "Nenhuma fala detectada", 2000);
                            return;
                        }
                        let to_paste = format!("{clean} ");
                        let pasted = tokio::task::spawn_blocking(move || {
                            inject_text_into_window(target_hwnd, &to_paste)
                        })
                        .await
                        .unwrap_or(false);

                        self.processing.store(false, Ordering::SeqCst);
                        if pasted {
                            self.record_transcript(app, clean.to_string());
                            self.set_visual_state(app, "done", "", 1400);
                        } else {
                            self.set_error_state(app, "Falha ao colar texto", 2400);
                        }
                    }
                    Err(err) => {
                        self.processing.store(false, Ordering::SeqCst);
                        self.set_error_state(app, &err, 2800);
                    }
                }
            }
            RecordingKind::Edit => {
                let mgr_emit = Arc::clone(self);
                let app_emit = app.clone();
                let stt = match self
                    .whisper_worker
                    .transcribe(
                        &wav.path,
                        &cfg.whisper_model,
                        &cfg.whisper_device,
                        cfg.whisper_keep_loaded,
                        move || mgr_emit.emit_visual(&app_emit),
                    )
                    .await
                {
                    Ok(r) => r,
                    Err(err) => {
                        self.processing.store(false, Ordering::SeqCst);
                        self.set_error_state(app, &err, 2800);
                        return;
                    }
                };

                let instruction = stt.text.trim().to_string();
                if instruction.is_empty() {
                    self.processing.store(false, Ordering::SeqCst);
                    self.set_error_state(app, "Instrução vazia", 2000);
                    return;
                }

                self.set_visual_state(app, "analyzing", "Editando...", 0);
                let edited = match call_llm_edit_selection(
                    &self.caleb,
                    &selected_text,
                    &instruction,
                    Some(&cfg.edit_system_prompt),
                )
                .await
                {
                        Ok(txt) => txt,
                        Err(err) => {
                            self.processing.store(false, Ordering::SeqCst);
                            self.set_error_state(app, &err, 2800);
                            return;
                        }
                    };

                let paste_copy = edited.clone();
                let pasted = tokio::task::spawn_blocking(move || {
                    inject_text_into_window(target_hwnd, &paste_copy)
                })
                .await
                .unwrap_or(false);

                self.processing.store(false, Ordering::SeqCst);
                if pasted {
                    self.record_transcript(app, format!("[Edição] {instruction}"));
                    self.set_visual_state(app, "done", "", 1500);
                } else {
                    self.set_error_state(app, "Falha ao colar edição", 2400);
                }
            }
            RecordingKind::Chat => {
                self.processing.store(false, Ordering::SeqCst);
            }
        }
    }

    // ------------------------------------------------------------------------
    // KOKORO TTS SOB DEMANDA (SEM PORTA HTTP)
    // ------------------------------------------------------------------------
    pub async fn synthesize_tts(
        self: &Arc<Self>,
        app: &AppHandle,
        text: String,
        voice_override: Option<String>,
        speed_override: Option<f32>,
    ) -> Result<TtsResult, String> {
        if self.tts_busy.swap(true, Ordering::SeqCst) {
            return Err("Já existe uma síntese de voz Kokoro em andamento.".to_string());
        }

        let cfg = self.get_config();
        let voice = voice_override
            .filter(|v| !v.trim().is_empty())
            .unwrap_or(cfg.tts_voice);
        let speed = speed_override.unwrap_or(cfg.tts_speed);
        let device = cfg.tts_device;
        let precision = cfg.tts_precision;

        let should_animate = !self.is_recording() && !self.processing.load(Ordering::Relaxed);
        if should_animate {
            self.set_visual_state(app, "thinking", "Sintetizando voz...", 0);
        }

        let res = synthesize_kokoro_oneshot(&text, &voice, speed, &device, &precision).await;
        self.tts_busy.store(false, Ordering::SeqCst);

        if should_animate {
            match &res {
                Ok(_) => self.set_visual_state(app, "done", "", 1000),
                Err(err) => self.set_error_state(app, err, 2600),
            }
        }

        res
    }

    // ------------------------------------------------------------------------
    // ESTADOS VISUAIS DO HANGAI
    // ------------------------------------------------------------------------
    fn record_transcript(&self, app: &AppHandle, text: String) {
        if let Ok(mut vis) = self.visual.lock() {
            vis.last_transcript = Some(text);
            vis.last_error = None;
        }
        self.emit_visual(app);
    }

    fn set_error_state(self: &Arc<Self>, app: &AppHandle, err: &str, revert_ms: u64) {
        let short = truncate_bubble(err, 36);
        if let Ok(mut vis) = self.visual.lock() {
            vis.last_error = Some(err.to_string());
            vis.recording_kind = None;
            vis.busy = false;
        }
        self.set_visual_state(app, "error", &short, revert_ms);
    }

    pub fn set_visual_state(
        self: &Arc<Self>,
        app: &AppHandle,
        new_state: &str,
        bubble: &str,
        revert_after_ms: u64,
    ) {
        let gen = self.state_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let is_rec = self.is_recording();
        let is_proc = self.processing.load(Ordering::Relaxed);
        if new_state != "sleepy" {
            self.sleepy_hint.store(false, Ordering::Relaxed);
        }

        if let Ok(mut vis) = self.visual.lock() {
            vis.state = new_state.to_string();
            vis.bubble_text = truncate_bubble(bubble, 36);
            if !is_rec {
                vis.recording_kind = None;
            }
            vis.busy = is_proc;
        }

        self.emit_visual(app);

        if revert_after_ms > 0 {
            let mgr = Arc::clone(self);
            let app_clone = app.clone();
            tauri::async_runtime::spawn(async move {
                tokio::time::sleep(Duration::from_millis(revert_after_ms)).await;
                if mgr.state_gen.load(Ordering::SeqCst) == gen
                    && !mgr.is_recording()
                    && !mgr.processing.load(Ordering::Relaxed)
                {
                    if let Ok(mut vis) = mgr.visual.lock() {
                        vis.state = "idle".to_string();
                        vis.bubble_text.clear();
                        vis.busy = false;
                    }
                    mgr.emit_visual(&app_clone);
                }
            });
        }
    }

    fn emit_visual(&self, app: &AppHandle) {
        let visual = self.get_visual();
        let _ = app.emit("voice://mascote-state", &visual);
        let status = self.get_runtime_status();
        let _ = app.emit("voice://status", &status);
    }
}

fn resolve_initial_position(cfg: &VoiceConfig) -> (i32, i32) {
    let (screen_w, screen_h) = get_screen_size();
    let max_x = (screen_w - MASCOTE_WIDTH).max(12);
    let max_y = (screen_h - MASCOTE_HEIGHT).max(12);

    if let (Some(x), Some(y)) = (cfg.mascote_x, cfg.mascote_y) {
        return (
            x.clamp(-MASCOTE_WIDTH / 2, screen_w - 48),
            y.clamp(0, screen_h - 48),
        );
    }

    ((max_x - 24).max(12), (max_y - 64).max(12))
}

fn truncate_bubble(raw: &str, max_chars: usize) -> String {
    let clean = raw.trim().replace(['\r', '\n'], " ");
    if clean.chars().count() <= max_chars {
        return clean;
    }
    let mut out: String = clean.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}
