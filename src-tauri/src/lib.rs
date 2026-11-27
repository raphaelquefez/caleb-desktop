mod audio_capture;
mod caleb;
mod config;
mod kcpps;
mod knowledge;
mod knowledge_rerank;
mod kokoro_tts;
mod mascote;
mod mascote_mask;
mod ort_runtime;
mod paths;
mod process_guard;
mod tray;
mod voice_config;
mod voice_engines;
mod vram;
mod whisper_stt;
mod win32_bridge;

use audio_capture::{list_input_devices, AudioInputDevice};
use caleb::{CalebManager, LlmStatus};
use config::{build_cli_args, cpu_supports_avx2, LlmLaunchConfig};
use kcpps::{
    delete_profile as fs_delete_profile, list_models as fs_list_models,
    read_profile as fs_read_profile, save_profile as fs_save_profile, KcppsProfileEntry,
    ModelsInventory,
};
use mascote::{VoiceMascoteManager, VoiceRuntimeStatus};
use paths::AppPaths;
use serde::Serialize;
use std::sync::Arc;
use tauri::{Manager, RunEvent, WindowEvent};
use voice_config::VoiceConfig;
use voice_engines::TtsResult;
use vram::{query_vram_status, VramStatus};
use win32_bridge::HotkeyAction;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceInfo {
    pub root: String,
    pub caleb_exe: String,
    pub models_dir: String,
    pub profiles_dir: String,
    pub motor_python_dir: String,
    pub cpu_supports_avx2: bool,
}

#[tauri::command]
fn get_workspace_info() -> Result<WorkspaceInfo, String> {
    let paths = AppPaths::resolve()?;
    Ok(WorkspaceInfo {
        root: paths.root.to_string_lossy().into_owned(),
        caleb_exe: paths.caleb_exe.to_string_lossy().into_owned(),
        models_dir: paths.models_dir.to_string_lossy().into_owned(),
        profiles_dir: paths.profiles_dir.to_string_lossy().into_owned(),
        motor_python_dir: paths.motor_python_dir().to_string_lossy().into_owned(),
        cpu_supports_avx2: cpu_supports_avx2(),
    })
}

#[tauri::command]
fn list_models() -> Result<ModelsInventory, String> {
    let paths = AppPaths::resolve()?;
    fs_list_models(&paths)
}

#[tauri::command]
async fn list_profiles(
    manager: tauri::State<'_, Arc<CalebManager>>,
) -> Result<Vec<KcppsProfileEntry>, String> {
    manager.reload_profiles_cache().await
}

#[tauri::command]
fn read_profile(filename: String) -> Result<LlmLaunchConfig, String> {
    let paths = AppPaths::resolve()?;
    fs_read_profile(&paths, &filename)
}

#[tauri::command]
async fn save_profile(
    filename: String,
    config: LlmLaunchConfig,
    manager: tauri::State<'_, Arc<CalebManager>>,
) -> Result<KcppsProfileEntry, String> {
    let paths = AppPaths::resolve()?;
    let entry = fs_save_profile(&paths, &filename, &config)?;
    let _ = manager.reload_profiles_cache().await;
    Ok(entry)
}

#[tauri::command]
async fn delete_profile(
    filename: String,
    manager: tauri::State<'_, Arc<CalebManager>>,
) -> Result<(), String> {
    let paths = AppPaths::resolve()?;
    fs_delete_profile(&paths, &filename)?;
    let _ = manager.reload_profiles_cache().await;
    Ok(())
}

#[tauri::command]
fn build_cli_preview(config: LlmLaunchConfig) -> Result<Vec<String>, String> {
    let paths = AppPaths::resolve()?;
    build_cli_args(&config, &paths, false)
}

#[tauri::command]
async fn start_llm(
    config: LlmLaunchConfig,
    app: tauri::AppHandle,
    manager: tauri::State<'_, Arc<CalebManager>>,
) -> Result<LlmStatus, String> {
    manager.start_llm(config, Some(app)).await
}

#[tauri::command]
async fn stop_llm(
    app: tauri::AppHandle,
    manager: tauri::State<'_, Arc<CalebManager>>,
) -> Result<LlmStatus, String> {
    Ok(manager.stop_llm(Some(app)).await)
}

#[tauri::command]
async fn get_llm_status(manager: tauri::State<'_, Arc<CalebManager>>) -> Result<LlmStatus, String> {
    Ok(manager.get_status().await)
}

#[tauri::command]
async fn get_vram_status(manager: tauri::State<'_, Arc<CalebManager>>) -> Result<VramStatus, String> {
    let pid = manager.tracked_pid().await;
    Ok(query_vram_status(pid).await)
}

// ============================================================================
// COMANDOS DE VOZ (WHISPER STT + KOKORO TTS) E MASCOTE HANGAI
// ============================================================================

#[tauri::command]
fn get_voice_status(
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> Result<VoiceRuntimeStatus, String> {
    Ok(voice.get_runtime_status())
}

#[tauri::command]
fn update_voice_config(
    config: VoiceConfig,
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> Result<VoiceRuntimeStatus, String> {
    voice.inner().update_config(&app, config)
}

#[tauri::command]
fn list_microphones() -> Vec<AudioInputDevice> {
    list_input_devices()
}

#[tauri::command]
fn set_mascote_visible(
    visible: bool,
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> VoiceRuntimeStatus {
    voice.inner().set_mascote_visible(&app, visible)
}

#[tauri::command]
fn mascote_drag_start(voice: tauri::State<'_, Arc<VoiceMascoteManager>>) {
    voice.drag_start();
}

#[tauri::command]
fn mascote_drag_update(
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> bool {
    voice.drag_update(&app)
}

#[tauri::command]
fn mascote_drag_end(
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) {
    voice.inner().drag_end(&app);
}

#[tauri::command]
async fn mascote_click(
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> Result<(), String> {
    let mgr = Arc::clone(voice.inner());
    mgr.handle_mascote_click(&app).await;
    Ok(())
}

#[tauri::command]
fn mascote_open_context_menu(
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> Result<(), String> {
    let menu = tray::build_app_menu(&app, voice.inner(), false)
        .map_err(|e| format!("Falha ao construir menu de contexto do Hangai: {e}"))?;
    if let Some(win) = app.get_webview_window("mascote") {
        win.popup_menu(&menu)
            .map_err(|e| format!("Falha ao abrir menu de contexto do Hangai: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
fn mascote_wave(
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) {
    voice.inner().trigger_wave(&app);
}

#[tauri::command]
fn mascote_set_sleepy_hint(
    sleepy: bool,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) {
    voice.inner().set_sleepy_hint(sleepy);
}

#[tauri::command]
async fn trigger_voice_action(
    mode: String,
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> Result<(), String> {
    let action = if mode.eq_ignore_ascii_case("edit") {
        HotkeyAction::Edit
    } else {
        HotkeyAction::Dictate
    };
    let mgr = Arc::clone(voice.inner());
    mgr.handle_global_trigger(&app, action, 0).await;
    Ok(())
}

#[tauri::command]
async fn start_chat_dictation(
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> Result<(), String> {
    let mgr = Arc::clone(voice.inner());
    mgr.start_chat_recording(&app).await
}

#[tauri::command]
async fn stop_chat_dictation(
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> Result<String, String> {
    let mgr = Arc::clone(voice.inner());
    mgr.stop_chat_recording_and_transcribe(&app).await
}

#[tauri::command]
fn cancel_voice_recording(
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) {
    voice.inner().cancel_recording(&app);
}

#[tauri::command]
async fn synthesize_tts(
    text: String,
    voice_name: Option<String>,
    speed: Option<f32>,
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) -> Result<TtsResult, String> {
    let mgr = Arc::clone(voice.inner());
    mgr.synthesize_tts(&app, text, voice_name, speed).await
}

#[tauri::command]
fn hide_main_to_tray(
    app: tauri::AppHandle,
    voice: tauri::State<'_, Arc<VoiceMascoteManager>>,
) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.hide();
    }
    tray::refresh_tray_menu(&app, voice.inner());
}

#[tauri::command]
async fn list_knowledge_zims() -> Result<Vec<knowledge::ZimLibraryInfo>, String> {
    tokio::task::spawn_blocking(|| {
        let paths = AppPaths::resolve()?;
        knowledge::list_zim_libraries(&paths)
    })
    .await
    .map_err(|e| format!("Falha ao listar bibliotecas ZIM: {e}"))?
}

#[tauri::command]
async fn search_knowledge(
    query: String,
    zim_file: Option<String>,
    limit: Option<usize>,
) -> Result<knowledge::KnowledgeSearchResponse, String> {
    tokio::task::spawn_blocking(move || {
        let paths = AppPaths::resolve()?;
        knowledge::search_knowledge_zim(&paths, &query, zim_file.as_deref(), limit)
    })
    .await
    .map_err(|e| format!("Falha na busca de conhecimento ZIM: {e}"))?
}

#[tauri::command]
async fn read_knowledge_article(
    zim_file: String,
    url: String,
    max_chars: Option<usize>,
) -> Result<knowledge::KnowledgeArticle, String> {
    tokio::task::spawn_blocking(move || {
        let paths = AppPaths::resolve()?;
        knowledge::read_knowledge_article_zim(&paths, &zim_file, &url, max_chars)
    })
    .await
    .map_err(|e| format!("Falha ao ler artigo ZIM: {e}"))?
}

#[tauri::command]
async fn query_knowledge_rag(
    query: String,
    top_k: Option<usize>,
    token_budget: Option<usize>,
) -> Result<knowledge_rerank::KnowledgeRagResult, String> {
    tokio::task::spawn_blocking(move || {
        let paths = AppPaths::resolve()?;
        knowledge_rerank::query_knowledge_rag(&paths, &query, top_k, token_budget)
    })
    .await
    .map_err(|e| format!("Falha no pipeline de conhecimento RAG: {e}"))?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let manager = Arc::new(CalebManager::new());
    let voice_manager = Arc::new(VoiceMascoteManager::new(Arc::clone(&manager)));

    let setup_voice = Arc::clone(&voice_manager);
    let exit_manager = Arc::clone(&manager);
    let exit_voice = Arc::clone(&voice_manager);

    let app = tauri::Builder::default()
        .manage(manager)
        .manage(voice_manager)
        .setup(move |app| {
            let handle = app.handle();
            setup_voice.initialize_window_and_hooks(handle);
            if let Err(err) = tray::setup_system_tray(handle, &setup_voice) {
                eprintln!("[CALEB][TRAY] Falha ao configurar ícone na System Tray: {err}");
            }
            Ok(())
        })
        .on_menu_event(|app, event| {
            tray::handle_menu_action(app, event.id().as_ref());
        })
        .invoke_handler(tauri::generate_handler![
            get_workspace_info,
            list_models,
            list_profiles,
            read_profile,
            save_profile,
            delete_profile,
            build_cli_preview,
            start_llm,
            stop_llm,
            get_llm_status,
            get_vram_status,
            get_voice_status,
            update_voice_config,
            list_microphones,
            set_mascote_visible,
            mascote_drag_start,
            mascote_drag_update,
            mascote_drag_end,
            mascote_click,
            mascote_open_context_menu,
            mascote_wave,
            mascote_set_sleepy_hint,
            trigger_voice_action,
            start_chat_dictation,
            stop_chat_dictation,
            cancel_voice_recording,
            synthesize_tts,
            hide_main_to_tray,
            list_knowledge_zims,
            search_knowledge,
            read_knowledge_article,
            query_knowledge_rag,
        ])
        .on_window_event(|window, event| match event {
            WindowEvent::CloseRequested { api, .. } => {
                if window.label() == "mascote" {
                    // Fechar a janela do Hangai apenas o oculta sem derrubar o CALEB.exe
                    api.prevent_close();
                    let app = window.app_handle();
                    let voice = app.state::<Arc<VoiceMascoteManager>>().inner().clone();
                    voice.set_mascote_visible(app, false);
                } else if window.label() == "main" {
                    // Encerrar a janela principal encerra tudo limpo (sem processos órfãos)
                    let app = window.app_handle();
                    let voice = app.state::<Arc<VoiceMascoteManager>>();
                    voice.shutdown();
                    let mgr = app.state::<Arc<CalebManager>>();
                    mgr.stop_blocking_on_exit();
                    app.exit(0);
                }
            }
            WindowEvent::Destroyed => {
                if window.label() == "main" {
                    let app = window.app_handle();
                    let voice = app.state::<Arc<VoiceMascoteManager>>();
                    voice.shutdown();
                    let mgr = app.state::<Arc<CalebManager>>();
                    mgr.stop_blocking_on_exit();
                }
            }
            _ => {}
        })
        .build(tauri::generate_context!())
        .expect("erro ao construir aplicação Tauri C.A.L.E.B.");

    app.run(move |_app_handle, event| {
        if let RunEvent::ExitRequested { .. } | RunEvent::Exit = event {
            exit_voice.shutdown();
            exit_manager.stop_blocking_on_exit();
        }
    });
}
