use crate::caleb::CalebManager;
use crate::mascote::VoiceMascoteManager;
use crate::voice_config::{get_preset_def, HOTKEY_PRESETS};
use crate::win32_bridge::HotkeyAction;
use std::sync::Arc;
use tauri::menu::{CheckMenuItemBuilder, Menu, MenuBuilder, MenuItemBuilder, SubmenuBuilder};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, Wry};

pub const TRAY_ID: &str = "caleb-tray";

pub fn build_app_menu(
    app: &AppHandle,
    voice: &VoiceMascoteManager,
    include_tray_items: bool,
) -> tauri::Result<Menu<Wry>> {
    let cfg = voice.get_config();
    let preset = get_preset_def(&cfg.hotkey_preset);
    let recording = voice.is_recording();

    let mut builder = MenuBuilder::new(app);

    if include_tray_items {
        let main_visible = app
            .get_webview_window("main")
            .and_then(|w| w.is_visible().ok())
            .unwrap_or(true);
        let main_label = if main_visible {
            "Ocultar janela principal C.A.L.E.B."
        } else {
            "Mostrar janela principal C.A.L.E.B."
        };
        builder = builder.item(&MenuItemBuilder::with_id("toggle_main", main_label).build(app)?);
    } else {
        builder = builder.item(
            &MenuItemBuilder::with_id("show_main", "Abrir janela C.A.L.E.B.").build(app)?,
        );
    }

    let hangai_visible = cfg.mascote_enabled && cfg.mascote_visible;
    let hangai_label = if hangai_visible {
        "Ocultar Hangai"
    } else {
        "Mostrar Hangai"
    };
    builder = builder
        .item(&MenuItemBuilder::with_id("toggle_hangai", hangai_label).build(app)?)
        .separator();

    if recording {
        builder = builder.item(
            &MenuItemBuilder::with_id("stop_recording", "Finalizar gravação agora").build(app)?,
        );
    } else {
        builder = builder
            .item(
                &MenuItemBuilder::with_id(
                    "trigger_dictate",
                    format!("Ditar agora ({})", preset.info.dictate_label),
                )
                .build(app)?,
            )
            .item(
                &MenuItemBuilder::with_id(
                    "trigger_edit",
                    format!("Editar seleção IA ({})", preset.info.edit_label),
                )
                .build(app)?,
            );
    }

    // Submenu: Presets de atalhos globais
    let mut preset_sub_builder = SubmenuBuilder::new(app, "Atalhos globais");
    for p in HOTKEY_PRESETS {
        let item_id = format!("preset:{}", p.info.id);
        preset_sub_builder = preset_sub_builder.item(
            &CheckMenuItemBuilder::with_id(item_id, p.info.label)
                .checked(cfg.hotkey_preset == p.info.id)
                .build(app)?,
        );
    }
    let preset_sub = preset_sub_builder.build()?;

    builder = builder
        .separator()
        .item(&preset_sub);

    if !include_tray_items {
        builder = builder.item(&MenuItemBuilder::with_id("wave_hangai", "Acenar (Hangai)").build(app)?);
    }

    builder = builder
        .separator()
        .item(&MenuItemBuilder::with_id("quit_app", "Sair do C.A.L.E.B.").build(app)?);

    builder.build()
}

pub fn setup_system_tray(app: &AppHandle, voice: &Arc<VoiceMascoteManager>) -> tauri::Result<()> {
    let menu = build_app_menu(app, voice, true)?;

    let mut tray_builder = TrayIconBuilder::with_id(TRAY_ID)
        .tooltip("C.A.L.E.B. Desktop — Governança Local & Hangai")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app = tray.app_handle();
                show_main_window(app);
            }
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        tray_builder = tray_builder.icon(icon);
    }

    tray_builder.build(app)?;
    Ok(())
}

pub fn refresh_tray_menu(app: &AppHandle, voice: &VoiceMascoteManager) {
    let Some(tray) = app.tray_by_id(TRAY_ID) else {
        return;
    };
    if let Ok(menu) = build_app_menu(app, voice, true) {
        let _ = tray.set_menu(Some(menu));
    }
}

pub fn show_main_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

pub fn toggle_main_window(app: &AppHandle, voice: &VoiceMascoteManager) {
    if let Some(win) = app.get_webview_window("main") {
        let visible = win.is_visible().unwrap_or(true);
        if visible {
            let _ = win.hide();
        } else {
            let _ = win.unminimize();
            let _ = win.show();
            let _ = win.set_focus();
        }
    }
    refresh_tray_menu(app, voice);
}

pub fn handle_menu_action(app: &AppHandle, id: &str) {
    let voice = app.state::<Arc<VoiceMascoteManager>>().inner().clone();

    if let Some(preset_id) = id.strip_prefix("preset:") {
        voice.set_hotkey_preset(app, preset_id);
        return;
    }

    match id {
        "toggle_main" => toggle_main_window(app, &voice),
        "show_main" => {
            show_main_window(app);
            refresh_tray_menu(app, &voice);
        }
        "toggle_hangai" => {
            let cfg = voice.get_config();
            let next_visible = !(cfg.mascote_enabled && cfg.mascote_visible);
            voice.set_mascote_visible(app, next_visible);
        }
        "wave_hangai" => {
            voice.trigger_wave(app);
        }
        "stop_recording" => {
            let app_clone = app.clone();
            tauri::async_runtime::spawn(async move {
                voice.finish_active_recording(&app_clone).await;
            });
        }
        "trigger_dictate" => {
            let app_clone = app.clone();
            tauri::async_runtime::spawn(async move {
                // Pequeno atraso para o menu nativo fechar e devolver foco à janela externa
                tokio::time::sleep(std::time::Duration::from_millis(140)).await;
                voice
                    .handle_global_trigger(&app_clone, HotkeyAction::Dictate, 0)
                    .await;
            });
        }
        "trigger_edit" => {
            let app_clone = app.clone();
            tauri::async_runtime::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(140)).await;
                voice
                    .handle_global_trigger(&app_clone, HotkeyAction::Edit, 0)
                    .await;
            });
        }
        "quit_app" => {
            voice.shutdown();
            let caleb = app.state::<Arc<CalebManager>>();
            caleb.stop_blocking_on_exit();
            app.exit(0);
        }
        _ => {}
    }
}
