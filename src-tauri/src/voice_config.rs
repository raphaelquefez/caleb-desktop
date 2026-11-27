use crate::paths::AppPaths;
use serde::{Deserialize, Serialize};

pub const DEFAULT_HOTKEY_PRESET: &str = "ctrl_shift_xd";
pub const DEFAULT_WHISPER_MODEL: &str = "large-v3-turbo";
pub const DEFAULT_WHISPER_DEVICE: &str = "cuda";
pub const DEFAULT_TTS_VOICE: &str = "pm_alex_santa";
pub const DEFAULT_TTS_SPEED: f32 = 1.0;
pub const DEFAULT_TTS_PRECISION: &str = "fp16";

fn default_tts_precision() -> String {
    DEFAULT_TTS_PRECISION.to_string()
}

fn default_edit_system_prompt() -> String {
    crate::voice_engines::EDIT_SYSTEM_PROMPT.to_string()
}

#[derive(Debug, Clone, Copy)]
pub struct HotkeySpec {
    pub modifiers: u32,
    pub vk: u32,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HotkeyPresetInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub dictate_label: &'static str,
    pub edit_label: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct HotkeyPresetDef {
    pub info: HotkeyPresetInfo,
    pub dictate: HotkeySpec,
    pub edit: HotkeySpec,
}

// Modificadores Win32 (iguais ao whisper_mascote.py)
pub const MOD_ALT: u32 = 0x0001;
pub const MOD_CONTROL: u32 = 0x0002;
pub const MOD_SHIFT: u32 = 0x0004;
pub const MOD_NOREPEAT: u32 = 0x4000;

pub const VK_SPACE: u32 = 0x20;
pub const VK_A: u32 = 0x41;
pub const VK_D: u32 = 0x44;
pub const VK_E: u32 = 0x45;
pub const VK_X: u32 = 0x58;
pub const VK_Z: u32 = 0x5A;
pub const VK_F9: u32 = 0x78;
pub const VK_F10: u32 = 0x79;

pub const HOTKEY_PRESETS: &[HotkeyPresetDef] = &[
    HotkeyPresetDef {
        info: HotkeyPresetInfo {
            id: "ctrl_shift_xd",
            label: "Ctrl+Shift+X / Ctrl+Shift+D (Legado Padrão)",
            dictate_label: "Ctrl+Shift+X",
            edit_label: "Ctrl+Shift+D",
        },
        dictate: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            vk: VK_X,
        },
        edit: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            vk: VK_D,
        },
    },
    HotkeyPresetDef {
        info: HotkeyPresetInfo {
            id: "ctrl_shift_dx",
            label: "Ctrl+Shift+D / Ctrl+Shift+X",
            dictate_label: "Ctrl+Shift+D",
            edit_label: "Ctrl+Shift+X",
        },
        dictate: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            vk: VK_D,
        },
        edit: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            vk: VK_X,
        },
    },
    HotkeyPresetDef {
        info: HotkeyPresetInfo {
            id: "ctrl_shift_de",
            label: "Ctrl+Shift+D / Ctrl+Shift+E",
            dictate_label: "Ctrl+Shift+D",
            edit_label: "Ctrl+Shift+E",
        },
        dictate: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            vk: VK_D,
        },
        edit: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            vk: VK_E,
        },
    },
    HotkeyPresetDef {
        info: HotkeyPresetInfo {
            id: "f9_f10",
            label: "F9 / F10",
            dictate_label: "F9",
            edit_label: "F10",
        },
        dictate: HotkeySpec {
            modifiers: MOD_NOREPEAT,
            vk: VK_F9,
        },
        edit: HotkeySpec {
            modifiers: MOD_NOREPEAT,
            vk: VK_F10,
        },
    },
    HotkeyPresetDef {
        info: HotkeyPresetInfo {
            id: "ctrl_shift_az",
            label: "Ctrl+Shift+A / Ctrl+Shift+Z",
            dictate_label: "Ctrl+Shift+A",
            edit_label: "Ctrl+Shift+Z",
        },
        dictate: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            vk: VK_A,
        },
        edit: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            vk: VK_Z,
        },
    },
    HotkeyPresetDef {
        info: HotkeyPresetInfo {
            id: "ctrl_alt_space_e",
            label: "Ctrl+Alt+Espaço / Ctrl+Alt+E",
            dictate_label: "Ctrl+Alt+Espaço",
            edit_label: "Ctrl+Alt+E",
        },
        dictate: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
            vk: VK_SPACE,
        },
        edit: HotkeySpec {
            modifiers: MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
            vk: VK_E,
        },
    },
];

pub const ALLOWED_WHISPER_MODELS: &[&str] = &["small", "large-v3-turbo"];
pub const ALLOWED_WHISPER_DEVICES: &[&str] = &["cuda", "cpu"];
pub const ALLOWED_KOKORO_VOICES: &[&str] = &["pm_alex_santa", "pm_alex", "pm_santa", "pf_dora"];
pub const ALLOWED_TTS_DEVICES: &[&str] = &["auto", "cpu", "cuda"];
pub const ALLOWED_TTS_PRECISIONS: &[&str] = &["fp16", "fp32"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VoiceConfig {
    pub mascote_enabled: bool,
    pub mascote_visible: bool,
    pub mascote_x: Option<i32>,
    pub mascote_y: Option<i32>,
    pub default_mode: String, // "dictate" | "edit"
    pub hotkey_preset: String,
    pub global_hotkeys_enabled: bool,

    // Captura & Whisper STT
    pub mic_device: Option<String>,
    pub whisper_model: String,
    pub whisper_device: String,
    #[serde(default)]
    pub whisper_keep_loaded: bool,

    // Kokoro TTS
    pub tts_voice: String,
    pub tts_speed: f32,
    pub tts_device: String,
    #[serde(default = "default_tts_precision")]
    pub tts_precision: String,

    // Prompt interno do editor de seleção por voz (F10)
    #[serde(default = "default_edit_system_prompt")]
    pub edit_system_prompt: String,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            mascote_enabled: true,
            mascote_visible: true,
            mascote_x: None,
            mascote_y: None,
            default_mode: "dictate".to_string(),
            hotkey_preset: DEFAULT_HOTKEY_PRESET.to_string(),
            global_hotkeys_enabled: true,
            mic_device: None,
            whisper_model: DEFAULT_WHISPER_MODEL.to_string(),
            whisper_device: DEFAULT_WHISPER_DEVICE.to_string(),
            whisper_keep_loaded: false,
            tts_voice: DEFAULT_TTS_VOICE.to_string(),
            tts_speed: DEFAULT_TTS_SPEED,
            tts_device: "auto".to_string(),
            tts_precision: DEFAULT_TTS_PRECISION.to_string(),
            edit_system_prompt: default_edit_system_prompt(),
        }
    }
}

impl VoiceConfig {
    pub fn normalized(mut self) -> Self {
        self.hotkey_preset = normalize_preset_id(&self.hotkey_preset).to_string();
        self.default_mode = "dictate".to_string();

        let m = self.whisper_model.trim().to_ascii_lowercase();
        self.whisper_model = if ALLOWED_WHISPER_MODELS.contains(&m.as_str()) {
            m
        } else {
            DEFAULT_WHISPER_MODEL.to_string()
        };

        let d = self.whisper_device.trim().to_ascii_lowercase();
        self.whisper_device = if ALLOWED_WHISPER_DEVICES.contains(&d.as_str()) {
            d
        } else {
            DEFAULT_WHISPER_DEVICE.to_string()
        };

        let v = self.tts_voice.trim().to_string();
        self.tts_voice = if ALLOWED_KOKORO_VOICES.contains(&v.as_str()) {
            v
        } else {
            DEFAULT_TTS_VOICE.to_string()
        };

        if !self.tts_speed.is_finite() {
            self.tts_speed = DEFAULT_TTS_SPEED;
        }
        self.tts_speed = self.tts_speed.clamp(0.5, 2.0);
        // Arredonda para 2 casas decimais
        self.tts_speed = (self.tts_speed * 100.0).round() / 100.0;

        let td = self.tts_device.trim().to_ascii_lowercase();
        self.tts_device = if ALLOWED_TTS_DEVICES.contains(&td.as_str()) {
            td
        } else {
            "auto".to_string()
        };

        let tp = self.tts_precision.trim().to_ascii_lowercase();
        self.tts_precision = if ALLOWED_TTS_PRECISIONS.contains(&tp.as_str()) {
            tp
        } else {
            DEFAULT_TTS_PRECISION.to_string()
        };

        if self.edit_system_prompt.trim().is_empty() {
            self.edit_system_prompt = default_edit_system_prompt();
        }

        if let Some(ref mic) = self.mic_device {
            if mic.trim().is_empty() {
                self.mic_device = None;
            }
        }

        if !self.mascote_enabled {
            self.mascote_visible = false;
        }

        self
    }
}

pub fn normalize_preset_id(raw: &str) -> &'static str {
    let lower = raw.trim().to_ascii_lowercase();
    for preset in HOTKEY_PRESETS {
        if preset.info.id == lower {
            return preset.info.id;
        }
    }
    DEFAULT_HOTKEY_PRESET
}

pub fn get_preset_def(id: &str) -> &'static HotkeyPresetDef {
    let norm = normalize_preset_id(id);
    HOTKEY_PRESETS
        .iter()
        .find(|p| p.info.id == norm)
        .unwrap_or(&HOTKEY_PRESETS[0])
}

pub fn list_hotkey_presets() -> Vec<HotkeyPresetInfo> {
    HOTKEY_PRESETS.iter().map(|p| p.info.clone()).collect()
}

pub fn load_voice_config() -> VoiceConfig {
    let Ok(paths) = AppPaths::resolve() else {
        return VoiceConfig::default();
    };
    let path = paths.voice_config_path();
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return VoiceConfig::default();
    };
    match serde_json::from_str::<VoiceConfig>(&raw) {
        Ok(cfg) => cfg.normalized(),
        Err(_) => VoiceConfig::default(),
    }
}

pub fn save_voice_config(cfg: &VoiceConfig) -> Result<(), String> {
    let paths = AppPaths::resolve()?;
    let path = paths.voice_config_path();
    let content = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Falha ao serializar voice_config.json: {e}"))?;
    std::fs::write(&path, content)
        .map_err(|e| format!("Falha ao gravar {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_follow_user_preferences() {
        let cfg = VoiceConfig::default();
        assert_eq!(cfg.hotkey_preset, "ctrl_shift_xd");
        assert_eq!(cfg.whisper_model, "large-v3-turbo");
        assert_eq!(cfg.whisper_device, "cuda");
        assert_eq!(cfg.tts_voice, "pm_alex_santa");
        assert!((cfg.tts_speed - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn normalization_clamps_and_sanitizes() {
        let cfg = VoiceConfig {
            hotkey_preset: "invalido".into(),
            whisper_model: "xyz".into(),
            whisper_device: "vulkan".into(),
            tts_voice: "desconhecida".into(),
            tts_speed: 9.0,
            default_mode: "qualquer".into(),
            ..Default::default()
        }
        .normalized();

        assert_eq!(cfg.hotkey_preset, "ctrl_shift_xd");
        assert_eq!(cfg.whisper_model, "large-v3-turbo");
        assert_eq!(cfg.whisper_device, "cuda");
        assert_eq!(cfg.tts_voice, "pm_alex_santa");
        assert!((cfg.tts_speed - 2.0).abs() < f32::EPSILON);
        assert_eq!(cfg.default_mode, "dictate");
    }
}
