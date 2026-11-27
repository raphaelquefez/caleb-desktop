use crate::config::{
    LlmLaunchConfig, ALLOWED_BATCH_SIZES, ALLOWED_JINJA_THINK, ALLOWED_QUANT_KV,
    ALLOWED_REASONING_EFFORT, KOBOLD_HOST, KOBOLD_PORT,
};
use crate::paths::{ensure_kcpps_extension, extract_basename, sanitize_filename, AppPaths};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelFileInfo {
    pub name: String,
    pub size_bytes: u64,
    pub size_mb: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelsInventory {
    pub models: Vec<ModelFileInfo>,
    pub mmprojs: Vec<ModelFileInfo>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KcppsProfileEntry {
    pub filename: String,
    pub model_file: String,
    pub mmproj_file: Option<String>,
    pub context_size: u32,
    pub backend: String,
    pub quant_kv: String,
    pub config: LlmLaunchConfig,
}

pub fn list_models(paths: &AppPaths) -> Result<ModelsInventory, String> {
    let mut models = Vec::new();
    let mut mmprojs = Vec::new();

    if !paths.models_dir.exists() {
        return Ok(ModelsInventory { models, mmprojs });
    }

    let entries = fs::read_dir(&paths.models_dir).map_err(|e| {
        format!(
            "Erro ao listar modelos em {}: {e}",
            paths.models_dir.display()
        )
    })?;

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()).map(str::to_string) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        let is_gguf = lower.ends_with(".gguf");
        let is_mmproj_ext = lower.ends_with(".mmproj");
        if !is_gguf && !is_mmproj_ext {
            continue;
        }

        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        let info = ModelFileInfo {
            name: name.clone(),
            size_bytes,
            size_mb: size_bytes / (1024 * 1024),
        };

        if is_mmproj_ext || lower.contains("mmproj") {
            mmprojs.push(info);
        } else {
            models.push(info);
        }
    }

    models.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    mmprojs.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));

    Ok(ModelsInventory { models, mmprojs })
}

pub fn list_profiles(paths: &AppPaths) -> Result<Vec<KcppsProfileEntry>, String> {
    let mut profiles = Vec::new();
    if !paths.profiles_dir.exists() {
        return Ok(profiles);
    }

    let entries = fs::read_dir(&paths.profiles_dir).map_err(|e| {
        format!(
            "Erro ao listar perfis em {}: {e}",
            paths.profiles_dir.display()
        )
    })?;

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(filename) = path.file_name().and_then(|s| s.to_str()).map(str::to_string) else {
            continue;
        };
        if !filename.to_ascii_lowercase().ends_with(".kcpps") {
            continue;
        }
        if let Ok(config) = parse_kcpps_file(&path, &filename) {
            profiles.push(KcppsProfileEntry {
                filename,
                model_file: config.model_file.clone(),
                mmproj_file: config.mmproj_file.clone(),
                context_size: config.context_size,
                backend: config.backend.clone(),
                quant_kv: config.quant_kv.clone(),
                config,
            });
        }
    }

    profiles.sort_by(|a, b| a.filename.to_lowercase().cmp(&b.filename.to_lowercase()));
    Ok(profiles)
}

pub fn read_profile(paths: &AppPaths, filename: &str) -> Result<LlmLaunchConfig, String> {
    let safe = ensure_kcpps_extension(&sanitize_filename(filename)?);
    let target = paths.profiles_dir.join(&safe);
    if !target.is_file() {
        return Err(format!("Perfil não encontrado: {safe}"));
    }
    parse_kcpps_file(&target, &safe)
}

pub fn save_profile(
    paths: &AppPaths,
    filename: &str,
    cfg: &LlmLaunchConfig,
) -> Result<KcppsProfileEntry, String> {
    let safe = ensure_kcpps_extension(&sanitize_filename(filename)?);
    let target = paths.profiles_dir.join(&safe);

    let mut obj = if target.is_file() {
        let raw = fs::read_to_string(&target)
            .map_err(|e| format!("Falha ao ler perfil existente {safe}: {e}"))?;
        match serde_json::from_str::<Value>(&raw) {
            Ok(Value::Object(map)) => map,
            _ => default_kcpps_map(),
        }
    } else {
        default_kcpps_map()
    };

    apply_config_to_kcpps_map(&mut obj, cfg, paths)?;

    let json_text = serde_json::to_string_pretty(&Value::Object(obj))
        .map_err(|e| format!("Falha ao serializar .kcpps: {e}"))?;
    fs::write(&target, json_text)
        .map_err(|e| format!("Falha ao gravar arquivo {safe}: {e}"))?;

    let saved_cfg = parse_kcpps_file(&target, &safe)?;
    Ok(KcppsProfileEntry {
        filename: safe,
        model_file: saved_cfg.model_file.clone(),
        mmproj_file: saved_cfg.mmproj_file.clone(),
        context_size: saved_cfg.context_size,
        backend: saved_cfg.backend.clone(),
        quant_kv: saved_cfg.quant_kv.clone(),
        config: saved_cfg,
    })
}

pub fn delete_profile(paths: &AppPaths, filename: &str) -> Result<(), String> {
    let safe = ensure_kcpps_extension(&sanitize_filename(filename)?);
    let target = paths.profiles_dir.join(&safe);
    if !target.is_file() {
        return Err(format!("Perfil não encontrado: {safe}"));
    }
    fs::remove_file(&target).map_err(|e| format!("Falha ao excluir {safe}: {e}"))
}

fn parse_kcpps_file(path: &Path, filename: &str) -> Result<LlmLaunchConfig, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Erro ao ler {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("JSON inválido em {}: {e}", path.display()))?;
    let map = val
        .as_object()
        .ok_or_else(|| format!("Estrutura JSON inválida em {}", path.display()))?;

    let mut cfg = LlmLaunchConfig::default();
    cfg.profile_name = Some(filename.to_string());
    cfg.router_mode = false;

    let model_raw = map
        .get("model_param")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            map.get("model").and_then(|v| match v {
                Value::Array(arr) => arr.first().and_then(Value::as_str),
                Value::String(s) => Some(s.as_str()),
                _ => None,
            })
        })
        .unwrap_or("");
    cfg.model_file = extract_basename(model_raw);

    let mmproj_raw = map
        .get("mmproj")
        .and_then(|v| match v {
            Value::Array(arr) => arr.first().and_then(Value::as_str),
            Value::String(s) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("");
    let mmproj_base = extract_basename(mmproj_raw);
    cfg.mmproj_file = if mmproj_base.is_empty() {
        None
    } else {
        Some(mmproj_base)
    };

    let use_cpu = map.get("usecpu").and_then(Value::as_bool).unwrap_or(false);
    let use_cuda = map.get("usecuda").filter(|v| !v.is_null());
    let use_vulkan = map.get("usevulkan").filter(|v| !v.is_null());

    if use_cpu {
        cfg.backend = "cpu".to_string();
    } else if let Some(cuda_val) = use_cuda {
        cfg.backend = "cuda".to_string();
        cfg.gpu_device_ids = extract_device_ids_from_value(cuda_val);
    } else {
        cfg.backend = "vulkan".to_string();
        if let Some(vk_val) = use_vulkan {
            cfg.gpu_device_ids = extract_device_ids_from_value(vk_val);
        }
    }

    if let Some(n) = map.get("gpulayers").and_then(Value::as_i64) {
        cfg.gpu_layers = n as i32;
    }
    cfg.threads = map
        .get("threads")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .map(|n| n as u32);
    cfg.blas_threads = map
        .get("blasthreads")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .map(|n| n as u32);

    if let Some(b) = map.get("batchsize").and_then(Value::as_i64) {
        let bi = b as i32;
        if ALLOWED_BATCH_SIZES.contains(&bi) {
            cfg.batch_size = bi;
        }
    }
    if let Some(ub) = map.get("ubatchsize").and_then(Value::as_i64) {
        let ubi = ub as i32;
        if ALLOWED_BATCH_SIZES.contains(&ubi) {
            cfg.ubatch_size = ubi;
        }
    }

    cfg.autofit = map.get("autofit").and_then(Value::as_bool).unwrap_or(false);
    cfg.autofit_padding = map
        .get("autofitpadding")
        .and_then(Value::as_u64)
        .map(|n| n as u32);
    cfg.high_priority = map.get("highpriority").and_then(Value::as_bool).unwrap_or(false);
    cfg.no_avx2 = map.get("noavx2").and_then(Value::as_bool).unwrap_or(false);
    cfg.use_mmap = map.get("usemmap").and_then(Value::as_bool).unwrap_or(true);
    cfg.use_mlock = map.get("usemlock").and_then(Value::as_bool).unwrap_or(false);
    cfg.use_direct_io = map.get("usedirectio").and_then(Value::as_bool).unwrap_or(false);

    if let Some(ctx) = map.get("contextsize").and_then(Value::as_u64) {
        cfg.context_size = (ctx as u32).clamp(256, 524288);
    }
    if let Some(gen_amt) = map.get("defaultgenamt").and_then(Value::as_u64) {
        cfg.default_gen_amt = (gen_amt as u32).min(cfg.context_size.saturating_sub(1)).max(1);
    }
    if let Some(q) = map.get("quantkv").and_then(Value::as_str) {
        let normalized = q.trim().to_ascii_lowercase();
        if ALLOWED_QUANT_KV.contains(&normalized.as_str()) {
            cfg.quant_kv = normalized;
        }
    }
    cfg.smart_cache = map
        .get("smartcache")
        .and_then(Value::as_u64)
        .map(|n| n as u32)
        .unwrap_or(0);

    cfg.flash_attention = !map.get("noflashattention").and_then(Value::as_bool).unwrap_or(false);
    cfg.fast_forward = !map.get("nofastforward").and_then(Value::as_bool).unwrap_or(false);
    cfg.context_shift = !map.get("noshift").and_then(Value::as_bool).unwrap_or(false);
    cfg.swa = !map.get("noswa").and_then(Value::as_bool).unwrap_or(false);

    cfg.jinja = map.get("jinja").and_then(Value::as_bool).unwrap_or(true);
    if let Some(jt) = map.get("jinjathink").and_then(Value::as_str) {
        let norm = jt.trim().to_ascii_lowercase();
        if ALLOWED_JINJA_THINK.contains(&norm.as_str()) {
            cfg.jinja_think = norm;
        }
    }
    if let Some(re) = map.get("reasoningeffort").and_then(Value::as_str) {
        let norm = re.trim().to_ascii_lowercase();
        if ALLOWED_REASONING_EFFORT.contains(&norm.as_str()) {
            cfg.reasoning_effort = norm;
        }
    }

    cfg.mmproj_cpu = map.get("mmprojcpu").and_then(Value::as_bool).unwrap_or(false);
    if let Some(vres) = map.get("visionmaxres").and_then(Value::as_u64) {
        cfg.vision_max_res = (vres as u32).clamp(512, 2048);
    }

    Ok(cfg)
}

fn extract_device_ids_from_value(v: &Value) -> Option<String> {
    match v {
        Value::Array(arr) => {
            let ids: Vec<String> = arr
                .iter()
                .filter_map(|x| x.as_i64().map(|n| n.to_string()))
                .collect();
            if ids.is_empty() {
                None
            } else {
                Some(ids.join(" "))
            }
        }
        _ => None,
    }
}

fn device_ids_to_json_array(raw: Option<&str>) -> Value {
    let ids: Vec<Value> = raw
        .unwrap_or("")
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter_map(|s| s.trim().parse::<i64>().ok())
        .map(|n| Value::Number(n.into()))
        .collect();
    Value::Array(ids)
}

fn apply_config_to_kcpps_map(
    obj: &mut Map<String, Value>,
    cfg: &LlmLaunchConfig,
    paths: &AppPaths,
) -> Result<(), String> {
    let model_path = if cfg.model_file.trim().is_empty() {
        String::new()
    } else {
        paths.model_cli_path(&cfg.model_file)
    };
    let mmproj_path = match cfg.mmproj_file.as_deref().map(str::trim) {
        Some(m) if !m.is_empty() => paths.model_cli_path(m),
        _ => String::new(),
    };

    let backend = cfg.backend.to_ascii_lowercase();
    match backend.as_str() {
        "cuda" => {
            obj.insert("usecuda".into(), device_ids_to_json_array(cfg.gpu_device_ids.as_deref()));
            obj.insert("usevulkan".into(), Value::Null);
            obj.insert("usecpu".into(), Value::Bool(false));
        }
        "cpu" => {
            obj.insert("usecuda".into(), Value::Null);
            obj.insert("usevulkan".into(), Value::Null);
            obj.insert("usecpu".into(), Value::Bool(true));
        }
        _ => {
            obj.insert("usecuda".into(), Value::Null);
            obj.insert("usevulkan".into(), device_ids_to_json_array(cfg.gpu_device_ids.as_deref()));
            obj.insert("usecpu".into(), Value::Bool(false));
        }
    }

    obj.insert(
        "model".into(),
        if model_path.is_empty() {
            Value::Array(vec![])
        } else {
            Value::Array(vec![Value::String(model_path.clone())])
        },
    );
    obj.insert("model_param".into(), Value::String(model_path));
    obj.insert("host".into(), Value::String(KOBOLD_HOST.to_string()));
    obj.insert("port".into(), json!(KOBOLD_PORT));
    obj.insert("port_param".into(), json!(KOBOLD_PORT));
    obj.insert("skiplauncher".into(), json!(true));
    obj.insert("showgui".into(), json!(false));
    obj.insert("singleinstance".into(), json!(true));

    obj.insert("gpulayers".into(), json!(cfg.gpu_layers));
    obj.insert("threads".into(), json!(cfg.threads.unwrap_or(0)));
    obj.insert("blasthreads".into(), json!(cfg.blas_threads.unwrap_or(0)));
    obj.insert("batchsize".into(), json!(cfg.batch_size));
    obj.insert("ubatchsize".into(), json!(cfg.ubatch_size));
    obj.insert("autofit".into(), json!(cfg.autofit));
    obj.insert("autofitpadding".into(), json!(cfg.autofit_padding.unwrap_or(1024)));
    obj.insert("highpriority".into(), json!(cfg.high_priority));
    obj.insert("noavx2".into(), json!(cfg.no_avx2));
    obj.insert("usemmap".into(), json!(cfg.use_mmap));
    obj.insert("usemlock".into(), json!(cfg.use_mlock));
    obj.insert("usedirectio".into(), json!(cfg.use_direct_io));

    obj.insert("contextsize".into(), json!(cfg.context_size));
    obj.insert("defaultgenamt".into(), json!(cfg.default_gen_amt));
    obj.insert("quantkv".into(), json!(cfg.quant_kv));
    obj.insert("smartcache".into(), json!(cfg.smart_cache));
    obj.insert("noflashattention".into(), json!(!cfg.flash_attention));
    obj.insert("nofastforward".into(), json!(!cfg.fast_forward));
    obj.insert("noshift".into(), json!(!cfg.context_shift));
    obj.insert("noswa".into(), json!(!cfg.swa));

    obj.insert("jinja".into(), json!(cfg.jinja));
    obj.insert("jinjathink".into(), json!(cfg.jinja_think));
    obj.insert("reasoningeffort".into(), json!(cfg.reasoning_effort));

    obj.insert("mmproj".into(), Value::String(mmproj_path));
    obj.insert("mmprojcpu".into(), json!(cfg.mmproj_cpu));
    obj.insert("visionmaxres".into(), json!(cfg.vision_max_res));

    obj.insert("admin".into(), json!(false));
    obj.insert("admindir".into(), json!(""));
    obj.insert("routermode".into(), json!(false));

    Ok(())
}

fn default_kcpps_map() -> Map<String, Value> {
    const DEFAULT_TEMPLATE_JSON: &str = r#"{
        "usecuda": null,
        "usevulkan": [],
        "usecpu": false,
        "model": [],
        "model_param": "",
        "contextsize": 16384,
        "gpulayers": 99,
        "host": "127.0.0.1",
        "launch": false,
        "tensor_split": null,
        "threads": 4,
        "port": 5001,
        "port_param": 5001,
        "agent": false,
        "agentload": "",
        "autofit": false,
        "autofitpadding": 1024,
        "batchsize": 512,
        "ubatchsize": -1,
        "benchmark": null,
        "blasthreads": 4,
        "chatcompletionsadapter": "AutoGuess",
        "cli": false,
        "debugmode": 0,
        "defaultgenamt": 2048,
        "device": "",
        "downloaddir": "",
        "draftamount": 4,
        "draftgpulayers": 999,
        "draftgpusplit": null,
        "draftmodel": "",
        "enableguidance": false,
        "failsafe": false,
        "foreground": false,
        "gendefaults": "",
        "gendefaultsoverwrite": false,
        "genlimit": 0,
        "highpriority": true,
        "ignoremissing": false,
        "jinja": true,
        "jinja_kwargs": "",
        "jinjatemplate": "",
        "jinjathink": "default",
        "lora": null,
        "loramult": 1.0,
        "lowvram": false,
        "maingpu": -1,
        "maxrequestsize": 32,
        "mcpfile": "",
        "mmproj": "",
        "mmprojcpu": false,
        "lazy_mode": "auto",
        "moe_cache_mib": 0,
        "moecpu": 0,
        "ffncpu": 0,
        "moeexperts": -1,
        "multiplayer": false,
        "nocertify": false,
        "nofastforward": false,
        "noflashattention": false,
        "noavx2": false,
        "nobostoken": false,
        "nommq": false,
        "nomodel": false,
        "noshift": false,
        "noswa": true,
        "onready": "",
        "overridekv": "",
        "overridenativecontext": 0,
        "overridetensors": "",
        "parallelrequests": 1,
        "paralleltotalcontext": 0,
        "password": null,
        "preloadstory": "",
        "prompt": "",
        "quantkv": "q4_0",
        "queuelimit": 10,
        "quiet": false,
        "ratelimit": 0,
        "reasoningeffort": "default",
        "remotetunnel": false,
        "ropeconfig": [0.0, 10000.0],
        "savedatafile": "",
        "singleinstance": true,
        "smartcache": 2,
        "smartcontext": false,
        "splitmode": "layer",
        "ssl": null,
        "swapadding": 0,
        "usemtp": false,
        "usemlock": false,
        "usemmap": true,
        "usedirectio": false,
        "visionmaxres": 1024,
        "visionmaxtokens": -1,
        "visionmintokens": -1,
        "websearch": false,
        "showgui": false,
        "skiplauncher": true,
        "hordemodelname": "",
        "hordeworkername": "",
        "hordekey": "",
        "hordemaxctx": 0,
        "hordegenlen": 0,
        "sdaudiovae": "",
        "sdclamped": 0,
        "sdclampedsoft": 0,
        "sdclip1": "",
        "sdclip2": "",
        "sdclipdevice": -2,
        "sdconvdirect": "off",
        "sdflashattention": false,
        "sdlora": [],
        "sdloramult": [1.0],
        "sdmaingpu": null,
        "sdmodel": "",
        "sdoffloadcpu": false,
        "sdphotomaker": "",
        "sdquant": 0,
        "sdllm": "",
        "sdthreads": 0,
        "sdtiledvae": 512,
        "sdupscaler": "",
        "sdvae": "",
        "sdvaeauto": false,
        "sdvaedevice": -1,
        "sdvramlimit": 0,
        "whispermodel": "",
        "ttsmodel": "",
        "ttswavtokenizer": "",
        "ttsgpu": false,
        "ttsmaxlen": 4096,
        "ttsthreads": 0,
        "ttsdir": "",
        "musicllm": "",
        "musicembeddings": "",
        "musicdiffusion": "",
        "musicvae": "",
        "musiclowvram": false,
        "embeddingsmodel": "",
        "embeddingsmaxctx": 4096,
        "embeddingsgpu": false,
        "rpcmode": "disabled",
        "rpcport": 5551,
        "rpchost": "0.0.0.0",
        "rpcdevice": "",
        "rpccache": "",
        "rpctargets": "",
        "admin": false,
        "adminpassword": null,
        "admindir": "",
        "adminunloadtimeout": 0,
        "routermode": false,
        "reqtimeout": 600,
        "autoswapmode": false,
        "autoswapthreshold": 256,
        "baseconfig": "",
        "sdvaecpu": false,
        "sdclipgpu": false,
        "istemplate": false
    }"#;
    serde_json::from_str::<Value>(DEFAULT_TEMPLATE_JSON)
        .ok()
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn save_and_read_kcpps_roundtrip() {
        let tmp = env::temp_dir().join(format!("caleb_test_kcpps_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("Modelos")).unwrap();
        fs::create_dir_all(tmp.join("Perfis_Kcpps")).unwrap();

        let paths = AppPaths {
            root: tmp.clone(),
            caleb_exe: tmp.join("CALEB.exe"),
            models_dir: tmp.join("Modelos"),
            profiles_dir: tmp.join("Perfis_Kcpps"),
        };

        let cfg = LlmLaunchConfig {
            model_file: "LFM2-1.2B-Tool-Q6_K.gguf".to_string(),
            backend: "cuda".to_string(),
            gpu_device_ids: Some("0".to_string()),
            flash_attention: false,
            quant_kv: "q8_0".to_string(),
            jinja_think: "true".to_string(),
            reasoning_effort: "medium".to_string(),
            mmproj_file: Some("mmproj-f16.gguf".to_string()),
            mmproj_cpu: true,
            vision_max_res: 1280,
            ..Default::default()
        };

        let saved = save_profile(&paths, "TestePerfil", &cfg).unwrap();
        assert_eq!(saved.filename, "TestePerfil.kcpps");

        let loaded = read_profile(&paths, "TestePerfil.kcpps").unwrap();
        assert_eq!(loaded.model_file, "LFM2-1.2B-Tool-Q6_K.gguf");
        assert_eq!(loaded.backend, "cuda");
        assert_eq!(loaded.gpu_device_ids.as_deref(), Some("0"));
        assert!(!loaded.flash_attention);
        assert_eq!(loaded.quant_kv, "q8_0");
        assert_eq!(loaded.jinja_think, "true");
        assert_eq!(loaded.reasoning_effort, "medium");
        assert_eq!(loaded.mmproj_file.as_deref(), Some("mmproj-f16.gguf"));
        assert!(loaded.mmproj_cpu);
        assert_eq!(loaded.vision_max_res, 1280);

        let _ = fs::remove_dir_all(&tmp);
    }
}
