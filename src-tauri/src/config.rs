use crate::paths::{ensure_kcpps_extension, sanitize_filename, AppPaths};
use serde::{Deserialize, Serialize};

pub const KOBOLD_HOST: &str = "127.0.0.1";
pub const KOBOLD_PORT: u16 = 5001;

pub const ALLOWED_BATCH_SIZES: &[i32] = &[-1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096];
pub const ALLOWED_QUANT_KV: &[&str] = &["f16", "bf16", "q8_0", "q5_1", "q4_0"];
pub const ALLOWED_JINJA_THINK: &[&str] = &["default", "true", "false"];
pub const ALLOWED_REASONING_EFFORT: &[&str] = &["default", "none", "low", "medium", "high", "xhigh"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LlmLaunchConfig {
    pub router_mode: bool,
    pub profile_name: Option<String>,
    pub model_file: String,

    // Hardware
    pub backend: String,
    pub gpu_device_ids: Option<String>,
    pub gpu_layers: i32,
    pub threads: Option<u32>,
    pub blas_threads: Option<u32>,
    pub batch_size: i32,
    pub ubatch_size: i32,
    pub autofit: bool,
    pub autofit_padding: Option<u32>,
    pub high_priority: bool,
    pub no_avx2: bool,
    pub use_mmap: bool,
    pub use_mlock: bool,
    pub use_direct_io: bool,

    // Contexto & Cache
    pub context_size: u32,
    pub default_gen_amt: u32,
    pub quant_kv: String,
    pub smart_cache: u32,
    pub flash_attention: bool,
    pub fast_forward: bool,
    pub context_shift: bool,
    pub swa: bool,

    // Template & Thinking
    pub jinja: bool,
    pub jinja_think: String,
    pub reasoning_effort: String,

    // Visão
    pub mmproj_file: Option<String>,
    pub mmproj_cpu: bool,
    pub vision_max_res: u32,

    // Router Mode
    pub base_config: Option<String>,
    pub req_timeout: Option<u32>,
}

pub fn cpu_supports_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        true
    }
}

impl Default for LlmLaunchConfig {
    fn default() -> Self {
        Self {
            router_mode: false,
            profile_name: None,
            model_file: String::new(),
            backend: "vulkan".to_string(),
            gpu_device_ids: None,
            gpu_layers: 99,
            threads: Some(4),
            blas_threads: Some(4),
            batch_size: 512,
            ubatch_size: -1,
            autofit: false,
            autofit_padding: Some(1024),
            high_priority: true,
            no_avx2: !cpu_supports_avx2(),
            use_mmap: true,
            use_mlock: false,
            use_direct_io: false,
            context_size: 16384,
            default_gen_amt: 2048,
            quant_kv: "q4_0".to_string(),
            smart_cache: 2,
            flash_attention: true,
            fast_forward: true,
            context_shift: true,
            swa: false,
            jinja: true,
            jinja_think: "default".to_string(),
            reasoning_effort: "default".to_string(),
            mmproj_file: None,
            mmproj_cpu: false,
            vision_max_res: 1024,
            base_config: None,
            req_timeout: Some(600),
        }
    }
}

pub fn validate_config(cfg: &LlmLaunchConfig, paths: &AppPaths, check_files: bool) -> Result<(), String> {
    let backend = cfg.backend.to_ascii_lowercase();
    if !matches!(backend.as_str(), "vulkan" | "cuda" | "cpu") {
        return Err(format!("Backend inválido '{}'. Use vulkan, cuda ou cpu.", cfg.backend));
    }

    if !(256..=524288).contains(&cfg.context_size) {
        return Err(format!(
            "--contextsize ({}) deve estar entre 256 e 524288.",
            cfg.context_size
        ));
    }

    if cfg.default_gen_amt == 0 || cfg.default_gen_amt >= cfg.context_size {
        return Err(format!(
            "--defaultgenamt ({}) deve ser maior que 0 e menor que --contextsize ({}).",
            cfg.default_gen_amt, cfg.context_size
        ));
    }

    if !ALLOWED_BATCH_SIZES.contains(&cfg.batch_size) {
        return Err(format!("--batchsize inválido: {}", cfg.batch_size));
    }
    if !ALLOWED_BATCH_SIZES.contains(&cfg.ubatch_size) {
        return Err(format!("--ubatchsize inválido: {}", cfg.ubatch_size));
    }

    if !ALLOWED_QUANT_KV.contains(&cfg.quant_kv.as_str()) {
        return Err(format!("--quantkv inválido: {}", cfg.quant_kv));
    }
    if !ALLOWED_JINJA_THINK.contains(&cfg.jinja_think.as_str()) {
        return Err(format!("--jinjathink inválido: {}", cfg.jinja_think));
    }
    if !ALLOWED_REASONING_EFFORT.contains(&cfg.reasoning_effort.as_str()) {
        return Err(format!("--reasoningeffort inválido: {}", cfg.reasoning_effort));
    }

    if let Some(mmproj) = cfg.mmproj_file.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let safe_mmproj = sanitize_filename(mmproj)?;
        if check_files && !paths.models_dir.join(&safe_mmproj).is_file() {
            return Err(format!("Arquivo mmproj não encontrado: {safe_mmproj}"));
        }
        if !(512..=2048).contains(&cfg.vision_max_res) {
            return Err(format!(
                "--visionmaxres ({}) deve estar entre 512 e 2048 px.",
                cfg.vision_max_res
            ));
        }
    }

    if cfg.router_mode {
        if let Some(base) = cfg.base_config.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let safe_base = ensure_kcpps_extension(&sanitize_filename(base)?);
            if check_files && !paths.profiles_dir.join(&safe_base).is_file() {
                return Err(format!("--baseconfig não encontrado em Perfis_Kcpps: {safe_base}"));
            }
        }
    } else {
        let safe_model = sanitize_filename(&cfg.model_file)?;
        if check_files && !paths.models_dir.join(&safe_model).is_file() {
            return Err(format!("Modelo GGUF não encontrado: {safe_model}"));
        }
    }

    Ok(())
}

pub fn build_cli_args(cfg: &LlmLaunchConfig, paths: &AppPaths, check_files: bool) -> Result<Vec<String>, String> {
    validate_config(cfg, paths, check_files)?;

    let mut args = vec![
        "--host".to_string(),
        KOBOLD_HOST.to_string(),
        "--port".to_string(),
        KOBOLD_PORT.to_string(),
        "--skiplauncher".to_string(),
        "--singleinstance".to_string(),
    ];

    if cfg.router_mode {
        args.push("--routermode".to_string());
        args.push("--admin".to_string());
        args.push("--admindir".to_string());
        args.push("./Perfis_Kcpps".to_string());

        if let Some(base) = cfg.base_config.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let base_path = paths.profile_cli_path(base);
            args.push("--baseconfig".to_string());
            args.push(base_path.clone());
            args.push("--config".to_string());
            args.push(base_path);
        } else {
            args.push("--nomodel".to_string());
        }
        if let Some(timeout) = cfg.req_timeout {
            if timeout > 0 {
                args.push("--reqtimeout".to_string());
                args.push(timeout.to_string());
            }
        }

        append_hardware_args(&mut args, cfg);
        return Ok(args);
    }

    // Modo Único: modelo obrigatório
    args.push("--model".to_string());
    args.push(paths.model_cli_path(&cfg.model_file));

    append_hardware_args(&mut args, cfg);

    // Contexto & Cache
    args.push("--contextsize".to_string());
    args.push(cfg.context_size.to_string());

    args.push("--defaultgenamt".to_string());
    args.push(cfg.default_gen_amt.to_string());

    args.push("--quantkv".to_string());
    args.push(cfg.quant_kv.clone());

    if cfg.smart_cache > 0 {
        args.push("--smartcache".to_string());
        args.push(cfg.smart_cache.to_string());
    }

    // Flash Attention já é ativo por padrão no KoboldCpp v1.124.2; só enviar --noflashattention quando desativado.
    if !cfg.flash_attention {
        args.push("--noflashattention".to_string());
    }
    if !cfg.fast_forward {
        args.push("--nofastforward".to_string());
    }
    if !cfg.context_shift {
        args.push("--noshift".to_string());
    }
    if !cfg.swa {
        args.push("--noswa".to_string());
    }

    // Template & Thinking
    if cfg.jinja {
        args.push("--jinja".to_string());
    }
    args.push("--jinjathink".to_string());
    args.push(cfg.jinja_think.clone());

    args.push("--reasoningeffort".to_string());
    args.push(cfg.reasoning_effort.clone());

    // Visão
    if let Some(mmproj) = cfg.mmproj_file.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--mmproj".to_string());
        args.push(paths.model_cli_path(mmproj));

        if cfg.mmproj_cpu {
            args.push("--mmprojcpu".to_string());
        }

        args.push("--visionmaxres".to_string());
        args.push(cfg.vision_max_res.to_string());
    }

    Ok(args)
}

fn append_hardware_args(args: &mut Vec<String>, cfg: &LlmLaunchConfig) {
    let backend = cfg.backend.to_ascii_lowercase();
    match backend.as_str() {
        "cuda" => {
            args.push("--usecuda".to_string());
            append_device_ids(args, cfg.gpu_device_ids.as_deref());
        }
        "cpu" => {
            args.push("--usecpu".to_string());
        }
        _ => {
            args.push("--usevulkan".to_string());
            append_device_ids(args, cfg.gpu_device_ids.as_deref());
        }
    }

    if backend != "cpu" {
        args.push("--gpulayers".to_string());
        args.push(cfg.gpu_layers.to_string());
    }

    if let Some(threads) = cfg.threads {
        if threads > 0 {
            args.push("--threads".to_string());
            args.push(threads.to_string());
        }
    }
    if let Some(blas_threads) = cfg.blas_threads {
        if blas_threads > 0 {
            args.push("--blasthreads".to_string());
            args.push(blas_threads.to_string());
        }
    }

    args.push("--batchsize".to_string());
    args.push(cfg.batch_size.to_string());

    args.push("--ubatchsize".to_string());
    args.push(cfg.ubatch_size.to_string());

    if cfg.autofit {
        args.push("--autofit".to_string());
        if let Some(pad) = cfg.autofit_padding {
            args.push("--autofitpadding".to_string());
            args.push(pad.to_string());
        }
    }

    if cfg.high_priority {
        args.push("--highpriority".to_string());
    }
    if cfg.no_avx2 {
        args.push("--noavx2".to_string());
    }
    if cfg.use_mmap {
        args.push("--usemmap".to_string());
    }
    if cfg.use_mlock {
        args.push("--usemlock".to_string());
    }
    if cfg.use_direct_io {
        args.push("--usedirectio".to_string());
    }
}

fn append_device_ids(args: &mut Vec<String>, raw_ids: Option<&str>) {
    if let Some(raw) = raw_ids {
        for token in raw.split(|c: char| c == ',' || c.is_whitespace()) {
            let trimmed = token.trim();
            if !trimmed.is_empty() && trimmed.chars().all(|c| c.is_ascii_digit()) {
                args.push(trimmed.to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn test_paths() -> AppPaths {
        AppPaths {
            root: PathBuf::from("."),
            caleb_exe: PathBuf::from("./CALEB.exe"),
            models_dir: PathBuf::from("./Modelos"),
            profiles_dir: PathBuf::from("./Perfis_Kcpps"),
        }
    }

    #[test]
    fn flash_attention_is_implicit_when_enabled_and_negated_when_disabled() {
        let mut cfg = LlmLaunchConfig {
            model_file: "Qwen3-4B.gguf".to_string(),
            flash_attention: true,
            ..Default::default()
        };
        let args_on = build_cli_args(&cfg, &test_paths(), false).unwrap();
        assert!(!args_on.contains(&"--noflashattention".to_string()));
        assert!(args_on.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(args_on.windows(2).any(|w| w == ["--port", "5001"]));
        assert!(args_on.contains(&"--skiplauncher".to_string()));
        assert!(args_on.contains(&"--singleinstance".to_string()));

        cfg.flash_attention = false;
        let args_off = build_cli_args(&cfg, &test_paths(), false).unwrap();
        assert!(args_off.contains(&"--noflashattention".to_string()));
    }

    #[test]
    fn router_mode_builds_admin_flags() {
        let cfg = LlmLaunchConfig {
            router_mode: true,
            base_config: Some("Qwen3_Padrao".to_string()),
            req_timeout: Some(300),
            ..Default::default()
        };
        let args = build_cli_args(&cfg, &test_paths(), false).unwrap();
        assert!(args.contains(&"--routermode".to_string()));
        assert!(args.contains(&"--admin".to_string()));
        assert!(args.windows(2).any(|w| w == ["--admindir", "./Perfis_Kcpps"]));
        assert!(args.windows(2).any(|w| w == ["--baseconfig", "./Perfis_Kcpps/Qwen3_Padrao.kcpps"]));
        assert!(args.windows(2).any(|w| w == ["--config", "./Perfis_Kcpps/Qwen3_Padrao.kcpps"]));
        assert!(args.windows(2).any(|w| w == ["--reqtimeout", "300"]));

        let cfg_nomodel = LlmLaunchConfig {
            router_mode: true,
            base_config: None,
            ..Default::default()
        };
        let args_nomodel = build_cli_args(&cfg_nomodel, &test_paths(), false).unwrap();
        assert!(args_nomodel.contains(&"--nomodel".to_string()));
    }
}
