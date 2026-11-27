use crate::paths::AppPaths;
use ort::{
    environment::Environment,
    ep::{self, ArenaExtendStrategy},
    session::{builder::GraphOptimizationLevel, Session},
};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn locate_onnxruntime_dll() -> Result<PathBuf, String> {
    if let Ok(custom) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(custom.trim());
        if p.is_file() {
            return Ok(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let beside_exe = exe_dir.join("onnxruntime.dll");
            if beside_exe.is_file() {
                return Ok(beside_exe);
            }
        }
    }

    let paths = AppPaths::resolve()?;
    let candidates = [
        paths.kokoro_dir().join("onnxruntime.dll"),
        paths.motor_python_dir().join("onnxruntime.dll"),
        paths.root.join("onnxruntime.dll"),
    ];
    for cand in candidates {
        if cand.is_file() {
            return Ok(cand);
        }
    }

    Err(
        "Biblioteca nativa onnxruntime.dll não encontrada na pasta do projeto (motor_python/onnxruntime.dll)."
            .to_string(),
    )
}

fn prepend_dir_to_path(dir: &Path) {
    let dir_str = dir.to_string_lossy();
    let current = std::env::var("PATH").unwrap_or_default();
    if !current
        .split(';')
        .any(|entry| entry.eq_ignore_ascii_case(&dir_str))
    {
        let updated = format!("{dir_str};{current}");
        // Executado uma única vez dentro do OnceLock antes de carregar o runtime ONNX
        unsafe {
            std::env::set_var("PATH", updated);
        }
    }
}

/// Retorna o `Environment` global do ONNX Runtime carregado dinamicamente da `onnxruntime.dll`
/// multi-arquitetura (compatível com CPUs sem AVX2 e com suporte a CUDAExecutionProvider).
pub fn get_ort_env() -> Result<&'static Environment, String> {
    ORT_ENV
        .get_or_init(|| {
            let dll_path = locate_onnxruntime_dll()?;
            if let Some(dll_dir) = dll_path.parent() {
                prepend_dir_to_path(dll_dir);
            }

            let builder = ort::init_from(&dll_path).map_err(|e| {
                format!(
                    "Falha ao carregar biblioteca dinâmica ONNX Runtime ({}): {e}",
                    dll_path.display()
                )
            })?;

            builder
                .with_name("caleb-desktop")
                .build()
                .map_err(|e| format!("Falha ao inicializar ambiente ONNX Runtime: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveOrtProvider {
    Cuda,
    Cpu,
}

impl ActiveOrtProvider {
    pub fn as_provider_name(self) -> &'static str {
        match self {
            Self::Cuda => "CUDAExecutionProvider",
            Self::Cpu => "CPUExecutionProvider",
        }
    }

    #[allow(dead_code)]
    pub fn as_device_key(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
        }
    }
}

/// Carrega um modelo `.onnx` no ONNX Runtime.
/// Quando `requested_device` é `"cuda"` ou `"auto"`, tenta primeiro `CUDAExecutionProvider`
/// e faz fallback automático e seguro para `CPUExecutionProvider` caso CUDA/cuDNN não estejam disponíveis.
pub fn load_ort_session(
    model_path: &Path,
    requested_device: &str,
    intra_threads: usize,
) -> Result<(Session, ActiveOrtProvider), String> {
    if !model_path.is_file() {
        return Err(format!(
            "Modelo ONNX não encontrado em {}",
            model_path.display()
        ));
    }

    let env = get_ort_env()?;
    let norm_dev = requested_device.trim().to_ascii_lowercase();
    let wants_cuda = norm_dev == "cuda" || norm_dev == "auto";
    let is_fp16_model = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase().contains("fp16"))
        .unwrap_or(false);
    let opt_level = if is_fp16_model {
        GraphOptimizationLevel::Level1
    } else {
        GraphOptimizationLevel::All
    };

    if wants_cuda {
        match try_commit_cuda(env, model_path, intra_threads, opt_level) {
            Ok(session) => return Ok((session, ActiveOrtProvider::Cuda)),
            Err(cuda_err) => {
                eprintln!(
                    "[CALEB][ORT] CUDA indisponível para '{}' ({cuda_err}); usando CPUExecutionProvider.",
                    model_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model.onnx")
                );
            }
        }
    }

    let session = Session::builder(env)
        .map_err(|e| format!("Falha ao criar SessionBuilder ORT: {e}"))?
        .with_optimization_level(opt_level)
        .unwrap_or_else(|e| e.recover())
        .with_intra_threads(intra_threads.max(1))
        .unwrap_or_else(|e| e.recover())
        .commit_from_file(model_path)
        .map_err(|e| {
            format!(
                "Falha ao carregar modelo ONNX ({}) na CPU: {e}",
                model_path.display()
            )
        })?;

    Ok((session, ActiveOrtProvider::Cpu))
}

fn try_commit_cuda(
    env: &Environment,
    model_path: &Path,
    intra_threads: usize,
    opt_level: GraphOptimizationLevel,
) -> Result<Session, String> {
    let cuda_ep = ep::CUDA::default()
        .with_device_id(0)
        .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
        .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
        .build()
        .error_on_failure();

    let mut builder = Session::builder(env)
        .map_err(|e| format!("SessionBuilder erro: {e}"))?
        .with_optimization_level(opt_level)
        .unwrap_or_else(|e| e.recover())
        .with_intra_threads(intra_threads.max(1))
        .unwrap_or_else(|e| e.recover())
        .with_execution_providers([cuda_ep])
        .map_err(|e| format!("Registro CUDA EP falhou: {e}"))?;

    builder
        .commit_from_file(model_path)
        .map_err(|e| format!("Commit CUDA EP falhou: {e}"))
}
