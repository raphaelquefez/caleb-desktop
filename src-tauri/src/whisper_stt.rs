use crate::paths::AppPaths;
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use tokio::io::AsyncWriteExt;

pub const WHISPER_SAMPLE_RATE: usize = 16_000;

struct ModelGgmlSpec {
    key: &'static str,
    filename: &'static str,
    url: &'static str,
}

/// Catálogo oficial de modelos GGML quantizados do `whisper.cpp` (`ggerganov/whisper.cpp`).
/// Mantém VRAM enxuta (~181 MB no `small` Q5_1 e ~547 MB no `large-v3-turbo` Q5_0) com aceleração nativa CUDA (sm_61+).
const MODEL_SPECS: &[ModelGgmlSpec] = &[
    ModelGgmlSpec {
        key: "small",
        filename: "ggml-small-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
    },
    ModelGgmlSpec {
        key: "large-v3-turbo",
        filename: "ggml-large-v3-turbo-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
    },
];

pub fn normalize_whisper_model_key(raw: &str) -> &'static str {
    let clean = raw.trim().to_ascii_lowercase();
    for spec in MODEL_SPECS {
        if spec.key == clean {
            return spec.key;
        }
    }
    "large-v3-turbo"
}

fn spec_for_model(key: &str) -> &'static ModelGgmlSpec {
    MODEL_SPECS
        .iter()
        .find(|s| s.key == key)
        .unwrap_or(&MODEL_SPECS[1])
}

/// Garante que o modelo GGML Q8_0 esteja salvo localmente em `<Modelos>/whisper_ggml/<arquivo>.bin`.
/// Se ainda não existir, baixa automaticamente do HuggingFace (`ggerganov/whisper.cpp`) com escrita atômica.
pub async fn ensure_whisper_model_local(
    paths: &AppPaths,
    model_key: &str,
) -> Result<PathBuf, String> {
    let norm_key = normalize_whisper_model_key(model_key);
    let spec = spec_for_model(norm_key);
    let ggml_dir = paths.whisper_ggml_dir();
    std::fs::create_dir_all(&ggml_dir).map_err(|e| {
        format!(
            "Falha ao criar diretório local de modelos Whisper GGML ({}): {e}",
            ggml_dir.display()
        )
    })?;

    let dest = ggml_dir.join(spec.filename);
    if dest.is_file() {
        let size = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
        if size > 10 * 1024 * 1024 {
            return Ok(dest);
        }
    }

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(1800))
        .user_agent("caleb-desktop/1.0")
        .build()
        .map_err(|e| format!("Falha ao criar cliente HTTP para download do Whisper GGML: {e}"))?;

    download_file_atomic(&client, spec.url, &dest).await?;
    Ok(dest)
}

async fn download_file_atomic(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
) -> Result<(), String> {
    let part_path = dest.with_extension("bin.part");
    let mut resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("Falha ao baixar {url}: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "Download de {url} retornou HTTP {}",
            resp.status()
        ));
    }

    let mut file = tokio::fs::File::create(&part_path)
        .await
        .map_err(|e| format!("Falha ao criar {}: {e}", part_path.display()))?;

    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("Erro lendo stream de {url}: {e}"))?
    {
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("Erro gravando {}: {e}", part_path.display()))?;
    }
    file.flush()
        .await
        .map_err(|e| format!("Erro finalizando {}: {e}", part_path.display()))?;
    drop(file);

    if dest.exists() {
        let _ = std::fs::remove_file(dest);
    }
    std::fs::rename(&part_path, dest).map_err(|e| {
        format!(
            "Falha ao mover {} para {}: {e}",
            part_path.display(),
            dest.display()
        )
    })?;
    Ok(())
}

// ============================================================================
// FFI NATIVO PARA whisper.dll / ggml.dll (ggml-org/whisper.cpp b5907)
// ============================================================================

const WHISPER_SAMPLING_GREEDY: c_int = 0;
const GGML_LOG_LEVEL_ERROR: c_int = 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct WhisperAheads {
    n_heads: usize,
    heads: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WhisperContextParams {
    use_gpu: bool,
    flash_attn: bool,
    gpu_device: c_int,
    dtw_token_timestamps: bool,
    dtw_aheads_preset: c_int,
    dtw_n_top: c_int,
    dtw_aheads: WhisperAheads,
    dtw_mem_size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WhisperGreedyParams {
    best_of: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WhisperBeamSearchParams {
    beam_size: c_int,
    patience: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WhisperVadParams {
    threshold: f32,
    min_speech_duration_ms: c_int,
    min_silence_duration_ms: c_int,
    max_speech_duration_s: f32,
    speech_pad_ms: c_int,
    samples_overlap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WhisperFullParams {
    strategy: c_int,

    n_threads: c_int,
    n_max_text_ctx: c_int,
    offset_ms: c_int,
    duration_ms: c_int,

    translate: bool,
    no_context: bool,
    no_timestamps: bool,
    single_segment: bool,
    print_special: bool,
    print_progress: bool,
    print_realtime: bool,
    print_timestamps: bool,

    token_timestamps: bool,
    thold_pt: f32,
    thold_ptsum: f32,
    max_len: c_int,
    split_on_word: bool,
    max_tokens: c_int,

    debug_mode: bool,
    audio_ctx: c_int,

    tdrz_enable: bool,

    suppress_regex: *const c_char,

    initial_prompt: *const c_char,
    carry_initial_prompt: bool,
    prompt_tokens: *const i32,
    prompt_n_tokens: c_int,

    language: *const c_char,
    detect_language: bool,

    suppress_blank: bool,
    suppress_nst: bool,

    temperature: f32,
    max_initial_ts: f32,
    length_penalty: f32,

    temperature_inc: f32,
    entropy_thold: f32,
    logprob_thold: f32,
    no_speech_thold: f32,

    greedy: WhisperGreedyParams,
    beam_search: WhisperBeamSearchParams,

    new_segment_callback: *const c_void,
    new_segment_callback_user_data: *mut c_void,

    progress_callback: *const c_void,
    progress_callback_user_data: *mut c_void,

    encoder_begin_callback: *const c_void,
    encoder_begin_callback_user_data: *mut c_void,

    abort_callback: *const c_void,
    abort_callback_user_data: *mut c_void,

    logits_filter_callback: *const c_void,
    logits_filter_callback_user_data: *mut c_void,

    grammar_rules: *const *const c_void,
    n_grammar_rules: usize,
    i_start_rule: usize,
    grammar_penalty: f32,

    vad: bool,
    vad_model_path: *const c_char,
    vad_params: WhisperVadParams,
}

type GgmlLogCallback = unsafe extern "C" fn(level: c_int, text: *const c_char, user_data: *mut c_void);

type FnWhisperContextDefaultParamsByRef = unsafe extern "C" fn() -> *mut WhisperContextParams;
type FnWhisperFreeContextParams = unsafe extern "C" fn(*mut WhisperContextParams);
type FnWhisperInitFromFileWithParams =
    unsafe extern "C" fn(*const c_char, WhisperContextParams) -> *mut c_void;
type FnWhisperFree = unsafe extern "C" fn(*mut c_void);
type FnWhisperFullDefaultParamsByRef = unsafe extern "C" fn(c_int) -> *mut WhisperFullParams;
type FnWhisperFreeParams = unsafe extern "C" fn(*mut WhisperFullParams);
type FnWhisperFull =
    unsafe extern "C" fn(*mut c_void, WhisperFullParams, *const f32, c_int) -> c_int;
type FnWhisperFullNSegments = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnWhisperFullGetSegmentText = unsafe extern "C" fn(*mut c_void, c_int) -> *const c_char;
type FnWhisperLogSet = unsafe extern "C" fn(Option<GgmlLogCallback>, *mut c_void);
type FnWhisperPrintSystemInfo = unsafe extern "C" fn() -> *const c_char;

type FnGgmlBackendLoadAllFromPath = unsafe extern "C" fn(*const c_char);
type FnGgmlBackendDevByType = unsafe extern "C" fn(c_int) -> *const c_void;

// `enum ggml_backend_dev_type`: CPU = 0, GPU = 1, IGPU = 2, ACCEL = 3
const GGML_BACKEND_DEVICE_TYPE_GPU: c_int = 1;

struct WhisperApi {
    _ggml_lib: Option<Library>,
    _whisper_lib: Library,
    gpu_device_available: bool,
    context_default_params_by_ref: FnWhisperContextDefaultParamsByRef,
    free_context_params: FnWhisperFreeContextParams,
    init_from_file_with_params: FnWhisperInitFromFileWithParams,
    whisper_free: FnWhisperFree,
    full_default_params_by_ref: FnWhisperFullDefaultParamsByRef,
    free_params: FnWhisperFreeParams,
    whisper_full: FnWhisperFull,
    full_n_segments: FnWhisperFullNSegments,
    full_get_segment_text: FnWhisperFullGetSegmentText,
}

// A DLL `whisper.dll` é singleton de processo; seus ponteiros de função são imutáveis após carregamento.
unsafe impl Send for WhisperApi {}
unsafe impl Sync for WhisperApi {}

static WHISPER_API: OnceLock<Result<WhisperApi, String>> = OnceLock::new();
static LAST_INIT_USED_CUDA: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn whisper_log_bridge(level: c_int, text: *const c_char, _user_data: *mut c_void) {
    if text.is_null() {
        return;
    }
    if let Ok(msg) = CStr::from_ptr(text).to_str() {
        if msg.contains("using CUDA")
            || msg.contains("CUDA0")
            || msg.contains("compute buffer (CUDA")
            || msg.contains("model buffer (CUDA")
            || msg.contains("backend_init_gpu: using")
        {
            LAST_INIT_USED_CUDA.store(true, Ordering::SeqCst);
        }
        if level >= GGML_LOG_LEVEL_ERROR {
            eprintln!("[whisper.cpp] {}", msg.trim_end());
        }
    }
}

fn prepend_dir_to_path(dir: &Path) {
    let dir_str = dir.to_string_lossy().to_string();
    let current = std::env::var("PATH").unwrap_or_default();
    let already_present = current
        .split(';')
        .any(|p| p.trim().eq_ignore_ascii_case(&dir_str));
    if !already_present {
        let next = if current.is_empty() {
            dir_str
        } else {
            format!("{dir_str};{current}")
        };
        std::env::set_var("PATH", next);
    }
}

fn get_whisper_api() -> Result<&'static WhisperApi, String> {
    let res = WHISPER_API.get_or_init(|| {
        let paths = AppPaths::resolve()?;
        let runtime_dir = paths.whisper_runtime_dir();
        let whisper_dll = runtime_dir.join("whisper.dll");
        if !whisper_dll.is_file() {
            return Err(format!(
                "whisper.dll não encontrada em {}. Verifique a pasta motor_python/whisper_runtime.",
                whisper_dll.display()
            ));
        }

        // Garante que as DLLs de suporte (ggml, cublas, cudart) sejam resolvidas a partir da pasta local.
        prepend_dir_to_path(&runtime_dir);
        if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
            let cuda_bin = PathBuf::from(cuda_path).join("bin");
            if cuda_bin.is_dir() {
                prepend_dir_to_path(&cuda_bin);
            }
        }

        unsafe {
            // Carrega ggml.dll e registra dinamicamente os backends (ggml-cuda.dll + ggml-cpu-*.dll) da pasta local.
            let ggml_dll = runtime_dir.join("ggml.dll");
            let mut gpu_device_available = false;
            let ggml_lib = if ggml_dll.is_file() {
                match Library::new(&ggml_dll) {
                    Ok(lib) => {
                        if let Ok(load_all) =
                            lib.get::<FnGgmlBackendLoadAllFromPath>(b"ggml_backend_load_all_from_path\0")
                        {
                            if let Ok(c_dir) = CString::new(runtime_dir.to_string_lossy().as_bytes()) {
                                load_all(c_dir.as_ptr());
                            }
                        }
                        if let Ok(dev_by_type) =
                            lib.get::<FnGgmlBackendDevByType>(b"ggml_backend_dev_by_type\0")
                        {
                            if !dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU).is_null() {
                                gpu_device_available = true;
                            }
                        }
                        Some(lib)
                    }
                    Err(e) => {
                        eprintln!("[whisper.cpp] Aviso ao pré-carregar ggml.dll: {e}");
                        None
                    }
                }
            } else {
                None
            };

            let whisper_lib = Library::new(&whisper_dll).map_err(|e| {
                format!(
                    "Falha ao carregar {} (verifique DLLs CUDA/GGML na mesma pasta): {e}",
                    whisper_dll.display()
                )
            })?;

            if let Ok(log_set) = whisper_lib.get::<FnWhisperLogSet>(b"whisper_log_set\0") {
                log_set(Some(whisper_log_bridge), std::ptr::null_mut());
            }

            if !gpu_device_available {
                if let Ok(sys_info) =
                    whisper_lib.get::<FnWhisperPrintSystemInfo>(b"whisper_print_system_info\0")
                {
                    let ptr = sys_info();
                    if !ptr.is_null() {
                        if let Ok(s) = CStr::from_ptr(ptr).to_str() {
                            if s.contains("CUDA = 1") {
                                gpu_device_available = true;
                            }
                        }
                    }
                }
            }

            macro_rules! load_sym {
                ($name:literal, $ty:ty) => {
                    *whisper_lib
                        .get::<$ty>($name)
                        .map_err(|e| format!("Símbolo ausente em whisper.dll: {e}"))?
                };
            }

            Ok(WhisperApi {
                _ggml_lib: ggml_lib,
                gpu_device_available,
                context_default_params_by_ref: load_sym!(
                    b"whisper_context_default_params_by_ref\0",
                    FnWhisperContextDefaultParamsByRef
                ),
                free_context_params: load_sym!(
                    b"whisper_free_context_params\0",
                    FnWhisperFreeContextParams
                ),
                init_from_file_with_params: load_sym!(
                    b"whisper_init_from_file_with_params\0",
                    FnWhisperInitFromFileWithParams
                ),
                whisper_free: load_sym!(b"whisper_free\0", FnWhisperFree),
                full_default_params_by_ref: load_sym!(
                    b"whisper_full_default_params_by_ref\0",
                    FnWhisperFullDefaultParamsByRef
                ),
                free_params: load_sym!(b"whisper_free_params\0", FnWhisperFreeParams),
                whisper_full: load_sym!(b"whisper_full\0", FnWhisperFull),
                full_n_segments: load_sym!(b"whisper_full_n_segments\0", FnWhisperFullNSegments),
                full_get_segment_text: load_sym!(
                    b"whisper_full_get_segment_text\0",
                    FnWhisperFullGetSegmentText
                ),
                _whisper_lib: whisper_lib,
            })
        }
    });

    match res {
        Ok(api) => Ok(api),
        Err(msg) => Err(msg.clone()),
    }
}

// ============================================================================
// MOTOR WHISPER NATIVO (GGML Q8_0 VIA whisper.cpp)
// ============================================================================

pub struct LoadedWhisperEngine {
    pub model_key: String,
    pub requested_device: String,
    pub active_device: String, // "cuda" | "cpu"
    ctx: *mut c_void,
}

// `whisper_context` é seguro para ser movido entre threads quando acessado sob exclusão mútua
// (garantido pelo `AsyncMutex` no `WhisperWorkerManager`).
unsafe impl Send for LoadedWhisperEngine {}

impl Drop for LoadedWhisperEngine {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            if let Ok(api) = get_whisper_api() {
                unsafe {
                    (api.whisper_free)(self.ctx);
                }
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

impl LoadedWhisperEngine {
    pub fn load_from_file(
        model_path: &Path,
        model_key: &str,
        requested_device: &str,
    ) -> Result<Self, String> {
        if !model_path.is_file() {
            return Err(format!(
                "Arquivo de modelo Whisper GGML não encontrado: {}",
                model_path.display()
            ));
        }

        let api = get_whisper_api()?;
        let c_path = CString::new(model_path.to_string_lossy().as_bytes())
            .map_err(|e| format!("Caminho inválido para modelo Whisper GGML: {e}"))?;

        let want_gpu = !requested_device.trim().eq_ignore_ascii_case("cpu");

        // 1. Tenta inicializar na GPU CUDA sempre que o usuário pedir CUDA (ou auto).
        if want_gpu {
            if let Some((ctx, used_cuda)) = init_context_raw(api, &c_path, true) {
                return Ok(Self {
                    model_key: model_key.to_string(),
                    requested_device: requested_device.trim().to_ascii_lowercase(),
                    active_device: if used_cuda { "cuda" } else { "cpu" }.to_string(),
                    ctx,
                });
            }
        }

        // 2. Fallback limpo para CPU (com seleção dinâmica SSE4.2/x64, sem AVX2 obrigatório).
        let (ctx, _) = init_context_raw(api, &c_path, false).ok_or_else(|| {
            format!(
                "Falha ao inicializar modelo Whisper GGML ({}) na GPU e na CPU.",
                model_path.display()
            )
        })?;

        Ok(Self {
            model_key: model_key.to_string(),
            requested_device: requested_device.trim().to_ascii_lowercase(),
            active_device: "cpu".to_string(),
            ctx,
        })
    }

    pub fn transcribe_wav_file(&mut self, wav_path: &Path) -> Result<String, String> {
        let samples = read_wav_mono_16k(wav_path)?;
        self.transcribe_samples(&samples)
    }

    pub fn transcribe_samples(&mut self, samples: &[f32]) -> Result<String, String> {
        if samples.is_empty() {
            return Ok(String::new());
        }
        if self.ctx.is_null() {
            return Err("Contexto Whisper GGML já foi liberado.".to_string());
        }

        let api = get_whisper_api()?;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 6) as c_int)
            .unwrap_or(4);

        unsafe {
            let params_ptr = (api.full_default_params_by_ref)(WHISPER_SAMPLING_GREEDY);
            if params_ptr.is_null() {
                return Err("whisper_full_default_params_by_ref retornou nulo.".to_string());
            }

            let lang_pt = c"pt";
            {
                let p = &mut *params_ptr;
                p.n_threads = n_threads;
                p.translate = false;
                p.no_context = true;
                p.no_timestamps = true;
                p.single_segment = false;
                p.print_special = false;
                p.print_progress = false;
                p.print_realtime = false;
                p.print_timestamps = false;
                p.language = lang_pt.as_ptr();
                p.detect_language = false;
                p.suppress_blank = true;
                p.suppress_nst = true;
                p.temperature = 0.0;
                p.greedy.best_of = 1;
            }

            let params_val = *params_ptr;
            let rc = (api.whisper_full)(
                self.ctx,
                params_val,
                samples.as_ptr(),
                samples.len() as c_int,
            );
            (api.free_params)(params_ptr);

            if rc != 0 {
                return Err(format!("whisper_full falhou com código {rc}."));
            }

            let n_segments = (api.full_n_segments)(self.ctx);
            let mut out = String::new();
            for i in 0..n_segments {
                let text_ptr = (api.full_get_segment_text)(self.ctx, i);
                if text_ptr.is_null() {
                    continue;
                }
                let seg = CStr::from_ptr(text_ptr).to_string_lossy();
                let trimmed = seg.trim();
                if !trimmed.is_empty() {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(trimmed);
                }
            }
            Ok(out.trim().to_string())
        }
    }
}

fn init_context_raw(
    api: &WhisperApi,
    c_path: &CString,
    use_gpu: bool,
) -> Option<(*mut c_void, bool)> {
    LAST_INIT_USED_CUDA.store(false, Ordering::SeqCst);
    unsafe {
        let cparams_ptr = (api.context_default_params_by_ref)();
        if cparams_ptr.is_null() {
            return None;
        }
        (*cparams_ptr).use_gpu = use_gpu;
        // Flash Attention em Pascal (sm_61) pode usar kernels menos otimizados; cuBLAS FP16/FP32 padrão é rápido e estável.
        (*cparams_ptr).flash_attn = false;
        (*cparams_ptr).gpu_device = 0;
        let cparams = *cparams_ptr;
        (api.free_context_params)(cparams_ptr);

        let ctx = (api.init_from_file_with_params)(c_path.as_ptr(), cparams);
        if ctx.is_null() {
            return None;
        }
        let used_cuda = use_gpu && (LAST_INIT_USED_CUDA.load(Ordering::SeqCst) || api.gpu_device_available);
        Some((ctx, used_cuda))
    }
}

// ============================================================================
// LEITURA WAV MONO 16 kHz (PCM16 / PCM32 / FLOAT32)
// ============================================================================

pub fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>, String> {
    let data = std::fs::read(path)
        .map_err(|e| format!("Falha ao ler arquivo WAV {}: {e}", path.display()))?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("Arquivo de áudio inválido (cabeçalho RIFF/WAVE esperado).".to_string());
    }

    let mut audio_format: u16 = 1;
    let mut channels: u16 = 1;
    let mut sample_rate: u32 = 16_000;
    let mut bits_per_sample: u16 = 16;
    let mut pcm_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        let body_start = pos + 8;
        let body_end = (body_start + chunk_size).min(data.len());

        if chunk_id == b"fmt " && body_end - body_start >= 16 {
            let fmt = &data[body_start..body_end];
            audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
            channels = u16::from_le_bytes([fmt[2], fmt[3]]).max(1);
            sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]).max(1);
            bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
        } else if chunk_id == b"data" {
            pcm_slice = Some(&data[body_start..body_end]);
            break;
        }

        pos = body_end + (chunk_size % 2);
    }

    let raw_pcm = pcm_slice.ok_or_else(|| "Chunk 'data' ausente no arquivo WAV.".to_string())?;
    let ch = channels as usize;

    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            raw_pcm
                .chunks_exact(frame_bytes)
                .map(|frame| {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]);
                        sum += s as f32 / 32768.0;
                    }
                    sum / ch as f32
                })
                .collect()
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            raw_pcm
                .chunks_exact(frame_bytes)
                .map(|frame| {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let b = &frame[c * 4..c * 4 + 4];
                        sum += f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                    sum / ch as f32
                })
                .collect()
        }
        (1, 32) => {
            let frame_bytes = 4 * ch;
            raw_pcm
                .chunks_exact(frame_bytes)
                .map(|frame| {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let b = &frame[c * 4..c * 4 + 4];
                        let s = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        sum += (s as f64 / 2147483648.0) as f32;
                    }
                    sum / ch as f32
                })
                .collect()
        }
        _ => {
            return Err(format!(
                "Formato WAV não suportado (format={audio_format}, bits={bits_per_sample})."
            ))
        }
    };

    if sample_rate == WHISPER_SAMPLE_RATE as u32 || mono.is_empty() {
        return Ok(mono);
    }

    let ratio = sample_rate as f64 / WHISPER_SAMPLE_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).round() as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let i0 = src_pos.floor() as usize;
        let i1 = (i0 + 1).min(mono.len() - 1);
        let frac = (src_pos - i0 as f64) as f32;
        let s = mono[i0] * (1.0 - frac) + mono[i1] * frac;
        resampled.push(s);
    }
    Ok(resampled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_whisper_ggml_model_keys() {
        assert_eq!(normalize_whisper_model_key("small"), "small");
        assert_eq!(normalize_whisper_model_key("MEDIUM"), "large-v3-turbo");
        assert_eq!(normalize_whisper_model_key("large-v3-turbo"), "large-v3-turbo");
        assert_eq!(normalize_whisper_model_key("desconhecido"), "large-v3-turbo");
    }
}
