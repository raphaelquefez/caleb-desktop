use crate::ort_runtime::load_ort_session;
use crate::paths::AppPaths;
use base64::Engine as _;
use ort::value::Tensor;
use regex::Regex;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub const SAMPLE_RATE: u32 = 24_000;
pub const MAX_PHONEME_LENGTH: usize = 510;
pub const STYLE_ROWS: usize = 510;
pub const STYLE_DIM: usize = 256;
pub const KOKORO_DEFAULT_VOICE: &str = "pm_alex_santa";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TtsResult {
    pub audio_base64: String,
    pub mime_type: String,
    pub voice: String,
    pub speed: f32,
    pub sample_rate: u32,
    pub duration_ms: u64,
    pub elapsed_ms: u64,
    pub provider: String,
}

// ============================================================================
// VOCABULÁRIO OFICIAL DO KOKORO v1.0 (config.json)
// ============================================================================

fn kokoro_vocab() -> &'static HashMap<char, i64> {
    static VOCAB: OnceLock<HashMap<char, i64>> = OnceLock::new();
    VOCAB.get_or_init(|| {
        let pairs: &[(char, i64)] = &[
            (';', 1),
            (':', 2),
            (',', 3),
            ('.', 4),
            ('!', 5),
            ('?', 6),
            ('—', 9),
            ('…', 10),
            ('"', 11),
            ('(', 12),
            (')', 13),
            ('“', 14),
            ('”', 15),
            (' ', 16),
            ('\u{0303}', 17),
            ('ʣ', 18),
            ('ʥ', 19),
            ('ʦ', 20),
            ('ʨ', 21),
            ('ᵝ', 22),
            ('\u{AB67}', 23),
            ('A', 24),
            ('I', 25),
            ('O', 31),
            ('Q', 33),
            ('S', 35),
            ('T', 36),
            ('W', 39),
            ('Y', 41),
            ('ᵊ', 42),
            ('a', 43),
            ('b', 44),
            ('c', 45),
            ('d', 46),
            ('e', 47),
            ('f', 48),
            ('h', 50),
            ('i', 51),
            ('j', 52),
            ('k', 53),
            ('l', 54),
            ('m', 55),
            ('n', 56),
            ('o', 57),
            ('p', 58),
            ('q', 59),
            ('r', 60),
            ('s', 61),
            ('t', 62),
            ('u', 63),
            ('v', 64),
            ('w', 65),
            ('x', 66),
            ('y', 67),
            ('z', 68),
            ('ɑ', 69),
            ('ɐ', 70),
            ('ɒ', 71),
            ('æ', 72),
            ('β', 75),
            ('ɔ', 76),
            ('ɕ', 77),
            ('ç', 78),
            ('ɖ', 80),
            ('ð', 81),
            ('ʤ', 82),
            ('ə', 83),
            ('ɚ', 85),
            ('ɛ', 86),
            ('ɜ', 87),
            ('ɟ', 90),
            ('ɡ', 92),
            ('ɥ', 99),
            ('ɨ', 101),
            ('ɪ', 102),
            ('ʝ', 103),
            ('ɯ', 110),
            ('ɰ', 111),
            ('ŋ', 112),
            ('ɳ', 113),
            ('ɲ', 114),
            ('ɴ', 115),
            ('ø', 116),
            ('ɸ', 118),
            ('θ', 119),
            ('œ', 120),
            ('ɹ', 123),
            ('ɾ', 125),
            ('ɻ', 126),
            ('ʁ', 128),
            ('ɽ', 129),
            ('ʂ', 130),
            ('ʃ', 131),
            ('ʈ', 132),
            ('ʧ', 133),
            ('ʊ', 135),
            ('ʋ', 136),
            ('ʌ', 138),
            ('ɣ', 139),
            ('ɤ', 140),
            ('χ', 142),
            ('ʎ', 143),
            ('ʒ', 147),
            ('ʔ', 148),
            ('ˈ', 156),
            ('ˌ', 157),
            ('ː', 158),
            ('ʰ', 162),
            ('ʲ', 164),
            ('↓', 169),
            ('→', 171),
            ('↗', 172),
            ('↘', 173),
            ('ᵻ', 177),
        ];
        pairs.iter().copied().collect()
    })
}

pub fn normalize_voice(raw_voice: Option<&str>) -> String {
    let v = raw_voice.unwrap_or("").trim();
    if v.is_empty() {
        KOKORO_DEFAULT_VOICE.to_string()
    } else {
        v.to_string()
    }
}

pub fn normalize_speed(raw_speed: Option<f32>) -> f32 {
    match raw_speed {
        Some(v) if v.is_finite() => v.clamp(0.5, 2.0),
        _ => 1.0,
    }
}

// ============================================================================
// LEITOR NATIVO DE VOZES (.npz / .npy -> voices-v1.0.bin)
// ============================================================================

static VOICE_CACHE: OnceLock<Mutex<HashMap<String, Vec<f32>>>> = OnceLock::new();

fn load_single_voice_from_npz(voices_path: &Path, voice_name: &str) -> Result<Vec<f32>, String> {
    let cache = VOICE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(existing) = guard.get(voice_name) {
            return Ok(existing.clone());
        }
    }

    let file = File::open(voices_path).map_err(|e| {
        format!(
            "Falha ao abrir arquivo de vozes {}: {e}",
            voices_path.display()
        )
    })?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("Arquivo voices-v1.0.bin inválido (ZIP/.npz esperado): {e}"))?;

    let entry_name = format!("{voice_name}.npy");
    let target_entry = if archive.by_name(&entry_name).is_ok() {
        entry_name
    } else {
        "pm_alex.npy".to_string()
    };

    let mut npy_bytes = Vec::new();
    {
        let mut zf = archive
            .by_name(&target_entry)
            .map_err(|e| format!("Voz '{target_entry}' não encontrada em voices-v1.0.bin: {e}"))?;
        zf.read_to_end(&mut npy_bytes)
            .map_err(|e| format!("Erro ao descompactar {target_entry}: {e}"))?;
    }

    let vec = parse_npy_f32(&npy_bytes)?;
    if vec.len() < STYLE_ROWS * STYLE_DIM {
        return Err(format!(
            "Vetor de voz '{target_entry}' com tamanho inesperado: {} floats",
            vec.len()
        ));
    }

    if let Ok(mut guard) = cache.lock() {
        guard.insert(voice_name.to_string(), vec.clone());
    }
    Ok(vec)
}

pub fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 12 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("Cabeçalho .npy inválido.".to_string());
    }
    let major = bytes[6];
    let data_offset = if major == 1 {
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        10 + header_len
    } else {
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        12 + header_len
    };
    if data_offset > bytes.len() {
        return Err("Offset de dados .npy fora dos limites.".to_string());
    }
    let payload = &bytes[data_offset..];
    if payload.len() % 4 != 0 {
        return Err("Payload .npy não alinhado em 4 bytes (float32).".to_string());
    }
    let mut out = Vec::with_capacity(payload.len() / 4);
    for chunk in payload.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn resolve_voice_style_matrix(voices_path: &Path, voice: &str) -> Result<Vec<f32>, String> {
    if voice == "pm_alex_santa" {
        let alex = load_single_voice_from_npz(voices_path, "pm_alex")?;
        let santa = load_single_voice_from_npz(voices_path, "pm_santa")?;
        let len = alex.len().min(santa.len());
        let mut mixed = Vec::with_capacity(len);
        for i in 0..len {
            mixed.push(alex[i] * 0.75 + santa[i] * 0.25);
        }
        return Ok(mixed);
    }
    load_single_voice_from_npz(voices_path, voice)
}

fn style_row_for_len(voice_matrix: &[f32], token_count: usize) -> Vec<f32> {
    let row = token_count.clamp(1, STYLE_ROWS) - 1;
    let start = row * STYLE_DIM;
    voice_matrix[start..start + STYLE_DIM].to_vec()
}

// ============================================================================
// FONEMIZADOR PT-BR NATIVO VIA FFI (espeak-ng.dll + espeak-ng-data)
// ============================================================================

type FnEspeakInitialize = unsafe extern "C" fn(c_int, c_int, *const c_char, c_int) -> c_int;
type FnEspeakSetVoiceByName = unsafe extern "C" fn(*const c_char) -> c_int;
type FnEspeakTextToPhonemes =
    unsafe extern "C" fn(*mut *const c_void, c_int, c_int) -> *const c_char;

struct EspeakRuntime {
    _lib: libloading::Library,
    set_voice: FnEspeakSetVoiceByName,
    text_to_phonemes: FnEspeakTextToPhonemes,
}

// `EspeakRuntime` só é acessado sob Mutex global, pois espeak-ng usa estado global em C.
unsafe impl Send for EspeakRuntime {}

static ESPEAK_INSTANCE: OnceLock<Mutex<Option<EspeakRuntime>>> = OnceLock::new();

fn resolve_espeak_paths(kokoro_dir: &Path) -> Result<(PathBuf, Option<PathBuf>), String> {
    let local_dll = kokoro_dir.join("espeak-ng.dll");
    let local_data = kokoro_dir.join("espeak-ng-data");
    if local_dll.is_file() && local_data.is_dir() {
        return Ok((local_dll, Some(local_data)));
    }

    // Fallback para instalação global do Windows caso o usuário mova os arquivos
    let program_files = [
        PathBuf::from(r"C:\Program Files\eSpeak NG"),
        PathBuf::from(r"C:\Program Files (x86)\eSpeak NG"),
    ];
    for pf in &program_files {
        for dll_name in ["libespeak-ng.dll", "espeak-ng.dll"] {
            let candidate = pf.join(dll_name);
            if candidate.is_file() {
                let data_dir = pf.join("espeak-ng-data");
                return Ok((candidate, data_dir.is_dir().then_some(data_dir)));
            }
        }
    }

    Err(format!(
        "Biblioteca nativa espeak-ng.dll / espeak-ng-data não encontrada em {}.",
        kokoro_dir.display()
    ))
}

fn ensure_espeak_loaded(kokoro_dir: &Path) -> Result<&'static Mutex<Option<EspeakRuntime>>, String> {
    let holder = ESPEAK_INSTANCE.get_or_init(|| Mutex::new(None));
    {
        let mut guard = holder
            .lock()
            .map_err(|_| "Falha ao travar mutex do fonemizador espeak-ng.".to_string())?;
        if guard.is_none() {
            let (dll_path, data_dir) = resolve_espeak_paths(kokoro_dir)?;
            let lib = unsafe { libloading::Library::new(&dll_path) }.map_err(|e| {
                format!(
                    "Falha ao carregar biblioteca nativa {}: {e}",
                    dll_path.display()
                )
            })?;

            let init_fn: FnEspeakInitialize = unsafe {
                *lib.get::<FnEspeakInitialize>(b"espeak_Initialize\0")
                    .map_err(|e| format!("Símbolo espeak_Initialize ausente: {e}"))?
            };
            let set_voice: FnEspeakSetVoiceByName = unsafe {
                *lib.get::<FnEspeakSetVoiceByName>(b"espeak_SetVoiceByName\0")
                    .map_err(|e| format!("Símbolo espeak_SetVoiceByName ausente: {e}"))?
            };
            let text_to_phonemes: FnEspeakTextToPhonemes = unsafe {
                *lib.get::<FnEspeakTextToPhonemes>(b"espeak_TextToPhonemes\0")
                    .map_err(|e| format!("Símbolo espeak_TextToPhonemes ausente: {e}"))?
            };

            let data_cstr = match data_dir {
                Some(ref dir) => Some(
                    CString::new(dir.to_string_lossy().as_bytes())
                        .map_err(|_| "Caminho inválido para espeak-ng-data.".to_string())?,
                ),
                None => None,
            };
            let data_ptr = data_cstr
                .as_ref()
                .map_or(std::ptr::null(), |cs| cs.as_ptr());

            // 0x02 = AUDIO_OUTPUT_SYNCHRONOUS
            let sr = unsafe { init_fn(0x02, 0, data_ptr, 0) };
            if sr <= 0 {
                return Err("espeak_Initialize falhou ao inicializar espeak-ng-data.".to_string());
            }

            let mut voice_ok = false;
            for vname in ["pt-br", "roa/pt-BR", "roa\\pt-BR", "pt"] {
                if let Ok(vc) = CString::new(vname) {
                    if unsafe { set_voice(vc.as_ptr()) } == 0 {
                        voice_ok = true;
                        break;
                    }
                }
            }
            if !voice_ok {
                return Err("Falha ao selecionar voz 'pt-br' no espeak-ng.".to_string());
            }

            *guard = Some(EspeakRuntime {
                _lib: lib,
                set_voice,
                text_to_phonemes,
            });
        }
    }
    Ok(holder)
}

#[derive(Debug)]
enum TextOrPunct {
    Text(String),
    Punct(String),
}

fn is_preserved_punct(ch: char) -> bool {
    matches!(
        ch,
        ';' | ':' | ',' | '.' | '!' | '?' | '—' | '…' | '"' | '“' | '”' | '(' | ')'
    )
}

/// Separa pontuações preservando decimais como `1,5` ou `4.6` intactos para o espeak-ng.
fn split_preserving_punctuation(input: &str) -> Vec<TextOrPunct> {
    let chars: Vec<char> = input.chars().collect();
    let mut segments = Vec::new();
    let mut cur_text = String::new();
    let mut cur_punct = String::new();

    for i in 0..chars.len() {
        let ch = chars[i];
        let is_decimal_sep = (ch == ',' || ch == '.')
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit();

        if is_preserved_punct(ch) && !is_decimal_sep {
            if !cur_text.trim().is_empty() {
                segments.push(TextOrPunct::Text(cur_text.trim().to_string()));
            }
            cur_text.clear();
            cur_punct.push(ch);
        } else if !cur_punct.is_empty() && ch.is_whitespace() {
            // absorve espaços logo após pontuação
        } else {
            if !cur_punct.is_empty() {
                segments.push(TextOrPunct::Punct(cur_punct.clone()));
                cur_punct.clear();
            }
            cur_text.push(ch);
        }
    }

    if !cur_text.trim().is_empty() {
        segments.push(TextOrPunct::Text(cur_text.trim().to_string()));
    }
    if !cur_punct.is_empty() {
        segments.push(TextOrPunct::Punct(cur_punct));
    }
    segments
}

fn strip_espeak_lang_flags(raw: &str) -> String {
    static RE_FLAGS: OnceLock<Regex> = OnceLock::new();
    let re = RE_FLAGS.get_or_init(|| Regex::new(r"\([a-z]{2}(?:-[a-zA-Z]{2,4})?\)").unwrap());
    re.replace_all(raw, "").into_owned()
}

fn phonemize_pt_br(kokoro_dir: &Path, text: &str) -> Result<String, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }

    let mutex = ensure_espeak_loaded(kokoro_dir)?;
    let guard = mutex
        .lock()
        .map_err(|_| "Falha ao adquirir lock do espeak-ng.".to_string())?;
    let rt = guard
        .as_ref()
        .ok_or_else(|| "Runtime espeak-ng não inicializado.".to_string())?;

    if let Ok(vc) = CString::new("pt-br") {
        let _ = unsafe { (rt.set_voice)(vc.as_ptr()) };
    }

    let segments = split_preserving_punctuation(trimmed);
    let text_mode: c_int = 1; // UTF-8
    let phonemes_mode: c_int = ((b'_' as c_int) << 8) | 0x02; // IPA + '_'

    let mut out = String::new();
    for seg in segments {
        match seg {
            TextOrPunct::Text(span) => {
                let clean_span = span.replace('\0', " ");
                let Ok(c_text) = CString::new(clean_span) else {
                    continue;
                };
                let mut ptr: *const c_void = c_text.as_ptr().cast();
                let mut clauses = Vec::new();
                while !ptr.is_null() {
                    let next_byte = unsafe { *(ptr.cast::<u8>()) };
                    if next_byte == 0 {
                        break;
                    }
                    let res_ptr =
                        unsafe { (rt.text_to_phonemes)(&mut ptr, text_mode, phonemes_mode) };
                    if !res_ptr.is_null() {
                        let s = unsafe { CStr::from_ptr(res_ptr) }.to_string_lossy();
                        let cleaned = strip_espeak_lang_flags(&s).replace('_', "");
                        let t = cleaned.trim();
                        if !t.is_empty() {
                            clauses.push(t.to_string());
                        }
                    }
                }
                let joined = clauses.join(" ");
                if !joined.is_empty() {
                    if !out.is_empty() && !out.ends_with([' ', '(', '"', '“']) {
                        out.push(' ');
                    }
                    out.push_str(&joined);
                }
            }
            TextOrPunct::Punct(p) => {
                let starts_open = p.starts_with(['(', '“']);
                if starts_open && !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str(&p);
                if !p.ends_with(['(', '“']) {
                    out.push(' ');
                }
            }
        }
    }

    let vocab = kokoro_vocab();
    let filtered: String = out.chars().filter(|c| vocab.contains_key(c)).collect();
    let normalized = filtered.split_whitespace().collect::<Vec<_>>().join(" ");
    Ok(normalized)
}

fn tokenize_phonemes(phonemes: &str) -> Vec<i64> {
    let vocab = kokoro_vocab();
    phonemes
        .chars()
        .filter_map(|c| vocab.get(&c).copied())
        .collect()
}

// ============================================================================
// DIVISÃO BALANCEADA DE FONEMAS (<= 510 TOKENS)
// ============================================================================

fn split_phoneme_batches(phonemes: &str, max_len: usize) -> Vec<String> {
    let trimmed = phonemes.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() <= max_len {
        return vec![trimmed.to_string()];
    }

    let words: Vec<&str> = trimmed.split_whitespace().collect();
    let mut batches = Vec::new();
    let mut current = String::new();

    for w in words {
        let w_len = w.chars().count();
        if w_len > max_len {
            if !current.is_empty() {
                batches.push(current.clone());
                current.clear();
            }
            let chars: Vec<char> = w.chars().collect();
            for chunk in chars.chunks(max_len) {
                batches.push(chunk.iter().collect());
            }
            continue;
        }
        let cand_len = if current.is_empty() {
            w_len
        } else {
            current.chars().count() + 1 + w_len
        };
        if cand_len > max_len && !current.is_empty() {
            batches.push(current.clone());
            current = w.to_string();
        } else if current.is_empty() {
            current = w.to_string();
        } else {
            current.push(' ');
            current.push_str(w);
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

fn pause_after_phonemes(phonemes: &str, sentence_pause: f32, clause_pause: f32) -> f32 {
    match phonemes.trim_end().chars().last() {
        Some('.' | '!' | '?' | '…') => sentence_pause,
        Some(',' | ';' | ':') => clause_pause,
        _ => 0.0,
    }
}

// ============================================================================
// LIMPEZA DE TEXTO PT-BR E DIVISÃO SEGURA DE SENTENÇAS (<= 280 CHARS)
// ============================================================================

fn abreviacoes_nao_quebrar() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        [
            "dr", "dra", "drs", "dras", "sr", "sra", "srs", "sras", "srta", "srtas", "prof",
            "profa", "profs", "profas", "eng", "enga", "arq", "adv", "me", "ms", "phd", "ex",
            "obs", "art", "arts", "inc", "par", "pág", "pag", "págs", "pags", "p", "pp", "cap",
            "caps", "vol", "vols", "fig", "figs", "tab", "tabs", "núm", "num", "n", "no", "tel",
            "cep", "cpf", "cnpj", "rg", "ltda", "cia", "corp", "etc", "vs", "cf", "op", "cit",
            "apud", "ed", "rev", "trad", "org", "coord", "coords", "dept", "depto", "univ", "av",
            "r", "al", "rod", "km", "aprox", "ref", "esq", "dir", "máx", "max", "mín", "min",
            "seg", "hr", "hrs", "jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set",
            "out", "nov", "dez", "st", "mr", "mrs", "jr", "et", "v",
        ]
        .into_iter()
        .collect()
    })
}

fn has_alnum_pt(s: &str) -> bool {
    s.chars().any(|c| c.is_alphanumeric())
}

fn strip_think_tags(raw: &str) -> String {
    let mut text = raw.to_string();
    loop {
        let lower = text.to_ascii_lowercase();
        let Some(start) = lower.find("<think>") else {
            break;
        };
        if let Some(end_rel) = lower[start + 7..].find("</think>") {
            let end = start + 7 + end_rel + 8;
            text.replace_range(start..end, "");
        } else {
            text.truncate(start);
            break;
        }
    }
    static RE_STRAY_THINK: OnceLock<Regex> = OnceLock::new();
    let re = RE_STRAY_THINK.get_or_init(|| Regex::new(r"(?i)</?think>").unwrap());
    re.replace_all(&text, "").into_owned()
}

fn clean_markdown_table_lines(text: &str) -> String {
    static RE_TABLE_SEP: OnceLock<Regex> = OnceLock::new();
    static RE_PURE_DIV: OnceLock<Regex> = OnceLock::new();
    static RE_CELL_TRIM: OnceLock<Regex> = OnceLock::new();

    let re_sep = RE_TABLE_SEP.get_or_init(|| {
        Regex::new(r"^\|?(?:\s*:?[-=_*~]{2,}:?\s*\|)+\s*:?[-=_*~]{2,}:?\s*\|?$").unwrap()
    });
    let re_div = RE_PURE_DIV.get_or_init(|| Regex::new(r"^[\s|:\-=_*~+•·]{2,}$").unwrap());
    let re_cell =
        RE_CELL_TRIM.get_or_init(|| Regex::new(r"^[\s:\-=_*~]+|[\s:\-=_*~]+$").unwrap());

    let mut cleaned = Vec::new();
    for raw_line in text.lines() {
        let stripped = raw_line.trim();
        if stripped.is_empty() {
            cleaned.push(String::new());
            continue;
        }
        if re_sep.is_match(stripped) || re_div.is_match(stripped) {
            continue;
        }
        if stripped.matches('|').count() >= 2 {
            let mut cells = Vec::new();
            for c in stripped.trim_matches('|').split('|') {
                let cell_clean = re_cell.replace_all(c.trim(), "").into_owned();
                if !cell_clean.is_empty() && has_alnum_pt(&cell_clean) {
                    cells.push(cell_clean);
                }
            }
            if cells.is_empty() {
                cleaned.push(String::new());
            } else {
                cleaned.push(format!("{}.", cells.join(", ")));
            }
            continue;
        }
        cleaned.push(raw_line.to_string());
    }
    cleaned.join("\n")
}

/// Normaliza espaços e pontuação preservando decimais (4.6, 1,5), horas (10:30) e siglas (C.A.L.E.B.).
fn normalizar_espacos_pontuacao_paragrafo(paragrafo: &str) -> String {
    static RE_WS: OnceLock<Regex> = OnceLock::new();
    static RE_DASHES: OnceLock<Regex> = OnceLock::new();
    static RE_LEAD_BULLET: OnceLock<Regex> = OnceLock::new();
    static RE_TRAIL_BULLET: OnceLock<Regex> = OnceLock::new();
    static RE_SP_BEFORE_PUNCT: OnceLock<Regex> = OnceLock::new();
    static RE_DUP_COMMA: OnceLock<Regex> = OnceLock::new();
    static RE_AFTER_BANG: OnceLock<Regex> = OnceLock::new();
    static RE_DUP_BANG: OnceLock<Regex> = OnceLock::new();

    let re_ws = RE_WS.get_or_init(|| Regex::new(r"[ \t]+").unwrap());
    let re_dashes = RE_DASHES.get_or_init(|| Regex::new(r"[-=_*~|]{2,}").unwrap());
    let re_lead =
        RE_LEAD_BULLET.get_or_init(|| Regex::new(r"^[\s,;:\-–—•*+➔→▪▫◦‣⁃]+").unwrap());
    let re_trail =
        RE_TRAIL_BULLET.get_or_init(|| Regex::new(r"[\s,\-–—•*+➔→▪▫◦‣⁃]+$").unwrap());
    let re_sp_punct = RE_SP_BEFORE_PUNCT.get_or_init(|| Regex::new(r"\s+([,;:.!?])").unwrap());
    let re_dup_comma = RE_DUP_COMMA.get_or_init(|| Regex::new(r"([,;:])(?:\s*[,;:])+").unwrap());
    let re_after_bang =
        RE_AFTER_BANG.get_or_init(|| Regex::new(r#"([;!?])([^\s"'\)\]\}])"#).unwrap());
    let re_dup_bang = RE_DUP_BANG.get_or_init(|| Regex::new(r"([!?])(?:\s*[!?])+").unwrap());

    let mut p = re_ws.replace_all(paragrafo, " ").trim().to_string();
    if p.is_empty() {
        return String::new();
    }
    p = re_dashes.replace_all(&p, " ").into_owned();
    p = re_lead.replace_all(&p, "").into_owned();
    p = re_trail.replace_all(&p, "").into_owned();
    if p.is_empty() || !has_alnum_pt(&p) {
        return String::new();
    }

    p = re_sp_punct.replace_all(&p, "$1").into_owned();
    p = re_dup_comma.replace_all(&p, "$1").into_owned();
    p = re_after_bang.replace_all(&p, "$1 $2").into_owned();
    p = re_dup_bang.replace_all(&p, "$1").into_owned();

    // Passada segura por caracteres para `,` / `:` (preserva 1,5 e 10:30) e `.` entre frases (preserva 4.6 e C.A.L.E.B.)
    let chars: Vec<char> = p.chars().collect();
    let mut fixed = String::with_capacity(p.len() + 8);
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        // Colapsa pontos repetidos ".." -> "." quando não precedido por padrão de sigla "X."
        if ch == '.' && i + 1 < chars.len() && chars[i + 1] == '.' {
            fixed.push('.');
            while i + 1 < chars.len() && chars[i + 1] == '.' {
                i += 1;
            }
            i += 1;
            continue;
        }

        fixed.push(ch);

        if (ch == ',' || ch == ':') && i + 1 < chars.len() {
            let next = chars[i + 1];
            if !next.is_ascii_digit()
                && !next.is_whitespace()
                && !matches!(next, '"' | '\'' | ')' | ']' | '}')
            {
                fixed.push(' ');
            }
        } else if ch == '.' && i >= 2 && i + 1 < chars.len() {
            let prev1 = chars[i - 1];
            let prev2 = chars[i - 2];
            let next = chars[i + 1];
            if prev1.is_lowercase() && prev2.is_lowercase() && next.is_uppercase() {
                fixed.push(' ');
            }
        }
        i += 1;
    }

    let out = re_ws.replace_all(&fixed, " ").trim().to_string();
    if has_alnum_pt(&out) {
        out
    } else {
        String::new()
    }
}

pub fn limpar_paragrafos_para_fala(texto: &str) -> Vec<String> {
    if texto.trim().is_empty() {
        return Vec::new();
    }

    static RE_BR_HR: OnceLock<Regex> = OnceLock::new();
    static RE_HTML: OnceLock<Regex> = OnceLock::new();
    static RE_FENCE: OnceLock<Regex> = OnceLock::new();
    static RE_DIV_LINE: OnceLock<Regex> = OnceLock::new();
    static RE_MD_IMG: OnceLock<Regex> = OnceLock::new();
    static RE_MD_LINK: OnceLock<Regex> = OnceLock::new();
    static RE_URL_HTTP: OnceLock<Regex> = OnceLock::new();
    static RE_URL_FILE: OnceLock<Regex> = OnceLock::new();
    static RE_URL_WWW: OnceLock<Regex> = OnceLock::new();
    static RE_HEADING: OnceLock<Regex> = OnceLock::new();
    static RE_QUOTE: OnceLock<Regex> = OnceLock::new();
    static RE_BULLET: OnceLock<Regex> = OnceLock::new();
    static RE_INLINE_BULLET: OnceLock<Regex> = OnceLock::new();
    static RE_MULTI_SYM: OnceLock<Regex> = OnceLock::new();
    static RE_MD_INLINE: OnceLock<Regex> = OnceLock::new();
    static RE_ELLIPSIS: OnceLock<Regex> = OnceLock::new();
    static RE_EMOJI: OnceLock<Regex> = OnceLock::new();

    let mut t = strip_think_tags(texto);
    t = RE_BR_HR
        .get_or_init(|| Regex::new(r"(?i)<(?:br|hr)\s*/?>").unwrap())
        .replace_all(&t, "\n")
        .into_owned();
    t = RE_HTML
        .get_or_init(|| Regex::new(r"</?[a-zA-Z][^>\n]*>").unwrap())
        .replace_all(&t, " ")
        .into_owned();

    t = t.replace("\r\n", "\n").replace('\r', "\n");

    t = RE_FENCE
        .get_or_init(|| Regex::new(r"```[^\n]*\n?").unwrap())
        .replace_all(&t, "\n")
        .into_owned();
    t = t.replace("```", "\n");

    t = RE_DIV_LINE
        .get_or_init(|| Regex::new(r"(?m)^\s*(?:[-=_*~|]\s*){2,}$").unwrap())
        .replace_all(&t, "\n")
        .into_owned();

    t = RE_MD_IMG
        .get_or_init(|| Regex::new(r"!\[([^\]]*)\]\([^\)]+\)").unwrap())
        .replace_all(&t, "$1")
        .into_owned();
    t = RE_MD_LINK
        .get_or_init(|| Regex::new(r"\[([^\]]+)\]\([^\)]+\)").unwrap())
        .replace_all(&t, "$1")
        .into_owned();

    t = RE_URL_HTTP
        .get_or_init(|| Regex::new(r#"https?://[^\s\)\]>\"']+"#).unwrap())
        .replace_all(&t, "")
        .into_owned();
    t = RE_URL_FILE
        .get_or_init(|| Regex::new(r#"file:///[^\s\)\]>\"']+"#).unwrap())
        .replace_all(&t, "")
        .into_owned();
    t = RE_URL_WWW
        .get_or_init(|| Regex::new(r#"\bwww\.[^\s\)\]>\"']+"#).unwrap())
        .replace_all(&t, "")
        .into_owned();

    t = clean_markdown_table_lines(&t);

    t = RE_HEADING
        .get_or_init(|| Regex::new(r"(?m)^\s{0,3}#{1,6}\s*").unwrap())
        .replace_all(&t, "")
        .into_owned();
    t = RE_QUOTE
        .get_or_init(|| Regex::new(r"(?m)^\s{0,3}>\s*").unwrap())
        .replace_all(&t, "")
        .into_owned();
    t = RE_BULLET
        .get_or_init(|| Regex::new(r"(?m)^\s*[-*•+➔→▪▫◦‣⁃]+\s*").unwrap())
        .replace_all(&t, "")
        .into_owned();
    t = RE_INLINE_BULLET
        .get_or_init(|| Regex::new(r"\s[-*•+]\s+").unwrap())
        .replace_all(&t, ", ")
        .into_owned();
    t = RE_MULTI_SYM
        .get_or_init(|| Regex::new(r"[-=_*~|]{2,}").unwrap())
        .replace_all(&t, " ")
        .into_owned();
    t = RE_MD_INLINE
        .get_or_init(|| Regex::new(r"[`\*#~|]+").unwrap())
        .replace_all(&t, "")
        .into_owned();

    // Remove underscores que não estejam entre caracteres alfanuméricos
    t = strip_non_word_underscores(&t);

    for (src, dst) in [
        ("“", "\""),
        ("”", "\""),
        ("‘", "'"),
        ("’", "'"),
        ("\u{00a0}", " "),
        ("➔", ", "),
        ("→", ", "),
        ("←", ", "),
        ("•", ", "),
        ("·", ", "),
        ("—", ", "),
        ("–", ", "),
    ] {
        t = t.replace(src, dst);
    }

    t = RE_ELLIPSIS
        .get_or_init(|| Regex::new(r"\.{3,}").unwrap())
        .replace_all(&t, ", ")
        .into_owned();
    t = t.replace(" - ", ", ");
    t = RE_EMOJI
        .get_or_init(|| {
            Regex::new(r"[\x{2600}-\x{27BF}\x{1F000}-\x{1FAFF}\x{FE00}-\x{FE0F}\x{20E3}\x{200B}-\x{200D}]")
                .unwrap()
        })
        .replace_all(&t, "")
        .into_owned();

    let mut paragrafos = Vec::new();
    for raw_par in t.split('\n') {
        let cleaned = normalizar_espacos_pontuacao_paragrafo(raw_par);
        if !cleaned.is_empty() && has_alnum_pt(&cleaned) {
            paragrafos.push(cleaned);
        }
    }
    paragrafos
}

fn strip_non_word_underscores(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '_' {
            let start = i;
            while i < chars.len() && chars[i] == '_' {
                i += 1;
            }
            let prev_word = start > 0 && chars[start - 1].is_alphanumeric();
            let next_word = i < chars.len() && chars[i].is_alphanumeric();
            if prev_word && next_word && (i - start) == 1 {
                out.push('_');
            } else {
                out.push(' ');
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn eh_ponto_abreviacao_ou_sigla(chars: &[char], dot_idx: usize) -> bool {
    if dot_idx + 1 < chars.len() && chars[dot_idx + 1].is_ascii_digit() {
        return true;
    }

    // Extrai token antes do ponto
    let mut start = dot_idx;
    while start > 0 {
        let prev = chars[start - 1];
        if prev.is_whitespace() || matches!(prev, '"' | '\'' | '“' | '‘' | '(' | '[' | '{') {
            break;
        }
        start -= 1;
    }
    if start == dot_idx {
        return false;
    }

    let token: String = chars[start..dot_idx].iter().collect();
    let token_with_dot = format!("{token}.");

    // Sigla com múltiplos pontos (ex.: C.A.L.E.B., E.U.A., p.ex.)
    static RE_ACRONYM: OnceLock<Regex> = OnceLock::new();
    if RE_ACRONYM
        .get_or_init(|| Regex::new(r"(?:[A-Za-zÀ-ÿ]\.){2,}$").unwrap())
        .is_match(&token_with_dot)
    {
        return true;
    }

    // Inicial única maiúscula (ex.: J. Silva)
    let token_chars: Vec<char> = token.chars().collect();
    if token_chars.len() == 1 && token_chars[0].is_uppercase() {
        return true;
    }

    // Item numerado curto (ex.: 1. Introdução)
    if (1..=3).contains(&token_chars.len()) && token_chars.iter().all(|c| c.is_ascii_digit()) {
        return true;
    }

    // Última palavra alfabética do token contra lista de abreviações PT-BR
    let last_word: String = token
        .chars()
        .rev()
        .take_while(|c| c.is_alphabetic())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if !last_word.is_empty()
        && abreviacoes_nao_quebrar().contains(last_word.to_lowercase().as_str())
    {
        return true;
    }

    false
}

pub fn dividir_sentencas_seguro(paragrafo: &str) -> Vec<String> {
    let texto = paragrafo.trim();
    if texto.is_empty() {
        return Vec::new();
    }

    let chars: Vec<char> = texto.chars().collect();
    let n = chars.len();
    let mut sentencas = Vec::new();
    let mut start_idx = 0usize;
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        if matches!(ch, '.' | '!' | '?' | ';') {
            let mut j = i;
            while j + 1 < n && matches!(chars[j + 1], '.' | '!' | '?' | ';') {
                j += 1;
            }
            while j + 1 < n && matches!(chars[j + 1], '"' | '\'' | '”' | '’' | ')' | ']' | '}')
            {
                j += 1;
            }

            let is_boundary = j + 1 >= n || chars[j + 1].is_whitespace();
            if is_boundary {
                if ch == '.' && eh_ponto_abreviacao_ou_sigla(&chars, i) {
                    i = j + 1;
                    continue;
                }
                let sent: String = chars[start_idx..=j].iter().collect();
                let sent_trim = sent.trim();
                if !sent_trim.is_empty() && has_alnum_pt(sent_trim) {
                    sentencas.push(sent_trim.to_string());
                }
                let mut k = j + 1;
                while k < n && chars[k].is_whitespace() {
                    k += 1;
                }
                start_idx = k;
                i = k;
                continue;
            }
        }
        i += 1;
    }

    if start_idx < n {
        let tail: String = chars[start_idx..].iter().collect();
        let tail_trim = tail.trim();
        if !tail_trim.is_empty() && has_alnum_pt(tail_trim) {
            sentencas.push(tail_trim.to_string());
        }
    }
    sentencas
}

fn split_clauses_safe(sentenca: &str) -> Vec<String> {
    let chars: Vec<char> = sentenca.chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        if matches!(chars[i], ';' | ':' | ',') && i + 1 < chars.len() && chars[i + 1].is_whitespace()
        {
            let seg: String = chars[start..=i].iter().collect();
            let trimmed = seg.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            i += 1;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            start = i;
            continue;
        }
        i += 1;
    }
    if start < chars.len() {
        let tail: String = chars[start..].iter().collect();
        let trimmed = tail.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn quebrar_sentenca_gigante_fallback(sentenca: &str, max_chars: usize) -> Vec<String> {
    let clausulas = split_clauses_safe(sentenca);
    let mut segmentos = Vec::new();
    let mut buffer = String::new();

    for clausula in clausulas {
        if !has_alnum_pt(&clausula) {
            continue;
        }
        let c_len = clausula.chars().count();
        if c_len <= max_chars {
            let b_len = buffer.chars().count();
            if buffer.is_empty() {
                buffer = clausula;
            } else if b_len + 1 + c_len <= max_chars {
                buffer.push(' ');
                buffer.push_str(&clausula);
            } else {
                segmentos.push(buffer);
                buffer = clausula;
            }
            continue;
        }

        if !buffer.is_empty() {
            segmentos.push(buffer.clone());
            buffer.clear();
        }

        let mut temp = String::new();
        for palavra in clausula.split_whitespace() {
            let p_len = palavra.chars().count();
            if p_len > max_chars {
                if !temp.is_empty() {
                    segmentos.push(temp.clone());
                    temp.clear();
                }
                let p_chars: Vec<char> = palavra.chars().collect();
                for fatia in p_chars.chunks(max_chars) {
                    let s: String = fatia.iter().collect();
                    if has_alnum_pt(&s) {
                        segmentos.push(s);
                    }
                }
                continue;
            }
            let t_len = temp.chars().count();
            if temp.is_empty() {
                temp = palavra.to_string();
            } else if t_len + 1 + p_len <= max_chars {
                temp.push(' ');
                temp.push_str(palavra);
            } else {
                if has_alnum_pt(&temp) {
                    segmentos.push(temp);
                }
                temp = palavra.to_string();
            }
        }
        if !temp.is_empty() && has_alnum_pt(&temp) {
            segmentos.push(temp);
        }
    }

    if !buffer.is_empty() && has_alnum_pt(&buffer) {
        segmentos.push(buffer);
    }
    segmentos
}

pub fn agrupar_blocos_por_paragrafo(
    texto: &str,
    max_chars: usize,
    hard_max_chars: usize,
) -> Vec<Vec<String>> {
    let limit = max_chars.min(hard_max_chars);
    let paragrafos = limpar_paragrafos_para_fala(texto);
    let mut resultado = Vec::new();

    for par in paragrafos {
        let sentencas = dividir_sentencas_seguro(&par);
        if sentencas.is_empty() {
            continue;
        }
        let mut blocos_par = Vec::new();
        let mut buffer = String::new();

        for sent in sentencas {
            let s_len = sent.chars().count();
            if s_len > limit {
                if !buffer.is_empty() {
                    blocos_par.push(buffer.clone());
                    buffer.clear();
                }
                for seg in quebrar_sentenca_gigante_fallback(&sent, limit) {
                    let seg_len = seg.chars().count();
                    let b_len = buffer.chars().count();
                    if buffer.is_empty() {
                        buffer = seg;
                    } else if b_len + 1 + seg_len <= limit {
                        buffer.push(' ');
                        buffer.push_str(&seg);
                    } else {
                        blocos_par.push(buffer);
                        buffer = seg;
                    }
                }
                continue;
            }

            let b_len = buffer.chars().count();
            if buffer.is_empty() {
                buffer = sent;
            } else if b_len + 1 + s_len <= limit {
                buffer.push(' ');
                buffer.push_str(&sent);
            } else {
                blocos_par.push(buffer);
                buffer = sent;
            }
        }

        if !buffer.is_empty() && has_alnum_pt(&buffer) {
            blocos_par.push(buffer);
        }
        if !blocos_par.is_empty() {
            resultado.push(blocos_par);
        }
    }
    resultado
}

// ============================================================================
// PÓS-PROCESSAMENTO DE ÁUDIO E CODIFICAÇÃO WAV 24kHz PCM16
// ============================================================================

/// Trim de silêncio por energia RMS em janelas (equivalente ao `librosa.effects.trim(..., top_db=60)`).
fn trim_rms_60db(samples: &[f32]) -> &[f32] {
    const FRAME_LEN: usize = 2048;
    const HOP_LEN: usize = 512;
    if samples.is_empty() {
        return samples;
    }
    let pad = FRAME_LEN / 2;
    let padded_len = samples.len() + 2 * pad;
    let n_frames = (padded_len - FRAME_LEN) / HOP_LEN + 1;

    let mut rms_vals = Vec::with_capacity(n_frames);
    let mut max_rms = 0.0f32;

    for f in 0..n_frames {
        let start = f * HOP_LEN;
        let mut sum_sq = 0.0f32;
        for j in 0..FRAME_LEN {
            let idx = start + j;
            let val = if idx < pad || idx >= pad + samples.len() {
                0.0
            } else {
                samples[idx - pad]
            };
            sum_sq += val * val;
        }
        let r = (sum_sq / FRAME_LEN as f32).sqrt();
        if r > max_rms {
            max_rms = r;
        }
        rms_vals.push(r);
    }

    if max_rms <= 1e-5 {
        return &[];
    }
    // -60 dB em amplitude equivale a 10^(-60/20) = 0.001 * max_rms
    let threshold = (max_rms * 1e-3).max(1e-5);
    let first = rms_vals.iter().position(|&r| r > threshold);
    let last = rms_vals.iter().rposition(|&r| r > threshold);

    match (first, last) {
        (Some(f0), Some(f1)) => {
            let s = (f0 * HOP_LEN).min(samples.len());
            let e = ((f1 + 1) * HOP_LEN).min(samples.len());
            if s < e {
                &samples[s..e]
            } else {
                &[]
            }
        }
        _ => &[],
    }
}

fn pos_processar_bloco_audio(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    const MAX_EDGE_SILENCE_MS: f32 = 150.0;
    const KEEP_EDGE_MS: f32 = 35.0;
    const FADE_MS: f32 = 10.0;
    const SILENCE_THRESHOLD: f32 = 0.003;

    if samples.is_empty() {
        return Vec::new();
    }

    let first_active = samples.iter().position(|s| s.abs() > SILENCE_THRESHOLD);
    let last_active = samples.iter().rposition(|s| s.abs() > SILENCE_THRESHOLD);
    let (Some(first), Some(last)) = (first_active, last_active) else {
        return Vec::new();
    };

    let max_edge = ((sample_rate as f32) * (MAX_EDGE_SILENCE_MS / 1000.0)) as usize;
    let keep_edge = ((sample_rate as f32) * (KEEP_EDGE_MS / 1000.0)) as usize;

    let start_idx = if first > max_edge {
        first.saturating_sub(keep_edge)
    } else {
        0
    };
    let trailing = samples.len().saturating_sub(1 + last);
    let end_idx = if trailing > max_edge {
        (last + 1 + keep_edge).min(samples.len())
    } else {
        samples.len()
    };

    let mut trimmed = samples[start_idx..end_idx].to_vec();
    if trimmed.is_empty() {
        return trimmed;
    }

    let fade_samples = (((sample_rate as f32) * (FADE_MS / 1000.0)) as usize).min(trimmed.len() / 4);
    if fade_samples > 1 {
        let n = trimmed.len();
        let denom = (fade_samples - 1) as f32;
        for k in 0..fade_samples {
            let gain_in = k as f32 / denom;
            let gain_out = 1.0 - gain_in;
            trimmed[k] *= gain_in;
            trimmed[n - fade_samples + k] *= gain_out;
        }
    }
    trimmed
}

fn encode_f32_mono_wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_size = (samples.len() * 2) as u32;
    let riff_size = 36 + data_size;
    let byte_rate = sample_rate * 2;
    let mut out = Vec::with_capacity(44 + data_size as usize);

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());

    for &s in samples {
        let pcm = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    out
}

// ============================================================================
// INFERÊNCIA KOKORO ONNX EM RUST PURO (VIA ORT)
// ============================================================================

fn infer_kokoro_chunk(
    session: &mut ort::session::Session,
    tokens_input_name: &str,
    kokoro_dir: &Path,
    chunk_text: &str,
    voice_matrix: &[f32],
    speed: f32,
) -> Result<Vec<f32>, String> {
    let phonemes = phonemize_pt_br(kokoro_dir, chunk_text)?;
    if phonemes.is_empty() {
        return Ok(Vec::new());
    }

    let batches = split_phoneme_batches(&phonemes, MAX_PHONEME_LENGTH);
    let mut chunk_audio = Vec::new();

    for (idx, ph_batch) in batches.iter().enumerate() {
        let mut tokens = tokenize_phonemes(ph_batch);
        if tokens.is_empty() {
            continue;
        }
        if tokens.len() > MAX_PHONEME_LENGTH {
            tokens.truncate(MAX_PHONEME_LENGTH);
        }

        let style_vec = style_row_for_len(voice_matrix, tokens.len());
        let mut padded_tokens = Vec::with_capacity(tokens.len() + 2);
        padded_tokens.push(0i64);
        padded_tokens.extend_from_slice(&tokens);
        padded_tokens.push(0i64);

        let seq_len = padded_tokens.len();
        let tok_tensor = Tensor::from_array(([1usize, seq_len], padded_tokens))
            .map_err(|e| format!("Erro criando tensor de tokens Kokoro: {e}"))?;
        let style_tensor = Tensor::from_array(([1usize, STYLE_DIM], style_vec))
            .map_err(|e| format!("Erro criando tensor style Kokoro: {e}"))?;
        let speed_tensor = Tensor::from_array(([1usize], vec![speed]))
            .map_err(|e| format!("Erro criando tensor speed Kokoro: {e}"))?;

        let outputs = session
            .run(ort::inputs![
                tokens_input_name => tok_tensor,
                "style" => style_tensor,
                "speed" => speed_tensor,
            ])
            .map_err(|e| format!("Erro na inferência ONNX do Kokoro TTS: {e}"))?;

        let (_, raw_audio) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Erro extraindo áudio float32 do Kokoro: {e}"))?;

        let trimmed = trim_rms_60db(raw_audio);
        chunk_audio.extend_from_slice(trimmed);

        if idx + 1 < batches.len() {
            let pause_sec = pause_after_phonemes(ph_batch, 0.25, 0.10);
            if pause_sec > 0.0 {
                let silence_len = (pause_sec * SAMPLE_RATE as f32) as usize;
                chunk_audio.resize(chunk_audio.len() + silence_len, 0.0);
            }
        }
    }

    Ok(pos_processar_bloco_audio(&chunk_audio, SAMPLE_RATE))
}

/// Sintetiza fala em português usando `kokoro-v1.0.onnx` + `voices-v1.0.bin` via `ort` em Rust nativo.
/// A sessão ONNX é liberada ao final da síntese para manter uso zero de VRAM em repouso.
pub async fn synthesize_kokoro_oneshot(
    text: &str,
    voice: &str,
    speed: f32,
    device: &str,
    precision: &str,
) -> Result<TtsResult, String> {
    let trimmed = text.trim().to_string();
    if trimmed.is_empty() {
        return Err("Texto vazio para síntese de voz.".to_string());
    }

    let voice_norm = normalize_voice(Some(voice));
    let speed_norm = normalize_speed(Some(speed));
    let device_norm = device.trim().to_ascii_lowercase();
    let precision_norm = if precision.trim().eq_ignore_ascii_case("fp32") {
        "fp32".to_string()
    } else {
        "fp16".to_string()
    };

    tokio::task::spawn_blocking(move || {
        let paths = AppPaths::resolve()?;
        let kokoro_dir = paths.kokoro_dir();
        let model_path = paths.kokoro_model_path_for(&precision_norm);
        let voices_path = kokoro_dir.join("voices-v1.0.bin");

        if !model_path.is_file() || !voices_path.is_file() {
            return Err(format!(
                "Arquivos do Kokoro TTS ausentes em {} (esperado kokoro-v1.0.fp16.onnx/kokoro-v1.0.onnx e voices-v1.0.bin).",
                kokoro_dir.display()
            ));
        }

        let blocos_por_par = agrupar_blocos_por_paragrafo(&trimmed, 280, 300);
        if blocos_por_par.is_empty() {
            return Err("Nenhum trecho falável encontrado após limpeza do texto.".to_string());
        }

        let started = Instant::now();
        let voice_matrix = resolve_voice_style_matrix(&voices_path, &voice_norm)?;
        let (mut session, active_provider) = load_ort_session(&model_path, &device_norm, 4)?;

        let tokens_input_name = session
            .inputs()
            .iter()
            .find(|inp| inp.name() == "input_ids")
            .map(|_| "input_ids".to_string())
            .unwrap_or_else(|| "tokens".to_string());

        let pause_block_samples = (0.18f32 * SAMPLE_RATE as f32) as usize;
        let pause_paragraph_samples = (0.35f32 * SAMPLE_RATE as f32) as usize;

        let mut valid_paragraphs: Vec<Vec<Vec<f32>>> = Vec::new();
        for par_blocos in &blocos_por_par {
            let mut par_audios = Vec::new();
            for chunk in par_blocos {
                let processed = infer_kokoro_chunk(
                    &mut session,
                    &tokens_input_name,
                    &kokoro_dir,
                    chunk,
                    &voice_matrix,
                    speed_norm,
                )?;
                if !processed.is_empty() {
                    par_audios.push(processed);
                }
            }
            if !par_audios.is_empty() {
                valid_paragraphs.push(par_audios);
            }
        }

        // Libera a sessão ORT imediatamente antes de codificar Base64
        drop(session);

        if valid_paragraphs.is_empty() {
            return Err("Kokoro TTS não gerou amostras de áudio para o texto informado.".to_string());
        }

        let mut final_samples: Vec<f32> = Vec::new();
        for (p_idx, par_segs) in valid_paragraphs.iter().enumerate() {
            for (b_idx, seg) in par_segs.iter().enumerate() {
                final_samples.extend_from_slice(seg);
                if b_idx + 1 < par_segs.len() {
                    final_samples.resize(final_samples.len() + pause_block_samples, 0.0);
                }
            }
            if p_idx + 1 < valid_paragraphs.len() {
                final_samples.resize(final_samples.len() + pause_paragraph_samples, 0.0);
            }
        }

        let duration_ms = ((final_samples.len() as u64) * 1000) / SAMPLE_RATE as u64;
        let wav_bytes = encode_f32_mono_wav_bytes(&final_samples, SAMPLE_RATE);
        let audio_base64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
        let elapsed_ms = started.elapsed().as_millis() as u64;

        Ok(TtsResult {
            audio_base64,
            mime_type: "audio/wav".to_string(),
            voice: voice_norm,
            speed: speed_norm,
            sample_rate: SAMPLE_RATE,
            duration_ms,
            elapsed_ms,
            provider: active_provider.as_provider_name().to_string(),
        })
    })
    .await
    .map_err(|e| format!("Falha na tarefa nativa Kokoro TTS: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_ptbr_sentences_preserving_caleb_and_decimals() {
        let text = "<think>ignorar</think>**Olá**, mundo! Eu sou o C.A.L.E.B. versão 1,5 operando às 10:30. Dr. Silva aprovou.";
        let blocos = agrupar_blocos_por_paragrafo(text, 280, 300);
        assert_eq!(blocos.len(), 1);
        let joined = blocos[0].join(" ");
        assert!(!joined.contains("ignorar"));
        assert!(joined.contains("C.A.L.E.B."));
        assert!(joined.contains("1,5"));
        assert!(joined.contains("10:30"));

        let sents = dividir_sentencas_seguro("Eu sou o C.A.L.E.B. versão 4.6. Segunda frase!");
        assert_eq!(sents.len(), 2);
        assert_eq!(sents[0], "Eu sou o C.A.L.E.B. versão 4.6.");
        assert_eq!(sents[1], "Segunda frase!");
    }
}
