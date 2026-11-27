use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
pub const MIN_AUDIO_SEC: f32 = 0.22;
pub const MAX_RECORDING_SEC: f32 = 90.0;
pub const EDIT_MIN_SPEECH_SEC: f32 = 0.45;
pub const EDIT_SILENCE_STOP_SEC: f32 = 2.8;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioInputDevice {
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone)]
pub struct RecordedWav {
    pub path: PathBuf,
    pub duration_sec: f32,
}

pub fn list_input_devices() -> Vec<AudioInputDevice> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.name().ok())
        .unwrap_or_default();

    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };

    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for dev in devices {
        if let Ok(name) = dev.name() {
            let trimmed = name.trim().to_string();
            if trimmed.is_empty() || !seen.insert(trimmed.clone()) {
                continue;
            }
            let is_default = !default_name.is_empty() && trimmed == default_name;
            out.push(AudioInputDevice {
                name: trimmed,
                is_default,
            });
        }
    }
    out.sort_by(|a, b| b.is_default.cmp(&a.is_default).then_with(|| a.name.cmp(&b.name)));
    out
}

pub struct ActiveRecording {
    stop_flag: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<i16>>>,
    thread: Option<JoinHandle<()>>,
}

impl ActiveRecording {
    pub fn start<FL, FA>(
        preferred_device: Option<String>,
        auto_stop_on_silence: bool,
        on_level: FL,
        on_auto_stop: FA,
    ) -> Result<Self, String>
    where
        FL: Fn(f32) + Send + Sync + 'static,
        FA: Fn() + Send + Sync + 'static,
    {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let samples = Arc::new(Mutex::new(Vec::<i16>::with_capacity(
            TARGET_SAMPLE_RATE as usize * 15,
        )));

        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();

        let stop_flag_t = Arc::clone(&stop_flag);
        let samples_t = Arc::clone(&samples);
        let on_level = Arc::new(on_level);
        let on_auto_stop = Arc::new(on_auto_stop);

        let thread = std::thread::Builder::new()
            .name("caleb-audio-capture".to_string())
            .spawn(move || {
                let host = cpal::default_host();
                let device = resolve_input_device(&host, preferred_device.as_deref());
                let Some(device) = device else {
                    let _ = ready_tx.send(Err("Nenhum microfone de entrada encontrado.".to_string()));
                    return;
                };

                let supported_cfg = match device.default_input_config() {
                    Ok(cfg) => cfg,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!(
                            "Falha ao consultar formato padrão do microfone: {e}"
                        )));
                        return;
                    }
                };

                let sample_format = supported_cfg.sample_format();
                let config: StreamConfig = supported_cfg.into();
                let channels = config.channels.max(1) as usize;
                let src_rate = config.sample_rate.0.max(8_000);

                let proc_state = Arc::new(Mutex::new(CaptureProcessor::new(
                    src_rate,
                    auto_stop_on_silence,
                )));
                let err_stop = Arc::clone(&stop_flag_t);
                let err_fn = move |err| {
                    eprintln!("[CALEB][AUDIO] Erro no stream cpal: {err}");
                    err_stop.store(true, Ordering::SeqCst);
                };

                let stream_res = match sample_format {
                    SampleFormat::F32 => {
                        let samples_cb = Arc::clone(&samples_t);
                        let proc_cb = Arc::clone(&proc_state);
                        let stop_cb = Arc::clone(&stop_flag_t);
                        let lvl_cb = Arc::clone(&on_level);
                        let auto_cb = Arc::clone(&on_auto_stop);
                        device.build_input_stream(
                            &config,
                            move |data: &[f32], _| {
                                if stop_cb.load(Ordering::Relaxed) {
                                    return;
                                }
                                process_interleaved_samples(
                                    data.iter().copied(),
                                    channels,
                                    &samples_cb,
                                    &proc_cb,
                                    &lvl_cb,
                                    &auto_cb,
                                );
                            },
                            err_fn,
                            None,
                        )
                    }
                    SampleFormat::I16 => {
                        let samples_cb = Arc::clone(&samples_t);
                        let proc_cb = Arc::clone(&proc_state);
                        let stop_cb = Arc::clone(&stop_flag_t);
                        let lvl_cb = Arc::clone(&on_level);
                        let auto_cb = Arc::clone(&on_auto_stop);
                        device.build_input_stream(
                            &config,
                            move |data: &[i16], _| {
                                if stop_cb.load(Ordering::Relaxed) {
                                    return;
                                }
                                process_interleaved_samples(
                                    data.iter().map(|&s| s as f32 / 32768.0),
                                    channels,
                                    &samples_cb,
                                    &proc_cb,
                                    &lvl_cb,
                                    &auto_cb,
                                );
                            },
                            err_fn,
                            None,
                        )
                    }
                    SampleFormat::U16 => {
                        let samples_cb = Arc::clone(&samples_t);
                        let proc_cb = Arc::clone(&proc_state);
                        let stop_cb = Arc::clone(&stop_flag_t);
                        let lvl_cb = Arc::clone(&on_level);
                        let auto_cb = Arc::clone(&on_auto_stop);
                        device.build_input_stream(
                            &config,
                            move |data: &[u16], _| {
                                if stop_cb.load(Ordering::Relaxed) {
                                    return;
                                }
                                process_interleaved_samples(
                                    data.iter().map(|&s| (s as f32 - 32768.0) / 32768.0),
                                    channels,
                                    &samples_cb,
                                    &proc_cb,
                                    &lvl_cb,
                                    &auto_cb,
                                );
                            },
                            err_fn,
                            None,
                        )
                    }
                    other => {
                        let _ = ready_tx.send(Err(format!(
                            "Formato de amostra não suportado pelo microfone: {other:?}"
                        )));
                        return;
                    }
                };

                let stream = match stream_res {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!("Falha ao abrir microfone: {e}")));
                        return;
                    }
                };

                if let Err(e) = stream.play() {
                    let _ = ready_tx.send(Err(format!("Falha ao iniciar captura de áudio: {e}")));
                    return;
                }

                let _ = ready_tx.send(Ok(()));

                let started = Instant::now();
                let mut max_triggered = false;
                while !stop_flag_t.load(Ordering::Relaxed) {
                    if !max_triggered && started.elapsed().as_secs_f32() >= MAX_RECORDING_SEC {
                        max_triggered = true;
                        on_auto_stop();
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }

                drop(stream);
            })
            .map_err(|e| format!("Falha ao iniciar thread de captura de áudio: {e}"))?;

        match ready_rx.recv_timeout(Duration::from_secs(4)) {
            Ok(Ok(())) => Ok(Self {
                stop_flag,
                samples,
                thread: Some(thread),
            }),
            Ok(Err(err)) => {
                stop_flag.store(true, Ordering::SeqCst);
                let _ = thread.join();
                Err(err)
            }
            Err(_) => {
                stop_flag.store(true, Ordering::SeqCst);
                let _ = thread.join();
                Err("Timeout aguardando inicialização do microfone.".to_string())
            }
        }
    }

    pub fn stop_and_save_wav(mut self) -> Result<RecordedWav, String> {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }

        let pcm = self
            .samples
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();

        let duration_sec = pcm.len() as f32 / TARGET_SAMPLE_RATE as f32;
        let wav_path = unique_temp_wav_path("caleb_stt");
        write_pcm16_mono_wav(&wav_path, &pcm, TARGET_SAMPLE_RATE)?;

        Ok(RecordedWav {
            path: wav_path,
            duration_sec,
        })
    }

    pub fn cancel(mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ActiveRecording {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn resolve_input_device(host: &cpal::Host, preferred_name: Option<&str>) -> Option<cpal::Device> {
    if let Some(wanted) = preferred_name.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(devices) = host.input_devices() {
            for dev in devices {
                if let Ok(name) = dev.name() {
                    if name.trim().eq_ignore_ascii_case(wanted) {
                        return Some(dev);
                    }
                }
            }
        }
    }
    host.default_input_device()
}

struct CaptureProcessor {
    src_rate: u32,
    auto_stop_on_silence: bool,
    started_at: Instant,
    last_level_emit: Instant,
    // Estado do resampler linear contínuo
    resample_pos: f64,
    prev_sample: f32,
    has_prev: bool,
    // Calibração de silêncio (igual ao whisper_mascote.py)
    noise_sum: f64,
    noise_count: u32,
    noise_floor: f32,
    speech_detected: bool,
    speech_total_sec: f32,
    last_speech_at: Instant,
    auto_stop_fired: bool,
}

impl CaptureProcessor {
    fn new(src_rate: u32, auto_stop_on_silence: bool) -> Self {
        let now = Instant::now();
        Self {
            src_rate,
            auto_stop_on_silence,
            started_at: now,
            last_level_emit: now.checked_sub(Duration::from_millis(100)).unwrap_or(now),
            resample_pos: 0.0,
            prev_sample: 0.0,
            has_prev: false,
            noise_sum: 0.0,
            noise_count: 0,
            noise_floor: 120.0,
            speech_detected: false,
            speech_total_sec: 0.0,
            last_speech_at: now,
            auto_stop_fired: false,
        }
    }
}

fn process_interleaved_samples<I, FL, FA>(
    iter: I,
    channels: usize,
    out_samples: &Arc<Mutex<Vec<i16>>>,
    proc_state: &Arc<Mutex<CaptureProcessor>>,
    on_level: &Arc<FL>,
    on_auto_stop: &Arc<FA>,
) where
    I: Iterator<Item = f32>,
    FL: Fn(f32) + Send + Sync + 'static,
    FA: Fn() + Send + Sync + 'static,
{
    // Downmix para mono f32
    let mut mono = Vec::new();
    let ch = channels.max(1);
    let mut acc = 0.0f32;
    let mut c_idx = 0usize;
    for s in iter {
        acc += s;
        c_idx += 1;
        if c_idx == ch {
            mono.push((acc / ch as f32).clamp(-1.0, 1.0));
            acc = 0.0;
            c_idx = 0;
        }
    }
    if mono.is_empty() {
        return;
    }

    let mut emit_level: Option<f32> = None;
    let mut trigger_auto_stop = false;

    let resampled_i16 = {
        let Ok(mut st) = proc_state.lock() else {
            return;
        };

        let mut chunk_16k = Vec::with_capacity(
            (mono.len() as u64 * TARGET_SAMPLE_RATE as u64 / st.src_rate as u64 + 4) as usize,
        );

        if st.src_rate == TARGET_SAMPLE_RATE {
            for &s in &mono {
                chunk_16k.push(float_to_i16(s));
            }
        } else {
            let step = st.src_rate as f64 / TARGET_SAMPLE_RATE as f64;
            let len = mono.len();
            let mut pos = st.resample_pos;

            while pos < len as f64 {
                let idx = pos.floor() as isize;
                let frac = (pos - idx as f64) as f32;
                let s0 = if idx < 0 {
                    if st.has_prev { st.prev_sample } else { mono[0] }
                } else {
                    mono[idx as usize]
                };
                let s1 = if (idx + 1) as usize >= len {
                    mono[len - 1]
                } else if idx + 1 < 0 {
                    mono[0]
                } else {
                    mono[(idx + 1) as usize]
                };
                let val = s0 + (s1 - s0) * frac;
                chunk_16k.push(float_to_i16(val));
                pos += step;
            }
            st.resample_pos = pos - len as f64;
            st.prev_sample = mono[len - 1];
            st.has_prev = true;
        }

        // RMS na escala PCM16 (igual ao whisper_mascote.py)
        let mut sq_sum = 0.0f64;
        for &s in &chunk_16k {
            let f = s as f64;
            sq_sum += f * f;
        }
        let rms = if chunk_16k.is_empty() {
            0.0
        } else {
            (sq_sum / chunk_16k.len() as f64).sqrt() as f32
        };

        let now = Instant::now();
        if now.duration_since(st.last_level_emit) >= Duration::from_millis(55) {
            st.last_level_emit = now;
            // Curva responsiva suave para microfones de fala normal
            let norm = ((rms - 80.0).max(0.0) / 4200.0).clamp(0.0, 1.0).powf(0.75);
            emit_level = Some(norm);
        }

        if st.auto_stop_on_silence && !st.auto_stop_fired && !chunk_16k.is_empty() {
            let elapsed = now.duration_since(st.started_at).as_secs_f32();
            if elapsed < 0.30 {
                st.noise_sum += rms as f64;
                st.noise_count += 1;
                let mean = (st.noise_sum / st.noise_count.max(1) as f64) as f32;
                st.noise_floor = mean.max(90.0);
            } else {
                let threshold = (st.noise_floor * 2.8).max(320.0);
                let dt = chunk_16k.len() as f32 / TARGET_SAMPLE_RATE as f32;
                if rms >= threshold {
                    st.speech_detected = true;
                    st.speech_total_sec += dt;
                    st.last_speech_at = now;
                } else if st.speech_detected
                    && st.speech_total_sec >= EDIT_MIN_SPEECH_SEC
                    && now.duration_since(st.last_speech_at).as_secs_f32() >= EDIT_SILENCE_STOP_SEC
                {
                    st.auto_stop_fired = true;
                    trigger_auto_stop = true;
                }
            }
        }

        chunk_16k
    };

    if let Ok(mut buf) = out_samples.lock() {
        buf.extend_from_slice(&resampled_i16);
    }

    if let Some(level) = emit_level {
        on_level(level);
    }
    if trigger_auto_stop {
        on_auto_stop();
    }
}

#[inline]
fn float_to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

pub fn unique_temp_wav_path(prefix: &str) -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}_{ts}_{seq}.wav"))
}

pub fn write_pcm16_mono_wav(
    path: &PathBuf,
    samples: &[i16],
    sample_rate: u32,
) -> Result<(), String> {
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let byte_rate: u32 = sample_rate * num_channels as u32 * (bits_per_sample as u32 / 8);
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let data_size: u32 = (samples.len() * 2) as u32;
    let riff_chunk_size: u32 = 36 + data_size;

    let mut bytes = Vec::with_capacity(44 + data_size as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff_chunk_size.to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&num_channels.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&bits_per_sample.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_size.to_le_bytes());
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }

    std::fs::write(path, bytes)
        .map_err(|e| format!("Falha ao gravar arquivo WAV temporário {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_valid_riff_wav_header() {
        let tmp = unique_temp_wav_path("caleb_test_hdr");
        let pcm = vec![0i16, 1000, -1000, 32767];
        write_pcm16_mono_wav(&tmp, &pcm, 16_000).unwrap();
        let data = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(&data[0..4], b"RIFF");
        assert_eq!(&data[8..12], b"WAVE");
        assert_eq!(data.len(), 44 + pcm.len() * 2);
    }
}
