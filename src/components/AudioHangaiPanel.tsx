import { useEffect, useId, useRef, useState } from "react";
import { api } from "../ipc";
import {
  DEFAULT_EDIT_SYSTEM_PROMPT,
  KOKORO_VOICES_META,
  WHISPER_MODELS_META,
  type KokoroVoiceOption,
  type TtsDeviceOption,
  type TtsPrecisionOption,
  type TtsResult,
  type VoiceConfig,
  type VoiceRuntimeStatus,
  type WhisperDeviceOption,
  type WhisperModelOption,
} from "../types";
import { base64ToBlobUrl, formatDurationMs } from "../utils/audio";
import { CompactSlider } from "./CompactSlider";

interface AudioHangaiPanelProps {
  hidden?: boolean;
  voiceStatus: VoiceRuntimeStatus | null;
  audioLevel: number;
  onUpdateVoiceConfig: (next: VoiceConfig) => Promise<void>;
  onRefreshVoiceStatus: () => Promise<void>;
}

const STATE_LABELS: Record<string, string> = {
  idle: "Em repouso (pronto)",
  sleepy: "Sonolento (inativo)",
  listening: "Ouvindo microfone...",
  thinking: "Transcrevendo / processando...",
  analyzing: "Analisando edição IA...",
  done: "Concluído",
  error: "Erro",
  wave: "Acenando",
  run_right: "Correndo (arrasto)",
  run_left: "Correndo (arrasto)",
};

export function AudioHangaiPanel({
  hidden = false,
  voiceStatus,
  audioLevel,
  onUpdateVoiceConfig,
  onRefreshVoiceStatus,
}: AudioHangaiPanelProps) {
  const uid = useId();
  const [saving, setSaving] = useState(false);
  const [panelFeedback, setPanelFeedback] = useState<string | null>(null);
  const [panelError, setPanelError] = useState<string | null>(null);

  // Campo de texto vazio para testar transcrição livremente
  const [testScratchpad, setTestScratchpad] = useState("");
  const [editPromptDraft, setEditPromptDraft] = useState(DEFAULT_EDIT_SYSTEM_PROMPT);

  const [sampleText, setSampleText] = useState(
    "Olá! Eu sou o C.A.L.E.B. operando com Kokoro TTS sob demanda, sem nenhuma porta HTTP extra."
  );
  const [ttsBusy, setTtsBusy] = useState(false);
  const [ttsError, setTtsError] = useState<string | null>(null);
  const [ttsAudioUrl, setTtsAudioUrl] = useState<string | null>(null);
  const [ttsMeta, setTtsMeta] = useState<TtsResult | null>(null);
  const prevAudioUrlRef = useRef<string | null>(null);

  useEffect(() => {
    return () => {
      if (prevAudioUrlRef.current) {
        URL.revokeObjectURL(prevAudioUrlRef.current);
      }
    };
  }, []);

  const cfg = voiceStatus?.config;
  const visual = voiceStatus?.visual;
  const hkStatus = voiceStatus?.hotkeyStatus;
  const workerStatus = voiceStatus?.whisperWorker;
  const presets = voiceStatus?.presets ?? [];
  const microphones = voiceStatus?.microphones ?? [];

  useEffect(() => {
    if (cfg?.editSystemPrompt) {
      setEditPromptDraft(cfg.editSystemPrompt);
    }
  }, [cfg?.editSystemPrompt]);

  const patchConfig = async (patch: Partial<VoiceConfig>) => {
    if (!cfg) return;
    setSaving(true);
    setPanelError(null);
    setPanelFeedback(null);
    try {
      await onUpdateVoiceConfig({ ...cfg, ...patch });
      setPanelFeedback("Configuração de Voz & Hangai salva.");
    } catch (err) {
      setPanelError(String(err));
    } finally {
      setSaving(false);
    }
  };

  const handleTestTts = async () => {
    if (!cfg || !sampleText.trim() || ttsBusy) return;
    setTtsBusy(true);
    setTtsError(null);
    try {
      const res = await api.synthesizeTts(
        sampleText.trim(),
        cfg.ttsVoice,
        cfg.ttsSpeed
      );
      const url = base64ToBlobUrl(res.audioBase64, res.mimeType);
      if (prevAudioUrlRef.current) {
        URL.revokeObjectURL(prevAudioUrlRef.current);
      }
      prevAudioUrlRef.current = url;
      setTtsAudioUrl(url);
      setTtsMeta(res);
    } catch (err) {
      setTtsError(String(err));
    } finally {
      setTtsBusy(false);
    }
  };

  if (!cfg || !visual) {
    return (
      <section
        id="panel-voice"
        role="tabpanel"
        aria-labelledby="tab-voice"
        hidden={hidden}
        className="panel-voice tab-panel"
      >
        <div className="feedback-banner">Carregando subsistema de Voz &amp; Hangai...</div>
      </section>
    );
  }

  const activePreset = presets.find((p) => p.id === cfg.hotkeyPreset);
  const isRecording = visual.recordingKind !== null;

  const workerState = workerStatus?.state ?? "stopped";
  const workerBadgeClass = !cfg.whisperKeepLoaded
    ? "status-badge--offline"
    : workerState === "ready"
      ? "status-badge--online"
      : workerState === "loading"
        ? "status-badge--starting"
        : workerState === "error"
          ? "status-badge--error"
          : "status-badge--offline";

  const workerBadgeLabel = !cfg.whisperKeepLoaded
    ? "Sob demanda"
    : workerState === "ready"
      ? `Pronto na ${(workerStatus?.loadedDevice ?? cfg.whisperDevice).toUpperCase()}`
      : workerState === "loading"
        ? "Carregando..."
        : workerState === "error"
          ? "Erro"
          : "Parado";

  return (
    <section
      id="panel-voice"
      role="tabpanel"
      aria-labelledby="tab-voice"
      hidden={hidden}
      className="panel-voice tab-panel"
    >
      <div className="bench-layout">
        {/* Barra superior de status resumido (Inset Grouped Card) */}
        <div className="mac-group">
          <h2 className="mac-group-title" id={`${uid}-voice-summary`}>
            Subsistema de Voz &amp; Mascote Hangai · Zero Portas Extras (Apenas :5001)
          </h2>
          <div
            className="mac-card voice-summary-card"
            role="region"
            aria-labelledby={`${uid}-voice-summary`}
          >
            <div className="voice-summary-bar">
              <div className="voice-summary-pills">
                <span
                  className={`status-badge ${
                    cfg.mascoteEnabled && cfg.mascoteVisible
                      ? "status-badge--online"
                      : "status-badge--offline"
                  }`}
                >
                  <span className="status-dot" aria-hidden="true" />
                  Hangai: {cfg.mascoteEnabled && cfg.mascoteVisible ? "Visível" : "Oculto"}
                </span>

                <span className="voice-pill">
                  Estado: <strong>{STATE_LABELS[visual.state] ?? visual.state}</strong>
                </span>

                <span className="voice-pill">
                  Whisper: <strong>{cfg.whisperModel}</strong> ({cfg.whisperDevice.toUpperCase()}
                  {cfg.whisperKeepLoaded && workerState === "ready" ? " · Residente" : ""})
                </span>

                <span className="voice-pill">
                  Kokoro: <strong>{cfg.ttsVoice}</strong> ({cfg.ttsSpeed.toFixed(2)}x)
                </span>

                {activePreset && (
                  <span className="voice-pill">
                    Atalhos: <strong>{activePreset.dictateLabel}</strong> /{" "}
                    <strong>{activePreset.editLabel}</strong>
                  </span>
                )}
              </div>

              <div className="inline-actions">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => void api.mascoteWave()}
                  disabled={!cfg.mascoteEnabled || !cfg.mascoteVisible}
                >
                  Acenar
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => void api.hideMainToTray()}
                  title="Oculta a janela principal mantendo o Hangai e os atalhos globais na System Tray"
                >
                  Minimizar p/ Tray
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => void onRefreshVoiceStatus()}
                >
                  Atualizar
                </button>
              </div>
            </div>

            {hkStatus && hkStatus.warnings.length > 0 && (
              <div className="feedback-banner is-error" role="alert">
                {hkStatus.warnings.join(" ")}
              </div>
            )}

            {panelError && (
              <div className="feedback-banner is-error" role="alert">
                {panelError}
              </div>
            )}
            {panelFeedback && !panelError && (
              <div className="feedback-banner is-ok">{panelFeedback}</div>
            )}
          </div>
        </div>

        {/* Grid 3 colunas simétrico (Apple Inset Grouped Cards) */}
        <div className="bench-grid">
          {/* Coluna 1: Mascote Hangai & Comportamento */}
          <div className="mac-group">
            <h2 className="mac-group-title" id={`${uid}-col-hangai`}>
              1. Mascote Hangai (Janela Nativa Tauri)
            </h2>
            <div
              className="mac-card inspector-card"
              role="region"
              aria-labelledby={`${uid}-col-hangai`}
            >
              <div className="inspector-row">
                <label htmlFor={`${uid}-mascote-en`} className="inspector-label-group is-clickable">
                  <span className="inspector-label">Ativar Mascote Hangai</span>
                </label>
                <input
                  id={`${uid}-mascote-en`}
                  type="checkbox"
                  role="switch"
                  className="mac-switch"
                  checked={cfg.mascoteEnabled}
                  disabled={saving}
                  onChange={(e) =>
                    void patchConfig({
                      mascoteEnabled: e.target.checked,
                      mascoteVisible: e.target.checked,
                    })
                  }
                />
              </div>

              <div className={`inspector-row ${!cfg.mascoteEnabled ? "is-disabled" : ""}`}>
                <label htmlFor={`${uid}-mascote-vis`} className="inspector-label-group is-clickable">
                  <span className="inspector-label">Visível na tela</span>
                </label>
                <input
                  id={`${uid}-mascote-vis`}
                  type="checkbox"
                  role="switch"
                  className="mac-switch"
                  checked={cfg.mascoteVisible}
                  disabled={saving || !cfg.mascoteEnabled}
                  onChange={(e) =>
                    void patchConfig({ mascoteVisible: e.target.checked })
                  }
                />
              </div>

              <div className="inspector-row">
                <label htmlFor={`${uid}-hk-en`} className="inspector-label-group is-clickable">
                  <span className="inspector-label">Atalhos Globais</span>
                </label>
                <input
                  id={`${uid}-hk-en`}
                  type="checkbox"
                  role="switch"
                  className="mac-switch"
                  checked={cfg.globalHotkeysEnabled}
                  disabled={saving}
                  onChange={(e) =>
                    void patchConfig({ globalHotkeysEnabled: e.target.checked })
                  }
                />
              </div>

              <div className="inspector-row">
                <label htmlFor={`${uid}-preset`} className="inspector-label-group">
                  <span className="inspector-label">Preset de Atalhos</span>
                </label>
                <select
                  id={`${uid}-preset`}
                  className="mac-select inspector-select inspector-select--wide"
                  value={cfg.hotkeyPreset}
                  disabled={saving || !cfg.globalHotkeysEnabled}
                  onChange={(e) => void patchConfig({ hotkeyPreset: e.target.value })}
                >
                  {presets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </div>

              {activePreset && (
                <div className="inspector-block">
                  <div className="voice-hotkey-card">
                    <div className="voice-hotkey-row">
                      <span>Ditar na janela ativa</span>
                      <kbd>{activePreset.dictateLabel}</kbd>
                    </div>
                    <div className="voice-hotkey-row">
                      <span>Editar texto selecionado (:5001)</span>
                      <kbd>{activePreset.editLabel}</kbd>
                    </div>
                  </div>
                </div>
              )}

              <div className="inspector-block">
                <div className="field">
                  <div className="inspector-subhead inspector-subhead--flex">
                    <label htmlFor={`${uid}-edit-prompt`}>
                      System Prompt da Edição IA ({activePreset?.editLabel ?? "F10"})
                    </label>
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      disabled={saving}
                      onClick={() => {
                        setEditPromptDraft(DEFAULT_EDIT_SYSTEM_PROMPT);
                        void patchConfig({ editSystemPrompt: DEFAULT_EDIT_SYSTEM_PROMPT });
                      }}
                    >
                      Restaurar padrão
                    </button>
                  </div>
                  <textarea
                    id={`${uid}-edit-prompt`}
                    rows={5}
                    value={editPromptDraft}
                    disabled={saving}
                    onChange={(e) => setEditPromptDraft(e.target.value)}
                  />
                  <div className="inline-actions">
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      disabled={
                        saving ||
                        !editPromptDraft.trim() ||
                        editPromptDraft === (cfg.editSystemPrompt ?? DEFAULT_EDIT_SYSTEM_PROMPT)
                      }
                      onClick={() =>
                        void patchConfig({ editSystemPrompt: editPromptDraft.trim() })
                      }
                    >
                      Salvar Prompt F10
                    </button>
                    <span className="hint-inline">
                      Envia <code>&lt;instrucao&gt;</code> + <code>&lt;texto&gt;</code> com{" "}
                      <code>temp=0.25</code>.
                    </span>
                  </div>
                </div>
              </div>

              <div className="inspector-block">
                <div className="hint-inline">
                  Janela transparente com <code>WS_EX_NOACTIVATE</code> +{" "}
                  <code>WS_EX_TOPMOST</code>: clique ou arraste o Hangai sem roubar o
                  foco do Word, navegador ou editor de código. Clique direito abre o
                  menu nativo.
                </div>
              </div>

              <div className="inspector-footer">
                <div className="inline-actions">
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => void api.triggerVoiceAction("dictate")}
                  >
                    {isRecording ? "Finalizar gravação" : "Testar Ditado"}
                  </button>
                  {isRecording && (
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={() => void api.cancelVoiceRecording()}
                    >
                      Cancelar
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>

          {/* Coluna 2: Microfone & Whisper STT */}
          <div className="mac-group">
            <h2 className="mac-group-title" id={`${uid}-col-whisper`}>
              2. Microfone &amp; Whisper STT
            </h2>
            <div
              className="mac-card inspector-card"
              role="region"
              aria-labelledby={`${uid}-col-whisper`}
            >
              <div className="inspector-row">
                <label htmlFor={`${uid}-mic`} className="inspector-label-group">
                  <span className="inspector-label">Microfone</span>
                </label>
                <div className="inline-actions inspector-control-group">
                  <select
                    id={`${uid}-mic`}
                    className="mac-select inspector-select inspector-select--wide"
                    value={cfg.micDevice ?? ""}
                    disabled={saving}
                    onChange={(e) =>
                      void patchConfig({
                        micDevice: e.target.value ? e.target.value : null,
                      })
                    }
                  >
                    <option value="">Padrão do Windows</option>
                    {microphones.map((m) => (
                      <option key={m.name} value={m.name}>
                        {m.name}
                        {m.isDefault ? " (Padrão)" : ""}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="btn btn-secondary btn-icon"
                    title="Recarregar lista de microfones"
                    aria-label="Recarregar lista de microfones"
                    onClick={() => void onRefreshVoiceStatus()}
                  >
                    ↻
                  </button>
                </div>
              </div>

              <div className="inspector-row">
                <div className="inspector-label-group">
                  <span className="inspector-label">Nível de Entrada</span>
                </div>
                <div className="voice-meter-inline">
                  <progress
                    className={`telemetry-progress ${isRecording ? "is-accent" : "is-muted"}`}
                    max={100}
                    value={isRecording ? Math.round(audioLevel * 100) : 0}
                    aria-label="Nível de entrada do microfone"
                  />
                  <span className="voice-meter-value">
                    {isRecording ? `${Math.round(audioLevel * 100)}%` : "Inativo"}
                  </span>
                </div>
              </div>

              <div className="inspector-row">
                <label htmlFor={`${uid}-whisper-model`} className="inspector-label-group inspector-label-group--fit">
                  <span className="inspector-label">Modelo Whisper</span>
                </label>
                <select
                  id={`${uid}-whisper-model`}
                  className="mac-select inspector-select inspector-select--whisper"
                  value={cfg.whisperModel}
                  disabled={saving}
                  onChange={(e) =>
                    void patchConfig({
                      whisperModel: e.target.value as WhisperModelOption,
                    })
                  }
                >
                  {WHISPER_MODELS_META.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id} · {m.vramHint}
                    </option>
                  ))}
                </select>
              </div>

              <div className="inspector-row">
                <div className="inspector-label-group">
                  <span className="inspector-label" id={`${uid}-wdev-lbl`}>
                    Dispositivo
                  </span>
                </div>
                <div
                  className="segmented-control"
                  role="group"
                  aria-labelledby={`${uid}-wdev-lbl`}
                >
                  <button
                    type="button"
                    className={`seg-btn ${cfg.whisperDevice === "cuda" ? "is-active" : ""}`}
                    aria-pressed={cfg.whisperDevice === "cuda"}
                    disabled={saving}
                    onClick={() =>
                      void patchConfig({ whisperDevice: "cuda" as WhisperDeviceOption })
                    }
                  >
                    GPU (CUDA)
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${cfg.whisperDevice === "cpu" ? "is-active" : ""}`}
                    aria-pressed={cfg.whisperDevice === "cpu"}
                    disabled={saving}
                    onClick={() =>
                      void patchConfig({ whisperDevice: "cpu" as WhisperDeviceOption })
                    }
                  >
                    CPU (0 VRAM)
                  </button>
                </div>
              </div>

              <div className="inspector-row">
                <label
                  htmlFor={`${uid}-whisper-resident`}
                  className="inspector-label-group is-clickable"
                >
                  <span className="inspector-label">
                    Manter na {cfg.whisperDevice === "cuda" ? "GPU" : "memória"}
                  </span>
                </label>
                <div className="inline-actions">
                  <span className={`status-badge ${workerBadgeClass}`}>
                    <span className="status-dot" aria-hidden="true" />
                    {workerBadgeLabel}
                  </span>
                  <input
                    id={`${uid}-whisper-resident`}
                    type="checkbox"
                    role="switch"
                    className="mac-switch"
                    checked={cfg.whisperKeepLoaded}
                    disabled={saving}
                    onChange={(e) =>
                      void patchConfig({ whisperKeepLoaded: e.target.checked })
                    }
                  />
                </div>
              </div>

              <div className="inspector-block">
                <span className="hint-inline">
                  {cfg.whisperKeepLoaded
                    ? "Mantém o modelo GGML quantizado (Q5_0/Q5_1) residente via whisper.cpp nativo (zero Python / zero porta HTTP) para transcrever sem atraso de carregamento. Desative quando quiser liberar a VRAM."
                    : "Modo sob demanda: carrega apenas ao falar e libera 100% da VRAM em seguida."}
                </span>
                {workerStatus?.error && cfg.whisperKeepLoaded && (
                  <div className="voice-last-error">{workerStatus.error}</div>
                )}
              </div>

              <div className="inspector-footer inspector-footer--stack">
                <div className="field">
                  <label htmlFor={`${uid}-stt-scratchpad`}>
                    Campo de teste de transcrição
                  </label>
                  <textarea
                    id={`${uid}-stt-scratchpad`}
                    className="voice-scratchpad"
                    rows={2}
                    value={testScratchpad}
                    onChange={(e) => setTestScratchpad(e.target.value)}
                    placeholder={
                      activePreset
                        ? `Clique aqui e pressione ${activePreset.dictateLabel} (ou no Hangai) para testar...`
                        : "Clique aqui e use o ditado para testar..."
                    }
                  />
                  {visual.lastError && (
                    <div className="voice-last-error">{visual.lastError}</div>
                  )}
                </div>
              </div>
            </div>
          </div>

          {/* Coluna 3: Kokoro TTS sob demanda */}
          <div className="mac-group">
            <h2 className="mac-group-title" id={`${uid}-col-kokoro`}>
              3. Kokoro TTS (Sob Demanda · Zero HTTP)
            </h2>
            <div
              className="mac-card inspector-card"
              role="region"
              aria-labelledby={`${uid}-col-kokoro`}
            >
              <div className="inspector-row">
                <label htmlFor={`${uid}-tts-voice`} className="inspector-label-group inspector-label-group--fit">
                  <span className="inspector-label">Voz PT-BR</span>
                </label>
                <select
                  id={`${uid}-tts-voice`}
                  className="mac-select inspector-select inspector-select--whisper"
                  value={cfg.ttsVoice}
                  disabled={saving}
                  onChange={(e) =>
                    void patchConfig({
                      ttsVoice: e.target.value as KokoroVoiceOption,
                    })
                  }
                >
                  {KOKORO_VOICES_META.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </div>

              <CompactSlider
                id={`${uid}-tts-speed`}
                label="Velocidade"
                value={cfg.ttsSpeed}
                min={0.5}
                max={2.0}
                step={0.05}
                displayValue={`${cfg.ttsSpeed.toFixed(2)}x`}
                ariaValueText={`${cfg.ttsSpeed.toFixed(2)} vezes`}
                disabled={saving}
                onChange={(val) => void patchConfig({ ttsSpeed: val })}
              />

              <div className="inspector-row">
                <div className="inspector-label-group">
                  <span className="inspector-label" id={`${uid}-ttsdev-lbl`}>
                    Execução ONNX
                  </span>
                </div>
                <div
                  className="segmented-control"
                  role="group"
                  aria-labelledby={`${uid}-ttsdev-lbl`}
                >
                  {(["auto", "cpu", "cuda"] as TtsDeviceOption[]).map((dev) => (
                    <button
                      key={dev}
                      type="button"
                      className={`seg-btn ${cfg.ttsDevice === dev ? "is-active" : ""}`}
                      aria-pressed={cfg.ttsDevice === dev}
                      disabled={saving}
                      onClick={() => void patchConfig({ ttsDevice: dev })}
                    >
                      {dev === "auto" ? "Auto" : dev.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div className="inspector-row">
                <div className="inspector-label-group">
                  <span className="inspector-label" id={`${uid}-ttsprec-lbl`}>
                    Precisão
                  </span>
                </div>
                <div
                  className="segmented-control"
                  role="group"
                  aria-labelledby={`${uid}-ttsprec-lbl`}
                >
                  {(
                    [
                      { id: "fp16", label: "FP16 (156 MB)" },
                      { id: "fp32", label: "FP32 (310 MB)" },
                    ] as ReadonlyArray<{ id: TtsPrecisionOption; label: string }>
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      className={`seg-btn ${(cfg.ttsPrecision ?? "fp16") === opt.id ? "is-active" : ""}`}
                      aria-pressed={(cfg.ttsPrecision ?? "fp16") === opt.id}
                      disabled={saving}
                      onClick={() => void patchConfig({ ttsPrecision: opt.id })}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="inspector-block">
                <div className="field">
                  <label htmlFor={`${uid}-tts-sample`}>Teste Rápido de Síntese</label>
                  <textarea
                    id={`${uid}-tts-sample`}
                    rows={3}
                    value={sampleText}
                    onChange={(e) => setSampleText(e.target.value)}
                  />
                </div>

                {ttsError && (
                  <div className="feedback-banner is-error" role="alert">
                    {ttsError}
                  </div>
                )}

                {ttsAudioUrl && (
                  <div className="tts-player-box">
                    <audio controls autoPlay src={ttsAudioUrl} className="tts-audio-el" />
                    {ttsMeta && (
                      <div className="hint-inline">
                        {ttsMeta.voice} · {ttsMeta.speed.toFixed(2)}x ·{" "}
                        {formatDurationMs(ttsMeta.durationMs)} (gerado em{" "}
                        {formatDurationMs(ttsMeta.elapsedMs)} via {ttsMeta.provider})
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="inspector-footer">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={ttsBusy || !sampleText.trim()}
                  onClick={() => void handleTestTts()}
                >
                  {ttsBusy ? "Sintetizando Kokoro..." : "Sintetizar e Ouvir"}
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
