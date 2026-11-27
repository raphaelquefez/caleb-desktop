import type { CSSProperties, KeyboardEvent } from "react";
import type { LlmStatus, VoiceRuntimeStatus, VramStatus } from "../types";

export type ActiveTab = "gguf" | "chat" | "voice";

const TAB_ORDER: ActiveTab[] = ["gguf", "chat", "voice"];

interface StatusHeaderProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  status: LlmStatus | null;
  vram: VramStatus | null;
  voiceStatus: VoiceRuntimeStatus | null;
  chatContextUsed: number | null;
  engineBusy: boolean;
  onStopEngine: () => void;
  onStartQuick: () => void;
  onToggleMascote: () => void;
}

export function StatusHeader({
  activeTab,
  onTabChange,
  status,
  vram,
  voiceStatus,
  chatContextUsed,
  engineBusy,
  onStopEngine,
  onStartQuick,
  onToggleMascote,
}: StatusHeaderProps) {
  const online = Boolean(status?.online);
  const starting = Boolean(status?.starting) || engineBusy;

  const stateLabel = starting
    ? "Carregando"
    : online
      ? "Online"
      : "Offline";

  const engineDotTone = starting
    ? "is-warn"
    : online
      ? "is-ok"
      : "is-muted";

  const activeModelDisplay =
    !online && !starting
      ? "Motor parado"
      : status?.routerMode
        ? `Router (${status.routerModels.length} perfis)`
        : status?.activeModel || status?.activeProfile || "Modelo carregado";

  const engineSubText = status?.pid
    ? `${stateLabel} · PID ${status.pid} · :5001`
    : `${stateLabel} · 127.0.0.1:5001`;

  const vramUsed = vram?.usedMb ?? 0;
  const vramTotal = vram?.totalMb ?? 0;
  const vramPercent = vram?.percent ?? 0;

  const vramTone = !vram?.available
    ? "is-muted"
    : vramPercent >= 85
      ? "is-danger"
      : vramPercent >= 60
        ? "is-warn"
        : "is-ok";

  const vramMetricText = vram?.available
    ? `${vramUsed}/${vramTotal} MB`
    : "Indisponível";

  const vramSubText = vram?.available
    ? `${vram.calebVramMb > 0 ? `CALEB ${vram.calebVramMb} MB` : `Livre ${vram.freeMb} MB`} · GPU ${vram.gpuUtilPercent}%${vram.gpuTempC !== null ? ` · ${vram.gpuTempC}°C` : ""}`
    : vram?.error || "Sem telemetria GPU";

  const ctxMax = status?.contextMax ?? status?.activeConfig?.contextSize ?? 0;
  const ctxUsed = Math.max(status?.contextUsed ?? 0, chatContextUsed ?? 0);
  const ctxPercent =
    ctxMax > 0 ? Math.min(100, Math.round((ctxUsed / ctxMax) * 100)) : 0;

  const ctxTone =
    ctxMax === 0
      ? "is-muted"
      : ctxPercent >= 85
        ? "is-danger"
        : ctxPercent >= 60
          ? "is-warn"
          : "is-ok";

  const ctxMetricText =
    ctxMax > 0
      ? `${ctxUsed.toLocaleString("pt-BR")}/${ctxMax.toLocaleString("pt-BR")}`
      : "—";

  const ctxSubText = status?.perf?.evalTps
    ? `Eval ${status.perf.evalTps} T/s${status.perf.promptTps ? ` · Prompt ${status.perf.promptTps} T/s` : ""}`
    : online
      ? "Aguardando geração"
      : "Motor parado";

  const hangaiVisible = Boolean(
    voiceStatus?.config.mascoteEnabled && voiceStatus?.config.mascoteVisible
  );
  const hangaiListening = voiceStatus?.visual.state === "listening";

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const idx = TAB_ORDER.indexOf(activeTab);
      const nextIdx =
        e.key === "ArrowRight"
          ? (idx + 1) % TAB_ORDER.length
          : (idx - 1 + TAB_ORDER.length) % TAB_ORDER.length;
      onTabChange(TAB_ORDER[nextIdx]);
    }
  };

  return (
    <header className="app-header">
      <div className="header-telemetry" aria-live="polite">
        <div
          className="telemetry-pill telemetry-pill--engine"
          title={`${activeModelDisplay} · ${engineSubText}`}
        >
          <div className="telemetry-pill-top">
            <span className={`indicator-dot ${engineDotTone}`} aria-hidden="true" />
            <span className="telemetry-pill-main truncate">{activeModelDisplay}</span>
          </div>
          <div className="telemetry-pill-sub truncate">{engineSubText}</div>
        </div>

        <div
          className="telemetry-pill telemetry-pill--metric telemetry-pill--vram"
          title={vram?.available ? `${vram.gpuName} · ${vramMetricText} (${vramPercent}%) · ${vramSubText}` : vramSubText}
        >
          <div className="progress-ring-wrapper">
            <progress
              className={`progress-ring ${vramTone}`}
              max={100}
              value={vram?.available ? vramPercent : 0}
              aria-label="Uso de VRAM"
              aria-valuetext={vram?.available ? `${vramPercent}% (${vramMetricText})` : "Indisponível"}
              style={{ "--ring-value": vram?.available ? vramPercent : 0 } as CSSProperties}
            />
            <span className="progress-ring-content" aria-hidden="true">
              {vram?.available ? `${vramPercent}%` : "—"}
            </span>
          </div>
          <div className="telemetry-pill-body">
            <div className="telemetry-pill-top">
              <span className="telemetry-pill-key">VRAM</span>
              <span className="telemetry-pill-main truncate">{vramMetricText}</span>
            </div>
            <div className="telemetry-pill-sub truncate">{vramSubText}</div>
          </div>
        </div>

        <div
          className="telemetry-pill telemetry-pill--metric telemetry-pill--ctx"
          title={`Contexto KV: ${ctxMetricText} (${ctxPercent}%) · ${ctxSubText}`}
        >
          <div className="progress-ring-wrapper">
            <progress
              className={`progress-ring ${ctxTone}`}
              max={100}
              value={ctxMax > 0 ? ctxPercent : 0}
              aria-label="Uso de contexto KV"
              aria-valuetext={ctxMax > 0 ? `${ctxPercent}% (${ctxMetricText})` : "Motor parado"}
              style={{ "--ring-value": ctxMax > 0 ? ctxPercent : 0 } as CSSProperties}
            />
            <span className="progress-ring-content" aria-hidden="true">
              {ctxMax > 0 ? `${ctxPercent}%` : "—"}
            </span>
          </div>
          <div className="telemetry-pill-body">
            <div className="telemetry-pill-top">
              <span className="telemetry-pill-key">Ctx KV</span>
              <span className="telemetry-pill-main truncate">{ctxMetricText}</span>
            </div>
            <div className="telemetry-pill-sub truncate">{ctxSubText}</div>
          </div>
        </div>
      </div>

      <div className="header-actions">
        <button
          type="button"
          className={`btn btn-ghost hangai-quick-btn ${
            hangaiListening ? "is-listening" : hangaiVisible ? "is-visible" : ""
          }`}
          onClick={onToggleMascote}
          title={
            hangaiVisible
              ? "Ocultar mascote Hangai da tela (atalhos globais permanecem ativos)"
              : "Mostrar mascote Hangai na tela"
          }
        >
          <span className="status-dot" aria-hidden="true" />
          <span>{hangaiListening ? "Ouvindo..." : "Hangai"}</span>
        </button>

        <div
          className="segmented-control tab-list"
          role="tablist"
          aria-label="Áreas do C.A.L.E.B."
        >
          <button
            id="tab-gguf"
            type="button"
            role="tab"
            aria-selected={activeTab === "gguf"}
            aria-controls="panel-gguf"
            tabIndex={activeTab === "gguf" ? 0 : -1}
            className={`seg-btn tab-btn ${activeTab === "gguf" ? "is-active" : ""}`}
            onClick={() => onTabChange("gguf")}
            onKeyDown={handleTabKeyDown}
          >
            Painel GGUF
          </button>
          <button
            id="tab-chat"
            type="button"
            role="tab"
            aria-selected={activeTab === "chat"}
            aria-controls="panel-chat"
            tabIndex={activeTab === "chat" ? 0 : -1}
            className={`seg-btn tab-btn ${activeTab === "chat" ? "is-active" : ""}`}
            onClick={() => onTabChange("chat")}
            onKeyDown={handleTabKeyDown}
          >
            Chat
          </button>
          <button
            id="tab-voice"
            type="button"
            role="tab"
            aria-selected={activeTab === "voice"}
            aria-controls="panel-voice"
            tabIndex={activeTab === "voice" ? 0 : -1}
            className={`seg-btn tab-btn ${activeTab === "voice" ? "is-active" : ""}`}
            onClick={() => onTabChange("voice")}
            onKeyDown={handleTabKeyDown}
          >
            Áudio &amp; Hangai
          </button>
        </div>

        {online || starting ? (
          <button
            type="button"
            className="btn btn-danger"
            onClick={onStopEngine}
            title="Desligar motor CALEB.exe (porta 5001)"
          >
            Desligar
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-primary"
            onClick={onStartQuick}
            title="Ligar motor CALEB.exe (porta 5001)"
          >
            Ligar
          </button>
        )}
      </div>
    </header>
  );
}
