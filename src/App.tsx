import { getCurrentWindow } from "@tauri-apps/api/window";
import { useCallback, useEffect, useState } from "react";
import { AudioHangaiPanel } from "./components/AudioHangaiPanel";
import { ChatPanel } from "./components/ChatPanel";
import { GgufPanel } from "./components/GgufPanel";
import { StatusHeader, type ActiveTab } from "./components/StatusHeader";
import { api } from "./ipc";
import {
  DEFAULT_GENERATION_PARAMS,
  DEFAULT_LAUNCH_CONFIG,
  DEFAULT_VOICE_CONFIG,
  type GenerationParams,
  type KcppsProfileEntry,
  type LlmLaunchConfig,
  type LlmStatus,
  type ModelsInventory,
  type VoiceConfig,
  type VoiceRuntimeStatus,
  type VramStatus,
  type WorkspaceInfo,
} from "./types";

async function isWindowHiddenOrMinimized(): Promise<boolean> {
  if (document.hidden || document.visibilityState === "hidden") {
    return true;
  }
  try {
    const win = getCurrentWindow();
    const [visible, minimized] = await Promise.all([
      win.isVisible(),
      win.isMinimized(),
    ]);
    return !visible || minimized;
  } catch {
    return false;
  }
}

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("gguf");
  const [config, setConfig] = useState<LlmLaunchConfig>(DEFAULT_LAUNCH_CONFIG);
  const [genParams, setGenParams] = useState<GenerationParams>(
    DEFAULT_GENERATION_PARAMS
  );
  const [systemPrompt, setSystemPrompt] = useState(
    "Você é C.A.L.E.B., um assistente local técnico, claro e objetivo."
  );
  const [inventory, setInventory] = useState<ModelsInventory>({
    models: [],
    mmprojs: [],
  });
  const [profiles, setProfiles] = useState<KcppsProfileEntry[]>([]);
  const [workspace, setWorkspace] = useState<WorkspaceInfo | null>(null);
  const [status, setStatus] = useState<LlmStatus | null>(null);
  const [vram, setVram] = useState<VramStatus | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [chatContextUsed, setChatContextUsed] = useState<number | null>(null);
  const [engineBusy, setEngineBusy] = useState(false);
  const [engineError, setEngineError] = useState<string | null>(null);

  const [voiceStatus, setVoiceStatus] = useState<VoiceRuntimeStatus | null>(null);
  const [audioLevel, setAudioLevel] = useState<number>(0);

  const refreshAssets = useCallback(async () => {
    const [ws, inv, profs] = await Promise.all([
      api.getWorkspaceInfo(),
      api.listModels(),
      api.listProfiles(),
    ]);
    setWorkspace(ws);
    setInventory(inv);
    setProfiles(profs);

    setConfig((prev) => {
      const updates: Partial<LlmLaunchConfig> = {};
      if (!prev.modelFile && inv.models.length > 0) {
        updates.modelFile = inv.models[0].name;
      }
      if (!ws.cpuSupportsAvx2 && !prev.profileName) {
        updates.noAvx2 = true;
      }
      return Object.keys(updates).length > 0 ? { ...prev, ...updates } : prev;
    });
  }, []);

  const refreshTelemetry = useCallback(async () => {
    try {
      const [llmSt, vramSt] = await Promise.all([
        api.getLlmStatus(),
        api.getVramStatus(),
      ]);
      setStatus(llmSt);
      setVram(vramSt);
      if (llmSt.recentLogs.length > 0) {
        setLogs(llmSt.recentLogs);
      }
    } catch {
      // Silencioso durante transição de janela/boot
    }
  }, []);

  const refreshVoiceStatus = useCallback(async () => {
    try {
      const vst = await api.getVoiceStatus();
      setVoiceStatus(vst);
    } catch {
      // Silencioso no boot
    }
  }, []);

  useEffect(() => {
    void refreshAssets();
    void refreshTelemetry();
    void refreshVoiceStatus();

    let pollInFlight = false;
    const pollTelemetryIfVisible = async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        if (await isWindowHiddenOrMinimized()) {
          return;
        }
        await refreshTelemetry();
      } finally {
        pollInFlight = false;
      }
    };

    const timer = window.setInterval(() => {
      void pollTelemetryIfVisible();
    }, 5000);

    const handleVisibilityChange = () => {
      if (!document.hidden) {
        void pollTelemetryIfVisible();
      }
    };
    document.addEventListener("visibilitychange", handleVisibilityChange);

    let disposed = false;
    let unlistenLog: (() => void) | undefined;
    let unlistenStatus: (() => void) | undefined;
    let unlistenVoiceStatus: (() => void) | undefined;
    let unlistenVoiceLevel: (() => void) | undefined;

    void api
      .onCalebLog((line) => {
        if (disposed) return;
        setLogs((prev) => [...prev.slice(-149), line]);
      })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlistenLog = fn;
        }
      });

    void api
      .onCalebStatus((nextStatus) => {
        if (disposed) return;
        setStatus(nextStatus);
      })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlistenStatus = fn;
        }
      });

    void api
      .onVoiceStatus((nextVoice) => {
        if (disposed) return;
        setVoiceStatus(nextVoice);
      })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlistenVoiceStatus = fn;
        }
      });

    void api
      .onVoiceLevel((lvl) => {
        if (disposed) return;
        setAudioLevel(Number.isFinite(lvl) ? Math.max(0, Math.min(1, lvl)) : 0);
      })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlistenVoiceLevel = fn;
        }
      });

    return () => {
      disposed = true;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", handleVisibilityChange);
      unlistenLog?.();
      unlistenStatus?.();
      unlistenVoiceStatus?.();
      unlistenVoiceLevel?.();
    };
  }, [refreshAssets, refreshTelemetry, refreshVoiceStatus]);

  const handleStartEngine = async () => {
    setEngineBusy(true);
    setEngineError(null);
    setChatContextUsed(null);
    try {
      const nextStatus = await api.startLlm(config);
      setStatus(nextStatus);
      await refreshTelemetry();
    } catch (err) {
      setEngineError(String(err));
      await refreshTelemetry();
    } finally {
      setEngineBusy(false);
    }
  };

  const handleStopEngine = async () => {
    setEngineBusy(true);
    setEngineError(null);
    try {
      const nextStatus = await api.stopLlm();
      setStatus(nextStatus);
      setChatContextUsed(null);
      await refreshTelemetry();
    } catch (err) {
      setEngineError(String(err));
    } finally {
      setEngineBusy(false);
    }
  };

  const handleUpdateVoiceConfig = async (next: VoiceConfig) => {
    const updated = await api.updateVoiceConfig(next);
    setVoiceStatus(updated);
  };

  const handleToggleMascote = async () => {
    const currentlyVisible = Boolean(
      voiceStatus?.config.mascoteEnabled && voiceStatus?.config.mascoteVisible
    );
    const updated = await api.setMascoteVisible(!currentlyVisible);
    setVoiceStatus(updated);
  };

  const voiceConfig = voiceStatus?.config ?? DEFAULT_VOICE_CONFIG;

  return (
    <div className="app-shell">
      <StatusHeader
        activeTab={activeTab}
        onTabChange={setActiveTab}
        status={status}
        vram={vram}
        voiceStatus={voiceStatus}
        chatContextUsed={chatContextUsed}
        engineBusy={engineBusy}
        onStopEngine={() => void handleStopEngine()}
        onStartQuick={() => void handleStartEngine()}
        onToggleMascote={() => void handleToggleMascote()}
      />

      <main className="app-main">
        <GgufPanel
          hidden={activeTab !== "gguf"}
          config={config}
          onChangeConfig={setConfig}
          genParams={genParams}
          onChangeGenParams={setGenParams}
          systemPrompt={systemPrompt}
          onChangeSystemPrompt={setSystemPrompt}
          inventory={inventory}
          profiles={profiles}
          workspace={workspace}
          logs={logs}
          engineError={engineError}
          onRefreshAssets={refreshAssets}
        />

        <ChatPanel
          hidden={activeTab !== "chat"}
          status={status}
          profiles={profiles}
          genParams={genParams}
          systemPrompt={systemPrompt}
          voiceConfig={voiceConfig}
          audioLevel={audioLevel}
          activeRecordingKind={voiceStatus?.visual.recordingKind ?? null}
          onTurnComplete={(usageTotal) => {
            if (typeof usageTotal === "number" && usageTotal > 0) {
              setChatContextUsed(usageTotal);
            }
            void refreshTelemetry();
          }}
        />

        <AudioHangaiPanel
          hidden={activeTab !== "voice"}
          voiceStatus={voiceStatus}
          audioLevel={audioLevel}
          onUpdateVoiceConfig={handleUpdateVoiceConfig}
          onRefreshVoiceStatus={refreshVoiceStatus}
        />
      </main>
    </div>
  );
}
