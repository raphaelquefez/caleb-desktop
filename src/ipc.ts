import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AudioInputDevice,
  KcppsProfileEntry,
  KnowledgeArticle,
  KnowledgeRagResult,
  KnowledgeSearchResponse,
  LlmLaunchConfig,
  LlmStatus,
  MascoteVisualState,
  ModelsInventory,
  TtsResult,
  VoiceConfig,
  VoiceRuntimeStatus,
  VramStatus,
  WorkspaceInfo,
  ZimLibraryInfo,
} from "./types";

export const api = {
  getWorkspaceInfo: () => invoke<WorkspaceInfo>("get_workspace_info"),
  listModels: () => invoke<ModelsInventory>("list_models"),
  listProfiles: () => invoke<KcppsProfileEntry[]>("list_profiles"),
  readProfile: (filename: string) =>
    invoke<LlmLaunchConfig>("read_profile", { filename }),
  saveProfile: (filename: string, config: LlmLaunchConfig) =>
    invoke<KcppsProfileEntry>("save_profile", { filename, config }),
  deleteProfile: (filename: string) =>
    invoke<void>("delete_profile", { filename }),
  buildCliPreview: (config: LlmLaunchConfig) =>
    invoke<string[]>("build_cli_preview", { config }),
  startLlm: (config: LlmLaunchConfig) =>
    invoke<LlmStatus>("start_llm", { config }),
  stopLlm: () => invoke<LlmStatus>("stop_llm"),
  getLlmStatus: () => invoke<LlmStatus>("get_llm_status"),
  getVramStatus: () => invoke<VramStatus>("get_vram_status"),

  // Voz (Whisper STT + Kokoro TTS) & Mascote Hangai
  getVoiceStatus: () => invoke<VoiceRuntimeStatus>("get_voice_status"),
  updateVoiceConfig: (config: VoiceConfig) =>
    invoke<VoiceRuntimeStatus>("update_voice_config", { config }),
  listMicrophones: () => invoke<AudioInputDevice[]>("list_microphones"),
  setMascoteVisible: (visible: boolean) =>
    invoke<VoiceRuntimeStatus>("set_mascote_visible", { visible }),
  mascoteDragStart: () => invoke<void>("mascote_drag_start"),
  mascoteDragUpdate: () => invoke<boolean>("mascote_drag_update"),
  mascoteDragEnd: () => invoke<void>("mascote_drag_end"),
  mascoteClick: () => invoke<void>("mascote_click"),
  mascoteOpenContextMenu: () => invoke<void>("mascote_open_context_menu"),
  mascoteWave: () => invoke<void>("mascote_wave"),
  mascoteSetSleepyHint: (sleepy: boolean) =>
    invoke<void>("mascote_set_sleepy_hint", { sleepy }),
  triggerVoiceAction: (mode: "dictate" | "edit") =>
    invoke<void>("trigger_voice_action", { mode }),
  startChatDictation: () => invoke<void>("start_chat_dictation"),
  stopChatDictation: () => invoke<string>("stop_chat_dictation"),
  cancelVoiceRecording: () => invoke<void>("cancel_voice_recording"),
  synthesizeTts: (text: string, voiceName?: string, speed?: number) =>
    invoke<TtsResult>("synthesize_tts", {
      text,
      voiceName: voiceName ?? null,
      speed: speed ?? null,
    }),
  hideMainToTray: () => invoke<void>("hide_main_to_tray"),

  // Módulo de Conhecimento Offline (.zim, zero porta HTTP)
  listKnowledgeZims: () => invoke<ZimLibraryInfo[]>("list_knowledge_zims"),
  searchKnowledge: (query: string, zimFile?: string, limit?: number) =>
    invoke<KnowledgeSearchResponse>("search_knowledge", {
      query,
      zimFile: zimFile ?? null,
      limit: limit ?? 10,
    }),
  readKnowledgeArticle: (zimFile: string, url: string, maxChars?: number) =>
    invoke<KnowledgeArticle>("read_knowledge_article", {
      zimFile,
      url,
      maxChars: maxChars ?? null,
    }),
  queryKnowledgeRag: (query: string, topK?: number, tokenBudget?: number) =>
    invoke<KnowledgeRagResult>("query_knowledge_rag", {
      query,
      topK: topK ?? 5,
      tokenBudget: tokenBudget ?? 1500,
    }),

  // Eventos Tauri
  onCalebLog: (handler: (line: string) => void): Promise<UnlistenFn> =>
    listen<string>("caleb://log", (event) => handler(event.payload)),
  onCalebStatus: (handler: (status: LlmStatus) => void): Promise<UnlistenFn> =>
    listen<LlmStatus>("caleb://status", (event) => handler(event.payload)),
  onVoiceConfig: (handler: (config: VoiceConfig) => void): Promise<UnlistenFn> =>
    listen<VoiceConfig>("voice://config", (event) => handler(event.payload)),
  onMascoteState: (
    handler: (visual: MascoteVisualState) => void
  ): Promise<UnlistenFn> =>
    listen<MascoteVisualState>("voice://mascote-state", (event) =>
      handler(event.payload)
    ),
  onVoiceStatus: (
    handler: (status: VoiceRuntimeStatus) => void
  ): Promise<UnlistenFn> =>
    listen<VoiceRuntimeStatus>("voice://status", (event) =>
      handler(event.payload)
    ),
  onVoiceLevel: (handler: (level: number) => void): Promise<UnlistenFn> =>
    listen<number>("voice://level", (event) => handler(event.payload)),
  onChatTranscript: (handler: (text: string) => void): Promise<UnlistenFn> =>
    listen<string>("voice://chat-transcript", (event) =>
      handler(event.payload)
    ),
};
