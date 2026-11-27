import { useEffect, useId, useRef, useState, type CSSProperties } from "react";
import { api } from "../ipc";
import type {
  GenerationParams,
  HardwareBackend,
  JinjaThinkOption,
  KcppsProfileEntry,
  LlmLaunchConfig,
  ModelsInventory,
  QuantKvOption,
  ReasoningEffortOption,
  WorkspaceInfo,
} from "../types";
import { CompactSlider } from "./CompactSlider";
import { InfoTooltip } from "./InfoTooltip";

const TOOLTIPS = {
  // Hardware & Offload
  backend:
    "Motor de aceleração usado pelo CALEB.exe. Vulkan funciona na maioria das GPUs; CUDA é exclusivo NVIDIA; CPU roda apenas no processador (sem usar VRAM).",
  gpuLayers:
    "Quantidade de camadas do modelo carregadas na VRAM da GPU. Em Auto (-1), o motor tenta enviar todas as camadas possíveis para máxima velocidade.",
  threads:
    "Número de threads de CPU usadas durante a geração de tokens. Em Auto, o motor escolhe automaticamente conforme os núcleos físicos.",
  blasThreads:
    "Threads de CPU dedicadas ao processamento inicial do prompt (prefill / BLAS). Em Auto, ajusta automaticamente para o processador.",
  batchSize:
    "Quantidade de tokens processados por lote no prompt. Valores maiores (512–1024) aceleram prompts longos, mas usam mais memória temporária.",
  ubatchSize:
    "Sub-lote físico processado por vez dentro de cada batch. Em Auto, o motor equilibra velocidade e uso de VRAM automaticamente.",
  autofit:
    "Calcula automaticamente quantas camadas e tamanho de contexto cabem na VRAM livre da GPU para evitar erros de falta de memória (OOM).",
  autofitPadding:
    "Margem de segurança em MB que o Autofit deixa livre na VRAM para o sistema operacional, monitor ou outros programas (como Whisper).",
  deviceIds:
    "Índice numérico da GPU desejada (ex.: 0 para a GPU principal, ou 0,1 em multi-GPU). Deixe vazio para detecção automática.",
  // Memória & Flags de Hardware
  highPriority:
    "Eleva a prioridade do processo CALEB.exe no Windows para reduzir engasgos na geração quando outros aplicativos estão abertos.",
  mmap:
    "Mapeia o arquivo .gguf diretamente do disco para a RAM (mmap), acelerando muito o carregamento inicial e reduzindo picos de memória.",
  noAvx2:
    "Desativa instruções AVX2 da CPU. Útil apenas em processadores mais antigos sem suporte a AVX2 ou para evitar travamentos de compatibilidade.",
  mlock:
    "Trava os pesos do modelo na memória RAM física (mlock), impedindo que o Windows mova o modelo para o arquivo de paginação (swap).",
  directIo:
    "Lê o arquivo do modelo diretamente do SSD sem passar pelo cache de arquivos do sistema, economizando RAM em máquinas com pouca memória livre.",
  // Contexto, Cache KV & Visão
  contextSize:
    "Tamanho máximo da janela de memória da conversa em tokens (prompt + histórico + resposta). Valores maiores aumentam bastante o uso de VRAM.",
  ctxPresets:
    "Atalhos rápidos para definir tamanhos padrão de janela de contexto (de 4k até 64k tokens).",
  defaultGen:
    "Quantidade padrão de tokens que o motor reserva para cada resposta gerada quando o cliente não especifica um limite.",
  smartCache:
    "Número de slots de cache inteligente de KV na memória para reutilizar prefixos e conversas sem reprocessar todo o prompt do zero.",
  quantKv:
    "Precisão de quantização do cache KV (memória de contexto). Formatos como q8_0 e q4_0 economizam muita VRAM em contextos longos com perda mínima.",
  // Flags de Cache & Contexto
  flashAttention:
    "Otimização de atenção que reduz uso de VRAM e acelera contextos longos (ativa por padrão no KoboldCpp; desativar envia --noflashattention).",
  fastForward:
    "Reaproveita o cache KV já calculado quando o prompt compartilha o mesmo prefixo, acelerando muito respostas em sequência.",
  contextShift:
    "Quando a conversa atinge o limite de contexto, descarta automaticamente tokens antigos para continuar gerando sem travar nem reprocessar tudo.",
  swa:
    "Usa Sliding Window Attention no cache KV para modelos compatíveis, reduzindo consumo de memória em janelas muito longas.",
  // Visão Multimodal
  mmproj:
    "Arquivo projetor multimodal (mmproj) necessário para modelos de visão (VL) conseguirem enxergar e analisar imagens.",
  visionMaxRes:
    "Resolução máxima em pixels usada para redimensionar imagens antes de enviá-las ao codificador visual. Valores maiores preservam detalhes, mas usam mais tokens.",
  mmprojCpu:
    "Executa o codificador de imagem (CLIP/mmproj) na CPU em vez da GPU, poupando VRAM quando a placa de vídeo está no limite.",
  // Template, Thinking & Geração
  jinja:
    "Usa o template Jinja embutido no arquivo GGUF para formatar mensagens de sistema, usuário, assistente e blocos de raciocínio corretamente.",
  jinjaThink:
    "Controla se modelos com raciocínio interno (<think>) devem ativar (true), desativar (false) ou seguir o padrão do template (default).",
  reasoningEffort:
    "Define a profundidade do raciocínio interno em modelos compatíveis (de none/low para respostas rápidas até high/xhigh para análises profundas).",
  // Amostragem (Chat)
  temperature:
    "Controla a criatividade e aleatoriedade das respostas. Valores baixos (0.1–0.4) são mais precisos e determinísticos; altos (0.8–1.2) ficam mais criativos.",
  topP:
    "Amostragem por núcleo (nucleus sampling): considera apenas o menor conjunto de palavras cuja probabilidade acumulada atinge P (ex.: 0.90 = 90%).",
  topK:
    "Limita a escolha da próxima palavra às K opções mais prováveis. Valores menores reduzem desvios; 0 desativa esse filtro.",
  repPen:
    "Penalidade contra repetições de palavras e frases já geradas. 1.0 desativa; valores entre 1.05 e 1.20 ajudam a evitar loops de texto.",
  maxTokens:
    "Limite máximo de tokens que o modelo pode gerar em uma única resposta no Chat.",
} as const;

const BATCH_SEGMENTS = [128, 256, 512, 1024];
const UBATCH_SEGMENTS = [-1, 128, 256, 512, 1024];
const QUANT_KV_OPTIONS: QuantKvOption[] = ["f16", "bf16", "q8_0", "q5_1", "q4_0"];
const JINJA_THINK_OPTIONS: JinjaThinkOption[] = ["default", "true", "false"];
const REASONING_EFFORT_OPTIONS: ReasoningEffortOption[] = [
  "default",
  "none",
  "low",
  "medium",
  "high",
  "xhigh",
];
const CTX_PRESETS = [4096, 8192, 16384, 24576, 32768, 65536];
const BACKEND_OPTIONS: ReadonlyArray<[HardwareBackend, string]> = [
  ["vulkan", "Vulkan"],
  ["cuda", "CUDA"],
  ["cpu", "CPU"],
];

const PAGES = [
  { id: 0, label: "Página 1 · Configurações & CLI" },
  { id: 1, label: "Página 2 · System Prompt & Logs" },
] as const;

interface GgufPanelProps {
  hidden?: boolean;
  config: LlmLaunchConfig;
  onChangeConfig: (next: LlmLaunchConfig) => void;
  genParams: GenerationParams;
  onChangeGenParams: (next: GenerationParams) => void;
  systemPrompt: string;
  onChangeSystemPrompt: (next: string) => void;
  inventory: ModelsInventory;
  profiles: KcppsProfileEntry[];
  workspace: WorkspaceInfo | null;
  logs: string[];
  engineError: string | null;
  onRefreshAssets: () => Promise<void>;
}

export function GgufPanel({
  hidden = false,
  config,
  onChangeConfig,
  genParams,
  onChangeGenParams,
  systemPrompt,
  onChangeSystemPrompt,
  inventory,
  profiles,
  workspace,
  logs,
  engineError,
  onRefreshAssets,
}: GgufPanelProps) {
  const uid = useId();
  const logsPreRef = useRef<HTMLPreElement | null>(null);
  const profileMenuRef = useRef<HTMLDivElement | null>(null);
  const [activePage, setActivePage] = useState<number>(0);
  const [selectedProfile, setSelectedProfile] = useState<string>("");
  const [profileNameInput, setProfileNameInput] = useState<string>("");
  const [profileMessage, setProfileMessage] = useState<string | null>(null);
  const [profileError, setProfileError] = useState<string | null>(null);
  const [profileMenuOpen, setProfileMenuOpen] = useState<boolean>(false);
  const [confirmDeleteFile, setConfirmDeleteFile] = useState<string | null>(null);
  const [cliPreview, setCliPreview] = useState<string[]>([]);
  const [cliPreviewErr, setCliPreviewErr] = useState<string | null>(null);

  useEffect(() => {
    if (config.profileName && !profileNameInput) {
      setProfileNameInput(config.profileName);
    }
  }, [config.profileName, profileNameInput]);

  useEffect(() => {
    let cancelled = false;
    api
      .buildCliPreview(config)
      .then((args) => {
        if (!cancelled) {
          setCliPreview(args);
          setCliPreviewErr(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setCliPreview([]);
          setCliPreviewErr(String(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [config]);

  // Fecha o menu de perfis ao clicar fora ou pressionar Esc
  useEffect(() => {
    if (!profileMenuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (profileMenuRef.current && !profileMenuRef.current.contains(e.target as Node)) {
        setProfileMenuOpen(false);
        setConfirmDeleteFile(null);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setProfileMenuOpen(false);
        setConfirmDeleteFile(null);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [profileMenuOpen]);

  // Auto-scroll suave do console lateral quando o usuário estiver próximo do fim
  useEffect(() => {
    const pre = logsPreRef.current;
    if (!pre) return;
    const dist = pre.scrollHeight - pre.scrollTop - pre.clientHeight;
    if (dist < 100) {
      pre.scrollTop = pre.scrollHeight;
    }
  }, [logs]);

  const update = <K extends keyof LlmLaunchConfig>(
    key: K,
    value: LlmLaunchConfig[K]
  ) => {
    onChangeConfig({ ...config, [key]: value });
  };

  const updateContextSize = (rawNextCtx: number) => {
    const safeCtx = Math.min(524288, Math.max(256, Math.round(rawNextCtx)));
    let nextGen = config.defaultGenAmt;
    if (nextGen >= safeCtx) {
      nextGen =
        safeCtx > 512
          ? Math.max(256, Math.floor((safeCtx - 1) / 256) * 256)
          : Math.max(1, safeCtx - 1);
    }
    onChangeConfig({
      ...config,
      contextSize: safeCtx,
      defaultGenAmt: nextGen,
    });
  };

  const updateDefaultGenAmt = (rawNextGen: number) => {
    const maxAllowed = Math.max(1, config.contextSize - 1);
    const safeGen = Math.min(maxAllowed, Math.max(1, Math.round(rawNextGen)));
    update("defaultGenAmt", safeGen);
  };

  const updateGen = <K extends keyof GenerationParams>(
    key: K,
    value: GenerationParams[K]
  ) => {
    onChangeGenParams({ ...genParams, [key]: value });
  };

  const handleLoadProfile = async (filename: string) => {
    if (!filename) return;
    setProfileError(null);
    setProfileMessage(null);
    setConfirmDeleteFile(null);
    setProfileMenuOpen(false);
    try {
      const loaded = await api.readProfile(filename);
      onChangeConfig({
        ...loaded,
        routerMode: config.routerMode,
        baseConfig: config.baseConfig,
        reqTimeout: config.reqTimeout,
        profileName: filename,
      });
      setSelectedProfile(filename);
      setProfileNameInput(filename);
      setProfileMessage(`Perfil "${filename}" carregado.`);
    } catch (err) {
      setProfileError(String(err));
    }
  };

  const handleSaveProfile = async () => {
    const rawName = (profileNameInput || selectedProfile || "").trim();
    if (!rawName) {
      setProfileError("Informe um nome para salvar o perfil .kcpps.");
      return;
    }
    setProfileError(null);
    setProfileMessage(null);
    setConfirmDeleteFile(null);
    try {
      const saved = await api.saveProfile(rawName, config);
      await onRefreshAssets();
      setSelectedProfile(saved.filename);
      setProfileNameInput(saved.filename);
      onChangeConfig({ ...config, profileName: saved.filename });
      setProfileMessage(`Perfil "${saved.filename}" salvo em Perfis_Kcpps.`);
    } catch (err) {
      setProfileError(String(err));
    }
  };

  const handleDeleteProfileByName = async (target: string) => {
    if (!target) return;
    if (confirmDeleteFile !== target) {
      setConfirmDeleteFile(target);
      return;
    }
    setProfileError(null);
    setProfileMessage(null);
    try {
      await api.deleteProfile(target);
      await onRefreshAssets();
      setConfirmDeleteFile(null);
      if (selectedProfile === target) {
        setSelectedProfile("");
      }
      if (profileNameInput.trim() === target) {
        setProfileNameInput("");
      }
      if (config.profileName === target) {
        onChangeConfig({ ...config, profileName: null });
      }
      setProfileMessage(`Perfil "${target}" removido.`);
    } catch (err) {
      setProfileError(String(err));
      setConfirmDeleteFile(null);
    }
  };

  const hasVision = Boolean(config.mmprojFile && config.mmprojFile.trim().length > 0);
  const isCpu = config.backend === "cpu";
  const isGpuAuto = config.gpuLayers === -1;

  const defaultGenSliderMin = config.contextSize > 512 ? 256 : 1;
  const defaultGenSliderMax =
    config.contextSize > 512
      ? Math.min(8192, Math.max(256, Math.floor((config.contextSize - 1) / 256) * 256))
      : Math.max(1, config.contextSize - 1);
  const defaultGenSliderStep = config.contextSize > 512 ? 256 : 1;

  const threadsSliderMax = Math.max(4, config.threads ?? 4);
  const blasThreadsSliderMax = Math.max(4, config.blasThreads ?? 4);
  const smartCacheSliderMax = Math.max(8, config.smartCache);

  const batchChoices = BATCH_SEGMENTS.includes(config.batchSize)
    ? BATCH_SEGMENTS
    : [...BATCH_SEGMENTS, config.batchSize];
  const ubatchChoices = UBATCH_SEGMENTS.includes(config.ubatchSize)
    ? UBATCH_SEGMENTS
    : [...UBATCH_SEGMENTS, config.ubatchSize];

  const trackStyle = {
    "--page-index": String(activePage),
  } as CSSProperties;

  return (
    <section
      id="panel-gguf"
      role="tabpanel"
      aria-labelledby="tab-gguf"
      hidden={hidden}
      className="panel-gguf tab-panel"
    >
      <div className="bench-layout">
        {/* NÍVEL 1: Barra Superior de Perfil & Modelo */}
        <div className="mac-card gguf-toolbar">
          <div className="gguf-toolbar-row">
            <div className="toolbar-segment-block">
              <span className="toolbar-label" id={`${uid}-mode-lbl`}>
                Modo
              </span>
              <div
                className="segmented-control"
                role="group"
                aria-labelledby={`${uid}-mode-lbl`}
              >
                <button
                  type="button"
                  className={`seg-btn ${!config.routerMode ? "is-active" : ""}`}
                  aria-pressed={!config.routerMode}
                  onClick={() => update("routerMode", false)}
                >
                  Único
                </button>
                <button
                  type="button"
                  className={`seg-btn ${config.routerMode ? "is-active" : ""}`}
                  aria-pressed={config.routerMode}
                  onClick={() => update("routerMode", true)}
                >
                  Router
                </button>
              </div>
            </div>

            <div className="toolbar-sep" aria-hidden="true" />

            {!config.routerMode ? (
              <div className="toolbar-field toolbar-field--model">
                <label htmlFor={`${uid}-model`} className="toolbar-label">
                  Modelo GGUF
                </label>
                <select
                  id={`${uid}-model`}
                  className="mac-select"
                  value={config.modelFile}
                  onChange={(e) => update("modelFile", e.target.value)}
                >
                  {inventory.models.length === 0 ? (
                    <option value="">Nenhum .gguf encontrado em ./Modelos</option>
                  ) : (
                    <>
                      <option value="">Selecione um modelo .gguf...</option>
                      {inventory.models.map((m) => (
                        <option key={m.name} value={m.name}>
                          {m.name} ({m.sizeMb.toLocaleString("pt-BR")} MB)
                        </option>
                      ))}
                    </>
                  )}
                </select>
              </div>
            ) : (
              <div className="toolbar-router-pair">
                <div className="toolbar-field toolbar-field--model">
                  <label htmlFor={`${uid}-basecfg`} className="toolbar-label">
                    Base Config
                  </label>
                  <select
                    id={`${uid}-basecfg`}
                    className="mac-select"
                    value={config.baseConfig ?? ""}
                    onChange={(e) => update("baseConfig", e.target.value || null)}
                  >
                    <option value="">Sob demanda (--nomodel)</option>
                    {profiles.map((p) => (
                      <option key={p.filename} value={p.filename}>
                        {p.filename}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="toolbar-field toolbar-field--timeout">
                  <label htmlFor={`${uid}-reqtimeout`} className="toolbar-label">
                    Timeout (s)
                  </label>
                  <input
                    id={`${uid}-reqtimeout`}
                    type="number"
                    className="mac-input mac-input--num"
                    min={0}
                    max={86400}
                    value={config.reqTimeout ?? 0}
                    onChange={(e) =>
                      update(
                        "reqTimeout",
                        Math.max(0, Number.parseInt(e.target.value || "0", 10))
                      )
                    }
                  />
                </div>
              </div>
            )}

            <div className="toolbar-sep" aria-hidden="true" />

            <div className="toolbar-field toolbar-field--profile">
              <span className="toolbar-label" id={`${uid}-profile-lbl`}>
                Perfil ({profiles.length})
              </span>
              <div className="inline-actions">
                <div ref={profileMenuRef} className="profile-menu">
                  <button
                    type="button"
                    className={`profile-menu-trigger ${selectedProfile ? "" : "is-placeholder"}`}
                    aria-labelledby={`${uid}-profile-lbl`}
                    aria-haspopup="menu"
                    aria-expanded={profileMenuOpen}
                    onClick={() => {
                      setProfileMenuOpen((open) => !open);
                      setConfirmDeleteFile(null);
                    }}
                  >
                    <span className="truncate">
                      {selectedProfile || "Carregar .kcpps..."}
                    </span>
                    <svg
                      className="profile-menu-chevron"
                      viewBox="0 0 16 16"
                      width="12"
                      height="12"
                      fill="none"
                      aria-hidden="true"
                    >
                      <path
                        d="M4 6l4 4 4-4"
                        stroke="currentColor"
                        strokeWidth="1.6"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </button>

                  {profileMenuOpen && (
                    <div className="profile-menu-popover" role="menu">
                      {profiles.length === 0 ? (
                        <div className="profile-menu-empty">
                          Nenhum perfil .kcpps salvo
                        </div>
                      ) : (
                        profiles.map((p) => {
                          const isSelected = selectedProfile === p.filename;
                          const isConfirming = confirmDeleteFile === p.filename;
                          return (
                            <div
                              key={p.filename}
                              className={`profile-menu-item ${isSelected ? "is-selected" : ""}`}
                            >
                              <button
                                type="button"
                                role="menuitem"
                                className="profile-menu-select"
                                onClick={() => void handleLoadProfile(p.filename)}
                              >
                                <span className="profile-menu-name truncate">
                                  {p.filename}
                                </span>
                                <span className="profile-menu-meta">
                                  {p.contextSize} · {p.quantKv}
                                </span>
                              </button>
                              <button
                                type="button"
                                className={`profile-menu-trash ${isConfirming ? "is-confirm" : ""}`}
                                title={
                                  isConfirming
                                    ? `Clique novamente para excluir "${p.filename}"`
                                    : `Excluir perfil "${p.filename}"`
                                }
                                aria-label={
                                  isConfirming
                                    ? `Confirmar exclusão de ${p.filename}`
                                    : `Excluir perfil ${p.filename}`
                                }
                                onClick={(e) => {
                                  e.stopPropagation();
                                  void handleDeleteProfileByName(p.filename);
                                }}
                              >
                                {isConfirming ? (
                                  <span className="profile-trash-confirm">Excluir?</span>
                                ) : (
                                  <svg
                                    viewBox="0 0 24 24"
                                    width="13"
                                    height="13"
                                    fill="none"
                                    stroke="currentColor"
                                    strokeWidth="2"
                                    strokeLinecap="round"
                                    strokeLinejoin="round"
                                    aria-hidden="true"
                                  >
                                    <polyline points="3 6 5 6 21 6" />
                                    <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
                                    <path d="M10 11v6" />
                                    <path d="M14 11v6" />
                                    <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" />
                                  </svg>
                                )}
                              </button>
                            </div>
                          );
                        })
                      )}
                    </div>
                  )}
                </div>

                <button
                  type="button"
                  className="btn btn-secondary btn-icon"
                  disabled={!selectedProfile}
                  title="Recarregar perfil selecionado"
                  aria-label="Recarregar perfil selecionado"
                  onClick={() => void handleLoadProfile(selectedProfile)}
                >
                  ↻
                </button>
              </div>
            </div>

            <div className="toolbar-field toolbar-field--save">
              <label htmlFor={`${uid}-profile-name`} className="visually-hidden">
                Nome do perfil .kcpps
              </label>
              <div className="inline-actions">
                <input
                  id={`${uid}-profile-name`}
                  type="text"
                  className="mac-input"
                  placeholder="Nome_Perfil.kcpps"
                  value={profileNameInput}
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  onChange={(e) => {
                    setProfileNameInput(e.target.value);
                    setConfirmDeleteFile(null);
                  }}
                />
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => void handleSaveProfile()}
                >
                  Salvar
                </button>
              </div>
            </div>
          </div>

          {config.routerMode && (
            <div className="router-notice" role="status">
              <strong>Router Mode:</strong>{" "}
              <code>--routermode --admin --admindir ./Perfis_Kcpps</code>
              {profiles.length === 0
                ? " — salve ao menos um perfil .kcpps para selecionar modelos no Chat."
                : ` · ${profiles.length} perfil(is) prontos para hotswap.`}
            </div>
          )}

          {(profileMessage || profileError) && (
            <div
              className={`feedback-banner ${profileError ? "is-error" : "is-ok"}`}
              role={profileError ? "alert" : "status"}
            >
              {profileError || profileMessage}
            </div>
          )}

          {engineError && (
            <div className="feedback-banner is-error" role="alert">
              {engineError}
            </div>
          )}
        </div>

        {/* NÍVEL 2: Carrossel Horizontal de 2 Folhas (Página 1: 3 Colunas + CLI | Página 2: Logs do Motor) */}
        <div className="gguf-pager-pane">
          <div className="pager-viewport">
            <div className="pager-track" style={trackStyle}>
              {/* FOLHA 1: 3 Colunas (Hardware, Contexto/KV/Visão, Template/Geração + CLI) */}
              <div
                className="pager-slide"
                aria-hidden={activePage !== 0}
                inert={activePage !== 0}
              >
                <div className="bench-grid">
                    {/* Hardware & Offload */}
                    <div className="mac-group">
                      <h2 className="mac-group-title" id={`${uid}-grp-hw`}>
                        Hardware &amp; Offload
                      </h2>
                      <div
                        className="mac-card inspector-card"
                        role="region"
                        aria-labelledby={`${uid}-grp-hw`}
                      >
                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.backend} className="inspector-label-wrap">
                            <div className="inspector-label-group">
                              <span className="inspector-label" id={`${uid}-bk-lbl`}>
                                Backend
                              </span>
                            </div>
                          </InfoTooltip>
                          <div
                            className="segmented-control"
                            role="group"
                            aria-labelledby={`${uid}-bk-lbl`}
                          >
                            {BACKEND_OPTIONS.map(([val, label]) => (
                              <button
                                key={val}
                                type="button"
                                className={`seg-btn ${config.backend === val ? "is-active" : ""}`}
                                aria-pressed={config.backend === val}
                                onClick={() => update("backend", val)}
                              >
                                {label}
                              </button>
                            ))}
                          </div>
                        </div>

                        <CompactSlider
                          id={`${uid}-gpulayers`}
                          label="GPU Layers"
                          flag="--gpulayers"
                          tooltip={TOOLTIPS.gpuLayers}
                          value={isGpuAuto ? 99 : config.gpuLayers}
                          min={0}
                          max={Math.max(99, isGpuAuto ? 99 : config.gpuLayers)}
                          step={1}
                          disabled={isCpu}
                          editable={!isGpuAuto}
                          editMin={0}
                          editMax={999}
                          displayValue={
                            isCpu ? "CPU" : isGpuAuto ? "Auto (-1)" : String(config.gpuLayers)
                          }
                          ariaValueText={isGpuAuto ? "Auto (-1)" : `${config.gpuLayers} camadas`}
                          headerExtra={
                            <button
                              type="button"
                              className={`btn-chip ${isGpuAuto ? "is-active" : ""}`}
                              aria-pressed={isGpuAuto}
                              disabled={isCpu}
                              title="Auto (-1): offload automático de camadas para a GPU"
                              onClick={() => update("gpuLayers", isGpuAuto ? 99 : -1)}
                            >
                              Auto
                            </button>
                          }
                          onChange={(next) => update("gpuLayers", Math.max(0, Math.round(next)))}
                        />

                        <CompactSlider
                          id={`${uid}-threads`}
                          label="Threads"
                          flag="--threads"
                          tooltip={TOOLTIPS.threads}
                          value={config.threads ?? 4}
                          min={1}
                          max={threadsSliderMax}
                          step={1}
                          editable={config.threads !== null}
                          editMin={1}
                          editMax={256}
                          displayValue={config.threads === null ? "Auto" : String(config.threads)}
                          ariaValueText={
                            config.threads === null ? "Automático" : `${config.threads} threads`
                          }
                          headerExtra={
                            <button
                              type="button"
                              className={`btn-chip ${config.threads === null ? "is-active" : ""}`}
                              aria-pressed={config.threads === null}
                              onClick={() => update("threads", config.threads === null ? 4 : null)}
                            >
                              Auto
                            </button>
                          }
                          onChange={(next) => update("threads", Math.max(1, Math.round(next)))}
                        />

                        <CompactSlider
                          id={`${uid}-blasthreads`}
                          label="BLAS Threads"
                          flag="--blasthreads"
                          tooltip={TOOLTIPS.blasThreads}
                          value={config.blasThreads ?? 4}
                          min={1}
                          max={blasThreadsSliderMax}
                          step={1}
                          editable={config.blasThreads !== null}
                          editMin={1}
                          editMax={256}
                          displayValue={
                            config.blasThreads === null ? "Auto" : String(config.blasThreads)
                          }
                          ariaValueText={
                            config.blasThreads === null
                              ? "Automático"
                              : `${config.blasThreads} BLAS threads`
                          }
                          headerExtra={
                            <button
                              type="button"
                              className={`btn-chip ${config.blasThreads === null ? "is-active" : ""}`}
                              aria-pressed={config.blasThreads === null}
                              onClick={() =>
                                update("blasThreads", config.blasThreads === null ? 4 : null)
                              }
                            >
                              Auto
                            </button>
                          }
                          onChange={(next) => update("blasThreads", Math.max(1, Math.round(next)))}
                        />

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.batchSize} className="inspector-label-wrap">
                            <div className="inspector-label-group">
                              <span className="inspector-label" id={`${uid}-batch-lbl`}>
                                Batch Size
                              </span>
                              <span className="inspector-flag">--batchsize</span>
                            </div>
                          </InfoTooltip>
                          <div
                            className="segmented-control"
                            role="group"
                            aria-labelledby={`${uid}-batch-lbl`}
                          >
                            {batchChoices.map((b) => (
                              <button
                                key={b}
                                type="button"
                                className={`seg-btn ${config.batchSize === b ? "is-active" : ""}`}
                                aria-pressed={config.batchSize === b}
                                onClick={() => update("batchSize", b)}
                              >
                                {b === -1 ? "Off" : b}
                              </button>
                            ))}
                          </div>
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.ubatchSize} className="inspector-label-wrap">
                            <div className="inspector-label-group">
                              <span className="inspector-label" id={`${uid}-ubatch-lbl`}>
                                uBatch Size
                              </span>
                              <span className="inspector-flag">--ubatchsize</span>
                            </div>
                          </InfoTooltip>
                          <div
                            className="segmented-control"
                            role="group"
                            aria-labelledby={`${uid}-ubatch-lbl`}
                          >
                            {ubatchChoices.map((b) => (
                              <button
                                key={b}
                                type="button"
                                className={`seg-btn ${config.ubatchSize === b ? "is-active" : ""}`}
                                aria-pressed={config.ubatchSize === b}
                                onClick={() => update("ubatchSize", b)}
                              >
                                {b === -1 ? "Auto" : b}
                              </button>
                            ))}
                          </div>
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.autofit} className="inspector-label-wrap">
                            <label
                              htmlFor={`${uid}-autofit`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">Autofit VRAM</span>
                              <span className="inspector-flag">--autofit</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-autofit`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.autofit}
                            onChange={(e) => update("autofit", e.target.checked)}
                          />
                        </div>

                        <CompactSlider
                          id={`${uid}-autofitpad`}
                          label="Autofit Padding"
                          flag="MB"
                          tooltip={TOOLTIPS.autofitPadding}
                          value={config.autofitPadding ?? 1024}
                          min={0}
                          max={4096}
                          step={128}
                          editMax={16384}
                          disabled={!config.autofit}
                          onChange={(v) => update("autofitPadding", Math.max(0, Math.round(v)))}
                        />

                        <div className={`inspector-row ${isCpu ? "is-disabled" : ""}`}>
                          <InfoTooltip text={TOOLTIPS.deviceIds} className="inspector-label-wrap">
                            <label htmlFor={`${uid}-devids`} className="inspector-label-group">
                              <span className="inspector-label">Device IDs</span>
                              <span className="inspector-flag">opcional</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-devids`}
                            type="text"
                            className="mac-input inspector-text-input"
                            placeholder="Auto (ex: 0)"
                            disabled={isCpu}
                            value={config.gpuDeviceIds ?? ""}
                            autoCorrect="off"
                            spellCheck={false}
                            onChange={(e) =>
                              update("gpuDeviceIds", e.target.value.trim() || null)
                            }
                          />
                        </div>

                        <div className="inspector-subhead">Memória &amp; Flags de Hardware</div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.highPriority} className="inspector-label-wrap">
                            <label
                              htmlFor={`${uid}-highprio`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">High Priority</span>
                              <span className="inspector-flag">--highpriority</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-highprio`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.highPriority}
                            onChange={(e) => update("highPriority", e.target.checked)}
                          />
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.mmap} className="inspector-label-wrap">
                            <label
                              htmlFor={`${uid}-mmap`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">Memory Map</span>
                              <span className="inspector-flag">mmap</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-mmap`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.useMmap}
                            onChange={(e) => update("useMmap", e.target.checked)}
                          />
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.noAvx2} className="inspector-label-wrap">
                            <label
                              htmlFor={`${uid}-noavx2`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">Desativar AVX2</span>
                              <span className="inspector-flag">--noavx2</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-noavx2`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.noAvx2}
                            onChange={(e) => update("noAvx2", e.target.checked)}
                          />
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.mlock} className="inspector-label-wrap">
                            <label
                              htmlFor={`${uid}-mlock`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">Memory Lock</span>
                              <span className="inspector-flag">--usemlock</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-mlock`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.useMlock}
                            onChange={(e) => update("useMlock", e.target.checked)}
                          />
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.directIo} className="inspector-label-wrap">
                            <label
                              htmlFor={`${uid}-directio`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">Direct I/O</span>
                              <span className="inspector-flag">--usedirectio</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-directio`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.useDirectIo}
                            onChange={(e) => update("useDirectIo", e.target.checked)}
                          />
                        </div>
                      </div>
                    </div>

                    {/* Contexto, Cache KV & Visão Multimodal */}
                    <div className="mac-group">
                      <h2 className="mac-group-title" id={`${uid}-grp-ctx`}>
                        Contexto, Cache KV &amp; Visão
                      </h2>
                      <div
                        className="mac-card inspector-card"
                        role="region"
                        aria-labelledby={`${uid}-grp-ctx`}
                      >
                        <CompactSlider
                          id={`${uid}-ctx`}
                          label="Context Size"
                          flag="--contextsize"
                          tooltip={TOOLTIPS.contextSize}
                          value={config.contextSize}
                          min={2048}
                          max={65536}
                          step={2048}
                          editMin={256}
                          editMax={524288}
                          editStep={256}
                          ariaValueText={`${config.contextSize} tokens`}
                          onChange={updateContextSize}
                        />

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.ctxPresets} className="inspector-label-wrap">
                            <div className="inspector-label-group">
                              <span className="inspector-label" id={`${uid}-ctx-presets-lbl`}>
                                Presets
                              </span>
                            </div>
                          </InfoTooltip>
                          <div
                            className="segmented-control"
                            role="group"
                            aria-labelledby={`${uid}-ctx-presets-lbl`}
                          >
                            {CTX_PRESETS.map((preset) => (
                              <button
                                key={preset}
                                type="button"
                                className={`seg-btn ${config.contextSize === preset ? "is-active" : ""}`}
                                aria-pressed={config.contextSize === preset}
                                onClick={() => updateContextSize(preset)}
                              >
                                {preset / 1024}k
                              </button>
                            ))}
                          </div>
                        </div>

                        <CompactSlider
                          id={`${uid}-defgen`}
                          label="Default Gen"
                          flag="--defaultgenamt"
                          tooltip={TOOLTIPS.defaultGen}
                          value={config.defaultGenAmt}
                          min={defaultGenSliderMin}
                          max={defaultGenSliderMax}
                          step={defaultGenSliderStep}
                          editMin={1}
                          editMax={Math.max(1, config.contextSize - 1)}
                          editStep={64}
                          ariaValueText={`${config.defaultGenAmt} tokens`}
                          onChange={updateDefaultGenAmt}
                        />

                        <CompactSlider
                          id={`${uid}-smartcache`}
                          label="SmartCache"
                          flag="--smartcache"
                          tooltip={TOOLTIPS.smartCache}
                          value={config.smartCache}
                          min={0}
                          max={smartCacheSliderMax}
                          step={1}
                          editMin={0}
                          editMax={32}
                          ariaValueText={
                            config.smartCache === 0
                              ? "Desativado"
                              : `${config.smartCache} slots`
                          }
                          onChange={(next) =>
                            update("smartCache", Math.max(0, Math.round(next)))
                          }
                        />

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.quantKv} className="inspector-label-wrap">
                            <div className="inspector-label-group">
                              <span className="inspector-label" id={`${uid}-quantkv-lbl`}>
                                Quant KV
                              </span>
                              <span className="inspector-flag">--quantkv</span>
                            </div>
                          </InfoTooltip>
                          <div
                            className="segmented-control"
                            role="group"
                            aria-labelledby={`${uid}-quantkv-lbl`}
                          >
                            {QUANT_KV_OPTIONS.map((q) => (
                              <button
                                key={q}
                                type="button"
                                className={`seg-btn ${config.quantKv === q ? "is-active" : ""}`}
                                aria-pressed={config.quantKv === q}
                                onClick={() => update("quantKv", q)}
                              >
                                {q}
                              </button>
                            ))}
                          </div>
                        </div>

                        <div className="inspector-subhead">Flags de Cache &amp; Contexto</div>

                        <div className="inspector-row">
                          <InfoTooltip
                            text={TOOLTIPS.flashAttention}
                            className="inspector-label-wrap"
                          >
                            <label
                              htmlFor={`${uid}-fa`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">Flash Attention</span>
                              <span className="inspector-flag">ON padrão</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-fa`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.flashAttention}
                            onChange={(e) => update("flashAttention", e.target.checked)}
                          />
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip
                            text={TOOLTIPS.fastForward}
                            className="inspector-label-wrap"
                          >
                            <label
                              htmlFor={`${uid}-ff`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">Fast Forward</span>
                              <span className="inspector-flag">--nofastforward</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-ff`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.fastForward}
                            onChange={(e) => update("fastForward", e.target.checked)}
                          />
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip
                            text={TOOLTIPS.contextShift}
                            className="inspector-label-wrap"
                          >
                            <label
                              htmlFor={`${uid}-shift`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">Context Shift</span>
                              <span className="inspector-flag">--noshift</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-shift`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.contextShift}
                            onChange={(e) => update("contextShift", e.target.checked)}
                          />
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.swa} className="inspector-label-wrap">
                            <label
                              htmlFor={`${uid}-swa`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">SWA KV Cache</span>
                              <span className="inspector-flag">--noswa</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-swa`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.swa}
                            onChange={(e) => update("swa", e.target.checked)}
                          />
                        </div>

                        <div className="inspector-subhead">Visão Multimodal</div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.mmproj} className="inspector-label-wrap">
                            <label htmlFor={`${uid}-mmproj`} className="inspector-label-group">
                              <span className="inspector-label">Vision Projector</span>
                              <span className="inspector-flag">--mmproj</span>
                            </label>
                          </InfoTooltip>
                          <select
                            id={`${uid}-mmproj`}
                            className="mac-select inspector-select inspector-select--wide"
                            value={config.mmprojFile ?? ""}
                            onChange={(e) => update("mmprojFile", e.target.value || null)}
                          >
                            <option value="">Desativado (sem visão)</option>
                            {inventory.mmprojs.map((mp) => (
                              <option key={mp.name} value={mp.name}>
                                {mp.name} ({mp.sizeMb.toLocaleString("pt-BR")} MB)
                              </option>
                            ))}
                          </select>
                        </div>

                        <CompactSlider
                          id={`${uid}-visionres`}
                          label="Vision Max Res"
                          flag="px"
                          tooltip={TOOLTIPS.visionMaxRes}
                          value={config.visionMaxRes}
                          min={512}
                          max={2048}
                          step={64}
                          disabled={!hasVision}
                          onChange={(v) =>
                            update("visionMaxRes", Math.min(2048, Math.max(512, Math.round(v))))
                          }
                        />

                        <div className={`inspector-row ${!hasVision ? "is-disabled" : ""}`}>
                          <InfoTooltip text={TOOLTIPS.mmprojCpu} className="inspector-label-wrap">
                            <label
                              htmlFor={`${uid}-mmprojcpu`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">CLIP mmproj na CPU</span>
                              <span className="inspector-flag">--mmprojcpu</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-mmprojcpu`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            disabled={!hasVision}
                            checked={config.mmprojCpu}
                            onChange={(e) => update("mmprojCpu", e.target.checked)}
                          />
                        </div>
                      </div>
                    </div>

                    {/* Coluna 3: Template, Thinking, Geração & Linha de Comando (CLI) */}
                    <div className="mac-group">
                      <h2 className="mac-group-title" id={`${uid}-grp-gen`}>
                        Template, Thinking &amp; Geração
                      </h2>
                      <div
                        className="mac-card inspector-card"
                        role="region"
                        aria-labelledby={`${uid}-grp-gen`}
                      >
                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.jinja} className="inspector-label-wrap">
                            <label
                              htmlFor={`${uid}-jinja`}
                              className="inspector-label-group is-clickable"
                            >
                              <span className="inspector-label">Jinja Template</span>
                              <span className="inspector-flag">--jinja</span>
                            </label>
                          </InfoTooltip>
                          <input
                            id={`${uid}-jinja`}
                            type="checkbox"
                            role="switch"
                            className="mac-switch"
                            checked={config.jinja}
                            onChange={(e) => update("jinja", e.target.checked)}
                          />
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip text={TOOLTIPS.jinjaThink} className="inspector-label-wrap">
                            <div className="inspector-label-group">
                              <span className="inspector-label" id={`${uid}-jthink-lbl`}>
                                Think
                              </span>
                              <span className="inspector-flag">--jinjathink</span>
                            </div>
                          </InfoTooltip>
                          <div
                            className="segmented-control"
                            role="group"
                            aria-labelledby={`${uid}-jthink-lbl`}
                          >
                            {JINJA_THINK_OPTIONS.map((opt) => (
                              <button
                                key={opt}
                                type="button"
                                className={`seg-btn ${config.jinjaThink === opt ? "is-active" : ""}`}
                                aria-pressed={config.jinjaThink === opt}
                                onClick={() => update("jinjaThink", opt)}
                              >
                                {opt}
                              </button>
                            ))}
                          </div>
                        </div>

                        <div className="inspector-row">
                          <InfoTooltip
                            text={TOOLTIPS.reasoningEffort}
                            className="inspector-label-wrap"
                          >
                            <label htmlFor={`${uid}-reason`} className="inspector-label-group">
                              <span className="inspector-label">Reasoning Effort</span>
                              <span className="inspector-flag">--reasoning</span>
                            </label>
                          </InfoTooltip>
                          <select
                            id={`${uid}-reason`}
                            className="mac-select inspector-select"
                            value={config.reasoningEffort}
                            onChange={(e) =>
                              update("reasoningEffort", e.target.value as ReasoningEffortOption)
                            }
                          >
                            {REASONING_EFFORT_OPTIONS.map((opt) => (
                              <option key={opt} value={opt}>
                                {opt}
                              </option>
                            ))}
                          </select>
                        </div>

                        <div className="inspector-subhead">Amostragem (Chat)</div>

                        <CompactSlider
                          id={`${uid}-temp`}
                          label="Temperature"
                          tooltip={TOOLTIPS.temperature}
                          value={genParams.temperature}
                          min={0}
                          max={2}
                          step={0.05}
                          editMin={0}
                          editMax={2}
                          editStep={0.05}
                          ariaValueText={genParams.temperature.toFixed(2)}
                          onChange={(v) =>
                            updateGen("temperature", Math.min(2, Math.max(0, Number(v.toFixed(2)))))
                          }
                        />

                        <CompactSlider
                          id={`${uid}-topp`}
                          label="Top P"
                          tooltip={TOOLTIPS.topP}
                          value={genParams.topP}
                          min={0}
                          max={1}
                          step={0.02}
                          editMin={0}
                          editMax={1}
                          editStep={0.01}
                          ariaValueText={genParams.topP.toFixed(2)}
                          onChange={(v) =>
                            updateGen("topP", Math.min(1, Math.max(0, Number(v.toFixed(2)))))
                          }
                        />

                        <CompactSlider
                          id={`${uid}-topk`}
                          label="Top K"
                          tooltip={TOOLTIPS.topK}
                          value={genParams.topK}
                          min={0}
                          max={200}
                          step={1}
                          editMin={0}
                          editMax={500}
                          editStep={1}
                          onChange={(v) => updateGen("topK", Math.max(0, Math.round(v)))}
                        />

                        <CompactSlider
                          id={`${uid}-reppen`}
                          label="Rep. Penalty"
                          tooltip={TOOLTIPS.repPen}
                          value={genParams.repPen}
                          min={1}
                          max={2}
                          step={0.02}
                          editMin={1}
                          editMax={2}
                          editStep={0.01}
                          ariaValueText={genParams.repPen.toFixed(2)}
                          onChange={(v) =>
                            updateGen("repPen", Math.min(2, Math.max(1, Number(v.toFixed(2)))))
                          }
                        />

                        <CompactSlider
                          id={`${uid}-maxtok`}
                          label="Max Tokens"
                          flag="Chat"
                          tooltip={TOOLTIPS.maxTokens}
                          value={genParams.maxTokens}
                          min={128}
                          max={8192}
                          step={128}
                          editMin={1}
                          editMax={131072}
                          editStep={64}
                          onChange={(v) => updateGen("maxTokens", Math.max(1, Math.round(v)))}
                        />

                        <div className="inspector-subhead">Linha de Comando (CLI)</div>

                        <div className="inspector-cli-section">
                          {cliPreviewErr ? (
                            <div className="feedback-banner is-error" role="alert">
                              {cliPreviewErr}
                            </div>
                          ) : (
                            <div
                              className="cli-preview cli-preview--block"
                              aria-label="Prévia exata da linha de comando"
                            >
                              <span className="cli-prompt" aria-hidden="true">
                                $
                              </span>
                              <code>CALEB.exe {cliPreview.join(" ")}</code>
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* FOLHA 2: System Prompt + Logs do Motor */}
                <div
                  className="pager-slide"
                  aria-hidden={activePage !== 1}
                  inert={activePage !== 1}
                >
                  <div className="page2-grid">
                    <div className="mac-group gguf-sysprompt-pane">
                      <h2 className="mac-group-title" id={`${uid}-sysprompt-heading`}>
                        System Prompt (Chat)
                      </h2>
                      <div
                        className="mac-card sysprompt-card"
                        role="region"
                        aria-labelledby={`${uid}-sysprompt-heading`}
                      >
                        <label htmlFor={`${uid}-sysprompt`} className="visually-hidden">
                          Instrução de sistema enviada no início da conversa no Chat
                        </label>
                        <textarea
                          id={`${uid}-sysprompt`}
                          className="sysprompt-textarea"
                          value={systemPrompt}
                          onChange={(e) => onChangeSystemPrompt(e.target.value)}
                          placeholder="Defina a personalidade e as regras do assistente..."
                        />
                      </div>
                    </div>

                    <div className="mac-group gguf-logs-pane">
                      <div className="logs-pane-titlebar">
                        <h2 className="mac-group-title" id={`${uid}-logs-heading`}>
                          Logs do Motor (CALEB.exe)
                        </h2>
                        <span className="logs-badge" title={workspace?.root}>
                          {logs.length} linhas
                        </span>
                      </div>
                      <div
                        className="mac-card logs-live-card"
                        role="region"
                        aria-labelledby={`${uid}-logs-heading`}
                      >
                        <pre ref={logsPreRef} className="logs-live-output">
                          {logs.length > 0 ? logs.join("\n") : "Nenhuma saída registrada ainda."}
                        </pre>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Navegador de Folhas (Setas + Bolinhas estilo macOS) */}
            <nav className="pager-controls" aria-label="Páginas do painel">
              <button
                type="button"
                className="pager-arrow"
                disabled={activePage === 0}
                onClick={() => setActivePage((p) => Math.max(0, p - 1))}
                aria-label="Página anterior"
                title="Página anterior"
              >
                ‹
              </button>

              <div className="pager-dots" role="tablist" aria-label="Selecionar página">
                {PAGES.map((page) => (
                  <button
                    key={page.id}
                    type="button"
                    role="tab"
                    aria-selected={activePage === page.id}
                    aria-label={page.label}
                    title={page.label}
                    className={`pager-dot ${activePage === page.id ? "is-active" : ""}`}
                    onClick={() => setActivePage(page.id)}
                  />
                ))}
              </div>

              <span className="pager-caption">
                {activePage === 1
                  ? `${PAGES[1].label} (${logs.length})`
                  : PAGES[0].label}
              </span>

              <button
                type="button"
                className="pager-arrow"
                disabled={activePage === PAGES.length - 1}
                onClick={() => setActivePage((p) => Math.min(PAGES.length - 1, p + 1))}
                aria-label="Próxima página"
                title="Próxima página"
              >
                ›
              </button>
            </nav>
          </div>
      </div>
    </section>
  );
}
