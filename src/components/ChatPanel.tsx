import {
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import { api } from "../ipc";
import type {
  ChatMessage,
  GenerationParams,
  KcppsProfileEntry,
  KnowledgeArticle,
  KnowledgeRagResult,
  LlmStatus,
  RankedKnowledgeChunk,
  RecordingKind,
  TtsResult,
  VoiceConfig,
} from "../types";
import { base64ToBlobUrl, formatDurationMs } from "../utils/audio";
import { parseThinkContent } from "../utils/thinkParser";
import { ThinkBlock } from "./ThinkBlock";

interface ChatPanelProps {
  hidden?: boolean;
  status: LlmStatus | null;
  profiles: KcppsProfileEntry[];
  genParams: GenerationParams;
  systemPrompt: string;
  voiceConfig: VoiceConfig;
  audioLevel: number;
  activeRecordingKind: RecordingKind | null;
  onTurnComplete: (usageTotalTokens?: number) => void;
}

interface MessageAudioClip {
  url: string;
  meta: TtsResult;
}

const CHAT_ENDPOINT = "http://127.0.0.1:5001/v1/chat/completions";

export function ChatPanel({
  hidden = false,
  status,
  profiles,
  genParams,
  systemPrompt,
  voiceConfig,
  audioLevel: _audioLevel,
  activeRecordingKind,
  onTurnComplete,
}: ChatPanelProps) {
  const uid = useId();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);

  // Ditado direto no campo do Chat
  const [chatTranscribing, setChatTranscribing] = useState(false);

  // Etapa 4A: Toggle "Usar conhecimento" (.zim + rerank CPU, sem acumular no histórico)
  const [useKnowledge, setUseKnowledge] = useState(false);
  const [knowledgeSearching, setKnowledgeSearching] = useState(false);
  const [viewerArticle, setViewerArticle] = useState<KnowledgeArticle | null>(null);
  const [viewerLoading, setViewerLoading] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const viewerDialogRef = useRef<HTMLDialogElement | null>(null);

  // Kokoro TTS por mensagem do assistente
  const [audioByMsg, setAudioByMsg] = useState<Record<string, MessageAudioClip>>({});
  const [ttsLoadingMsgId, setTtsLoadingMsgId] = useState<string | null>(null);
  const [ttsErrorByMsg, setTtsErrorByMsg] = useState<Record<string, string>>({});
  const audioUrlsRef = useRef<string[]>([]);

  const formRef = useRef<HTMLFormElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);

  const isChatRecording = activeRecordingKind === "chat";
  const isGlobalRecording =
    activeRecordingKind !== null && activeRecordingKind !== "chat";

  const routerModelOptions = useMemo(() => {
    const fromServer = status?.routerModels ?? [];
    if (fromServer.length > 0) return fromServer;
    return profiles.map((p) => p.filename);
  }, [status?.routerModels, profiles]);

  useEffect(() => {
    if (status?.routerMode && routerModelOptions.length > 0) {
      if (!selectedModel || !routerModelOptions.includes(selectedModel)) {
        setSelectedModel(routerModelOptions[0]);
      }
    } else if (!status?.routerMode && status?.activeModel) {
      setSelectedModel(status.activeModel);
    }
  }, [status?.routerMode, status?.activeModel, routerModelOptions, selectedModel]);

  useEffect(() => {
    const el = listRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distanceFromBottom < 140) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  // Escuta transcrição do Chat (com guarda `disposed` para evitar listener duplicado no StrictMode)
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void api
      .onChatTranscript((transcript) => {
        if (disposed) return;
        const clean = transcript.trim();
        if (!clean) return;
        setInput((prev) => (prev.trim() ? `${prev.trimEnd()} ${clean}` : clean));
        setChatTranscribing(false);
        textareaRef.current?.focus();
      })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlisten = fn;
        }
      });
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  // Revoga URLs blob ao desmontar
  useEffect(() => {
    return () => {
      for (const url of audioUrlsRef.current) {
        URL.revokeObjectURL(url);
      }
      audioUrlsRef.current = [];
    };
  }, []);

  const stopGeneration = () => {
    abortRef.current?.abort();
    abortRef.current = null;
  };

  const handleToggleChatMic = async () => {
    if (chatTranscribing) return;
    setChatError(null);

    if (isChatRecording) {
      setChatTranscribing(true);
      try {
        await api.stopChatDictation();
        // O texto é inserido via evento `voice://chat-transcript` (evita duplicação)
      } catch (err) {
        setChatError(String(err));
      } finally {
        setChatTranscribing(false);
      }
      return;
    }

    try {
      await api.startChatDictation();
    } catch (err) {
      setChatError(String(err));
    }
  };

  const handleCancelChatMic = () => {
    void api.cancelVoiceRecording();
    setChatTranscribing(false);
  };

  const handleSpeakMessage = async (msgId: string, answerText: string) => {
    const clean = answerText.trim();
    if (!clean || ttsLoadingMsgId !== null) return;

    setTtsLoadingMsgId(msgId);
    setTtsErrorByMsg((prev) => {
      const next = { ...prev };
      delete next[msgId];
      return next;
    });

    try {
      const res = await api.synthesizeTts(
        clean,
        voiceConfig.ttsVoice,
        voiceConfig.ttsSpeed
      );
      const url = base64ToBlobUrl(res.audioBase64, res.mimeType);
      audioUrlsRef.current.push(url);
      setAudioByMsg((prev) => {
        const old = prev[msgId];
        if (old) {
          URL.revokeObjectURL(old.url);
        }
        return { ...prev, [msgId]: { url, meta: res } };
      });
    } catch (err) {
      setTtsErrorByMsg((prev) => ({ ...prev, [msgId]: String(err) }));
    } finally {
      setTtsLoadingMsgId(null);
    }
  };

  const handleOpenSourceArticle = async (src: RankedKnowledgeChunk) => {
    setViewerError(null);
    setViewerLoading(true);
    setViewerArticle(null);
    const dlg = viewerDialogRef.current;
    if (dlg && !dlg.open) {
      dlg.showModal();
    }
    try {
      const art = await api.readKnowledgeArticle(src.base, src.url);
      setViewerArticle(art);
    } catch (err) {
      setViewerError(String(err));
    } finally {
      setViewerLoading(false);
    }
  };

  const handleCloseViewer = () => {
    viewerDialogRef.current?.close();
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const promptText = input.trim();
    if (!promptText || isStreaming || knowledgeSearching) return;

    if (!status?.online) {
      setChatError("Motor CALEB.exe offline. Ligue o motor no Painel GGUF antes de conversar.");
      return;
    }

    setChatError(null);
    setInput("");

    // Etapa 4A: quando "Usar conhecimento" estiver ativo, roda o pipeline (.zim + rerank CPU)
    // ANTES de enviar ao LLM, sem guardar os trechos no histórico (`messages`).
    let ragResult: KnowledgeRagResult | null = null;
    let userPayloadContent = promptText;

    if (useKnowledge) {
      setKnowledgeSearching(true);
      try {
        ragResult = await api.queryKnowledgeRag(promptText, 5, 1500);
        if (ragResult.chunks.length > 0 && ragResult.contextBlock.trim().length > 0) {
          userPayloadContent = [
            "Responda SOMENTE com base nos trechos de conhecimento abaixo.",
            "Regras obrigatórias:",
            "1. Cite explicitamente o título da fonte usada (ex.: [Fonte: Título]).",
            "2. Não invente informações que não estejam nos trechos.",
            '3. Se os trechos não bastarem para responder à pergunta, diga claramente que não encontrou informações suficientes na base de conhecimento.',
            "",
            "<conhecimento>",
            ragResult.contextBlock,
            "</conhecimento>",
            "",
            "Pergunta do usuário:",
            promptText,
          ].join("\n");
        } else {
          userPayloadContent = [
            "Responda SOMENTE com base na base de conhecimento offline.",
            "Nenhum trecho relevante foi encontrado na base de conhecimento para esta pergunta.",
            'Diga claramente ao usuário que você não encontrou informações sobre isso na base de conhecimento.',
            "",
            "Pergunta do usuário:",
            promptText,
          ].join("\n");
        }
      } catch (err) {
        setChatError(`Falha ao buscar conhecimento offline: ${String(err)}`);
        setKnowledgeSearching(false);
        return;
      } finally {
        setKnowledgeSearching(false);
      }
    }

    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      rawContent: promptText,
      reasoningExtra: "",
    };

    const assistantId = crypto.randomUUID();
    const modelForRequest = status.routerMode
      ? selectedModel || routerModelOptions[0] || status.activeModel
      : selectedModel || status.activeModel || "default";

    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      rawContent: "",
      reasoningExtra: "",
      modelUsed: modelForRequest,
      streaming: true,
      knowledgeSources: ragResult ? ragResult.chunks : undefined,
      knowledgeMeta: ragResult
        ? {
            totalMs: ragResult.totalMs,
            rerankMs: ragResult.rerankMs,
            estimatedTokens: ragResult.estimatedTokens,
            articlesParsed: ragResult.articlesParsed,
          }
        : undefined,
    };

    const historyPayload = [
      ...(systemPrompt.trim()
        ? [{ role: "system", content: systemPrompt.trim() }]
        : []),
      ...messages.map((m) => ({
        role: m.role,
        content:
          m.role === "assistant"
            ? parseThinkContent(m.rawContent, m.reasoningExtra).answer || m.rawContent
            : m.rawContent,
      })),
      { role: "user", content: userPayloadContent },
    ];

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;
    let observedUsageTokens: number | undefined;

    try {
      const response = await fetch(CHAT_ENDPOINT, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        signal: controller.signal,
        body: JSON.stringify({
          model: modelForRequest,
          messages: historyPayload,
          stream: true,
          stream_options: { include_usage: true },
          temperature: genParams.temperature,
          top_p: genParams.topP,
          top_k: genParams.topK,
          repetition_penalty: genParams.repPen,
          rep_pen: genParams.repPen,
          max_tokens: genParams.maxTokens,
        }),
      });

      if (!response.ok || !response.body) {
        const errBody = await response.text().catch(() => "");
        throw new Error(
          `HTTP ${response.status} em /v1/chat/completions${errBody ? `: ${errBody.slice(0, 240)}` : ""}`
        );
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let sseBuffer = "";
      let streamDone = false;

      while (!streamDone) {
        const { value, done } = await reader.read();
        if (done) break;

        sseBuffer += decoder.decode(value, { stream: true });
        const lines = sseBuffer.split(/\r?\n/);
        sseBuffer = lines.pop() ?? "";

        let contentDelta = "";
        let reasoningDelta = "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload) continue;
          if (payload === "[DONE]") {
            streamDone = true;
            break;
          }

          try {
            const parsed = JSON.parse(payload);
            const delta = parsed?.choices?.[0]?.delta;
            if (typeof delta?.content === "string") {
              contentDelta += delta.content;
            }
            const extraThink =
              typeof delta?.reasoning_content === "string"
                ? delta.reasoning_content
                : typeof delta?.reasoning === "string"
                  ? delta.reasoning
                  : "";
            if (extraThink) {
              reasoningDelta += extraThink;
            }

            const totalTokens = Number(parsed?.usage?.total_tokens);
            if (Number.isFinite(totalTokens) && totalTokens > 0) {
              observedUsageTokens = totalTokens;
            }
          } catch {
            // Ignora linha SSE incompleta ou comentário keepalive
          }
        }

        if (contentDelta || reasoningDelta) {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    rawContent: m.rawContent + contentDelta,
                    reasoningExtra: m.reasoningExtra + reasoningDelta,
                  }
                : m
            )
          );
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        const msgText = err instanceof Error ? err.message : String(err);
        setChatError(msgText);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, error: msgText } : m
          )
        );
      }
    } finally {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? { ...m, streaming: false, usageTokens: observedUsageTokens }
            : m
        )
      );
      setIsStreaming(false);
      abortRef.current = null;
      onTurnComplete(observedUsageTokens);
    }
  };

  const handleTextareaKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (e.nativeEvent.isComposing || e.keyCode === 229) {
        return;
      }
      formRef.current?.requestSubmit();
    }
  };

  return (
    <section
      id="panel-chat"
      role="tabpanel"
      aria-labelledby="tab-chat"
      hidden={hidden}
      className="panel-chat tab-panel"
    >
      {status?.routerMode && (
        <div className="chat-toolbar">
          <div className="field inline-field">
            <label htmlFor={`${uid}-router-model`}>Modelo (Router Mode)</label>
            <select
              id={`${uid}-router-model`}
              value={selectedModel}
              disabled={isStreaming}
              onChange={(e) => setSelectedModel(e.target.value)}
            >
              {routerModelOptions.length === 0 ? (
                <option value="">Nenhum perfil .kcpps disponível</option>
              ) : (
                routerModelOptions.map((modelId) => (
                  <option key={modelId} value={modelId}>
                    {modelId}
                  </option>
                ))
              )}
            </select>
          </div>
        </div>
      )}

      <div
        ref={listRef}
        className="chat-messages"
        role="log"
        aria-live="polite"
        aria-relevant="additions text"
      >
        {messages.length === 0 ? (
          <div className="chat-empty">
            <p>
              Conectado diretamente em{" "}
              <code>http://127.0.0.1:5001/v1/chat/completions</code> (SSE streaming).
            </p>
            <p className="muted">
              Use o botão de <strong>Microfone</strong> para ditar via Whisper (
              {voiceConfig.whisperModel}/{voiceConfig.whisperDevice.toUpperCase()}) ou{" "}
              <strong>Ouvir resposta</strong> com Kokoro ({voiceConfig.ttsVoice}).
            </p>
          </div>
        ) : (
          messages.map((msg) => {
            if (msg.role === "user") {
              return (
                <article key={msg.id} className="chat-bubble chat-bubble--user">
                  <div className="bubble-meta">Você</div>
                  <div className="bubble-body">{msg.rawContent}</div>
                </article>
              );
            }

            const parsed = parseThinkContent(msg.rawContent, msg.reasoningExtra);
            const clip = audioByMsg[msg.id];
            const isTtsLoading = ttsLoadingMsgId === msg.id;
            const msgTtsErr = ttsErrorByMsg[msg.id];
            const canSpeak =
              !msg.streaming && !msg.error && parsed.answer.trim().length > 0;

            return (
              <article key={msg.id} className="chat-bubble chat-bubble--assistant">
                <div className="bubble-meta">
                  <span>C.A.L.E.B.</span>
                  {msg.modelUsed && (
                    <span className="bubble-model">{msg.modelUsed}</span>
                  )}
                  {msg.streaming && (
                    <span className="streaming-pill">streaming...</span>
                  )}

                  {canSpeak && (
                    <div className="bubble-actions">
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        disabled={ttsLoadingMsgId !== null}
                        onClick={() => void handleSpeakMessage(msg.id, parsed.answer)}
                        title={`Sintetizar com Kokoro (${voiceConfig.ttsVoice} · ${voiceConfig.ttsSpeed.toFixed(2)}x)`}
                      >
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
                          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                          <path d="M15.5 8.5a5 5 0 0 1 0 7" />
                          <path d="M19 5a9.5 9.5 0 0 1 0 14" />
                        </svg>
                        <span>
                          {isTtsLoading
                            ? "Sintetizando..."
                            : clip
                              ? "Regerar áudio"
                              : "Ouvir resposta"}
                        </span>
                      </button>
                    </div>
                  )}
                </div>

                {parsed.hasThink && (
                  <ThinkBlock
                    thinking={parsed.thinking}
                    isThinkingOpen={parsed.isThinkingOpen}
                  />
                )}

                {msg.error ? (
                  <div className="feedback-banner is-error" role="alert">
                    {msg.error}
                  </div>
                ) : (
                  <div className="bubble-body">
                    {parsed.answer ||
                      (msg.streaming && !parsed.hasThink ? "Gerando..." : "")}
                  </div>
                )}

                {msgTtsErr && (
                  <div className="feedback-banner is-error" role="alert">
                    {msgTtsErr}
                  </div>
                )}

                {msg.knowledgeSources && msg.knowledgeSources.length > 0 && (
                  <div className="knowledge-sources-box">
                    <div className="knowledge-sources-head">
                      <span>Fontes consultadas ({msg.knowledgeSources.length})</span>
                      {msg.knowledgeMeta && (
                        <span className="hint-inline">
                          ~{msg.knowledgeMeta.estimatedTokens} tok ·{" "}
                          {msg.knowledgeMeta.totalMs}ms (rerank{" "}
                          {msg.knowledgeMeta.rerankMs}ms)
                        </span>
                      )}
                    </div>
                    <div className="knowledge-sources-list">
                      {msg.knowledgeSources.map((src, sIdx) => (
                        <button
                          key={`${src.base}-${src.url}-${sIdx}`}
                          type="button"
                          className="btn-chip knowledge-source-chip"
                          title={`Abrir artigo completo: ${src.baseLabel} › ${src.titulo} › ${src.secao}`}
                          onClick={() => void handleOpenSourceArticle(src)}
                        >
                          {src.baseLabel} › {src.titulo} › {src.secao} (
                          {Math.round(src.score * 100)}%)
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {clip && (
                  <div className="bubble-audio-player">
                    <audio controls autoPlay src={clip.url} className="tts-audio-el" />
                    <span className="hint-inline">
                      {clip.meta.voice} · {clip.meta.speed.toFixed(2)}x ·{" "}
                      {formatDurationMs(clip.meta.durationMs)} (
                      {formatDurationMs(clip.meta.elapsedMs)})
                    </span>
                  </div>
                )}
              </article>
            );
          })
        )}
      </div>

      {chatError && (
        <div className="feedback-banner is-error" role="alert">
          {chatError}
        </div>
      )}

      <div className="chat-knowledge-bar">
        <label htmlFor={`${uid}-use-knowledge`} className="chat-knowledge-toggle">
          <input
            id={`${uid}-use-knowledge`}
            type="checkbox"
            role="switch"
            className="mac-switch"
            checked={useKnowledge}
            disabled={isStreaming || knowledgeSearching}
            onChange={(e) => setUseKnowledge(e.target.checked)}
          />
          <span>Usar conhecimento (.zim)</span>
        </label>
        <span className="hint-inline">
          {knowledgeSearching
            ? "Buscando nas bases offline e reclassificando trechos em CPU..."
            : useKnowledge
              ? "Ativo: injeta até 5 trechos (~1500 tokens) com fonte citada sem acumular no histórico."
              : "Desativado: conversa direta com o modelo."}
        </span>
      </div>

      <form ref={formRef} className="chat-composer" onSubmit={handleSubmit}>
        <label htmlFor={`${uid}-chat-input`} className="visually-hidden">
          Mensagem para enviar ao modelo
        </label>
        <textarea
          ref={textareaRef}
          id={`${uid}-chat-input`}
          rows={3}
          placeholder={
            isChatRecording
              ? "Ouvindo microfone... clique em Parar Mic para transcrever"
              : chatTranscribing
                ? "Transcrevendo fala com Whisper..."
                : "Digite sua mensagem ou use o microfone... (Enter envia · Shift+Enter quebra linha)"
          }
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleTextareaKeyDown}
        />
        <div className="composer-actions">
          <button
            type="button"
            className={`btn chat-mic-btn ${
              isChatRecording ? "btn-danger is-recording" : "btn-ghost"
            }`}
            disabled={isStreaming || chatTranscribing || isGlobalRecording}
            onClick={() => void handleToggleChatMic()}
            title={
              isChatRecording
                ? "Finalizar gravação e transcrever no campo de texto"
                : `Ditar mensagem com Whisper (${voiceConfig.whisperModel} / ${voiceConfig.whisperDevice.toUpperCase()})`
            }
          >
            <svg
              viewBox="0 0 24 24"
              width="14"
              height="14"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <rect x="9" y="2" width="6" height="11" rx="3" />
              <path d="M5 10a7 7 0 0 0 14 0" />
              <line x1="12" y1="17" x2="12" y2="21" />
              <line x1="8" y1="21" x2="16" y2="21" />
            </svg>
            <span>
              {chatTranscribing
                ? "Transcrevendo..."
                : isChatRecording
                  ? "Parar"
                  : "Ditar"}
            </span>
          </button>

          {isChatRecording && (
            <button
              type="button"
              className="btn btn-ghost"
              onClick={handleCancelChatMic}
              title="Descartar gravação atual"
            >
              Cancelar
            </button>
          )}

          {isStreaming ? (
            <button
              type="button"
              className="btn btn-danger"
              onClick={stopGeneration}
            >
              Parar
            </button>
          ) : (
            <button
              type="submit"
              className="btn btn-primary"
              disabled={
                !input.trim() ||
                isChatRecording ||
                chatTranscribing ||
                knowledgeSearching
              }
            >
              {knowledgeSearching ? "Buscando..." : "Enviar"}
            </button>
          )}
        </div>
      </form>

      <dialog
        ref={viewerDialogRef}
        className="knowledge-dialog"
        onClick={(e) => {
          if (e.target === viewerDialogRef.current) {
            handleCloseViewer();
          }
        }}
      >
        <div className="knowledge-dialog-head">
          <div>
            <strong>{viewerArticle?.titulo ?? "Artigo da Base de Conhecimento"}</strong>
            {viewerArticle && (
              <div className="hint-inline">
                {viewerArticle.base} · {viewerArticle.secoes.length} seções ·{" "}
                {viewerArticle.chunks.length} pedaços ({viewerArticle.elapsedMs}ms
                {viewerArticle.fromCache ? " · cache LRU" : ""})
              </div>
            )}
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-xs"
            onClick={handleCloseViewer}
          >
            Fechar
          </button>
        </div>
        <div className="knowledge-dialog-body">
          {viewerLoading && <p className="muted">Carregando e limpando seções do artigo...</p>}
          {viewerError && (
            <div className="feedback-banner is-error" role="alert">
              {viewerError}
            </div>
          )}
          {viewerArticle &&
            viewerArticle.secoes.map((sec, idx) => (
              <section key={`${sec.titulo}-${idx}`} className="knowledge-article-section">
                <h3>{sec.titulo}</h3>
                <p>{sec.texto}</p>
              </section>
            ))}
        </div>
      </dialog>
    </section>
  );
}
