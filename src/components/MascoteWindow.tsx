import { useEffect, useRef, useState, type MouseEvent, type PointerEvent } from "react";
import { api } from "../ipc";
import type { MascoteVisualState } from "../types";

const CANVAS_W = 228;
const CANVAS_H = 162;
const SPRITE_SIZE = 112;
const ANCHOR_X = CANVAS_W / 2;
const ANCHOR_Y = CANVAS_H - 2;
const SLEEPY_AFTER_MS = 28_000;
const CROSSFADE_MS = 140;
const HIT_ALPHA_THRESHOLD = 24;
const MASK_BYTE_LEN = (SPRITE_SIZE * SPRITE_SIZE) / 8;

const spriteAlphaMasks = new WeakMap<HTMLImageElement, Uint8Array>();

function buildSpriteAlphaMask(
  img: HTMLImageElement,
  scratchCtx: CanvasRenderingContext2D | null
): Uint8Array | null {
  if (!scratchCtx) return null;
  scratchCtx.clearRect(0, 0, SPRITE_SIZE, SPRITE_SIZE);
  scratchCtx.drawImage(img, 0, 0, SPRITE_SIZE, SPRITE_SIZE);
  const data = scratchCtx.getImageData(0, 0, SPRITE_SIZE, SPRITE_SIZE).data;
  const mask = new Uint8Array(MASK_BYTE_LEN);
  for (let i = 0; i < SPRITE_SIZE * SPRITE_SIZE; i++) {
    if (data[i * 4 + 3] >= HIT_ALPHA_THRESHOLD) {
      mask[i >> 3] |= 1 << (i & 7);
    }
  }
  return mask;
}

function isImageOpaqueAt(img: HTMLImageElement | undefined, sx: number, sy: number): boolean {
  if (!img || sx < 0 || sx >= SPRITE_SIZE || sy < 0 || sy >= SPRITE_SIZE) {
    return false;
  }
  const mask = spriteAlphaMasks.get(img);
  if (!mask) {
    return true;
  }
  const idx = sy * SPRITE_SIZE + sx;
  return (mask[idx >> 3] & (1 << (idx & 7))) !== 0;
}

const STATE_FRAME_DELAY_MS: Record<string, number> = {
  idle: 240,
  sleepy: 320,
  listening: 150,
  thinking: 170,
  analyzing: 170,
  done: 115,
  error: 180,
  wave: 160,
  run_right: 80,
  run_left: 80,
};

interface ManifestFile {
  states: Record<
    string,
    {
      frames?: string[];
      right?: string[];
      left?: string[];
    }
  >;
}

type SpriteBank = Record<string, HTMLImageElement[]>;

function loadImage(src: string): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

async function loadAllSprites(): Promise<SpriteBank> {
  const base = "/assets/mascote_hangai/sliced";
  const resp = await fetch(`${base}/manifest.json`);
  const manifest = (await resp.json()) as ManifestFile;
  const bank: SpriteBank = {};
  const scratchCanvas = document.createElement("canvas");
  scratchCanvas.width = SPRITE_SIZE;
  scratchCanvas.height = SPRITE_SIZE;
  const scratchCtx = scratchCanvas.getContext("2d", { willReadFrequently: true });

  const loadList = async (paths: string[]): Promise<HTMLImageElement[]> => {
    const loaded = await Promise.all(paths.map((rel) => loadImage(`${base}/${rel}`)));
    const valid = loaded.filter((img): img is HTMLImageElement => img !== null);
    for (const img of valid) {
      if (!spriteAlphaMasks.has(img)) {
        const mask = buildSpriteAlphaMask(img, scratchCtx);
        if (mask) {
          spriteAlphaMasks.set(img, mask);
        }
      }
    }
    return valid;
  };

  for (const [stateName, info] of Object.entries(manifest.states || {})) {
    if (stateName === "run") {
      const right = await loadList(info.right ?? info.frames ?? []);
      const left = await loadList(info.left ?? info.frames ?? []);
      bank.run_right = right;
      bank.run_left = left;
      bank.run = right.length > 0 ? right : left;
    } else {
      bank[stateName] = await loadList(info.frames ?? []);
    }
  }
  return bank;
}

export function MascoteWindow() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const spritesRef = useRef<SpriteBank>({});

  const [visual, setVisual] = useState<MascoteVisualState>({
    state: "idle",
    bubbleText: "",
    recordingKind: null,
    busy: false,
    visible: true,
    enabled: true,
    defaultMode: "dictate",
    hotkeyPreset: "ctrl_shift_xd",
    dictateLabel: "Ctrl+Shift+X",
    editLabel: "Ctrl+Shift+D",
    lastTranscript: null,
    lastError: null,
  });
  const [isDragging, setIsDragging] = useState(false);
  const [isHovering, setIsHovering] = useState(false);
  const hoverRef = useRef(false);
  const renderedSpriteRef = useRef<{
    img: HTMLImageElement | undefined;
    scaleBoost: number;
  }>({
    img: undefined,
    scaleBoost: 1,
  });

  // Refs mutáveis para o loop 60fps sem re-renderizar o React a cada frame
  const animStateRef = useRef({
    currentState: "idle",
    prevState: "idle",
    frameIdx: 0,
    prevFrameIdx: 0,
    lastFrameStepAt: performance.now(),
    transitionStartedAt: 0,
    lastActivityAt: performance.now(),
    audioLevel: 0,
    smoothAudioLevel: 0,
    busy: false,
  });

  const dragRef = useRef({
    pointerId: -1,
    active: false,
    moved: false,
    rafPending: false,
  });

  const switchVisualState = (nextState: string, busy: boolean) => {
    const st = animStateRef.current;
    const normalized = nextState || "idle";
    st.busy = busy;
    if (normalized !== "sleepy") {
      st.lastActivityAt = performance.now();
    }
    if (st.currentState !== normalized) {
      st.prevState = st.currentState;
      st.prevFrameIdx = st.frameIdx;
      st.currentState = normalized;
      st.frameIdx = 0;
      st.lastFrameStepAt = performance.now();
      st.transitionStartedAt = performance.now();
    }
  };

  useEffect(() => {
    let active = true;
    void loadAllSprites().then((bank) => {
      if (active) {
        spritesRef.current = bank;
      }
    });

    void api.getVoiceStatus().then((st) => {
      if (!active) return;
      setVisual(st.visual);
      switchVisualState(st.visual.state, st.visual.busy);
    });

    let unlistenState: (() => void) | undefined;
    let unlistenLevel: (() => void) | undefined;

    void api
      .onMascoteState((nextVisual) => {
        if (!active) return;
        setVisual(nextVisual);
        switchVisualState(nextVisual.state, nextVisual.busy);
      })
      .then((fn) => {
        unlistenState = fn;
      });

    void api
      .onVoiceLevel((level) => {
        animStateRef.current.audioLevel = Number.isFinite(level)
          ? Math.max(0, Math.min(1, level))
          : 0;
      })
      .then((fn) => {
        unlistenLevel = fn;
      });

    return () => {
      active = false;
      unlistenState?.();
      unlistenLevel?.();
    };
  }, []);

  // Loop Canvas suave com DPI scaling, crossfade de estado e anel reativo de áudio
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(CANVAS_W * dpr);
    canvas.height = Math.round(CANVAS_H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = true;

    let rafId = 0;
    const prefersReducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;

    const render = (now: number) => {
      const st = animStateRef.current;
      const bank = spritesRef.current;

      // Suaviza nível do microfone para animação orgânica
      const targetLevel = st.currentState === "listening" ? st.audioLevel : 0;
      st.smoothAudioLevel += (targetLevel - st.smoothAudioLevel) * 0.22;

      // Entra em estado sonolento após 28s parado em idle (igual whisper_mascote.py)
      if (
        st.currentState === "idle" &&
        !st.busy &&
        !dragRef.current.active &&
        now - st.lastActivityAt >= SLEEPY_AFTER_MS
      ) {
        st.prevState = st.currentState;
        st.prevFrameIdx = st.frameIdx;
        st.currentState = "sleepy";
        st.frameIdx = 0;
        st.lastFrameStepAt = now;
        st.transitionStartedAt = now;
        void api.mascoteSetSleepyHint(true);
      }

      const frames = bank[st.currentState] || bank.idle || [];
      let delayMs = STATE_FRAME_DELAY_MS[st.currentState] ?? 200;
      if (st.currentState === "listening") {
        // Cadência discretamente mais viva quando o usuário fala mais alto
        delayMs = Math.max(105, Math.round(155 - st.smoothAudioLevel * 45));
      }

      if (frames.length > 0 && now - st.lastFrameStepAt >= delayMs) {
        st.lastFrameStepAt = now;
        if (st.currentState === "sleepy") {
          if (st.frameIdx < frames.length - 1) {
            st.frameIdx += 1;
          } else {
            st.frameIdx = Math.max(0, frames.length - 3);
          }
        } else {
          st.frameIdx = (st.frameIdx + 1) % frames.length;
        }
      }

      ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

      // Halo sutil e reativo de nível de áudio atrás do Hangai durante gravação
      if (st.currentState === "listening") {
        const radius = 34 + st.smoothAudioLevel * 20;
        const grad = ctx.createRadialGradient(
          ANCHOR_X,
          ANCHOR_Y - SPRITE_SIZE * 0.45,
          10,
          ANCHOR_X,
          ANCHOR_Y - SPRITE_SIZE * 0.45,
          radius + 14
        );
        const alpha = 0.14 + st.smoothAudioLevel * 0.26;
        grad.addColorStop(0, `rgba(56, 189, 248, ${alpha.toFixed(3)})`);
        grad.addColorStop(1, "rgba(56, 189, 248, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(ANCHOR_X, ANCHOR_Y - SPRITE_SIZE * 0.45, radius + 14, 0, Math.PI * 2);
        ctx.fill();

        // Barrinhas discretas de nível de voz na base
        const bars = 5;
        const barW = 4;
        const gap = 4;
        const totalW = bars * barW + (bars - 1) * gap;
        const startX = ANCHOR_X - totalW / 2;
        const baseY = CANVAS_H - 3;
        const weights = [0.55, 0.85, 1.0, 0.85, 0.55];
        for (let i = 0; i < bars; i++) {
          const wave = prefersReducedMotion
            ? 1
            : 0.78 + 0.22 * Math.sin(now * 0.01 + i * 1.15);
          const h = Math.max(
            3,
            Math.round((4 + st.smoothAudioLevel * 12) * weights[i] * wave)
          );
          ctx.fillStyle = "rgba(56, 189, 248, 0.9)";
          ctx.beginPath();
          ctx.roundRect(startX + i * (barW + gap), baseY - h, barW, h, 2);
          ctx.fill();
        }
      }

      const drawSprite = (img: HTMLImageElement, alpha: number, scaleBoost = 1) => {
        const size = SPRITE_SIZE * scaleBoost;
        const x = ANCHOR_X - size / 2;
        const y = ANCHOR_Y - size;
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.drawImage(img, x, y, size, size);
        ctx.restore();
      };

      const curImg = frames[st.frameIdx % Math.max(1, frames.length)];
      const fadeProgress = prefersReducedMotion
        ? 1
        : Math.min(1, (now - st.transitionStartedAt) / CROSSFADE_MS);

      const scaleBoost =
        st.currentState === "listening" && !prefersReducedMotion
          ? 1 + st.smoothAudioLevel * 0.045
          : 1;

      renderedSpriteRef.current.img = curImg;
      renderedSpriteRef.current.scaleBoost = scaleBoost;

      if (fadeProgress < 1 && st.prevState !== st.currentState) {
        const prevFrames = bank[st.prevState] || bank.idle || [];
        const prevImg =
          prevFrames[st.prevFrameIdx % Math.max(1, prevFrames.length)];
        if (prevImg) {
          drawSprite(prevImg, 1 - fadeProgress, 1);
        }
        if (curImg) {
          drawSprite(curImg, fadeProgress, scaleBoost);
        }
      } else if (curImg) {
        drawSprite(curImg, 1, scaleBoost);
      }

      rafId = window.requestAnimationFrame(render);
    };

    rafId = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  const isPointOverMascote = (clientX: number, clientY: number): boolean => {
    const canvas = canvasRef.current;
    if (!canvas) return false;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;

    const lx = ((clientX - rect.left) / rect.width) * CANVAS_W;
    const ly = ((clientY - rect.top) / rect.height) * CANVAS_H;

    const { img, scaleBoost } = renderedSpriteRef.current;
    const size = SPRITE_SIZE * (scaleBoost || 1);
    const drawX = ANCHOR_X - size / 2;
    const drawY = ANCHOR_Y - size;

    const sx = Math.floor(((lx - drawX) / size) * SPRITE_SIZE);
    const sy = Math.floor(((ly - drawY) / size) * SPRITE_SIZE);
    return isImageOpaqueAt(img, sx, sy);
  };

  const updateHoverState = (next: boolean) => {
    if (hoverRef.current !== next) {
      hoverRef.current = next;
      setIsHovering(next);
    }
  };

  const wakeIfSleepy = () => {
    const st = animStateRef.current;
    st.lastActivityAt = performance.now();
    if (st.currentState === "sleepy") {
      switchVisualState("idle", st.busy);
      void api.mascoteSetSleepyHint(false);
    }
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !isPointOverMascote(e.clientX, e.clientY)) return;
    updateHoverState(true);
    wakeIfSleepy();
    dragRef.current.pointerId = e.pointerId;
    dragRef.current.active = true;
    dragRef.current.moved = false;
    e.currentTarget.setPointerCapture(e.pointerId);
    void api.mascoteDragStart();
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current.active) {
      const over = isPointOverMascote(e.clientX, e.clientY);
      updateHoverState(over);
      if (over) {
        wakeIfSleepy();
      }
      return;
    }
    if (dragRef.current.rafPending) return;
    dragRef.current.rafPending = true;
    window.requestAnimationFrame(() => {
      dragRef.current.rafPending = false;
      if (!dragRef.current.active) return;
      void api.mascoteDragUpdate().then((moved) => {
        if (moved && !dragRef.current.moved) {
          dragRef.current.moved = true;
          setIsDragging(true);
        }
      });
    });
  };

  const handlePointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current.active || e.pointerId !== dragRef.current.pointerId) {
      return;
    }
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    dragRef.current.moved = false;
    dragRef.current.pointerId = -1;
    setIsDragging(false);
    updateHoverState(isPointOverMascote(e.clientX, e.clientY));
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignora se captura já foi liberada
    }
    void api.mascoteDragEnd();
    if (!wasMoved) {
      void api.mascoteClick();
    }
  };

  const handlePointerLeave = () => {
    if (!dragRef.current.active) {
      updateHoverState(false);
    }
  };

  const handleContextMenu = (e: MouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!isPointOverMascote(e.clientX, e.clientY)) {
      return;
    }
    wakeIfSleepy();
    void api.mascoteOpenContextMenu();
  };

  const showBubble =
    Boolean(visual.bubbleText) &&
    ["listening", "thinking", "analyzing", "error"].includes(visual.state);

  const bubbleTone =
    visual.state === "listening"
      ? "tone-listening"
      : visual.state === "error"
        ? "tone-error"
        : "tone-thinking";

  const tooltip =
    visual.recordingKind !== null
      ? "Clique para finalizar a gravação · Botão direito: opções"
      : `Hangai (${visual.dictateLabel} = Ditar · ${visual.editLabel} = Editar IA · Botão direito: menu)`;

  return (
    <div
      className={`mascote-stage ${isDragging ? "is-dragging" : isHovering ? "is-hovering" : ""}`}
      title={isHovering || isDragging ? tooltip : undefined}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onPointerLeave={handlePointerLeave}
      onContextMenu={handleContextMenu}
    >
      <div
        className={`mascote-bubble ${bubbleTone}`}
        hidden={!showBubble}
        role="status"
        aria-live="polite"
      >
        <span className="mascote-bubble-dot" aria-hidden="true" />
        <span>{visual.bubbleText}</span>
      </div>

      <canvas
        ref={canvasRef}
        className="mascote-canvas"
        width={CANVAS_W}
        height={CANVAS_H}
        aria-label="Mascote Hangai"
      />
    </div>
  );
}
