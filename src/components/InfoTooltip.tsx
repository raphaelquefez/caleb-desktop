import { useCallback, useEffect, useId, useRef, useState, type ReactNode } from "react";

interface InfoTooltipProps {
  text: string;
  children: ReactNode;
  className?: string;
}

export function InfoTooltip({ text, children, className }: InfoTooltipProps) {
  const tipId = useId();
  const triggerRef = useRef<HTMLSpanElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const openTimerRef = useRef<number | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const [coords, setCoords] = useState<{ top: number; left: number; placeBelow: boolean }>({
    top: 0,
    left: 0,
    placeBelow: false,
  });

  const clearTimers = useCallback(() => {
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const hideNow = useCallback(() => {
    clearTimers();
    const pop = popoverRef.current;
    if (pop && pop.matches(":popover-open")) {
      try {
        pop.hidePopover();
      } catch {
        // Ignora se já fechado
      }
    }
  }, [clearTimers]);

  const showNow = useCallback(() => {
    const trigger = triggerRef.current;
    const pop = popoverRef.current;
    if (!trigger || !pop) return;

    const rect = trigger.getBoundingClientRect();
    const margin = 10;
    const estWidth = 264;
    const placeBelow = rect.top < 110;
    const top = placeBelow ? rect.bottom + 6 : rect.top - 6;
    const clampedLeft = Math.max(
      margin,
      Math.min(rect.left, window.innerWidth - estWidth - margin)
    );

    setCoords({ top, left: clampedLeft, placeBelow });

    if (!pop.matches(":popover-open")) {
      try {
        pop.showPopover();
      } catch {
        // Ignora se o popover não puder abrir no estado atual
      }
    }
  }, []);

  const scheduleOpen = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    if (popoverRef.current?.matches(":popover-open")) return;
    if (openTimerRef.current !== null) return;
    openTimerRef.current = window.setTimeout(() => {
      openTimerRef.current = null;
      showNow();
    }, 180);
  }, [showNow]);

  const scheduleClose = useCallback(() => {
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current !== null) return;
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      hideNow();
    }, 120);
  }, [hideNow]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        hideNow();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      clearTimers();
    };
  }, [clearTimers, hideNow]);

  return (
    <span
      ref={triggerRef}
      className={`tooltip-trigger ${className ?? ""}`}
      aria-describedby={tipId}
      onMouseEnter={scheduleOpen}
      onMouseLeave={scheduleClose}
      onFocus={scheduleOpen}
      onBlur={scheduleClose}
    >
      {children}
      <div
        ref={popoverRef}
        id={tipId}
        role="tooltip"
        popover="manual"
        className={`mac-tooltip ${coords.placeBelow ? "is-below" : "is-above"}`}
        style={{ top: `${coords.top}px`, left: `${coords.left}px` }}
        onMouseEnter={() => {
          if (closeTimerRef.current !== null) {
            window.clearTimeout(closeTimerRef.current);
            closeTimerRef.current = null;
          }
        }}
        onMouseLeave={scheduleClose}
      >
        {text}
      </div>
    </span>
  );
}
