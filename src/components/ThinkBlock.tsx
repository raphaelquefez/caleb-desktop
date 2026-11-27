import { useEffect, useRef, useState } from "react";

interface ThinkBlockProps {
  thinking: string;
  isThinkingOpen: boolean;
}

export function ThinkBlock({ thinking, isThinkingOpen }: ThinkBlockProps) {
  const [open, setOpen] = useState<boolean>(isThinkingOpen);
  const userInteractedRef = useRef(false);
  const wasThinkingOpenRef = useRef(isThinkingOpen);

  useEffect(() => {
    if (isThinkingOpen && !wasThinkingOpenRef.current && !userInteractedRef.current) {
      setOpen(true);
    }
    if (!isThinkingOpen && wasThinkingOpenRef.current && !userInteractedRef.current) {
      setOpen(false);
    }
    wasThinkingOpenRef.current = isThinkingOpen;
  }, [isThinkingOpen]);

  return (
    <details
      className="think-block"
      open={open}
      onToggle={(e) => {
        const nextOpen = e.currentTarget.open;
        if (nextOpen !== open) {
          userInteractedRef.current = true;
          setOpen(nextOpen);
        }
      }}
    >
      <summary>
        {isThinkingOpen
          ? "Raciocínio em andamento (<think>)..."
          : "Raciocínio do modelo (<think>)"}
      </summary>
      <div className="think-content">{thinking || "..."}</div>
    </details>
  );
}
