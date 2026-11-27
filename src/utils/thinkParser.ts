export interface ParsedThinkContent {
  thinking: string;
  answer: string;
  isThinkingOpen: boolean;
  hasThink: boolean;
}

const OPEN_TAG = "<think>";
const CLOSE_TAG = "</think>";

/**
 * Separa blocos `<think>...</think>` (mesmo incompletos durante streaming)
 * e combina com `reasoningExtra` (ex.: `delta.reasoning_content`).
 */
export function parseThinkContent(
  rawContent: string,
  reasoningExtra = ""
): ParsedThinkContent {
  const thinkParts: string[] = [];
  const answerParts: string[] = [];

  if (reasoningExtra.trim().length > 0) {
    thinkParts.push(reasoningExtra.trim());
  }

  let cursor = 0;
  let insideThink = false;

  while (cursor < rawContent.length) {
    if (!insideThink) {
      const openIdx = rawContent.indexOf(OPEN_TAG, cursor);
      if (openIdx === -1) {
        const tail = rawContent.slice(cursor);
        // Evita piscar prefixo parcial "<thi..." enquanto streaming ainda não fechou a tag
        const partialStart = findPartialTagPrefix(tail, OPEN_TAG);
        if (partialStart !== -1) {
          answerParts.push(tail.slice(0, partialStart));
        } else {
          answerParts.push(tail);
        }
        break;
      }
      if (openIdx > cursor) {
        answerParts.push(rawContent.slice(cursor, openIdx));
      }
      insideThink = true;
      cursor = openIdx + OPEN_TAG.length;
    } else {
      const closeIdx = rawContent.indexOf(CLOSE_TAG, cursor);
      if (closeIdx === -1) {
        const tail = rawContent.slice(cursor);
        const partialStart = findPartialTagPrefix(tail, CLOSE_TAG);
        if (partialStart !== -1) {
          thinkParts.push(tail.slice(0, partialStart));
        } else {
          thinkParts.push(tail);
        }
        break;
      }
      if (closeIdx > cursor) {
        thinkParts.push(rawContent.slice(cursor, closeIdx));
      }
      insideThink = false;
      cursor = closeIdx + CLOSE_TAG.length;
    }
  }

  const thinking = thinkParts.join("\n").trim();
  const answer = answerParts.join("").trimStart();
  const hasThink =
    thinking.length > 0 || insideThink || rawContent.includes(OPEN_TAG);

  return {
    thinking,
    answer,
    isThinkingOpen: insideThink,
    hasThink,
  };
}

function findPartialTagPrefix(text: string, tag: string): number {
  const maxCheck = Math.min(text.length, tag.length - 1);
  for (let len = maxCheck; len >= 1; len--) {
    const suffix = text.slice(text.length - len);
    if (tag.startsWith(suffix)) {
      return text.length - len;
    }
  }
  return -1;
}
