import assert from "node:assert/strict";
import test from "node:test";
import { parseThinkContent } from "../src/utils/thinkParser.ts";

test("separates complete <think> block from final answer", () => {
  const parsed = parseThinkContent("<think>Analisando passo a passo</think>\n\nResposta final.");
  assert.equal(parsed.hasThink, true);
  assert.equal(parsed.isThinkingOpen, false);
  assert.equal(parsed.thinking, "Analisando passo a passo");
  assert.equal(parsed.answer, "Resposta final.");
});

test("handles streaming incomplete <think> block and partial closing tag", () => {
  const step1 = parseThinkContent("<think>Pensando ainda</thi");
  assert.equal(step1.hasThink, true);
  assert.equal(step1.isThinkingOpen, true);
  assert.equal(step1.thinking, "Pensando ainda");
  assert.equal(step1.answer, "");

  const step2 = parseThinkContent("<think>Pensando ainda</think>Pronto!");
  assert.equal(step2.hasThink, true);
  assert.equal(step2.isThinkingOpen, false);
  assert.equal(step2.thinking, "Pensando ainda");
  assert.equal(step2.answer, "Pronto!");
});

test("combines reasoning_content extra field with plain answer", () => {
  const parsed = parseThinkContent("42", "Cálculo interno: 6 * 7 = 42");
  assert.equal(parsed.hasThink, true);
  assert.equal(parsed.isThinkingOpen, false);
  assert.equal(parsed.thinking, "Cálculo interno: 6 * 7 = 42");
  assert.equal(parsed.answer, "42");
});
