import assert from "node:assert/strict";
import test from "node:test";
import type { AssistantMessage, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import {
  buildHistory,
  normalizeMessages,
  normalizeToolUseId,
} from "../src/kiro/transform.ts";

const COMPOSITE_ID =
  "call_3d7a7d2e307e4049af5d836f0ccb152e|rgc/LA9f768UYB4GATF2qH73Fpj0FikVX9qzdiTJ7yjqfzef4MmTKqYUbOIZU";
const KIRO_SAFE_ID = /^[A-Za-z0-9_.:-]{1,64}$/;

function assistantToolCall(id: string, stopReason: "toolUse" | "aborted" = "toolUse"): AssistantMessage {
  return {
    role: "assistant",
    content: [{ type: "toolCall", id, name: "bash", arguments: { command: "pwd" } }],
    api: "kiro-api",
    provider: "kiro",
    model: "amazon-ergo",
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason,
    timestamp: 1,
  };
}

function toolResult(id: string, text: string): ToolResultMessage {
  return {
    role: "toolResult",
    toolCallId: id,
    toolName: "bash",
    content: [{ type: "text", text }],
    isError: false,
    timestamp: 2,
  };
}

function user(text: string): UserMessage {
  return { role: "user", content: [{ type: "text", text }], timestamp: 3 };
}

test("normalizeToolUseId keeps valid Kiro IDs", () => {
  for (const id of [
    "toolu_01EAQTdWVWWyaGRcjCHMF77j",
    "call_a023d1c5-0b4a-4b75-ae9a-2ed6c734b79d",
    "call_abc.def",
    "call_abc:def",
    "a".repeat(64),
  ]) {
    assert.equal(normalizeToolUseId(id), id);
  }
});

test("normalizeToolUseId produces deterministic Kiro-safe IDs", () => {
  for (const id of [COMPOSITE_ID, `call_${"a".repeat(450)}+/=|`, "call_abc/def"]) {
    const normalized = normalizeToolUseId(id);
    assert.match(normalized, KIRO_SAFE_ID);
    assert.equal(normalized, normalizeToolUseId(id));
  }
  assert.notEqual(normalizeToolUseId(COMPOSITE_ID), normalizeToolUseId("call_other"));
});

test("normalizeMessages drops results of aborted turns only", () => {
  const messages = normalizeMessages([
    assistantToolCall("call_aborted", "aborted"),
    toolResult("call_aborted", "partial"),
    toolResult("call_outside_context", "preserved"),
    user("continue"),
  ]);

  assert.equal(messages.length, 2);
  assert.equal(messages[0]?.role, "toolResult");
  assert.equal(messages[0]?.toolCallId, "call_outside_context");
  assert.equal(messages[1]?.role, "user");
});

test("buildHistory pairs cross-provider tool uses and results", () => {
  const messages = normalizeMessages([
    assistantToolCall(COMPOSITE_ID),
    toolResult(COMPOSITE_ID, "ok"),
    user("continue"),
  ]);
  const { history } = buildHistory(messages, "amazon-ergo");
  const toolUses = history.flatMap((entry) => entry.assistantResponseMessage?.toolUses ?? []);
  const toolResults = history.flatMap(
    (entry) => entry.userInputMessage?.userInputMessageContext?.toolResults ?? [],
  );

  assert.equal(toolUses.length, 1);
  assert.equal(toolResults.length, 1);
  assert.match(toolUses[0]!.toolUseId, KIRO_SAFE_ID);
  assert.equal(toolResults[0]!.toolUseId, toolUses[0]!.toolUseId);
});