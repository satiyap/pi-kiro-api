// Vendored from pi-kiro (MIT, Copyright (c) 2026 Hongyi Lyu). See NOTICE.
//
// pi Message[] → Kiro history transformation.
//
// Kiro uses an alternating userInputMessage/assistantResponseMessage shape.
// We merge consecutive user messages (and tool-result entries) into the
// preceding user message to satisfy alternation without synthetic padding —
// the padding used to cause echo-loop bugs downstream.

import { createHash } from "node:crypto";
import type {
  ImageContent,
  Message,
  TextContent,
  ThinkingContent,
  Tool,
  ToolCall,
  ToolResultMessage,
} from "@earendil-works/pi-ai";

// pi >= 0.8x carries the system prompt and the tool set as `role: "system"`
// messages inside context.messages (content + named `sections`, plus
// `toolsAdded`/`toolsRemoved`), and may leave context.systemPrompt/tools empty.
// Kiro has no system role: anything that is not user/assistant was falling
// through to the tool-result branch and produced a toolResult with no
// toolUseId, which Kiro rejects with 400 "Invalid tool use format." Fold the
// system messages back into a system prompt + tool list (same semantics as
// pi-ai's getCurrentSystemMessage/getCurrentTools) and drop them.
interface SystemLikeMessage {
  role: "system";
  content?: string | Array<{ type: string; text?: string }>;
  sections?: Record<string, string | null>;
  toolsAdded?: Tool[];
  toolsRemoved?: Array<{ name: string }>;
}

function systemContentText(content: SystemLikeMessage["content"]): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((b) => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text as string)
    .join("\n");
}

export function splitSystemMessages(
  messages: Message[],
  systemPrompt: string | undefined,
  tools: Tool[] | undefined,
): { systemPrompt: string; tools: Tool[] | undefined; messages: Message[] } {
  const rest: Message[] = [];
  const content: string[] = [];
  const sections = new Map<string, string>();
  const toolMap = new Map<string, Tool>();
  let sawSystem = false;
  for (const msg of messages) {
    if ((msg as unknown as { role: string }).role !== "system") {
      rest.push(msg);
      continue;
    }
    sawSystem = true;
    const sm = msg as unknown as SystemLikeMessage;
    const text = systemContentText(sm.content);
    if (text.length > 0) content.push(text);
    for (const [name, value] of Object.entries(sm.sections ?? {})) {
      if (value === null) sections.delete(name);
      else sections.set(name, value);
    }
    for (const t of sm.toolsRemoved ?? []) toolMap.delete(t.name);
    for (const t of sm.toolsAdded ?? []) toolMap.set(t.name, t);
  }
  if (!sawSystem) return { systemPrompt: systemPrompt ?? "", tools, messages };
  const parts = [systemPrompt ?? "", ...content, ...sections.values()].filter((p) => p.length > 0);
  const mergedTools = tools && tools.length > 0 ? tools : [...toolMap.values()];
  return {
    systemPrompt: parts.join("\n\n"),
    tools: mergedTools.length > 0 ? mergedTools : undefined,
    messages: rest,
  };
}

const KIRO_TOOL_USE_ID = /^[A-Za-z0-9_.:-]{1,64}$/;

export function normalizeToolUseId(toolUseId: string): string {
  if (KIRO_TOOL_USE_ID.test(toolUseId)) return toolUseId;
  const digest = createHash("sha256").update(toolUseId).digest("hex").slice(0, 59);
  return `call_${digest}`;
}

function normalizeAssistantToolUseIds(msg: Message): Message {
  if (msg.role !== "assistant" || !Array.isArray(msg.content)) return msg;
  let changed = false;
  const content = msg.content.map((block) => {
    if (block.type !== "toolCall") return block;
    const id = normalizeToolUseId(block.id);
    if (id === block.id) return block;
    changed = true;
    return { ...block, id };
  });
  return changed ? { ...msg, content } : msg;
}

function normalizeToolResult(msg: ToolResultMessage): ToolResultMessage {
  const toolCallId = normalizeToolUseId(msg.toolCallId);
  return toolCallId === msg.toolCallId ? msg : { ...msg, toolCallId };
}

export function normalizeMessages(messages: Message[]): Message[] {
  const removedToolUseIds = new Set<string>();
  const complete = messages.filter((msg) => {
    if (msg.role !== "assistant") return true;
    if (msg.stopReason !== "error" && msg.stopReason !== "aborted") return true;
    if (Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (block.type === "toolCall") removedToolUseIds.add(block.id);
      }
    }
    return false;
  });

  return complete.flatMap((msg) => {
    if (msg.role === "toolResult") {
      return removedToolUseIds.has(msg.toolCallId) ? [] : [normalizeToolResult(msg)];
    }
    return [normalizeAssistantToolUseIds(msg)];
  });
}

// ---- Kiro wire format --------------------------------------------------

export interface KiroImage {
  format: string;
  source: { bytes: string };
}

export interface KiroToolUse {
  name: string;
  toolUseId: string;
  input: Record<string, unknown>;
}

export interface KiroToolResult {
  content: Array<{ text: string }>;
  status: "success" | "error";
  toolUseId: string;
}

export interface KiroToolSpec {
  toolSpecification: {
    name: string;
    description: string;
    inputSchema: { json: Record<string, unknown> };
  };
}

export interface KiroUserInputMessage {
  content: string;
  modelId: string;
  origin: string;
  images?: KiroImage[];
  userInputMessageContext?: { toolResults?: KiroToolResult[]; tools?: KiroToolSpec[] };
}

export interface KiroAssistantResponseMessage {
  content: string;
  toolUses?: KiroToolUse[];
}

export interface KiroHistoryEntry {
  userInputMessage?: KiroUserInputMessage;
  assistantResponseMessage?: KiroAssistantResponseMessage;
}

// ---- Utilities ---------------------------------------------------------

export const TOOL_RESULT_LIMIT = 250_000;

/**
 * Origin tag sent on every userInputMessage. Kiro API-key auth requires the
 * `AI_EDITOR` origin; the OAuth-based CLI uses `KIRO_CLI`.
 */
export const KIRO_ORIGIN = "AI_EDITOR";

/** Middle-ellipsis truncation: preserve start and end. */
export function truncate(text: string, limit: number): string {
  if (text.length <= limit) return text;
  const half = Math.floor(limit / 2);
  return `${text.substring(0, half)}\n... [TRUNCATED] ...\n${text.substring(text.length - half)}`;
}

export function extractImages(msg: Message): ImageContent[] {
  if (msg.role === "toolResult" || typeof msg.content === "string") return [];
  if (!Array.isArray(msg.content)) return [];
  return msg.content.filter((c): c is ImageContent => c.type === "image");
}

export function getContentText(msg: Message): string {
  if (msg.role === "toolResult") {
    return msg.content.map((c) => (c.type === "text" ? c.text : "")).join("");
  }
  if (typeof msg.content === "string") return msg.content;
  if (!Array.isArray(msg.content)) return "";
  return msg.content
    .map((c) => {
      if (c.type === "text") return (c as TextContent).text;
      if (c.type === "thinking") return (c as ThinkingContent).thinking;
      return "";
    })
    .join("");
}

/**
 * Parse tool-call arguments defensively. Historical messages (including
 * those from other providers via cross-provider handoff) may carry args
 * that aren't valid JSON. Fall back to {} rather than crashing the stream.
 */
export function parseToolArgs(input: unknown): Record<string, unknown> {
  if (input && typeof input === "object") return input as Record<string, unknown>;
  if (typeof input !== "string") return {};
  try {
    return JSON.parse(input) as Record<string, unknown>;
  } catch {
    return {};
  }
}

export function convertToolsToKiro(tools: Tool[]): KiroToolSpec[] {
  return tools.map((tool) => ({
    toolSpecification: {
      name: tool.name,
      description: tool.description,
      inputSchema: { json: tool.parameters as Record<string, unknown> },
    },
  }));
}

export function convertImagesToKiro(
  images: Array<{ mimeType: string; data: string }>,
): KiroImage[] {
  return images.map((img) => ({
    format: img.mimeType.split("/")[1] || "png",
    source: { bytes: img.data },
  }));
}

// ---- History builder ---------------------------------------------------

/**
 * Split messages into history + current turn. The current turn is the trailing
 * user message (+ any following tool results) or the trailing assistant
 * message when it carries tool calls. Everything before goes into history.
 *
 * System prompt is prepended to the first user message in history, not sent
 * as a separate field (Kiro doesn't have one).
 */
export function buildHistory(
  messages: Message[],
  modelId: string,
  systemPrompt?: string,
): { history: KiroHistoryEntry[]; systemPrepended: boolean; currentMsgStartIdx: number } {
  const history: KiroHistoryEntry[] = [];
  let systemPrepended = false;

  // Walk backwards to find where the "current turn" begins.
  let currentMsgStartIdx = messages.length - 1;
  while (currentMsgStartIdx > 0 && messages[currentMsgStartIdx]?.role === "toolResult") {
    currentMsgStartIdx--;
  }
  const anchor = messages[currentMsgStartIdx];
  if (anchor?.role === "assistant") {
    const hasToolCall =
      Array.isArray(anchor.content) && anchor.content.some((b) => b.type === "toolCall");
    if (!hasToolCall) currentMsgStartIdx++;
  }

  const historyMessages = messages.slice(0, currentMsgStartIdx);

  for (let i = 0; i < historyMessages.length; i++) {
    const msg = historyMessages[i];
    if (!msg) continue;

    if (msg.role === "user") {
      let content = typeof msg.content === "string" ? msg.content : getContentText(msg);
      if (systemPrompt && !systemPrepended) {
        content = `${systemPrompt}\n\n${content}`;
        systemPrepended = true;
      }
      const images = extractImages(msg);
      const uim: KiroUserInputMessage = {
        content,
        modelId,
        origin: KIRO_ORIGIN,
        ...(images.length > 0 ? { images: convertImagesToKiro(images) } : {}),
      };

      const prev = history[history.length - 1];
      if (prev?.userInputMessage) {
        // Merge into previous user message — Kiro alternates user/assistant.
        prev.userInputMessage.content += `\n\n${uim.content}`;
        if (uim.images) {
          prev.userInputMessage.images = [...(prev.userInputMessage.images ?? []), ...uim.images];
        }
      } else {
        history.push({ userInputMessage: uim });
      }
      continue;
    }

    if (msg.role === "assistant") {
      let armContent = "";
      const armToolUses: KiroToolUse[] = [];
      if (Array.isArray(msg.content)) {
        for (const block of msg.content) {
          if (block.type === "text") {
            armContent += (block as TextContent).text;
          } else if (block.type === "thinking") {
            armContent = `<thinking>${(block as ThinkingContent).thinking}</thinking>\n\n${armContent}`;
          } else if (block.type === "toolCall") {
            const tc = block as ToolCall;
            armToolUses.push({
              name: tc.name,
              toolUseId: tc.id,
              input: parseToolArgs(tc.arguments),
            });
          }
        }
      }
      if (!armContent && armToolUses.length === 0) continue;
      history.push({
        assistantResponseMessage: {
          content: armContent,
          ...(armToolUses.length > 0 ? { toolUses: armToolUses } : {}),
        },
      });
      continue;
    }

    // toolResult — batch consecutive results
    const trMsg = msg as ToolResultMessage;
    const toolResults: KiroToolResult[] = [
      {
        content: [{ text: truncate(getContentText(msg), TOOL_RESULT_LIMIT) }],
        status: trMsg.isError ? "error" : "success",
        toolUseId: trMsg.toolCallId,
      },
    ];
    const trImages: ImageContent[] = [];
    if (Array.isArray(trMsg.content)) {
      for (const c of trMsg.content) if (c.type === "image") trImages.push(c as ImageContent);
    }

    let j = i + 1;
    while (j < historyMessages.length && historyMessages[j]?.role === "toolResult") {
      const next = historyMessages[j] as ToolResultMessage;
      toolResults.push({
        content: [{ text: truncate(getContentText(next), TOOL_RESULT_LIMIT) }],
        status: next.isError ? "error" : "success",
        toolUseId: next.toolCallId,
      });
      if (Array.isArray(next.content)) {
        for (const c of next.content) if (c.type === "image") trImages.push(c as ImageContent);
      }
      j++;
    }
    i = j - 1;

    const prev = history[history.length - 1];
    if (prev?.userInputMessage) {
      // Merge tool results into previous user message to preserve alternation.
      prev.userInputMessage.content += "\n\nTool results provided.";
      if (trImages.length > 0) {
        prev.userInputMessage.images = [
          ...(prev.userInputMessage.images ?? []),
          ...convertImagesToKiro(trImages),
        ];
      }
      if (!prev.userInputMessage.userInputMessageContext) {
        prev.userInputMessage.userInputMessageContext = {};
      }
      prev.userInputMessage.userInputMessageContext.toolResults = [
        ...(prev.userInputMessage.userInputMessageContext.toolResults ?? []),
        ...toolResults,
      ];
    } else {
      history.push({
        userInputMessage: {
          content: "Tool results provided.",
          modelId,
          origin: KIRO_ORIGIN,
          ...(trImages.length > 0 ? { images: convertImagesToKiro(trImages) } : {}),
          userInputMessageContext: { toolResults },
        },
      });
    }
  }

  return { history, systemPrepended, currentMsgStartIdx };
}
