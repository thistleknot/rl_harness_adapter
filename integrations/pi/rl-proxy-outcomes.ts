import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";

const TEST_COMMAND = /\b(pytest|py\.test|unittest|npm\s+(run\s+)?test|npm\s+t)\b/i;
const FAIL_SIGNS = /\b\d+\s+(failed|errors?)\b|\bFAILED\b|\bFAIL\b|npm ERR!|Traceback \(most recent call last\)|^ERROR\b/m;
const PASS_SIGNS = /\b[1-9]\d*\s+passed\b|^Ran\s+[1-9]\d*\s+tests? in [\d.]+s\s*\n+\s*OK\b/m;
const TOOL_ERROR_RE = /^(?:Error:|tool result error|schema error|ENOENT\b|EACCES\b|Permission denied)/im;

export default function installRLProxyOutcomes(pi: ExtensionAPI): void {
  const base = process.env.RL_PROXY_URL || "http://127.0.0.1:4010";
  pi.on("tool_result", async (event: any, ctx: any) => {
    try {
      const command = String(event?.input?.command || "");
      const text = Array.isArray(event?.content)
        ? event.content.map((c: any) => c?.text || "").join("\n")
        : String(event?.content || "");
      let verified: 1 | 0 | null = null;
      if (event?.isError || TOOL_ERROR_RE.test(text)) {
        verified = 0;
      } else if (event?.toolName === "bash" && TEST_COMMAND.test(command)) {
        if (FAIL_SIGNS.test(text)) verified = 0;
        else if (PASS_SIGNS.test(text)) verified = 1;
      }
      if (verified === null) return;
      await fetch(`${base}/v1/outcomes`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          harness_id: "pi",
          session_id: ctx?.sessionId || "default",
          verified_win: verified,
        }),
        signal: AbortSignal.timeout(1500),
      });
    } catch (_) {
      // Proxy down or slow: never block or break Pi.
    }
  });
}
