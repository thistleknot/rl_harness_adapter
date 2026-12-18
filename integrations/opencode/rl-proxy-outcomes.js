/**
 * rl-proxy-outcomes OpenCode plugin
 *
 * Reports test-run results to the rl_harness_proxy so trajectories get a
 * verified_win label (1 = tests passed, 0 = tests failed).
 *
 * Spec: no governing spec found. Basis: operator instruction 2026-12-09,
 * "Milestone 1 - Autonomous opencode integration"; proxy contract is
 * POST /v1/outcomes in rl_harness_proxy/proxy.py.
 *
 * Stage | Mechanism | Contract
 * --- | --- | ---
 * CLASSIFY | Decide from bash args/output whether a test run passed, failed, or is not a test run. | [mandatory] R1
 * REPORT | POST the verdict to the proxy with a 1500 ms timeout; swallow every error. | [mandatory] R2
 *
 * R1: When tool is bash and the command is pytest/unittest/npm test, classify pass (1) or fail (0); anything unclear is null and is not posted.
 * R2: If the proxy is down or slow, the system shall not block or break OpenCode.
 * CLOSED: none.
 * Preconditions: Node 18+ (global fetch, AbortSignal.timeout).
 * Failure modes: unreachable proxy or 404 (no trajectory for the session) is ignored silently.
 *
 * classifyOutcome is attached to the server function (RLProxyOutcomes.classifyOutcome)
 * rather than exported beside it, so the OpenCode loader sees only { id, server }.
 */

const TEST_COMMAND = /\b(pytest|py\.test|unittest|npm\s+(run\s+)?test|npm\s+t)\b/i;
const FAIL_SIGNS = /\b\d+\s+(failed|errors?)\b|\bFAILED\b|\bFAIL\b|npm ERR!|Traceback \(most recent call last\)|^ERROR\b/m;
const PASS_SIGNS = /\b[1-9]\d*\s+passed\b|^Ran\s+[1-9]\d*\s+tests? in [\d.]+s\s*\n+\s*OK\b/m;

/**
 * Classify a finished tool call as a test pass, test failure, or neither.
 *
 * @param {string} tool Tool name (only 'bash' is considered).
 * @param {{command?: string}|undefined} args Tool arguments.
 * @param {string|{output?: string}|undefined} output Tool output text or output object.
 * @returns {1|0|null} 1 passed, 0 failed, null not a test run or unclear.
 */
function classifyOutcome(tool, args, output) {
  const text = typeof output === 'string' ? output : (output && (output.output || output.content || output.error)) || '';
  const isToolError =
    Boolean(output && typeof output === 'object' && output.isError) ||
    /^(?:Error:|tool result error|schema error|ENOENT\b|EACCES\b|Permission denied)/im.test(text);
  if (isToolError) return 0;
  if (tool !== 'bash' && tool !== 'shell' && tool !== 'execute') return null;
  const command = (args && (args.command || args.cmd)) || '';
  const looksLikeTestRun = TEST_COMMAND.test(command) || (!command && /test session starts|^Ran \d+ tests?|\b\d+\s+passed in [\d.]+s/m.test(text));
  if (!looksLikeTestRun) return null;
  if (FAIL_SIGNS.test(text)) return 0;
  if (PASS_SIGNS.test(text)) return 1;
  return null;
}

/** @type {import('@opencode-ai/plugin').Plugin} */
const RLProxyOutcomes = async () => ({
  // Stamp live LLM requests with the session id so proxy.py logs the same
  // session_id that POST /v1/outcomes later reports (otherwise it is "default" -> 404).
  'chat.headers': async (input, output) => {
    if (input && input.sessionID) output.headers['x-session-id'] = input.sessionID;
  },
  'tool.execute.after': async (input, output) => {
    try {
      const verified = classifyOutcome(input.tool, input.args, output);
      if (verified === null) return;
      const base = process.env.RL_PROXY_URL || 'http://127.0.0.1:4010';
      await fetch(`${base}/v1/outcomes`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          harness_id: 'opencode',
          session_id: input.sessionID || 'default',
          verified_win: verified,
        }),
        signal: AbortSignal.timeout(1500),
      });
    } catch (_) {
      // Proxy down or slow: never block or break OpenCode.
    }
  },
});

RLProxyOutcomes.classifyOutcome = classifyOutcome;

export { classifyOutcome, RLProxyOutcomes as server };

export default {
  id: 'rl-proxy-outcomes',
  async setup(ctx) {
    const hooks = await RLProxyOutcomes(ctx);
    if (ctx?.session?.hook) {
      try {
        await ctx.session.hook('http.request', async (event) => {
          const headers = event?.headers || {};
          await hooks['chat.headers']({ sessionID: event?.sessionID }, { headers });
        });
      } catch (_) {
        // Optional hook in OpenCode v2 builds without http.request.
      }
    }
    if (ctx?.tool?.hook) {
      await ctx.tool.hook('execute.after', async (event) => {
        await hooks['tool.execute.after'](
          { tool: event?.tool ?? event?.name ?? '', args: event?.args ?? event?.input, sessionID: event?.sessionID },
          event?.output ?? event,
        );
      });
    }
  },
};
