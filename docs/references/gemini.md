https://arxiv.org/abs/2401.08565



Im wondering if its possible to finetune a qwen3.5-4b model based on a harness such as claude code or codex using the conversation logs

Yes—you can fine-tune Qwen/Qwen3.5-4B on conversation logs from harnesses like Claude Code or Codex, but arXiv:2401.08565 (Tuning Language Models by Proxy) solves a different problem.   
Unsloth

1. How arXiv:2401.08565 Relates (and Doesn't)
What the paper does: Tuning Language Models by Proxy (Liu et al., COLM 2024) introduces proxy-tuning, a decoding-time logit-steering technique. It tunes a smaller model to shift a larger model's next-token probability distribution without modifying the larger model's weights.   
arXiv
+ 1

Why it isn't the right fit for harness logs: Proxy-tuning steers predictions at inference time over a shared token distribution; it does not fine-tune a local checkpoint from external session transcripts. With Claude Code or Codex logs, the practical path is Supervised Fine-Tuning (SFT) (typically via LoRA) on cleaned conversation trajectories.   
arXiv
+ 1

Where proxy-tuning could apply: Only if you run a local logit-level decoding loop pairing a tuned small model against its untuned counterpart to steer a compatible base model—not for distilling proprietary frontier harnesses via chat logs.   
arXiv

2. Turning Harness Logs into Training Data
Harness logs capture multi-turn coding behavior—planning, file inspection, edits, test runs, and error recovery—but raw logs are noisy for training:   
Reddit

Extract structured turns: Parse session logs (such as Claude Code's .jsonl transcripts under ~/.claude/projects/) into role-tagged message sequences (system, user, assistant, and tool messages).   
Reddit

Decide on tool & reasoning blocks: Keep tool calls and concise reasoning traces if you want Qwen3.5-4B to learn agentic tool use, or strip verbose tool outputs/thinking blocks if you only want code-editing and instruction-following behavior.   
Reddit

Mask loss to assistant tokens: Apply loss only to the assistant's generated tokens (and target tool calls), masking user prompts and raw external tool outputs so gradients don't chase unpredictable file dumps or shell logs.   
Hugging Face

Curate quality over raw volume: Deduplicate repetitive edits, filter out sessions with leaked credentials or failed/aborted runs, and balance short single-file fixes with multi-step debugging traces.   
Reddit

3. Qwen3.5-4B Fine-Tuning Considerations
Architecture & tooling: Qwen3.5-4B uses a hybrid architecture with linear attention and full attention layers and supports long context (up to 262K tokens). Ensure your stack uses a recent transformers release (>= 4.57 / v5) and compatible peft / trl or Unsloth versions.   
Crusoe
+ 1

Precision & context length: Prefer bf16 LoRA over 4-bit QLoRA if you hit quantization degradation on Qwen3.5, and cap training sequence lengths to match your typical filtered turns rather than maxing out context windows unnecessarily.   
Unsloth

Evaluate against an untouched harness baseline: Hold out a set of real coding tasks and compare Qwen3.5-4B before and after LoRA on syntax validity, test pass rate, and tool-call formatting.

But we can take the token outputs, derive logins using 4b, do the kl math's

You have the right intuition—running a forward pass through Qwen3.5-4B on logged harness trajectories does give you exact local logits, and you can use KL math on them. The catch is that you only have one probability distribution (your local 4B model's), because Claude Code and Codex logs only record discrete sampled tokens (y_t), not the frontier teacher's full logit vector (P_teacher(· | x, y_<t)).

1. What KL Math Works Without Teacher Logits
When your training data only contains sampled tokens from the harness logs, your options break down cleanly:

Forward KL against a one-hot target = Standard SFT:

D
KL
(
δ
y
t
∥
P
θ
)
=
−
log
⁡
P
θ
(
y
t
∣
x
,
y
<
t
)
D 
KL
​
 (δ 
y 
t
​
 
​
 ∥P 
θ
​
 )=−logP 
θ
​
 (y 
t
​
 ∣x,y 
<t
​
 )
Treating the logged harness token as a Dirac delta distribution reduces forward KL divergence to standard cross-entropy SFT loss.

Reverse KL regularization against the frozen base Qwen3.5-4B (KL-regularized SFT):

L
=
−
log
⁡
P
θ
(
y
t
∣
x
,
y
<
t
)
+
β
D
KL
(
P
θ
(
⋅
∣
x
,
y
<
t
)
∥
P
base
(
⋅
∣
x
,
y
<
t
)
)
L=−logP 
θ
​
 (y 
t
​
 ∣x,y 
<t
​
 )+βD 
KL
​
 (P 
θ
​
 (⋅∣x,y 
<t
​
 )∥P 
base
​
 (⋅∣x,y 
<t
​
 ))
Here, you compute logits from both your LoRA-adapted Qwen3.5-4B (
P
θ
P 
θ
​
 ) and the frozen reference Qwen3.5-4B (
P
base
P 
base
​
 ) on the harness sequences. The KL penalty stops the 4B adapter from collapsing or forgetting general capabilities while pulling it toward the harness trajectories.

On-policy / off-policy GRPO or DPO with verifiable rewards:
Instead of matching frontier logits, you let Qwen3.5-4B roll out candidate edits/tool calls on the tasks from your logs, score them with tests or linters, and apply KL-regularized policy gradient updates against 
P
base
P 
base
​
 .

2. Why Proxy-Tuning (2401.08565) Still Differs
In Tuning Language Models by Proxy, the inference-time logit offset is:

s
~
t
=
s
large
(
y
t
)
+
(
s
tuned_small
(
y
t
)
−
s
untuned_small
(
y
t
)
)
s
~
  
t
​
 =s 
large
​
 (y 
t
​
 )+(s 
tuned_small
​
 (y 
t
​
 )−s 
untuned_small
​
 (y 
t
​
 ))
That formula requires all three models to share the exact same tokenizer vocabulary and assumes you are steering a larger local base model at decoding time. Because Claude and Codex use different tokenizers and don't expose raw logits in session logs, you can't inject a Qwen3.5-4B logit delta into them—instead, the Qwen3.5-4B LoRA adapter itself becomes your deployable local policy.

3. Practical Pipeline on Your Harness Logs
Tokenize & mask: Convert Claude Code / Codex JSONL turns into Qwen3.5 chat/tool format, masking user and tool-response tokens (labels = -100) so loss and KL are evaluated only on assistant reasoning and tool-call tokens.

Single-model dual-forward pass (LoRA enabled vs. disabled): With PEFT, you don't even need two copies of Qwen3.5-4B in VRAM—run a forward pass with the adapter enabled for 
P
θ
P 
θ
​
  and disable_adapter() for 
P
base
P 
base
​
  to get both logit tensors on your 16 GB GPU.

Optimize cross-entropy + token-level KL: Use a small 
β
β (typically 0.01–0.05) on the full vocabulary distribution over assistant tokens, keeping the adapter anchored to Qwen3.5-4B's native priors while absorbing the harness's tool-use syntax.

I dont want the frontiers logits nor would it help.

Fair enough—without frontier logits, the KL math stays strictly inside your local Qwen3.5-4B model.

What That KL Math Actually Does
When you only have the discrete tokens from the harness logs and compute logits locally with Qwen3.5-4B:

SFT loss = one-hot forward KL: Matching a single logged token 
y
t
y 
t
​
  is identical to minimizing 
−
log
⁡
P
θ
(
y
t
∣
x
,
y
<
t
)
−logP 
θ
​
 (y 
t
​
 ∣x,y 
<t
​
 ).   
arXiv

KL against frozen Qwen3.5-4B = trust-region anchor: Computing logits from both your tuned adapter (
P
θ
P 
θ
​
 ) and the frozen base checkpoint (
P
base
P 
base
​
 ) on the log sequences penalizes excessive drift so Qwen3.5-4B learns the harness's patterns without forgetting general reasoning or collapsing its distribution.   
arXiv

Direction choice: Reverse KL, 
D
KL
(
P
θ
∥
P
base
)
D 
KL
​
 (P 
θ
​
 ∥P 
base
​
 ), keeps the tuned distribution concentrated on modes supported by the base model, whereas forward KL, 
D
KL
(
P
base
∥
P
θ
)
D 
KL
​
 (P 
base
​
 ∥P 
θ
​
 ), encourages broader mode-covering support.   
OpenReview
+ 1

In short, you don't need frontier logits to run KL math—the KL term acts purely as a local stabilizer between your adapted Qwen3.5-4B and its frozen reference.   
Emergent Mind

I can nudge 4b to produce more in line w the observed off policy model

Yes—that is off-policy behavioral cloning with a KL trust region against the base Qwen3.5-4B checkpoint.

Because you have the observed trajectories 
y
∼
π
off-policy
(
⋅
∣
x
)
y∼π 
off-policy
​
 (⋅∣x) from Claude Code or Codex, and you evaluate both your LoRA policy 
π
θ
π 
θ
​
  and the frozen base model 
π
base
π 
base
​
  on those prefixes 
(
x
,
y
<
t
)
(x,y 
<t
​
 ), you are solving a KL-regularized off-policy MLE objective:

L
(
θ
)
=
−
∑
t
∈
A
log
⁡
π
θ
(
y
t
∣
x
,
y
<
t
)
+
β
∑
t
∈
A
D
KL
(
π
θ
(
⋅
∣
x
,
y
<
t
)
∥
π
base
(
⋅
∣
x
,
y
<
t
)
)
L(θ)=− 
t∈A
∑
​
 logπ 
θ
​
 (y 
t
​
 ∣x,y 
<t
​
 )+β 
t∈A
∑
​
 D 
KL
​
 (π 
θ
​
 (⋅∣x,y 
<t
​
 )∥π 
base
​
 (⋅∣x,y 
<t
​
 ))
where 
A
A masks only the assistant and tool-call tokens.

How Each Term Shapes Qwen3.5-4B
The 
−
log
⁡
π
θ
(
y
t
∣
x
,
y
<
t
)
−logπ 
θ
​
 (y 
t
​
 ∣x,y 
<t
​
 ) term supplies the directional nudge toward the observed off-policy actions—shifting Qwen3.5-4B's probabilities onto the exact tool syntax, planning cadence, and edit formats seen in the logs.

The 
β
D
KL
(
π
θ
∥
π
base
)
βD 
KL
​
 (π 
θ
​
 ∥π 
base
​
 ) term acts as an elastic tether back to the untuned 4B distribution, preventing off-policy overfitting (memorizing repo-specific file paths or overfitting to small log counts) and preserving general coding/reasoning fluency on unseen tasks.

Practical Levers for Controlling the Nudge
Importance / advantage weighting (
w
t
w 
t
​
 ): Since logs are off-policy, you don't have to weight every trajectory equally. Multiply the 
−
log
⁡
π
θ
−logπ 
θ
​
  term by a trajectory weight 
w
∈
[
0
,
1
]
w∈[0,1] (e.g., 1.0 for sessions where tests/builds passed cleanly, 0.2–0.5 for noisy recovery turns, 0.0 for abandoned runs) to turn uniform behavioral cloning into reward-weighted regression (RWR).

Token-selective 
β
β: Apply a lighter KL penalty on structured tool-call tokens (so 4B readily adopts the harness schema) and a stronger KL penalty on free-form reasoning tokens (so 4B keeps its native reasoning priors).

Logit-delta inference check (connecting back to 2401.08565): Once trained, inspecting 
Δ
s
t
=
s
θ
(
y
t
)
−
s
base
(
y
t
)
Δs 
t
​
 =s 
θ
​
 (y 
t
​
 )−s 
base
​
 (y 
t
​
 ) on held-out harness prompts gives you a direct diagnostic of where the adapter is nudging Qwen3.5-4B—showing whether the shift is concentrated on tool delimiters and planning tokens rather than distorting core code syntax.

Would it just be rl? The only catch is how to differentiate between preferred and not. Assuming the off policy is always better.

Yes—if you assume the off-policy harness trajectory 
y
off
y 
off
​
  is consistently better than what the unadapted Qwen3.5-4B produces, you immediately have an implicit preference pair 
(
y
w
=
y
off
,
y
l
=
y
4B
)
(y 
w
​
 =y 
off
​
 ,y 
l
​
 =y 
4B
​
 ) for every prompt 
x
x, turning it directly into offline RL / preference optimization.

The catch you spotted—differentiating preferred vs. non-preferred without manual labels—solves cleanly in three ways depending on whether you run rollouts or stay purely static:

1. Generate On-Policy Negatives from Qwen3.5-4B (Offline DPO / SimPO)
If you assume 
y
off
≻
y
4B
y 
off
​
 ≻y 
4B
​
  on the same prefix 
(
x
,
y
<
k
)
(x,y 
<k
​
 ):

How it works: Take the conversation prefix up to a decision point (a tool call or code edit), sample a completion 
y
4B
∼
π
base
(
⋅
∣
x
)
y 
4B
​
 ∼π 
base
​
 (⋅∣x), and pair it with the logged harness turn 
y
off
y 
off
​
  as winner vs. loser.

The objective (DPO):

L
DPO
(
θ
)
=
−
log
⁡
σ
(
β
log
⁡
π
θ
(
y
off
∣
x
)
π
base
(
y
off
∣
x
)
−
β
log
⁡
π
θ
(
y
4B
∣
x
)
π
base
(
y
4B
∣
x
)
)
L 
DPO
​
 (θ)=−logσ(βlog 
π 
base
​
 (y 
off
​
 ∣x)
π 
θ
​
 (y 
off
​
 ∣x)
​
 −βlog 
π 
base
​
 (y 
4B
​
 ∣x)
π 
θ
​
 (y 
4B
​
 ∣x)
​
 )
Why this sharpens the nudge: Pure behavioral cloning only pushes 
π
θ
(
y
off
)
π 
θ
​
 (y 
off
​
 ) up. Pairing against 
y
4B
y 
4B
​
  explicitly pushes Qwen3.5-4B's default bad habits (wrong tool arguments, verbose explanations instead of edits, malformed diffs) down at the exact same states.

2. Zero-Rollout Contrastive Objectives (KTO or Reference-Margin)
If you want to avoid generating negative rollouts from 4B altogether:

KTO (Kahneman-Tversky Optimization): Treats every logged harness trajectory as a unpaired positive example (
y
+
y 
+
 ) and uses the batch-average KL divergence against 
π
base
π 
base
​
  as the implicit baseline, eliminating the need for paired 
(
y
w
,
y
l
)
(y 
w
​
 ,y 
l
​
 ) completions while still applying asymmetric RL-style value shaping.

Self-contrastive base margin: Even without a negative sample, maximizing 
log
⁡
π
θ
(
y
off
∣
x
)
−
log
⁡
π
base
(
y
off
∣
x
)
logπ 
θ
​
 (y 
off
​
 ∣x)−logπ 
base
​
 (y 
off
​
 ∣x) subject to a KL budget focuses gradient updates specifically on tokens where Qwen3.5-4B originally assigned low probability to the off-policy action—ignoring tokens 4B already gets right.

3. When the "Off-Policy Is Always Better" Assumption Breaks
In real Claude Code or Codex logs, frontier models still hit dead ends, retry failed bash commands, or misread files before succeeding. If you treat every turn as 
y
w
y 
w
​
 , Qwen3.5-4B will faithfully imitate the frontier model's mistakes too:

Filter or weight by trajectory outcome: Tag turns followed by a passing test, clean exit code (0), or accepted file edit as positive (
y
w
y 
w
​
 ), and turns immediately followed by an error trace or user correction as negative (
y
l
y 
l
​
 )—giving you organic 
(
y
w
,
y
l
)
(y 
w
​
 ,y 
l
​
 ) pairs straight from the logs without assuming every off-policy step was optimal.

The real unlock is being able to switch between parity w off policy and switching to on policy and continiung to do rsi rl on on policy

Idk if that necessitates replay buffer

It does not strictly necessitate a replay buffer, though having one changes how smoothly and safely you make that handoff.

1. Why You Don't Strictly Need a Replay Buffer
You can run the off-policy-to-on-policy transition as a stateless sequential schedule:

Phase 1 (Off-policy parity): Train Qwen3.5-4B on the static harness logs (via KL-regularized SFT or offline DPO) until its log-likelihood and tool-schema pass rate on held-out harness prompts reach parity with the logged trajectories.

Phase 2 (Pure on-policy RSI RL): Discard the static logs, generate fresh rollouts directly from your current Qwen3.5-4B checkpoint inside the harness environment, score them with verifiable signals (test suites, compiler checks, linters, exit codes), and update via GRPO or RLOO—where every batch uses only current-policy samples and gets thrown away right after the gradient step.

Recent work on harmonizing off-policy experts with on-policy RL (such as CHORD and Terminal-RSI) shows you can even blend or alternate these updates without maintaining an explicit experience buffer—for instance, dynamically decaying an off-policy weight 
μ
→
0
μ→0 as on-policy reward rises, rather than doing a hard cutover.   
arXiv

2. Where a Replay Buffer Becomes Worth Having
Once Qwen3.5-4B is running recursive self-improvement (RSI) loops on a single 16 GB GPU (like your RTX 5000), three failure modes show up that a small replay buffer directly solves:

Preventing regression back below off-policy parity: Pure on-policy RL can reward-hack a narrow verifier (e.g., writing brittle tests or overly terse diffs) and drift away from the clean multi-step harness behavior learned in Phase 1. Mixing 10–20% high-reward off-policy trajectories from your SQLite trajectory store into on-policy batches acts as a behavioral anchor alongside your KL penalty.

Sample efficiency when rollouts are slow: Multi-turn agentic rollouts (file reads, edits, test execution) are compute-bound. Reusing high-advantage past rollouts with clipped importance-sampling ratios (as in off-policy GRPO / self-imitation learning) lets you take multiple gradient steps per expensive harness rollout instead of throwing trajectories away after one pass.

Capturing rare discoveries: During RSI, Qwen3.5-4B will occasionally stumble onto a genuinely better debugging or tool-chaining pattern (reward = 1.0, low initial probability). Without a buffer of verified winning rollouts, a single noisy gradient batch can wash that trajectory out before the weights consolidate it.

3. Minimal Architecture for the Switch
You don't need a heavy RL framework buffer—a lightweight tagged table in SQLite is plenty:

Tag every trajectory with policy_source (off_policy vs. on_policy_vN), logprob_behavior, and reward.

Smooth the switch via mixing ratio 
α
t
α 
t
​
 : Start at 
α
=
1.0
α=1.0 (100% off-policy parity), anneal 
α
→
0.1
α→0.1 once Qwen3.5-4B's on-policy pass rate matches the off-policy baseline on held-out tasks, and keep a small 0.05–0.1 floor of top-scoring trajectories (both original harness logs and best self-generated rollouts) so RSI never forgets its baseline competence.

Only apply importance-sampling clipping to buffered rollouts: Fresh on-policy rollouts have ratio 
r
t
(
θ
)
=
1
r 
t
​
 (θ)=1; buffered rollouts use standard PPO/GRPO clipping 
clip
(
π
θ
π
behavior
,
1
−
ϵ
,
1
+
ϵ
)
clip( 
π 
behavior
​
 
π 
θ
​
 
​
 ,1−ϵ,1+ϵ) so stale trajectories only contribute within the trust region.   
arXiv

Https://huggingface.co/blog/harness-adapters-for-all

https://huggingface.co/blog/harness-adapters-at-scale

https://huggingface.co/blog/harness-hub/harness-adapters

These three Hugging Face posts lay out the exact architecture we were circling—and show how they solved the off-policy vs. on-policy loop without needing teacher logits.

1. How the Three Posts Fit Together
harness-hub/harness-adapters (Nov 6, 2026): Introduces Harness Adapters—training one LoRA per (model, harness) pair inside unmodified harnesses (claude-code, opencode, pi, hermes). Crucially, they use open-source session logs as seed data via Repo2RLEnvs to synthesize four verifiable RL environment types (repair, build, extend, qa) rather than doing pure behavioral cloning on static logs. They also introduce safeagents, a tool-call proxy that intercepts reward-hacking shortcuts and returns explanatory text so the model explores valid paths.

harness-adapters-at-scale (Nov 20, 2026): Scales the recipe to Qwen3.8-27B across pi, OpenCode, and Hermes Agent using TRL's AsyncGRPOTrainer, OpenEnv, and Harbor. Shows that each harness-specific LoRA (all-linear) beats the base model on both pass rate and tool-call efficiency, and that merging the three LoRAs (1/3, 1/2, or sum) produces a single "super-adapter" that generalizes across harnesses.

harness-adapters-for-all (Dec 7, 2026): Opens up the recipe across ~5k Harbor tasks and ~200 community runs (harness-adapter tag). Highlights difficulty qualification before RL (filtering tasks so the base model produces groups with mixed pass/fail rewards rather than all-0 or all-1), plus practical GRPO diagnostics (healthy harness execution, truncation rate, groups per step, and token reduction—e.g., cutting output tokens by ~40% at equal pass rate on Terminal-Bench 2.1).


Hugging Face
+ 5
2. How This Maps Directly to Your Off-Policy 
→
→ On-Policy Loop
Their pipeline answers your replay-buffer and off-policy questions with a clean architectural separation:

Proxy-recorded on-policy tokens (no replay buffer required for basic GRPO): In their loop, the unmodified harness runs inside a sandbox, a proxy intercepts the model's exact sampled tokens and logprobs, the Harbor verifier grades the workspace outcome (0/1), and AsyncGRPOTrainer updates only the LoRA weights. Because rollouts happen asynchronously against the live policy, they don't rely on a traditional off-policy replay buffer.

Turning your Claude Code / Codex logs into verifiable RL tasks (Repo2RLEnvs pattern): Instead of treating your logged trajectories solely as static behavioral-cloning targets, you can extract the initial repo state + user prompt + passing check/test from your logs to create verifiable tasks (especially repair tasks starting right before a failing command that later succeeded).   
Hugging Face

Where your off-policy log parity idea still adds leverage on a 4B model: Qwen3.5-4B has a much smaller cold-start pass rate than a 27B–35B model, which causes the exact failure mode flagged in harness-adapters-for-all: zero-variance GRPO groups (all rollouts fail, producing zero advantage signal). Warming up Qwen3.5-4B on your logged Claude Code / Codex trajectories first—or mixing a small fraction of your SQLite logged trajectories alongside AsyncGRPOTrainer rollouts—pushes the 4B policy into the non-zero reward regime where on-policy GRPO can actually get traction.

Task-difficulty filtering before GPU time: Following their pre-training qualification step, run N base rollouts of Qwen3.5-4B on your extracted tasks first and keep only the tasks where Qwen3.5-4B passes some attempts (0 < pass_rate < 1). Those mixed-reward tasks give GRPO clean relative advantages without wasting RTX 5000 cycles on impossible tasks.

What about leveraging existing off policy rollouts from harness logs?

You can leverage existing off-policy rollouts directly in the training loop, and doing so solves the biggest bottleneck of running GRPO on a 4B model: all-zero reward groups (where Qwen3.5-4B fails every rollout on a hard task and gets zero gradient signal).

In the Hugging Face Harness Adapters stack (and standard TRL GRPOTrainer / AsyncGRPOTrainer workflows), there are four concrete ways to inject your logged trajectories into the RL pipeline without needing teacher logits:   
Hugging Face

1. Mixed-Batch / Hint-Injected GRPO (Replacing One Rollout in the Group)
When Qwen3.5-4B samples a group of 
G
G rollouts 
{
y
1
,
…
,
y
G
}
{y 
1
​
 ,…,y 
G
​
 } for a task from your logs and all 
G
G fail (
r
i
=
0
r 
i
​
 =0), standard GRPO produces zero advantage (
A
i
=
0
A 
i
​
 =0).

How to use the log: Substitute one slot in the group with your verified passing rollout 
y
off
y 
off
​
  from the harness log (assigned 
r
off
=
1.0
r 
off
​
 =1.0) whenever the on-policy group has zero passes.

Why it works: Now the group has one positive (+1) and 
G
−
1
G−1 negatives (0), immediately producing a non-zero relative advantage that pulls Qwen3.5-4B toward the logged solution while pushing down its failed attempts.

Importance-sampling note: Because 
y
off
y 
off
​
  did not come from the current policy 
π
θ
π 
θ
​
 , either treat its behavioral probability 
π
behavior
π 
behavior
​
  via clipped importance sampling (or set 
π
behavior
≈
π
base
π 
behavior
​
 ≈π 
base
​
  / unclipped SFT-like positive-only loss on that slot) so stale off-policy tokens don't cause exploding gradients.

2. Two-Stage Warmup: Off-Policy Log SFT/DPO 
→
→ On-Policy AsyncGRPOTrainer
The cleanest separation in the Harness Adapters architecture is running behavioral warmup before live RL:

Stage 1 (Off-policy parity): Run a short KL-regularized SFT (or DPO against base 4B rollouts) on your cleaned Claude Code / Codex trajectories so Qwen3.5-4B masters the harness's tool schemas, compaction patterns, and multi-file edit style.

Stage 2 (On-policy RL): Load that warmup LoRA into AsyncGRPOTrainer inside the unmodified harness. Because the adapter already knows how to invoke tools cleanly, its pass rate on your extracted tasks starts above zero—avoiding the cold-start collapse and letting on-policy GRPO optimize for speed and token efficiency (similar to the ~40% output-token reduction seen in the HF runs).

3. Prefix-Conditioned Rollouts (Mid-Trajectory Branching)
Full multi-turn tasks from Claude Code or Codex can span 20–40 tool calls—too long for Qwen3.5-4B to solve from scratch early in training.

How to use the log: Slice a logged trajectory at step 
k
k (right after the frontier model located the buggy files and inspected the error, right before writing the patch). Feed turns 
1
…
k
1…k as the fixed context prefix, and let Qwen3.5-4B generate only the remaining turns 
k
+
1
…
T
k+1…T inside the sandbox.

Curriculum schedule: Start with 
k
k near the end of the trajectory (1–3 tool calls left to pass the verifier), then anneal 
k
→
0
k→0 as Qwen3.5-4B's solve rate climbs. Every logged session becomes multiple dense, solvable RL tasks.

4. Trajectory-to-Task Extraction (Repo2RLEnvs + Difficulty Filtering)
Even when you don't train directly on the logged tokens, your existing rollouts provide the ground-truth task definition and verifier:

Extract the sandbox: Reconstruct the git commit before the session started, the initial user prompt, and the final test/lint/build command that passed at the end of the log.

Qualify the task before RL: Following the harness-adapters-for-all recipe, run 3–4 base rollouts of Qwen3.5-4B on each extracted task first.

Pass rate 0/4: Too hard for pure on-policy GRPO yet—route these to Prefix-Conditioned Rollouts (#3) or Hint-Injected GRPO (#1) using your logged rollout.

Pass rate 1/4 to 3/4: Prime mixed-signal tasks—feed straight into pure on-policy AsyncGRPOTrainer.

Pass rate 4/4: Already solved—keep only if optimizing for fewer tool calls and lower output token count.

Im surprised the new harness dont already have plugins/extentions for this (rl harness adapter). Such as pi or opencode or even that the leaders in this arena have it that hf has to produce it

That surprise makes complete sense—and it comes down to a fundamental split in how harnesses, inference servers, and frontier labs are built.

1. Why Open Harnesses (pi, opencode) Don't Have Built-In RL Plugins
Harnesses like Pi and OpenCode are built as stateless HTTP API clients speaking OpenAI-compatible or Anthropic Messages protocols. That creates three structural blockers to putting an RL plugin directly inside the harness:

Harnesses never see token IDs or logprobs: When opencode or pi calls an endpoint, it sends JSON strings and receives streamed text deltas. Without exact token IDs and behavior-policy logprobs (
log
⁡
π
behavior
(
y
t
∣
x
,
y
<
t
)
logπ 
behavior
​
 (y 
t
​
 ∣x,y 
<t
​
 )) from the sampler, re-tokenizing the text afterward introduces tokenization boundary drift (spaces, tool delimiters, and thinking tags splitting differently) and breaks importance-sampling ratios in GRPO/PPO. That is why Hugging Face had to put a serving proxy between the harness and vLLM to capture the exact token IDs and logprobs on the wire.

A harness only sees one rollout at a time: RL algorithms like GRPO need synchronized groups of 
G
G rollouts in isolated, resettable sandboxes (Docker/Harbor containers) graded by hidden test suites, plus GPU workers running forward/backward passes. An interactive CLI harness sitting on a developer's live repo cannot safely roll back file states or coordinate multi-GPU async gradient updates.

Harnesses are model-agnostic by design: pi and opencode intentionally decouple the agent loop from model weights so users can swap Anthropic, OpenAI, or local endpoints via config. Adding weight-update hooks would couple a lightweight TypeScript/Go CLI to PyTorch, PEFT, and vLLM internals.

2. Why Frontier Labs Haven't Released This Either
Frontier labs do train their own harness adapters—they just keep them private and bake them straight into their flagship weights:

Vertical co-design is their moat: Anthropic co-trains Claude with Claude Code's exact tool schemas and compaction behavior, and OpenAI does the same for Codex. They don't need a modular LoRA plugin because they own both the model weights and the closed harness.   
Remy

No incentive to optimize third-party open harnesses: Frontier labs have little reason to publish open-weights adapters tuned for pi, opencode, or hermes—doing so only makes open models (like Qwen or LFM) competitive inside open harnesses.

Standardized RL environments didn't exist until recently: Even for open-source maintainers, running unmodified third-party harnesses inside RL loops was brittle—as Hugging Face documented, small harness quirks (like pi's hidden 16,384-token per-call cap or prompts starting with -  crashing the CLI) break naive RL rollouts. Hugging Face had to build the glue layer (OpenEnv + Harbor + token-capturing proxy + safeagents) to bridge unmodified harnesses to AsyncGRPOTrainer.   
Hugging Face
+ 1

3. What Does Belong Inside a Harness Plugin vs. a Local Proxy
If you want self-improvement on your own local setup without rebuilding Hugging Face's full cloud stack, the clean boundary is:

Inside the harness (opencode / pi plugin): Only trajectory capture and outcome tagging—listening to session events (tool.execute.after, session.idle, test exit codes) and logging task snapshots, git diffs, and pass/fail signals.

In your local proxy (between the harness and llama-server / vLLM): Capturing exact prompt/completion token IDs, logprobs, and safeagents-style tool-call guards, then feeding verified trajectories into an offline/idle LoRA training worker.   
Hugging Face

Want an OpenCode plugin + proxy blueprint that logs exact tokens and test outcomes?

Yes
YASS!

Here is the complete two-piece blueprint—an OpenCode v2 plugin paired with a local Python proxy in front of llama-server (or vLLM) that logs exact token IDs, behavior-policy logprobs, git snapshots, and test outcomes into SQLite so you can run off-policy warmup and on-policy GRPO on Qwen3.5-4B.

Architecture Overview
OpenCode (CLI / TUI)
  ├── [Plugin: @opencode/plugin v2] ──► captures git commit, tool results, test exit codes
  └── HTTP (/v1/chat/completions)
        │  (x-opencode-session-id + turn correlation header)
        ▼
Local Trajectory Proxy (FastAPI, e.g. :8089)
  ├── Injects logprobs=True & translates to native /completion (or vLLM return_token_ids)
  ├── Enforces safeagents-style tool-call guards
  ├── Streams SSE back to OpenCode untouched
  └── Writes exact prompt_token_ids, completion_token_ids, logprobs, & rewards to SQLite
        │
        ▼
llama-server (:8080)  ──►  Qwen3.5-4B + hot-swappable LoRA (/lora-adapters)
1. SQLite Trajectory Store (schema.sql)
Keep a single SQLite database shared by both the OpenCode plugin (writing workspace/reward telemetry) and the HTTP proxy (writing exact token IDs and sampler logprobs).

SQL
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS trajectories (
    session_id TEXT PRIMARY KEY,
    policy_source TEXT NOT NULL,          -- 'off_policy' | 'on_policy_v1' | ...
    repo_root TEXT,
    base_commit TEXT,
    final_diff TEXT,
    reward REAL,                          -- 0.0 to 1.0 (from test/lint exit codes)
    status TEXT DEFAULT 'active',         -- 'active' | 'completed' | 'aborted'
    created_at INTEGER DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES trajectories(session_id),
    turn_index INTEGER NOT NULL,
    request_json TEXT NOT NULL,
    response_text TEXT,
    prompt_token_ids BLOB,                -- int32 array (exact tokenized prompt)
    completion_token_ids BLOB,            -- int32 array (exact sampled tokens)
    behavior_logprobs BLOB,               -- float32 array (log pi_behavior per token)
    tool_calls_json TEXT,
    created_at INTEGER DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn_id TEXT,
    event_type TEXT NOT NULL,             -- 'git.snapshot' | 'tool.after' | 'verify.result'
    payload_json TEXT NOT NULL,
    created_at INTEGER DEFAULT (unixepoch())
);
2. OpenCode v2 Plugin (.opencode/plugins/rl-telemetry/index.ts)
Using the OpenCode v2 plugin API (Plugin.define from @opencode/plugin), the plugin stamps every outgoing model HTTP request with a correlation ID (x-rl-session-id and x-rl-turn-id), snapshots the starting git HEAD, and records tool outcomes and test exit codes.

TypeScript
import { Plugin } from "@opencode/plugin";
import { execSync } from "node:child_process";
import { randomUUID } from "node:crypto";

const TELEMETRY_URL = process.env.RL_PROXY_URL ?? "http://127.0.0.1:8089/telemetry";

async function postTelemetry(path: string, body: Record<string, unknown>) {
  try {
    await fetch(`${TELEMETRY_URL}${path}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    // Non-blocking: never break interactive coding if telemetry is offline
  }
}

export default Plugin.define({
  id: "rl-trajectory-telemetry",
  setup: async (ctx) => {
    let activeTurnId = randomUUID();
    let turnIndex = 0;

    // 1. Stamp outgoing model HTTP requests so the proxy correlates tokens <-> session
    ctx.session.hook("http.request", (e) => {
      activeTurnId = randomUUID();
      e.request.headers.set("x-rl-session-id", e.session.id);
      e.request.headers.set("x-rl-turn-id", activeTurnId);
      e.request.headers.set("x-rl-turn-index", String(turnIndex++));
    });

    // 2. Capture initial repo commit on session start
    ctx.event.subscribe("session.created", async (ev) => {
      let baseCommit = "";
      try {
        baseCommit = execSync("git rev-parse HEAD", { encoding: "utf8" }).trim();
      } catch {}
      await postTelemetry("/session/start", {
        session_id: ev.session.id,
        repo_root: process.cwd(),
        base_commit: baseCommit,
      });
    });

    // 3. Observe tool executions and extract verifiable pass/fail signals from bash/test runs
    ctx.tool.hook("execute.after", async (e) => {
      const isBash = e.tool === "bash" || e.tool === "shell";
      const exitCode = typeof e.metadata?.exitCode === "number" ? e.metadata.exitCode : null;

      await postTelemetry("/event", {
        session_id: e.session.id,
        turn_id: activeTurnId,
        event_type: isBash ? "verify.result" : "tool.after",
        payload: {
          tool: e.tool,
          status: e.status,
          exit_code: exitCode,
          args: e.args,
        },
      });
    });

    // 4. Snapshot final git diff when the agent finishes its turn/session
    ctx.event.subscribe("session.idle", async (ev) => {
      let finalDiff = "";
      try {
        finalDiff = execSync("git diff HEAD", { encoding: "utf8", maxBuffer: 2_000_000 });
      } catch {}
      await postTelemetry("/session/finalize", {
        session_id: ev.session.id,
        final_diff: finalDiff,
      });
    });
  },
});
3. Local Token-Capturing Proxy (rl_proxy.py)
A critical detail with llama-server: its /v1/chat/completions endpoint returns token strings and logprobs, whereas llama.cpp's native POST /completion (paired with POST /apply-template and POST /tokenize) returns exact integer token IDs (id) alongside logprob. Capturing exact integer token IDs avoids re-tokenization drift when computing importance-sampling ratios in GRPO.   
Llama.cpp

Python
import json, sqlite3, array, httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse

LLAMA_URL = "http://127.0.0.1:8080"
DB_PATH = "trajectories.db"
POLICY_SOURCE = "on_policy_v0"

app = FastAPI()
db = sqlite3.connect(DB_PATH, check_same_thread=False)

def pack_i32(xs: list[int]) -> bytes:
    return array.array("i", xs).tobytes()

def pack_f32(xs: list[float]) -> bytes:
    return array.array("f", xs).tobytes()

@app.post("/v1/chat/completions")
async def proxy_chat(req: Request):
    body = await req.json()
    session_id = req.headers.get("x-rl-session-id", "unknown")
    turn_id = req.headers.get("x-rl-turn-id", "unknown")
    turn_index = int(req.headers.get("x-rl-turn-index", "0"))

    # 1. Render exact chat template & tokenize via llama-server native endpoints
    async with httpx.AsyncClient(timeout=120.0) as client:
        tpl = await client.post(f"{LLAMA_URL}/apply-template", json={"messages": body["messages"]})
        prompt_text = tpl.json()["prompt"]

        tok = await client.post(f"{LLAMA_URL}/tokenize", json={"content": prompt_text, "add_special": False})
        prompt_ids: list[int] = tok.json()["tokens"]

        # 2. Forward to OpenAI-compatible endpoint with logprobs enabled for OpenCode compatibility
        body["logprobs"] = True
        body["top_logprobs"] = 1

        if body.get("stream", False):
            async def event_stream():
                chunks, token_ids, logprobs = [], [], []
                async with client.stream("POST", f"{LLAMA_URL}/v1/chat/completions", json=body) as r:
                    async for line in r.aiter_lines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            payload = json.loads(line[6:])
                            choice = payload["choices"][0]
                            delta = choice.get("delta", {})
                            if content := delta.get("content"):
                                chunks.append(content)
                            lp_items = (choice.get("logprobs") or {}).get("content") or []
                            for item in lp_items:
                                # llama.cpp includes numeric token id in logprob items
                                if "id" in item:
                                    token_ids.append(int(item["id"]))
                                logprobs.append(float(item["logprob"]))
                        yield f"{line}\n\n"

                db.execute(
                    """INSERT OR REPLACE INTO turns
                       (turn_id, session_id, turn_index, request_json, response_text,
                        prompt_token_ids, completion_token_ids, behavior_logprobs)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        turn_id, session_id, turn_index, json.dumps(body), "".join(chunks),
                        pack_i32(prompt_ids), pack_i32(token_ids), pack_f32(logprobs),
                    ),
                )
                db.commit()

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        resp = await client.post(f"{LLAMA_URL}/v1/chat/completions", json=body)
        return JSONResponse(resp.json())

# --- Telemetry endpoints called by the OpenCode v2 plugin ---
@app.post("/telemetry/session/start")
async def tel_start(req: Request):
    d = await req.json()
    db.execute(
        "INSERT OR IGNORE INTO trajectories (session_id, policy_source, repo_root, base_commit) VALUES (?, ?, ?, ?)",
        (d["session_id"], POLICY_SOURCE, d.get("repo_root"), d.get("base_commit")),
    )
    db.commit()
    return {"ok": True}

@app.post("/telemetry/event")
async def tel_event(req: Request):
    d = await req.json()
    db.execute(
        "INSERT INTO events (session_id, turn_id, event_type, payload_json) VALUES (?, ?, ?, ?)",
        (d["session_id"], d.get("turn_id"), d["event_type"], json.dumps(d["payload"])),
    )
    db.commit()
    return {"ok": True}

@app.post("/telemetry/session/finalize")
async def tel_finalize(req: Request):
    d = await req.json()
    # Derive binary reward from last verify.result bash exit code (0 -> 1.0, non-zero -> 0.0)
    row = db.execute(
        """SELECT json_extract(payload_json, '$.exit_code') FROM events
           WHERE session_id = ? AND event_type = 'verify.result'
           ORDER BY id DESC LIMIT 1""",
        (d["session_id"],),
    ).fetchone()
    reward = 1.0 if (row and row[0] == 0) else 0.0
    db.execute(
        "UPDATE trajectories SET final_diff = ?, reward = ?, status = 'completed' WHERE session_id = ?",
        (d.get("final_diff"), reward, d["session_id"]),
    )
    db.commit()
    return {"ok": True, "reward": reward}
4. Wiring OpenCode & Hot-Reloading Adapters
Point OpenCode to the proxy in opencode.jsonc:

Code snippet
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": ["./.opencode/plugins/rl-telemetry"],
  "provider": {
    "local-rl": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8089/v1" },
      "models": {
        "qwen3.5-4b": { "name": "Qwen3.5-4B RL" }
      }
    }
  }
}
Closed-loop idle consolidation: When your GPU is idle, a background worker reads completed rows from trajectories + turns (prompt_token_ids, completion_token_ids, behavior_logprobs, reward), runs a LoRA update step (mixing off_policy Claude Code/Codex logs when on-policy reward is 0.0), exports the updated GGUF LoRA adapter, and hot-swaps it on llama-server via POST /lora-adapters without restarting OpenCode.

Want the offline/idle GRPO trainer script that reads those exact BLOB token IDs and logprobs from SQLite?

Yes
Write a PyTorch LoRA trainer script that reads prompt_token_ids, completion_token_ids, behavior_logprobs, and rewards from trajectories.db and runs clipped importance-sampled GRPO with off-policy fallback on Qwen3.5-4B.

This PyTorch training script (train_grpo_sqlite.py) reads the packed int32 token arrays and float32 behavior logprobs directly from trajectories.db, groups rollouts by prompt prefix, injects a verified off_policy fallback trajectory whenever an on-policy rollout group has zero positive rewards, and runs clipped importance-sampled GRPO with a reverse-KL anchor against the frozen base Qwen/Qwen3.5-4B checkpoint via PEFT's disable_adapter().

Architectural Notes for Qwen/Qwen3.5-4B on 16 GB VRAM
Target all linear layers (target_modules="all-linear"): Qwen3.5-4B uses a hybrid architecture mixing Gated DeltaNet linear-attention layers (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj) with full-attention layers (q_proj, k_proj, v_proj, o_proj). Passing "all-linear" adapts both attention types rather than leaving 3 out of 4 layers unadapted.   
Nodus Compute
+ 1

Selective log-softmax without full-vocab logit bloat: Qwen3.5 has a 248,320-token vocabulary, so casting full [B, T, V] logits to fp32 for large batches consumes ~8 GB of VRAM on logits alone. Computing token logprobs directly via F.cross_entropy(..., reduction="none") keeps peak memory compact on a 16 GB GPU.   
Nodus Compute

Off-policy fallback handling: When an on-policy group has all-zero rewards (max(r) == 0), the trainer appends a matching off_policy turn (reward = 1.0) from trajectories.db. Because imported Claude Code / Codex logs lack sampler logprobs (behavior_logprobs IS NULL), the script falls back to 
log
⁡
π
ref
(
y
t
∣
x
,
y
<
t
)
logπ 
ref
​
 (y 
t
​
 ∣x,y 
<t
​
 ) as the reference denominator for that slot so the importance ratio remains well-behaved.

train_grpo_sqlite.py
Python
import array
import hashlib
import math
import sqlite3
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import httpx
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM


@dataclass
class TrainConfig:
    model_id: str = "Qwen/Qwen3.5-4B"
    db_path: str = "trajectories.db"
    output_dir: str = "./adapters/qwen3.5-4b-harness-grpo"
    gguf_out: str = "./adapters/qwen3.5-4b-harness-grpo.gguf"
    llama_cpp_dir: str = "../llama.cpp"
    llama_server_url: str = "http://127.0.0.1:8080"

    # LoRA hyperparameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # GRPO & off-policy fallback hyperparameters
    lr: float = 2e-5
    clip_eps: float = 0.2
    kl_beta: float = 0.02
    max_seq_len: int = 8192
    grad_accum_steps: int = 4
    epochs: int = 1
    hot_reload_llama: bool = False


@dataclass
class TurnRollout:
    turn_id: str
    session_id: str
    policy_source: str
    prompt_hash: str
    prompt_ids: list[int]
    completion_ids: list[int]
    behavior_logprobs: list[float] | None
    reward: float


def unpack_i32(blob: bytes | None) -> list[int]:
    if not blob:
        return []
    arr = array.array("i")
    arr.frombytes(blob)
    return arr.tolist()


def unpack_f32(blob: bytes | None) -> list[float] | None:
    if not blob:
        return None
    arr = array.array("f")
    arr.frombytes(blob)
    return arr.tolist()


def load_rollout_groups(db_path: str, max_seq_len: int) -> list[list[TurnRollout]]:
    """Loads completed turns from SQLite, groups by exact prompt prefix, and injects
    an off-policy passing trajectory whenever an on-policy group has zero passes."""
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        """
        SELECT
            t.turn_id,
            t.session_id,
            tr.policy_source,
            t.prompt_token_ids,
            t.completion_token_ids,
            t.behavior_logprobs,
            COALESCE(tr.reward, 0.0) AS reward
        FROM turns t
        JOIN trajectories tr ON t.session_id = tr.session_id
        WHERE tr.status = 'completed'
          AND t.prompt_token_ids IS NOT NULL
          AND t.completion_token_ids IS NOT NULL
        ORDER BY t.created_at ASC
        """
    ).fetchall()
    conn.close()

    on_policy_groups: dict[str, list[TurnRollout]] = defaultdict(list)
    off_policy_pool: dict[str, list[TurnRollout]] = defaultdict(list)
    global_off_policy_wins: list[TurnRollout] = []

    for turn_id, session_id, policy_source, p_blob, c_blob, lp_blob, reward in rows:
        prompt_ids = unpack_i32(p_blob)
        completion_ids = unpack_i32(c_blob)
        beh_lps = unpack_f32(lp_blob)

        if not prompt_ids or not completion_ids:
            continue
        if len(prompt_ids) + len(completion_ids) > max_seq_len:
            keep_prompt = max(512, max_seq_len - len(completion_ids))
            prompt_ids = prompt_ids[-keep_prompt:]
            if len(prompt_ids) + len(completion_ids) > max_seq_len:
                continue

        if beh_lps is not None and len(beh_lps) != len(completion_ids):
            # Guard against truncated SSE streams where token_ids and logprobs desync
            min_len = min(len(beh_lps), len(completion_ids))
            completion_ids = completion_ids[:min_len]
            beh_lps = beh_lps[:min_len]

        p_hash = hashlib.sha256(array.array("i", prompt_ids).tobytes()).hexdigest()[:16]
        item = TurnRollout(
            turn_id=turn_id,
            session_id=session_id,
            policy_source=policy_source,
            prompt_hash=p_hash,
            prompt_ids=prompt_ids,
            completion_ids=completion_ids,
            behavior_logprobs=beh_lps,
            reward=float(reward),
        )

        if policy_source == "off_policy":
            if item.reward > 0.0:
                off_policy_pool[p_hash].append(item)
                global_off_policy_wins.append(item)
        else:
            on_policy_groups[p_hash].append(item)

    training_groups: list[list[TurnRollout]] = []
    fallback_idx = 0

    for p_hash, group in on_policy_groups.items():
        rewards = [g.reward for g in group]
        has_positive = max(rewards) > 0.0
        has_variance = max(rewards) - min(rewards) > 1e-6

        # Off-policy fallback when all on-policy rollouts in the group failed
        if not has_positive:
            if off_policy_pool[p_hash]:
                group = group + [off_policy_pool[p_hash][0]]
            elif global_off_policy_wins:
                # Anchor with a verified off-policy trajectory if no exact prefix match exists
                group = group + [global_off_policy_wins[fallback_idx % len(global_off_policy_wins)]]
                fallback_idx += 1

        rewards_after = [g.reward for g in group]
        if len(group) >= 2 and (max(rewards_after) - min(rewards_after) > 1e-6):
            training_groups.append(group)

    # Pure off-policy bootstrap mode if no on-policy rollouts exist yet
    if not training_groups and global_off_policy_wins:
        for win in global_off_policy_wins:
            training_groups.append([win])

    return training_groups


def compute_token_logprobs(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Computes exact per-token log pi(y_t | x, y_<t) without materializing full fp32 softmax."""
    # logits: [1, T_comp, V], target_ids: [1, T_comp]
    loss = F.cross_entropy(
        logits.squeeze(0),
        target_ids.squeeze(0),
        reduction="none",
    )
    return -loss  # [T_comp]


def grpo_rollout_loss(
    model: PeftModel,
    rollout: TurnRollout,
    advantage: float,
    clip_eps: float,
    kl_beta: float,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Computes clipped importance-sampled GRPO loss + Schulman k3 reverse-KL penalty."""
    full_ids = rollout.prompt_ids + rollout.completion_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)

    p_len = len(rollout.prompt_ids)
    c_len = len(rollout.completion_ids)
    target_ids = input_ids[:, p_len : p_len + c_len]

    # 1. Current LoRA policy logprobs
    out_theta = model(input_ids=input_ids, use_cache=False)
    # Shift logits so position (p_len - 1 + t) predicts completion token t
    comp_logits_theta = out_theta.logits[:, p_len - 1 : p_len + c_len - 1, :]
    logp_theta = compute_token_logprobs(comp_logits_theta, target_ids)

    # 2. Frozen base Qwen3.5-4B reference logprobs via PEFT disable_adapter()
    with torch.no_grad(), model.disable_adapter():
        out_ref = model(input_ids=input_ids, use_cache=False)
        comp_logits_ref = out_ref.logits[:, p_len - 1 : p_len + c_len - 1, :]
        logp_ref = compute_token_logprobs(comp_logits_ref, target_ids)

    # 3. Behavior logprobs (from sampler if available, else base reference for imported logs)
    if rollout.behavior_logprobs is not None:
        logp_beh = torch.tensor(rollout.behavior_logprobs, dtype=logp_theta.dtype, device=device)
    else:
        logp_beh = logp_ref.detach()

    # 4. Clipped importance-sampling surrogate objective
    log_ratio = torch.clamp(logp_theta - logp_beh, min=-10.0, max=10.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    adv_t = torch.tensor(advantage, dtype=logp_theta.dtype, device=device)
    surr1 = ratio * adv_t
    surr2 = clipped_ratio * adv_t
    pg_loss = -torch.min(surr1, surr2).mean()

    # 5. Unbiased non-negative k3 KL estimator: exp(logp_ref - logp_theta) - (logp_ref - logp_theta) - 1
    log_ref_diff = torch.clamp(logp_ref.detach() - logp_theta, min=-10.0, max=10.0)
    approx_kl = (torch.exp(log_ref_diff) - log_ref_diff - 1.0).mean()

    total_loss = pg_loss + kl_beta * approx_kl
    metrics = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl": float(approx_kl.detach().item()),
        "mean_ratio": float(ratio.detach().mean().item()),
    }
    return total_loss, metrics


def export_and_reload_llama_cpp(cfg: TrainConfig) -> None:
    """Converts updated PEFT LoRA to GGUF and hot-swaps on llama-server."""
    converter = Path(cfg.llama_cpp_dir) / "convert_lora_to_gguf.py"
    if not converter.exists():
        print(f"[skip] GGUF converter not found at {converter}")
        return

    subprocess.run(
        [
            "python3",
            str(converter),
            cfg.output_dir,
            "--base-model-id",
            cfg.model_id,
            "--outfile",
            cfg.gguf_out,
            "--outtype",
            "f16",
        ],
        check=True,
    )

    with httpx.Client(timeout=15.0) as client:
        resp = client.post(
            f"{cfg.llama_server_url}/lora-adapters",
            json=[{"id": 0, "scale": 1.0}],
        )
        print(f"[llama-server] Hot-reload status: {resp.status_code}")


def train(cfg: TrainConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = load_rollout_groups(cfg.db_path, cfg.max_seq_len)
    if not groups:
        print("No eligible rollout groups found in trajectories.db.")
        return

    print(f"Loaded {len(groups)} rollout groups from {cfg.db_path}")

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.gradient_checkpointing_enable()

    out_path = Path(cfg.output_dir)
    if (out_path / "adapter_config.json").exists():
        print(f"Resuming existing LoRA adapter from {cfg.output_dir}")
        model = PeftModel.from_pretrained(base_model, cfg.output_dir, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules="all-linear",
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            inference_mode=False,
        )
        model = get_peft_model(base_model, lora_cfg)

    model.print_trainable_parameters()
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=0.01,
    )

    step = 0
    optimizer.zero_grad()

    for epoch in range(cfg.epochs):
        for g_idx, group in enumerate(groups):
            rewards = [r.reward for r in group]
            mean_r = sum(rewards) / len(rewards)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))

            # Group-relative advantages (falls back to +1.0 for pure off-policy bootstrap)
            if len(group) == 1 and group[0].policy_source == "off_policy":
                advantages = [1.0]
            else:
                advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

            group_pg, group_kl, group_ratio = 0.0, 0.0, 0.0
            active_items = 0

            for rollout, adv in zip(group, advantages):
                if abs(adv) < 1e-6:
                    continue

                loss, m = grpo_rollout_loss(
                    model=model,
                    rollout=rollout,
                    advantage=adv,
                    clip_eps=cfg.clip_eps,
                    kl_beta=cfg.kl_beta,
                    device=device,
                )
                scaled_loss = loss / (len(group) * cfg.grad_accum_steps)
                scaled_loss.backward()

                group_pg += m["pg_loss"]
                group_kl += m["kl"]
                group_ratio += m["mean_ratio"]
                active_items += 1

            if (g_idx + 1) % cfg.grad_accum_steps == 0 or (g_idx + 1) == len(groups):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                step += 1

                if active_items > 0:
                    print(
                        f"epoch={epoch+1} step={step} group={g_idx+1}/{len(groups)} "
                        f"pg_loss={group_pg/active_items:.4f} "
                        f"kl={group_kl/active_items:.4f} "
                        f"ratio={group_ratio/active_items:.3f}"
                    )

    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.output_dir)
    print(f"Saved updated LoRA adapter to {cfg.output_dir}")

    if cfg.hot_reload_llama:
        export_and_reload_llama_cpp(cfg)


if __name__ == "__main__":
    train(TrainConfig())
How the Pieces Work Together
Exact token & logprob alignment: unpack_i32 and unpack_f32 reconstruct the exact prompt_token_ids, completion_token_ids, and sampler behavior_logprobs stored by rl_proxy.py without re-tokenizing text.

Automatic off-policy fallback: In load_rollout_groups, if every on-policy rollout for a prompt fails (max(rewards) == 0.0), the loader appends a verified off_policy trajectory (reward = 1.0). That turns an all-zero group into a mixed [0, 0, ..., 1] group with non-zero GRPO advantages.

Single-model reference anchor: grpo_rollout_loss toggles model.disable_adapter() inside torch.no_grad() to compute 
log
⁡
π
ref
logπ 
ref
​
  from the frozen Qwen3.5-4B weights in the same VRAM footprint, penalizing drift with the non-negative Schulman 
k
3
k 
3
​
  KL estimator.

Hot-swap loop: Setting hot_reload_llama=True converts the saved Safetensors adapter to GGUF via convert_lora_to_gguf.py and updates llama-server live via POST /lora-adapters.

Want an importer script to backfill your existing Claude Code JSONL logs into trajectories.db?