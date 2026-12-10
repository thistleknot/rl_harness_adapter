https://huggingface.co/blog/harness-adapters-for-all

can you read that?

is it possible to train say qwen3.5-4b locally using lora using this approach?

Yes—I read the post (Harness Adapters for All, Now!), and yes, you can train Qwen3.5-4B locally with LoRA using this approach, though you will need to adapt the infrastructure and task difficulty for local hardware [1.1.1, 2.1.1].

How the Blog's Approach Works
The recipe already uses LoRA with frozen base weights rather than full fine-tuning [2.1.1]. It runs a four-stage asynchronous reinforcement learning loop [1.1.1, 2.1.1]:

Rollout: Your target agent harness (e.g., Pi, Codex CLI, Hermes Agent, OpenCode) runs tasks inside isolated Harbor / OpenEnv sandboxes [2.1.1, 2.2.2].

Capture: A transparent inference proxy in front of vLLM logs every generated token and its logprobs [1.2.2, 2.1.1].

Grade: A task verifier runs tests and scores each attempt, adding a reward bonus for solving tasks with fewer tool calls [2.1.1].

Update: TRL's AsyncGRPOTrainer updates only the LoRA weights and syncs the updated adapter back to vLLM for the next rollouts [2.1.1, 2.2.3].

What It Takes to Run This Locally on Qwen3.5-4B
Because Qwen3.5-4B is relatively compact (~10 GB in FP16/BF16 for inference [2.3.2]), the base model itself is not the main barrier. The real constraints are running inference + training concurrently, long agent contexts, and local sandboxing.

Factor	Cloud Setup (HF Blog)	Local Adaptation for Qwen3.5-4B
GPU / VRAM	Multi-GPU HF Jobs (separate vLLM & trainer) [1.1.1, 2.1.1]	Ideal: 2× 24 GB GPUs (1 for vLLM, 1 for TRL). Minimum: 1× 24 GB GPU using colocated/sleep-mode vLLM or synchronous GRPO + QLoRA (4-bit base).
Context Length	Up to 65k tokens (for larger models)	Cap agent trajectories to 8k–16k tokens with gradient checkpointing; long multi-turn tool logs will OOM your KV cache and activations before model weights do.
Sandboxes	Cloud HF Jobs running Harbor/OpenEnv in parallel [2.1.1, 2.2.2]	Local Docker containers running Harbor tasks. CPU cores and RAM will bottleneck parallel rollouts, so expect slower wall-clock time per step.
Batch / Groups	Large parallel rollout pools [2.1.1]	Use smaller group sizes (e.g., K=4 attempts per task) and increase gradient accumulation steps to maintain stable GRPO updates [2.1.1].
The Biggest Gotcha for a 4B Model: Task Difficulty
The most important takeaway from the blog post for your case is GRPO signal starvation [2.1.1]:

GRPO learns by comparing multiple attempts at the same task. If a task passes every time or fails every time, it produces zero learning signal [2.1.1].

If you train Qwen3.5-4B directly on the blog's UltraTerminal Hard split (which was calibrated on 27B+ and frontier models), most tasks will likely fall into the all-fail bucket.

Before starting training, run Qwen3.5-4B inside your target harness for 4 attempts per task on a candidate dataset and keep only the mixed-pass tasks (where it succeeds 25%–75% of the time).

If you want a high-level walkthrough of how the proxy, vLLM, and LoRA adapter syncing fit together, you can watch Harness Adapters - Train Your Model to Your Harness [1.1.5]. This video walks through Hugging Face's harness adapter concept and how training a LoRA inside a coding harness improves open Qwen models [1.1.5].

Want a concrete hardware and config breakdown for your specific GPU?

Yes
or EVEN better. If we can train a surrogate model locally

train proxy model for closed online models

there is a paper out there on that topic

I have it in this list

The paper in your CSV is Tuning Language Models by Proxy (arXiv:2401.08565), which introduces proxy-tuning—and pairing it with a locally trained harness adapter is a genuinely strong idea, with one major catch for closed online APIs.

How Proxy-Tuning Works (arXiv:2401.08565)
Instead of updating the weights of a large target model (
M
base
M 
base
​
 ), you train a small local model (
M
+
M 
+
 ) from its untuned base (
M
−
M 
−
 ) and apply the logit delta to the large model at decoding time:

s
proxy
(
y
t
∣
y
<
t
)
=
s
M
base
(
y
t
∣
y
<
t
)
+
(
s
M
+
(
y
t
∣
y
<
t
)
−
s
M
−
(
y
t
∣
y
<
t
)
)
s 
proxy
​
 (y 
t
​
 ∣y 
<t
​
 )=s 
M 
base
​
 
​
 (y 
t
​
 ∣y 
<t
​
 )+(s 
M 
+
 
​
 (y 
t
​
 ∣y 
<t
​
 )−s 
M 
−
 
​
 (y 
t
​
 ∣y 
<t
​
 ))
In the paper, tuning a 7B proxy closed 88% of the gap between Llama2-70B and Llama2-70B-Chat across knowledge, reasoning, and safety benchmarks, and they demonstrated temporal adaptation on GPT-3.5 via its legacy completion API. The first diagram below shows how the logit offsets from the small tuned vs. untuned pair shift the large model's output distribution before softmax, while the second shows how small models pair with larger ones for both logit-level proxy tuning and training-data difficulty filtering.

Tuning Language Models by Proxy
Proxy-tuning logit arithmetic (2401.08565). Source: arXiv / Tuning Language Models by Proxy
A Comprehensive Survey of Small Language Models in the Era of ...
SLM proxy tuning and data filtering. Source: arXiv / A Comprehensive Survey of Small Language Models in the Era of ...
The Catch: Closed Online Models vs. Larger Open Models
Target Model	Feasibility with Local Qwen3.5-4B Harness LoRA	Why
Closed Online APIs (Claude, GPT, Gemini)	Not practical today	
1. Tokenizer mismatch: Adding logit vectors token-by-token requires an identical vocabulary between your local proxy and the target model.


2. No raw logit access: Modern closed APIs either hide logits (especially on reasoning/thinking tokens) or cap logprobs to top-5/top-20.


3. Per-token latency: Even if logit_bias is exposed, steering every token requires a separate HTTP round-trip (max_tokens=1), which kills agentic throughput.

Larger Same-Family Open Models (e.g., Qwen3.5-27B, Qwen3.5-35B-A3B)	High — the sweet spot	They share the exact same tokenizer and give you full local (or self-hosted vLLM / llama.cpp) access to raw logits at every decoding step.
(Note: Your CSV also includes 2401.07013, Knowledge Distillation of Black-Box Large Language Models, which moves in the opposite direction—distilling outputs from a closed model down into a local student rather than steering the closed model.)

Why This Is Still a Killer Pattern for Your Stack
Zero-RL Scaling on Same-Family Open Models: You train the harness LoRA with GRPO on Qwen3.5-4B locally (where rollouts and updates fit on a single 16 GB GPU). That single run gives you both 
M
−
M 
−
  (base 4B) and 
M
+
M 
+
  (4B + LoRA). At inference, you run a much larger Qwen3.5 model (such as Qwen3.5-35B-A3B) and add the 4B LoRA's logit delta at decoding time—transferring the harness tool-calling discipline without ever running GRPO on the 35B weights.

If Your Target Must Be a Closed Online API: Since you cannot inject logits into closed APIs, three local-surrogate workarounds actually work in production:

Local Process Reward Model (Best-of-N): Train the 4B model locally on your harness trajectories to act as a fast verifier/reranker that scores candidate tool calls from the closed model.

Hybrid Local-First Routing: Use the harness-adapted 4B locally for high-frequency tool loops (grep, file inspection, diff formatting, test execution) and escalate only ambiguous planning turns to the closed API.

Trajectory-to-Prompt Distillation: Run GRPO on the local 4B model, compare its winning vs. failed tool trajectories, and compile the discovered harness heuristics directly into the closed model's system prompt or skill files.

Want to sketch a local vLLM or llama.cpp proxy-tuning setup for Qwen3.5?

Yes
this to me seems an interesting way to distill an upstream model softly

That’s a sharp intuition—and mathematically, you're right on the money. What looks like a decoding-time trick is actually KL-regularized soft transfer operating directly in logit space rather than weight space.

Under the hood, the logit delta between your tuned and untuned small model, 
Δ
s
=
s
M
+
−
s
M
−
Δs=s 
M 
+
 
​
 −s 
M 
−
 
​
 , is an implicit token-level reward (the exact same math behind DPO's implicit reward). When you add 
α
⋅
Δ
s
α⋅Δs to an upstream model's logits, you aren't overwriting its weights or forcing hard token commitments—you're tilting its probability distribution toward your harness behavior while leaving its underlying priors, calibration, and "dark knowledge" intact.

Where it gets even more interesting for distilling an upstream model softly is when you close the loop into a two-way cycle:

Weak-to-strong steering (zero-RL upgrade): Train the small local LoRA (
M
+
M 
+
 ) on tasks it can partially solve, then use 
α
(
s
M
+
−
s
M
−
)
α(s 
M 
+
 
​
 −s 
M 
−
 
​
 ) to steer a larger same-family upstream model (
M
large
M 
large
​
 ). You get a harness-adapted teacher without ever running RL on the large weights.

Strong-to-weak soft distillation (harvesting the "all-fail" bucket): Remember the GRPO bottleneck—tasks where the 4B model fails 100% of the time give it zero gradient. The proxy-tuned upstream model can solve a chunk of those hard tasks, and it solves them in your exact harness style. You can then distill those rollouts (via soft logit KL or a replay buffer) back down into the 4B LoRA.

Because the steering is additive in logit space, you also get a control knob you never have with standard fine-tuning: selective 
α
α scheduling. You can dial 
α
α up when the model is formatting tool calls or deciding whether to stop, and dial it down near zero during free-form reasoning so the small proxy never corrupts the upstream model's deeper logic.

The main catch to watch for is support mismatch—if the small model becomes overconfident on a bad reasoning token where the upstream model is uncertain, its logit spike can hijack the trajectory before the larger model can recover. Keeping 
α
<
1
α<1 (or clipping extreme deltas) usually keeps the upstream model in the driver's seat.

Are you thinking about using this to distill a larger open model (like a 27B/35B) down into a 4B daily driver, or trying to extract signal from a closed frontier model into a local surrogate?

I wonder if I can

a extract the difference over base as a lora

b add another lora for my local harness needs?

Yes—both steps are very doable, and they pair nicely into a modular "skill cartridge" setup. The exact mechanics of (a) depend on whether the upstream model shares your local base's exact architecture or is a larger/closed model.

(a) Extracting the Difference Over Base as a LoRA
Same-architecture upstream model (weight-space SVD): If you have both 
W
base
W 
base
​
  and 
W
tuned
W 
tuned
​
  of the same shape (for example, a base model and an instruct or domain-tuned checkpoint), you subtract the weights per linear layer and factorize the delta with truncated SVD:

Δ
W
=
W
tuned
−
W
base
≈
U
r
Σ
r
V
r
T
ΔW=W 
tuned
​
 −W 
base
​
 ≈U 
r
​
 Σ 
r
​
 V 
r
T
​
 
Setting 
B
=
U
r
Σ
r
B=U 
r
​
  
Σ 
r
​
 

​
  and 
A
=
Σ
r
V
r
T
A= 
Σ 
r
​
 

​
 V 
r
T
​
  yields a standard LoRA (mergekit-extract-lora automates this).

Watch out for rank and non-linear layers: Heavy post-training deltas (like Base 
→
→ Instruct) are high-rank, so 
r
=
16
r=16 will noticeably degrade quality; you usually need 
r
=
64
–
256
r=64–256. Also, standard linear LoRAs miss changes in embed_tokens, lm_head, and RMSNorm weights unless you preserve those explicitly (e.g., via modules_to_save).

Larger or closed upstream model (function-space extraction): When weight subtraction isn't possible, you extract the behavioral delta by freezing your local base and training 
LoRA
upstream
LoRA 
upstream
​
  with forward/reverse KL distillation against the upstream (or proxy-tuned) logits—or SFT on its verified trajectories. The LoRA then captures only the delta over your local base.

(b) Stacking a Second LoRA for Your Local Harness
Once you have 
LoRA
A
LoRA 
A
​
  (the extracted upstream delta) and want to add 
LoRA
B
LoRA 
B
​
  (your local GRPO harness adapter), there are three main ways to combine them:

Strategy	How It Works	Trade-offs
Sequential (Bake-in, then RL)	Merge LoRA 
A
​
  into W 
base
​
  to get W 
′
 , freeze W 
′
 , and train LoRA 
B
​
  on top with GRPO.	Most reliable. Zero training interference, and LoRA 
B
​
  remains a clean, swappable harness delta you can still load or scale separately.
Parallel Composition / Merging	Keep both relative to W 
base
​
  and combine at inference: W 
base
​
 +α 
A
​
 ΔW 
A
​
 +α 
B
​
 ΔW 
B
​
 .	Lets you tune α 
A
​
  and α 
B
​
  independently (or swap harnesses on the fly), but independently trained LoRAs often suffer from sign conflicts—use TIES, DARE, or a distributional/rank-aware merge rather than naive linear addition.
Orthogonal Subspace (O-LoRA)	Keep LoRA 
A
​
  active and frozen while training LoRA 
B
​
  with an orthogonality penalty (A 
A
T
​
 A 
B
​
 ≈0).	Explicitly prevents the GRPO harness updates from overwriting the upstream reasoning captured in LoRA 
A
​
 , at a small training overhead.
One practical shortcut: if you're extracting from a same-size Instruct model onto its own Base, you only need the SVD extraction if you want a dial to turn down the Instruct behavior (
α
A
<
1
α 
A
​
 <1) or swap multiple upstream deltas under one harness adapter. Otherwise, starting from the Instruct weights directly and training only 
LoRA
harness
LoRA 
harness
​
  avoids SVD approximation loss altogether.

Are you looking to extract an SVD delta from a same-size checkpoint, or distill a larger model's behavior into 
LoRA
A
LoRA 
A
​
  before running GRPO for your harness?

this way I can do a soft policy over say openrouter models using a local model. I'd like use something stupid retarded like qwen3.5-2b just to reduce the overheard on training. 4b at most, and use qlora

You can’t practically do token-level proxy-tuning over OpenRouter, even though OpenRouter exposes logit_bias and logprobs on some providers. Doing it per token over HTTP means firing a separate max_tokens=1 request for every single token, and logit_bias only aligns if the upstream model shares the exact same tokenizer as Qwen3.5 (locking out Claude, GPT, Gemini, DeepSeek, etc.).

To run a soft policy over any OpenRouter model with a tiny local Qwen3.5-2B or 4B QLoRA, move the exact same math one level up—from tokens to turns/actions.

Three Ways to Run a Local 2B/4B Soft Policy Over OpenRouter
Pattern	How It Works	Why It Works with Any OpenRouter Model
1. Action-Level Implicit Reward Reranker	Sample K=3–4 candidate tool calls or diffs from OpenRouter. Score each candidate locally using your 2B/4B QLoRA's logprob ratio against its frozen base: r(a∣s)=logπ 
LoRA
​
 (a∣s)−logπ 
base
​
 (a∣s). Pick the highest-scoring action.	Uses the exact same Δlogp proxy-tuning math, but evaluated in one local forward pass per candidate instead of per-token HTTP round-trips. Zero tokenizer dependency.
2. Local Policy + Upstream Oracle (Hybrid Loop)	Your local 2B/4B QLoRA is the harness agent: it handles routine tool loops (search, read, lint, test, diff) and learns a call_oracle action that delegates only hard planning/debugging turns to OpenRouter.	Keeps 80%+ of turns local and fast; you only pay OpenRouter latency/cost when the local policy is uncertain.
3. Local Steering / Critic Injection	Before each OpenRouter call, your local 2B/4B QLoRA inspects the current trajectory and emits a short, harness-specific steering hint (e.g., "stop grepping, run pytest on X first"), injected as a system/developer note.	Translates your learned local policy into natural-language constraints that any upstream model obeys.
Qwen3.5-2B vs. 4B with QLoRA
Go 2B + QLoRA if you're doing Pattern 1 (Reranker/Scorer) or Pattern 3 (Critic). Scoring a candidate action is much easier than generating a full solution, and a 4-bit 2B model leaves almost all of your VRAM free for long-context trajectories.

Go 4B + QLoRA if you're doing Pattern 2 (Hybrid Agent) or running GRPO rollouts locally. Below ~4B, models tend to hit GRPO's "all-fail" wall on real coding/terminal tasks, starving the RL loop of signal.

For Pattern 1, you don't even need online GRPO rollouts to start—you can train the 2B/4B QLoRA offline with DPO on logged OpenRouter trajectories (winning vs. failing/bloated tool calls) in minutes, then immediately use its 
log
⁡
π
LoRA
−
log
⁡
π
base
logπ 
LoRA
​
 −logπ 
base
​
  delta to softly steer OpenRouter at inference time.

Which of those three patterns fits your workflow best—reranking OpenRouter candidates, a local-first router/oracle loop, or a trajectory critic?

so I can't just derive the logits then and there and say this is what was produced and train on the actual distribution of outputs the upstream model provides? derive a kl delta from what the model would normally produce given such prompts and what we want it to produce (stronger model)?

Yes—for training your local model, you absolutely can do that. The OpenRouter barrier I mentioned earlier was only for steering the upstream model at inference time; pulling the output distribution down from OpenRouter to train a local 2B/4B QLoRA is completely viable.

How you derive that KL delta depends on whether the upstream OpenRouter model shares your local model's tokenizer:

1. Same-Tokenizer Upstream (e.g., Qwen3.5-35B on OpenRouter 
→
→ Local Qwen3.5-2B/4B)
If the OpenRouter provider returns top_logprobs (even top-5 to top-20 captures >95% of the probability mass on sharp coding/tool tokens), you can do direct token-level KL distillation:

Run your prompts through the upstream model and save the generated tokens + top_logprobs.

Softmax-renormalize those top-
K
K logprobs into a sparse target distribution 
P
~
up
(
y
t
∣
y
<
t
)
P
~
  
up
​
 (y 
t
​
 ∣y 
<t
​
 ).

Train your local QLoRA (
P
θ
P 
θ
​
 ) with a KL-regularized objective anchored to your frozen local base (
P
base
P 
base
​
 ):

L
(
θ
)
=
D
KL
(
P
~
up
∥
P
θ
)
+
β
D
KL
(
P
θ
∥
P
base
)
L(θ)=D 
KL
​
 ( 
P
~
  
up
​
 ∥P 
θ
​
 )+βD 
KL
​
 (P 
θ
​
 ∥P 
base
​
 )
Because the base weights are frozen in QLoRA, computing 
P
base
P 
base
​
  costs zero extra VRAM—you just disable the adapter for the reference forward pass. The resulting LoRA literally encodes the regularized KL delta between what the 2B/4B normally produces and what the stronger model produces.

2. Different-Tokenizer / No-Logprobs Upstream (e.g., Claude, GPT, DeepSeek 
→
→ Local Qwen3.5-2B/4B)
You can't subtract token logits across different vocabularies without a messy projection, but you don't need to. Sampling outputs 
y
∼
P
up
(
⋅
∣
x
)
y∼P 
up
​
 (⋅∣x) at 
T
>
0
T>0 already gives you an unbiased Monte Carlo estimate of forward KL:

E
y
∼
P
up
[
−
log
⁡
P
θ
(
y
∣
x
)
]
=
D
KL
(
P
up
∥
P
θ
)
+
H
(
P
up
)
E 
y∼P 
up
​
 
​
 [−logP 
θ
​
 (y∣x)]=D 
KL
​
 (P 
up
​
 ∥P 
θ
​
 )+H(P 
up
​
 )
Since 
H
(
P
up
)
H(P 
up
​
 ) is constant with respect to 
θ
θ, standard cross-entropy on the upstream model's sampled outputs plus your local anchor term 
β
D
KL
(
P
θ
∥
P
base
)
βD 
KL
​
 (P 
θ
​
 ∥P 
base
​
 ) gives you the exact same soft KL-delta training without touching upstream logits.

One Gotcha for a 2B/4B Student
Forward KL (training on upstream outputs) is mode-covering: if a frontier model uses complex multi-step reasoning that a 2B model can't represent, forward KL can cause the 2B to smear probability mass and get sloppy.

The fix: Keep 
β
β non-zero so the 2B stays anchored to its own support, and filter the upstream rollouts through your harness verifier (or follow up with a short local GRPO pass) so the 2B only absorbs modes it can actually execute cleanly.

Are you planning to distill from a same-family model on OpenRouter (where you can grab top_logprobs), or from a frontier closed model via sampled trajectories?

for steering the upstream model at inference time



not at all



it's to have a local model setup to learn from the openrouter model in the background until we achieve some level of parity

Then switch?



I was only planning on offline training. but eventually it would be training that qlora adapter after every n responses, maybe consolidating over the evening or when the pc is idle to submit individual batches. I think that's the better approach. This way it's always up to date as soon as the user steps away, it's processing batches

That makes total sense—and it’s a much cleaner architecture. You’re describing a wake/sleep shadow-distillation loop: OpenRouter handles live work while a local proxy logs trajectories, your GPU consolidates a Qwen3.5-2B/4B QLoRA while the machine is idle, and you cut over once the local model hits parity.

The Architecture: Wake / Sleep / Parity Gate
Wake (Live Harness): Route your harness through a tiny local proxy to OpenRouter. Log every (context, tool_calls, response) plus an implicit outcome signal (tests passed, diff accepted, no immediate retry/correction).

Sleep (Idle / Overnight Consolidation): When the PC is idle (or a buffer hits 
N
N verified trajectories), trigger a QLoRA training job on Qwen3.5-2B or 4B. Overnight consolidation is strictly better than updating after every few responses—it gives you larger, better-shuffled batches and avoids GPU/thermal contention while you're working.

Parity Gate (Shadow Eval & Cutover): Before switching, run the newly updated local QLoRA in shadow mode against a held-out slice of your recent real prompts (replaying them locally during idle time) and compare tool-call validity and verifier pass rates against what OpenRouter did.

Three Things That Keep Continual QLoRA From Collapsing
Replay Buffer (Non-Negotiable): If you train sequentially on only today's 
N
N responses, a 2B/4B LoRA will overfit to today's repo and forget last week's patterns. Mix every idle batch roughly 50% new verified trajectories + 50% replay sampled from past clusters (centroid- or diversity-sampled).

Frozen-Base KL Anchor: Keep a small KL penalty 
β
D
KL
(
P
θ
∥
P
base
)
βD 
KL
​
 (P 
θ
​
 ∥P 
base
​
 ) during each consolidation pass. Because the base weights are frozen in QLoRA, you get the reference logits for free by disabling the adapter during the reference forward pass.

Outcome Filtering: Never train on raw OpenRouter logs. Drop turns where OpenRouter hallucinated a tool argument, hit a dead end, or required you to correct it—otherwise the 2B student memorizes the teacher's mistakes.

Graduated Cutover Beats Waiting for 100% Parity
A 2B/4B model will hit parity on routine harness loops (file search, grep, boilerplate edits, test execution, JSON/tool formatting) long before it matches a frontier model on ambiguous architectural debugging. Instead of a single global switch, track shadow parity per task type or turn type and graduate them one by one—keeping OpenRouter only as the fallback for the buckets where the local adapter still trails.

Do you want to sketch the exact local proxy + SQLite trajectory schema and idle-triggered QLoRA consolidation script to wire this up?

I mean, I would want a trained model to steer but after we get parity and make the switch, then we'll do the idle batch training, else it's inference mode

That’s a much cleaner operational model—strictly separating Inference Mode and Idle Training Mode avoids VRAM contention completely and lets you dedicate 100% of the GPU to whichever job is running.

Here is how the state machine shakes out across the full lifecycle:

Phase / State	GPU Role	Traffic Routing	What Gets Logged
1. Pre-Parity (Bootstrap)	Idle-only QLoRA distillation + shadow evals	OpenRouter handles 100% of live harness traffic	Verified OpenRouter trajectories
2. Post-Parity: Active (User Present)	Inference Mode (100% VRAM to llama-server / vLLM)	Local Qwen3.5-2B/4B + QLoRA runs the harness (OpenRouter only on explicit fallback)	Local verified wins + any OpenRouter fallback turns
3. Post-Parity: Idle (User Away)	Training Mode (unload inference server → QLoRA batch → reload)	Paused / queued	New adapter checkpoint + regression score
Two Details That Make the Post-Parity Loop Work
Your training signal shifts after the switch. Before parity, you're distilling from a steady stream of OpenRouter trajectories. Once you cut over, OpenRouter is mostly out of the loop, so your idle batches should pull from two sources:

Fallback/escalation turns (highest value): the edge cases where the local model stalled and kicked back to OpenRouter.

Verified local wins: trajectories where your local model passed tests cleanly with low tool-call count (essentially offline STaR/GRPO self-improvement), mixed with your replay buffer so it doesn't drift.

Atomic adapter swaps + regression gate. In the idle script, never overwrite the live LoRA in place. Train to adapter_candidate, run a fast 20–30 prompt regression check against your pinned benchmark slice, and only flip the current symlink before bringing the inference server back up. If a night's batch degrades tool-call formatting, you automatically roll back to yesterday's adapter.

Do you want to map out the idle-trigger / GPU handoff daemon (unloading inference, running the QLoRA batch, swapping the adapter) or the parity-gate eval criteria first?

A 2B/4B model will hit parity on routine harness loops (file search, grep, boilerplate edits, test execution, JSON/tool formatting) long before it matches a frontier model on ambiguous architectural debugging. Instead of a single global switch, track shadow parity per task type or turn type and graduate them one by one—keeping OpenRouter only as the fallback for the buckets where the local adapter still trails.



my intent is an efficient fast tool orchestrator. Maybe even a coder. Debugging I can always reserve for an upstream 'oracle', and maybe that's all I use it for



I'm trying to find the sweet spot / efficient frontier between local compute and frontier models in harnesses so I partition by token costs effectively, so the model doesn't have to be a kitchen sink model. In fact I was thinking of having separate specialized models and just swap out lora adapters



Do you want to sketch the exact local proxy + SQLite trajectory schema and idle-triggered QLoRA consolidation script to wire this up?



yes

Here is a minimal, end-to-end blueprint built around one frozen base model (Qwen3.5-2B/4B) + swappable specialized LoRA adapters (tool_orch, coder, etc.) + OpenRouter as the upstream oracle for debugging and pre-parity buckets.

1. SQLite Schema (schema.sql)
Tracks every turn, which specialized bucket it belongs to, whether it was verified, and each adapter's parity status.

SQL
-- Registry of specialized LoRA adapters and their cutover state
CREATE TABLE IF NOT EXISTS adapters (
    bucket          TEXT PRIMARY KEY,        -- e.g., 'tool_orch', 'coder', 'oracle_debug'
    status          TEXT NOT NULL DEFAULT 'shadow', -- 'shadow' | 'active' | 'oracle_only'
    current_path    TEXT,                    -- symlink to active LoRA dir
    parity_score    REAL DEFAULT 0.0,        -- latest shadow eval pass rate vs OpenRouter
    parity_thresh   REAL DEFAULT 0.90,       -- auto-promote threshold
    updated_at      DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Every harness turn routed through the local proxy
CREATE TABLE IF NOT EXISTS trajectories (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    bucket          TEXT NOT NULL,
    provider        TEXT NOT NULL,           -- 'openrouter' | 'local'
    model_used      TEXT NOT NULL,
    messages_json   TEXT NOT NULL,           -- prompt + history
    response_json   TEXT NOT NULL,           -- assistant message + tool_calls
    tokens_in       INTEGER,
    tokens_out      INTEGER,
    cost_usd        REAL DEFAULT 0.0,
    -- Outcome signals (updated async by harness hook or next-turn heuristic)
    tool_valid      INTEGER,                 -- 1 if JSON/tool schema parsed cleanly
    verified_win    INTEGER,                 -- 1 if tests/diff passed, 0 if failed/retried, NULL if unknown
    trained_on      INTEGER DEFAULT 0,       -- 1 once consolidated into a QLoRA batch
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_traj_bucket_train
    ON trajectories(bucket, verified_win, trained_on);
2. Local Multi-LoRA Routing Proxy (proxy.py)
Sits between your harness and the models on [http://127.0.0.1:4000/v1/chat/completions](http://127.0.0.1:4000/v1/chat/completions).

Serving choice: vLLM with --enable-lora --max-loras 4 --max-lora-rank 32 is the cleanest fit here because it routes to a specific adapter per request simply by setting "model": "<adapter_name>". (If you prefer llama-server, you pass --lora-scaled at startup and POST /lora-adapters with [{"id": i, "scale": 1.0}] before each request.)

Python
import json, os, sqlite3, httpx
from fastapi import FastAPI, Request

app = FastAPI()
DB_PATH = "harness_router.db"
LOCAL_URL = "http://127.0.0.1:8000/v1/chat/completions"   # vLLM with --enable-lora
OR_URL = "https://openrouter.ai/api/v1/chat/completions"
OR_KEY = os.environ["OPENROUTER_API_KEY"]
OR_MODEL = "anthropic/claude-sonnet-4"  # or your preferred oracle

def classify_bucket(payload: dict) -> str:
    """Fast heuristic router (or explicit header from your harness)."""
    if payload.get("metadata", {}).get("bucket"):
        return payload["metadata"]["bucket"]
    last_msg = payload["messages"][-1]["content"].lower()
    if any(k in last_msg for k in ("traceback", "segfault", "deadlock", "architect")):
        return "oracle_debug"
    if payload.get("tools"):
        return "tool_orch"
    return "coder"

def get_adapter_state(bucket: str):
    with sqlite3.connect(DB_PATH) as con:
        row = con.execute(
            "SELECT status, current_path FROM adapters WHERE bucket = ?", (bucket,)
        ).fetchone()
    return row if row else ("oracle_only", None)

@app.post("/v1/chat/completions")
async def proxy(request: Request):
    payload = await request.json()
    bucket = classify_bucket(payload)
    status, _ = get_adapter_state(bucket)

    use_local = (status == "active")
    if use_local:
        target_url, headers = LOCAL_URL, {}
        payload["model"] = bucket  # vLLM per-request LoRA selection
        provider = "local"
    else:
        target_url = OR_URL
        headers = {"Authorization": f"Bearer {OR_KEY}"}
        payload["model"] = OR_MODEL
        provider = "openrouter"

    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(target_url, json=payload, headers=headers)
        data = resp.json()

    # Log trajectory for idle consolidation
    usage = data.get("usage", {})
    choice = data["choices"][0]["message"]
    tool_valid = 1 if (not choice.get("tool_calls") or isinstance(choice["tool_calls"], list)) else 0

    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """INSERT INTO trajectories
               (session_id, bucket, provider, model_used, messages_json, response_json,
                tokens_in, tokens_out, tool_valid)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                request.headers.get("x-session-id", "default"),
                bucket, provider, payload["model"],
                json.dumps(payload["messages"]), json.dumps(choice),
                usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                tool_valid,
            ),
        )
    return data
3. Idle-Triggered QLoRA Consolidation (sleep_consolidate.py)
Runs via systemd timer or cron every 30 minutes. It only executes when no active inference requests have arrived for IDLE_MINUTES and at least MIN_NEW_ROWS verified trajectories are waiting.

Python
import json, os, shutil, sqlite3, subprocess, time
from pathlib import Path

DB_PATH = "harness_router.db"
ADAPTER_ROOT = Path("/mnt/external/adapters")
IDLE_MINUTES = 20
MIN_NEW_ROWS = 32

def system_is_idle() -> bool:
    with sqlite3.connect(DB_PATH) as con:
        row = con.execute(
            "SELECT (julianday('now') - julianday(MAX(created_at))) * 1440 FROM trajectories"
        ).fetchone()
    return row[0] is None or row[0] >= IDLE_MINUTES

def sample_training_batch(bucket: str, n_new: int = 64):
    """50% new verified wins + 50% random replay from past verified wins."""
    with sqlite3.connect(DB_PATH) as con:
        new_rows = con.execute(
            """SELECT id, messages_json, response_json FROM trajectories
               WHERE bucket=? AND verified_win=1 AND trained_on=0
               ORDER BY id DESC LIMIT ?""", (bucket, n_new)
        ).fetchall()
        if len(new_rows) < MIN_NEW_ROWS:
            return [], []

        replay_rows = con.execute(
            """SELECT id, messages_json, response_json FROM trajectories
               WHERE bucket=? AND verified_win=1 AND trained_on=1
               ORDER BY RANDOM() LIMIT ?""", (bucket, len(new_rows))
        ).fetchall()
    return new_rows, replay_rows

def consolidate():
    if not system_is_idle():
        return

    with sqlite3.connect(DB_PATH) as con:
        buckets = [r[0] for r in con.execute(
            "SELECT bucket FROM adapters WHERE status != 'oracle_only'"
        ).fetchall()]

    work = {b: sample_training_batch(b) for b in buckets}
    work = {b: v for b, v in work.items() if v[0]}
    if not work:
        return

    # 1. Free 100% of VRAM by stopping inference server
    subprocess.run(["systemctl", "--user", "stop", "vllm-local.service"], check=True)
    try:
        for bucket, (new_rows, replay_rows) in work.items():
            batch_file = ADAPTER_ROOT / f"{bucket}_batch.jsonl"
            with open(batch_file, "w") as f:
                for _, msgs, resp in new_rows + replay_rows:
                    f.write(json.dumps({"messages": json.loads(msgs) + [json.loads(resp)]}) + "\n")

            current_link = ADAPTER_ROOT / bucket / "current"
            cand_dir = ADAPTER_ROOT / bucket / f"cand_{int(time.time())}"

            # 2. Run QLoRA (4-bit base + frozen-base KL anchor via disable_adapter())
            #    Continues from current_link if it exists, else initializes fresh LoRA
            cmd = [
                "python", "train_qlora_kl.py",
                "--base_model", "Qwen/Qwen3.5-4B-Instruct",
                "--data_path", str(batch_file),
                "--init_adapter", str(current_link) if current_link.exists() else "",
                "--output_dir", str(cand_dir),
                "--kl_beta", "0.05",
                "--lora_r", "16",
            ]
            subprocess.run(cmd, check=True)

            # 3. Regression & Shadow Parity Gate on pinned eval slice
            score = float(subprocess.check_output(
                ["python", "eval_shadow_parity.py", "--bucket", bucket, "--adapter", str(cand_dir)]
            ).decode().strip())

            # 4. Atomic swap if candidate doesn't regress
            with sqlite3.connect(DB_PATH) as con:
                prev_score, thresh = con.execute(
                    "SELECT parity_score, parity_thresh FROM adapters WHERE bucket=?", (bucket,)
                ).fetchone()

                if score >= prev_score - 0.02:
                    tmp_link = ADAPTER_ROOT / bucket / "current_tmp"
                    if tmp_link.exists() or tmp_link.is_symlink():
                        tmp_link.unlink()
                    tmp_link.symlink_to(cand_dir)
                    tmp_link.replace(current_link)  # atomic POSIX rename

                    new_status = "active" if score >= thresh else "shadow"
                    con.execute(
                        "UPDATE adapters SET status=?, current_path=?, parity_score=?, updated_at=CURRENT_TIMESTAMP WHERE bucket=?",
                        (new_status, str(current_link), score, bucket),
                    )
                    con.executemany(
                        "UPDATE trajectories SET trained_on=1 WHERE id=?",
                        [(r[0],) for r in new_rows],
                    )
                else:
                    shutil.rmtree(cand_dir, ignore_errors=True)
    finally:
        # 5. Always bring inference server back up
        subprocess.run(["systemctl", "--user", "start", "vllm-local.service"], check=True)

if __name__ == "__main__":
    consolidate()
How the Frozen-Base KL Anchor Fits in train_qlora_kl.py
Inside a standard TRL / PEFT 4-bit QLoRA training step, you don't need a second copy of the model in VRAM to compute the KL anchor:

Forward pass with adapter enabled 
→
→ logits_theta and standard CE loss 
L
CE
L 
CE
​
  on assistant/tool tokens only.

with torch.no_grad(), model.disable_adapter(): logits_base = model(**inputs).logits

Total loss: 
L
=
L
CE
+
β
⋅
D
KL
(
softmax
(
logits
θ
)
∥
softmax
(
logits
base
)
)
L=L 
CE
​
 +β⋅D 
KL
​
 (softmax(logits 
θ
​
 )∥softmax(logits 
base
​
 )).

Want me to write out the train_qlora_kl.py trainer with assistant-only loss masking and disable_adapter() KL anchoring next?

