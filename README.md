# NeuroTwin V2

**A hospital digital twin for evaluating reinforcement-learning bed allocation under operational stress.**

**Live demo:** https://neurotwin-swart.vercel.app (the API sleeps when idle; the first load can take about a minute)

NeuroTwin simulates patient flow through an emergency department, medical and surgical wards and an ICU. Capacity is limited by nurse staffing, and the model includes off-service placement, ICU step-down and deterioration. It compares a reinforcement-learning policy (PPO, **implemented from scratch** in PyTorch) with rule-based policies and an exactly solved optimisation model. Comparisons use normal conditions and stress conditions the agent never saw in training, with pre-registered statistics.

> **Simulation only.** NeuroTwin is a final-year research project. The model is not calibrated to any real hospital, all results are simulation results, and it is not a clinical or decision-support tool.

## What is in it

| Component | Highlights | Report |
|---|---|---|
| Discrete-event simulator | Written from scratch; Common Random Numbers by design; validated against M/M/c and M/M/c/K (15/15 inside 95% CI; detects 5% input errors); Welch warm-up | [Stage 2](docs/stage2_validation_report.md) |
| Digital twin | Exact snapshot/restore; what-if branching with remaining stays re-drawn given elapsed time (inspection-paradox safe); warm-start pool | [Stage 3](docs/stage3_digital_twin_report.md) |
| Baselines | FCFS, Priority, Load-Balancing, Trunk-Reservation, and an exact myopic MIP checked against LP and Hungarian oracles; tuned on validation seeds with the RL cost | [Stage 4](docs/stage4_baselines_report.md) |
| RL | Gymnasium env (7 masked actions, semi-Markov reward); in-house PPO with γ^Δt GAE, checked against stable-baselines3 and MaskablePPO | [Stage 5](docs/stage5_rl_report.md) |
| Evaluation | 2,500 test episodes; hierarchical paired bootstrap; Holm over 100 comparisons; protocol committed before the test run | [Stage 6](docs/stage6_evaluation_report.md) |
| Robustness | Degradation index, CRN variance reduction, learned bed-reservation structure, ablations, domain randomisation, constrained PPO | [Stage 7](docs/stage7_analysis_report.md) |
| Platform | What-if engine and live decision-maker race (identical patients for every competitor), post-hoc explanation layer with fact-check guard, FastAPI backend, Next.js dashboard with a live 3D hospital (WebGL2 renderer written from scratch, flat plan as fallback) | [Stages 8–11](docs/stage8_11_platform_report.md) |
| Inside the agent | For any live RL decision: each voting network's action probabilities, what Load-Balancing would have done in the same state (consulted, never obeyed), and integrated-gradients attributions of the chosen-vs-runner-up logit margin with a completeness check. The critic's value is deliberately not shown (not calibrated in absolute terms) | `neurotwin/rl/introspect.py` |
| Possible futures and reproduction | From any live moment, 16 shared random futures per decision-maker as percentile bands with a paired comparison; and any of the 1,500 runs of the final test re-simulated on the server and compared digit by digit with the published file | `neurotwin/whatif/fan.py`, `POST /api/reproduce` |
| Map of what the agent learned | 3,000 real decisions placed by PCA of the latest agent's last hidden layer (training seeds only; descriptive). The main axis tracks crowding (38% of variance) and the agent's "keep beds free" choices sit on the crowded side | `neurotwin/experiments/policy_map.py` |
| Training replay | The logged learning curves of v1, v2 and v3 (reward, policy entropy, critic explained variance; median and range over five agents) played back on the Results page. Mid-training network snapshots were not kept, so it replays curves, not behaviour | `neurotwin/experiments/training_curves.py` |

## Main findings (simulation, test seeds)

Three generations of the agent, in order: **v1** (learned from scratch on normal days), **v2** (starts as a copy of Load-Balancing, then improved with RL) and **v3** (v2 plus training on varied days that include crises; the latest, and the website's default).

- **The first agent (v1) matches the best tuned rule, Load-Balancing:** no significant difference in overall cost in any scenario. It **beats** Priority, Trunk-Reservation, FCFS and the exact one-step optimiser in most scenarios, including stress it never trained on.
- The apparent validation advantage over Load-Balancing **disappeared on fresh test seeds**, a case of model-selection optimism.
- **RL agent v2 beats Load-Balancing on normal days.** PPO initialised by imitating Load-Balancing, fine-tuned with RL, five agents voting: **8.5% lower cost** in the training scenario (Holm p = 0.0005) on a fresh, never-used seed block; ties in demand surge, staff shortage and bed loss; 3.5% higher under combined stress (not significant). Pure imitation alone was 58% worse than the rule, so the RL fine-tuning is what makes it beat its teacher. Pre-registered (RESEARCH.md v2.8); selection fixed before the one-time test.
- **RL agent v3 (crisis-trained), first test: lower cost than Load-Balancing in two situations, only one of which repeated (next point):** −5.1% cost on normal days (Holm p = 0.024) and −5.3% under staff shortage (p = 0.0005) on a second fresh seed block; ties under demand surge, bed loss and combined stress. Crisis conditions are part of v3's training (disclosed). Pre-registered as RESEARCH.md v2.10.
- **Sensitivity analysis: the normal-day gain repeats, the staff-shortage gain does not.** On a third block of new seeds v3 is 7.4% cheaper than Load-Balancing on normal days (Holm p = 0.0025), but only 2.9% cheaper under staff shortage (not significant). With one assumption changed at a time and no retraining, the normal-day gain holds in three of four settings. It disappears when an off-service stay is 25% longer instead of 10%, where v3 is also **8.0% worse** under bed loss. When deterioration is halved, the one-step optimiser has lower cost than v3 in three of five scenarios (descriptive). [Stage 7 §10](docs/stage7_analysis_report.md).
- **Learned-policy failure mode:** one of five PPO agents collapsed (holding patients while beds emptied) in 2% of its stress episodes. No rule-based policy ever collapsed.
- **A parameter-free safety guard fixes it:** forbidding HOLD while the ED is full (pre-registered, no retraining) cut collapses from 5 to 0 of 1,250 test episodes. The cost: +4.4% in the staff-shortage scenario; elsewhere no significant change, and the guarded agent still ties Load-Balancing.
- **Under normal load, PPO learned a soft bed-reservation policy.** It holds more often as free beds run out, the threshold shape queueing theory predicts. Under unseen stress that structure disappears.
- **Common random numbers narrowed confidence intervals up to 12.5×.** Without them, PPO's 9% advantage over Priority would have been undetectable.
- **Ablations:** the priority-weighted reward is the component that matters most (uniform weights give +11% cost). No single observation group is necessary.
- **The fixed diversion penalty has no measurable effect,** because diversions are too rare in training to give a learning signal. A pre-registered λ-conditioned constrained PPO with online dual ascent adapts its multiplier as designed, but does **not** reduce diversions under stress. This is a negative result: a constraint cannot steer an outcome the policy never learned to influence.
- **Domain-randomised PPO** has nominally 3–5% lower cost under every stress scenario at no cost in A, but none of these differences is significant after correction.

Full numbers, CIs and caveats are in the stage reports. One protocol amendment (censoring-inclusive boarding time) is disclosed in Stage 6 §2.

## Repository layout

```
neurotwin/
  simulation/     discrete-event engine, config, RNG streams, analytical validation
  digital_twin/   observable state, history, snapshots, warm-start pool
  policies/       baselines, exact MIP, PPO policy wrappers and ensemble, decision log, insight recorder
  rl/             Gymnasium env, actions, features, in-house PPO (rl/ppo/), attribution (introspect.py)
  experiments/    seeds, objective, tuning, training, evaluation, statistics, robustness,
                  v2/v3 pipelines, policy map, training curves
  whatif/         counterfactual engine, live race, possible-futures bands (fan.py)
  explanation/    post-hoc explanations (template + guarded LLM interface)
  api/            FastAPI backend
dashboard/        Next.js + TypeScript dashboard (tests: npm test)
config/           all model, policy, reward and PPO parameters (JSON)
docs/             stage reports and committed result data (docs/data/)
tests/            pytest suite (183 tests; 181 in the fast subset)
```

## Setup

Python 3.10+ (developed on 3.11.9, Windows 11), Node.js 20+ for the dashboard.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest                 # full suite, ~3-4 min
.\.venv\Scripts\python.exe -m pytest -m "not slow"   # fast subset
```

## Reproducing the study

All runs are deterministic given their seeds. Times are for a 20-core laptop CPU.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m neurotwin.simulation.validation.report --heavy           # analytical validation (~1 min)
& $py -m neurotwin.simulation.validation.warmup --days 84         # Welch warm-up (~1 min)
& $py -m neurotwin.experiments.load                               # scenario offered loads
& $py -m neurotwin.experiments.tuning                             # baseline tuning, validation seeds (~5 min)
& $py -m neurotwin.rl.ppo.validate cartpole                       # PPO gate 2 (~1 min)
& $py -m neurotwin.rl.ppo.validate hospital                       # PPO gate 3 (~4 min)
& $py -m neurotwin.experiments.train_ppo --name final_A --agents 5 --workers 5   # ~30 min
& $py -m neurotwin.experiments.evaluate --split test --out docs/data/stage6       # ~4 min
& $py -m neurotwin.experiments.robustness
& $py -m neurotwin.experiments.crn_check
& $py -m neurotwin.experiments.structure
& $py -m neurotwin.experiments.ablations train --workers 8      # ~80 min
& $py -m neurotwin.experiments.ablations evaluate
```

The later agents and analyses (each sealed-block `test` step is one-time by design; seed blocks are listed in RESEARCH.md):

```powershell
& $py -m neurotwin.experiments.shield --workers 10               # safety guard (v2.7)
& $py -m neurotwin.experiments.bc_ppo clone                      # v2: copy Load-Balancing,
& $py -m neurotwin.experiments.bc_ppo finetune --workers 5       #     then fine-tune with PPO,
& $py -m neurotwin.experiments.bc_ppo validate                   #     select on validation seeds,
& $py -m neurotwin.experiments.bc_ppo test                       #     test once (fresh block 1)
& $py -m neurotwin.experiments.final_eval --workers 10           # v2 against all baselines
& $py -m neurotwin.experiments.v3 finetune --workers 5           # v3: crisis days (~45 min)
& $py -m neurotwin.experiments.v3 validate
& $py -m neurotwin.experiments.v3 test                           # fresh block 2; refuses a rerun
& $py -m neurotwin.experiments.sensitivity --workers 10      # changed assumptions (~15 min; refuses a rerun)
& $py -m neurotwin.experiments.policy_map                        # descriptive map (training seeds)
& $py -m neurotwin.experiments.training_curves                   # condensed training logs
```

Any published test episode can also be re-simulated and compared with its stored value on the Results page ("Re-run any test result yourself") or through `POST /api/reproduce`.
Seed ranges (training, validation, test) are disjoint and asserted in code (`neurotwin/experiments/seeds.py`). On Windows, keep parallel training at 8 workers or fewer: PyTorch's DLLs can exhaust the memory commit limit.

## Running the platform

**Docker (same as the hosted version, one URL):**
```powershell
docker build -t neurotwin .
docker run -p 7860:7860 neurotwin            # open http://localhost:7860  (demo: /simulation/?demo=1)
```

**Development (hot reload):**
```powershell
.\.venv\Scripts\python.exe -m uvicorn neurotwin.api.app:app --port 8000   # API
cd dashboard; npm install; npm run dev                                     # http://localhost:3000
```
The trained agents are committed (about 52 KB each): `results/ppo/final_A/` (v1), `results/ppo/bc_ppo/` (v2) and
`results/ppo/v3/` (v3). The dashboard's default decision-maker is the v3 five-network vote; v1 in the dashboard
is agent 1, because agent 0 has the documented collapse mode.

## Deploying for free

The live demo runs on two free tiers:

| Part | Host | What it runs |
|---|---|---|
| API and simulator | Render (free web service, Docker) | this repository's `Dockerfile`; the port comes from `PORT` |
| Dashboard | Vercel (root directory `dashboard`) | the static Next.js export |

1. **Render:** create a *Web Service* from this repository, runtime **Docker**, plan **Free**, health check `/api/health`.
2. **Vercel:** import the repository, set **Root Directory** to `dashboard` and the environment variable
   `NEXT_PUBLIC_API_URL` to the Render URL (no trailing slash).
3. **CORS:** on Render, set `NEUROTWIN_CORS_ORIGINS` to the Vercel URL. To also admit the project's preview
   URLs, set `NEUROTWIN_CORS_ORIGIN_REGEX`, e.g. `https://neurotwin(-[a-z0-9-]+-<team>)?\.vercel\.app`.

The Python backend cannot run on Vercel itself, for three reasons:
- PyTorch exceeds Vercel's function size limit.
- Simulation sessions live in server memory.
- What-if runs exceed its free time limits.

A free Render service sleeps after 15 idle minutes; the first request then takes about a minute.

**Optional LLM explanations at zero cost:** the offline template explainer is the default and needs nothing. To use a free-tier LLM instead, set three **secret environment variables** on the API host:

| Variable | Example (Google Gemini free tier) | Example (Groq free tier) |
|---|---|---|
| `NEUROTWIN_LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` | `https://api.groq.com/openai/v1` |
| `NEUROTWIN_LLM_MODEL` | a Gemini model name listed in AI Studio | a model name listed in the Groq console |
| `NEUROTWIN_LLM_API_KEY` | your key from aistudio.google.com | your key from console.groq.com |

Never put keys in code or commit them. Explanations stay fact-checked against the decision log, capped at `NEUROTWIN_LLM_MAX_PER_HOUR` (default 60) and cached. If the provider fails or the cap is reached, the template is used.

## Documents

- [PROJECT_SPEC.md](PROJECT_SPEC.md): goals and scope
- [RESEARCH.md](RESEARCH.md): research questions, verified literature, the locked experimental design, and a changelog of every design change with its reason
- [ARCHITECTURE.md](ARCHITECTURE.md): components and interfaces
- [ROADMAP.md](ROADMAP.md): stages and completion criteria
- `docs/`: one report per stage, with the evidence behind every claim

## Limitations

- Model parameters are plausible assumptions, not estimates from real data, and v3's advantage depends on them: it disappears when off-service stays are 25% longer.
- The learned look-ahead is about half a day (γ = 0.95 per hour).
- v3 trained on crisis conditions, so its crisis results show that a crisis-trained agent can beat the rules in crises, not that it generalises to unseen ones (v1 and v2 answer that).
- Attributions, the policy map and "possible futures" are descriptive aids (RESEARCH.md §6.28), not evidence of causes or of performance.
- Results hold only for the evaluated scenarios and parameter ranges.
- The LLM explanation backend is implemented and tested, but no provider is connected.
