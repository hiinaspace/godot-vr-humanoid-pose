# Sprint 2026-10 round log

Branch `sprint/2026-10-ml-direction`. Direction memo and digest live in the org vault
(`projects/vr-humanoid-pose/sources/2026-10-19-*`).

## Round 1: frozen evaluation oracle (tag `oracle-v1`)

Builder: Claude Sonnet 5.5 (`claude-sonnet-5-5`). Owner-judged property: one command prints a frozen
evaluation table (Basis vs GT) on subject-disjoint held-out CMU and Xsens data, and the table is
trustworthy (GT-as-prediction scores 0, Basis reproduces documented values, left/right/axis
conventions verified on both datasets). Strike counter: none.

What was built (all under `validation/sprint/`, locked files listed in `LOCK.md`):

| file | role |
|---|---|
| `conventions.py` | canonical 14-joint skeleton, axes, units, fps, rotation convention, FK templates, clip loader (locked) |
| `splits.py`, `splits_v1.json` | subject-disjoint splits + Zenodo/CMU source pins (json locked) |
| `oracle.py` | calibration, tracker-input generator (`inputs-v1`), metrics, aggregation, report writer (locked) |
| `baselines.py` | `gt`, `gt_rot` (GT rotations through the oracle's template FK), `basis` (`basis_research`, untuned) |
| `eval.py` | `uv run python -m validation.sprint.eval --method {gt,gt_rot,basis} --split test [--quick]` |
| `probe_conventions.py` | asserts conventions on real CMU/Xsens clips |
| `repro_legacy.py` | reproduces the pre-sprint documented Basis numbers (unlocked helper) |
| `tests/test_sprint_oracle.py` | 11 tests: split disjointness, GT -> 0, known-offset MPJPE, jitter on a sine, conventions, determinism |

Command: `UV_PROJECT_ENVIRONMENT=$HOME/.cache/venvs/godot-vr-humanoid-pose uv run python -m validation.sprint.eval --method basis --split test`
writes `validation/reports/sprint-2026-10/basis_test.{md,json}`. Wall clock on sayu (16 workers,
CPU only): `gt` 3 s, `gt_rot` 4 s, `basis` 23 s for the whole `test` group (3 sets x 2 variants);
per set 1-7 s. `--split cmu_all` (2.08 M frames) takes 26 s.

### Gates

| gate | result |
|---|---|
| GT scores 0 on every metric except GT jitter | PASS: MPJPE full/upper/lower/root-rel/hand/p95 are exactly 0.00, MPJRE and bone-dir < 1e-9 deg (float round-off), jitter equals GT jitter, on all 6 set x variant rows |
| Basis reproduces documented numbers within 10 % | CMU PASS, Xsens FAIL AS DOCUMENTED but explained (below) |
| Convention probe passes on both datasets | PASS (CMU 210 clips, Xsens 56 + 3 mirror clips, 10 mirror pairs) |
| tests | 11/11 sprint tests pass; full suite 240 pass, 1 pre-existing unrelated failure (`test_live_capture::test_tcp_recorder_flushes_after_abrupt_client_disconnect`: `struct.pack("hh")` for SO_LINGER is invalid on this kernel) |
| ruff format/check, ty on `validation/sprint` | clean |

### Basis reproduction

Documented (macro mean over clips of the old `upper_body` set = head, chest, spine, L/R shoulder,
L/R elbow, L/R hand; the head term carries the 8.25 cm tracker mounting offset): CMU all clips
7.67 cm; Xsens official eval 9.03 cm (lower 27.28).

| pipeline | CMU all (2514 clips) | Xsens eval (11 clips) |
|---|---|---|
| documented (old runner, 120 Hz CMU) | 7.67 | 9.03 |
| old runner re-run today on the eval clips | n/a | 9.03 (bit-identical: code and cache unchanged) |
| oracle loaders + old whole-clip calibration + old floor, T-pose frame **kept** | n/a | **9.03** (lower 27.28) |
| oracle loaders + old calibration, T-pose frame dropped | 8.01 (60 Hz) | 6.68 (lower 23.44) |
| oracle (`basis`, own calibration, clean inputs), same legacy joint set, macro | **7.71** | 7.10 (frame-pooled 7.83) |

Diagnosis of the Xsens gap (verified to the digit above): every Xsens BVH starts with a T-pose
reference frame at the origin, followed by a 3-7 m jump into the take. The old pipeline fed that
frame to the stateful Basis estimator. In short clips (`eval_S01_A09_3`: 11.70 vs 7.16 cm;
`eval_S02_A09_3`: 13.49 vs 5.46 cm) Basis never recovers from the teleport, which also doubles
its lower-body error (27.4 vs 14.2 cm). So 9.03 cm was partly a harness artifact. The oracle uses
that frame as the T-pose calibration pose and drops it from the evaluated clip. Nothing in Basis
was tuned. Consequence for the memo's predictions: the Basis Xsens-eval baseline is 7.8 cm
legacy-set / 10.4 cm in the new MPJPE-upper set, not 9.0; the earlier GRU-vs-Basis Xsens
comparison (0.0903 vs 0.0907) used the same poisoned frame 0 and should not be cited.

### Basis table (`--split test`, `basis_research`, untuned; cm unless noted)

| set | variant | clips | frames | MPJPE-full | upper | lower | root-rel | jitter (GT) | p95 full | hand | legacy-upper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cmu_test | clean | 118 | 96 204 | 17.65 | 10.86 | 25.81 | 18.11 | 2.72 (2.26) | 31.62 | 0.00 | 8.15 |
| cmu_test | corrupted | 118 | 96 204 | 18.69 | 12.52 | 26.10 | 18.95 | 5.12 (2.26) | 31.69 | 14.36 | 12.55 |
| xsens_eval | clean | 11 | 126 192 | 18.26 | 10.37 | 27.72 | 19.25 | 3.34 (2.04) | 27.78 | 0.00 | 7.83 |
| xsens_eval | corrupted | 11 | 126 192 | 19.39 | 12.16 | 28.07 | 19.64 | 5.76 (2.04) | 29.34 | 14.40 | 12.31 |
| xsens_val (S09) | clean | 12 | 156 879 | 15.59 | 7.73 | 25.03 | 17.77 | 2.14 (2.22) | 30.98 | 0.00 | 6.07 |
| xsens_val (S09) | corrupted | 12 | 156 879 | 16.74 | 9.72 | 25.16 | 18.25 | 4.66 (2.22) | 32.11 | 14.36 | 10.68 |

Headline numbers are frame-pooled; clip-macro means are in the JSON. Jitter unit: 1e2 m/s^3 (AGRoL), all 14 joints, GT in brackets. MPJRE is n/a for Basis (it emits
positions plus a few rotations in its own frame convention); the bone-direction error column
(20.5-24.0 deg) is the rotation-free proxy. Per-activity CMU tables are in the report.
`gt_rot` floor (GT rotations through the oracle template FK): CMU test 5.75 cm full / 5.20 upper,
Xsens eval 5.64 / 2.82, Xsens val 6.85 / 3.50.

Splits: CMU test 8 subjects / 119 clips (118 evaluated, one under 16 frames), val 15 subjects /
322 clips, train 89 subjects / 2073 clips (the sha1 rule yields 8, not ~12, test subjects).
Xsens: official train 106 clips and eval 11; val subject S09 (12 clips with mirrors) removed from
train (94 clips left). Official eval subjects S01, S02, S05 are also in train (recorded in
`splits_v1.json`); the 3 `named` eval clips have unknown subject identity and make up 54 % of eval
frames. Xsens source pinned: Zenodo record 8427980 revision 1 (modified 2023-10-12, CC BY 4.0),
`data.zip` 573 126 833 bytes, md5 `c9f08cf9...` matches Zenodo, sha256 in `splits_v1.json`.

### Oracle design decisions worth knowing (all frozen in oracle-v1)

* Joints: the cached canonical skeleton has 14 joints (no neck, pelvis or upper-leg joints), so
  full = 11 non-input joints, upper = 6 (chest, spine, L/R shoulder, L/R elbow), lower = 5 (hips,
  L/R knee, L/R foot). `foot` is the CMU foot-bone end (mid-foot) but the Xsens ankle: a few-cm
  convention difference between the datasets.
* Calibration is pose-invariant rigid lengths (bone-chain height, arm length, shoulder width) on
  the calibration pose (Xsens T-pose frame; CMU first 10 frames), each x(1 +- 5 %), seeded per clip.
  Height above the floor is never read from the clip: CMU clips can start lying on the floor.
  Playspace floor is Y = 0.
* Inputs `inputs-v1`: 24 floats per frame (3 trackers x pos+quat, 3 validity flags), seed 20261019
  mixed with clip id and variant. `corrupted` = fitted model with Gaussian jitter and the
  `overshoot` term disabled (overshoot = 6 ms x finite-difference acceleration; on mocap it made
  3 m hand steps from 0.2 m clean steps). Dropout, bias, drift, 1-frame latency and re-acquire
  excursions are kept. Tracker rotations are never corrupted.
* Rotations: "incoming-bone" convention (see `conventions.py`), template FK per dataset.

### Doubts and design questions

1. The fitted controller drift amplitude (hands 9-14 cm, documented as an over-estimate) makes the
   `corrupted` hand error 14.4 cm, larger than any upper-body error. The corrupted column measures
   drift tolerance more than dropout tolerance. Fixing it means oracle-v2.
2. Template FK from three noisy scalars leaves a 5-7 cm floor for rotation-output models, 3-3.5 cm
   on upper joints. Models should return their own positions (FK with their own bone lengths) or
   the calibration should carry more lengths; both are oracle-v2 questions.
3. Hand tracker rotations are native joint frames (CMU forearm bone, Xsens hand), not comparable
   across datasets; only head rotation was verified (+Z forward, median cos 0.97-0.98).
4. Xsens A09 train clips have the feet up to 0.8 m below Y = 0 for thousands of frames, and the
   val subject S09 has 118 GT discontinuities (> 0.5 m in one frame). Kept as is; they raise
   Basis lower-body and p95 on `xsens_val`.
5. Leg rest directions differ by 15-20 degrees between CMU and Xsens; upper-body ones agree within
   ~8 degrees. Joint-rotation targets for lower body are therefore not cross-dataset canonical.

## Round 2: oracle-v2, canonical retarget, HMD-Poser-design E1 (tag `oracle-v2`)

Builder: Claude Sonnet 5.5 (`claude-sonnet-5-5`). Owner-judged property (round): an HMD-Poser-design model trained only on
CMU + SparsePoser Xsens train beats Basis on the held-out validation sets on MPJPE-upper and MPJPE-lower without exceeding
1.5x GT jitter, evaluated through the frozen oracle. Strike counter: none.

Built: `oracle_v2.py` (imports v1, adds columns only; LOCK.md updated, `eval.py` defaults to `--oracle v2`, `--ckpt` for
models), `rest.py` (canonical rest directions, dataset->canonical rotation retarget, mirror, forearm probe), `train.py`
(743 lines: data, hmdposer + avatarposer, loss, resumable loop, MLflow experiment `sprint-2026-10`, selftest/overfit gates),
`baselines.py` gains `gt_canon`, `report_e1.py`, `tests/test_sprint_round2.py` (6 tests).

### Design choices
* Canonical rest dirs = left/right-symmetrised mean of the two dataset templates. Rotation target = dataset incoming-bone
  rotation times the constant swing P_j (canonical -> dataset rest dir), then a per-frame swing fix so bone directions are exact;
  twist is inherited. Root keeps the dataset orientation.
* Bone lengths are NOT rigid in the cached 14-joint skeletons (hips->knee, shoulder, head vary by 5-50 mm within a clip because
  virtual pelvis/clavicle joints are missing). Oracle-v2 uses the clip median length; the floor of that choice (`gt_canon`) is 0.52 cm
  MPJPE-full (CMU test) and 0.37 cm (Xsens). Reproducing GT exactly needs per-frame lengths (max error 3e-12 m on 50+50 clips).
* Pops are measured on swing-only rotations derived from positions, so Basis is comparable; swivel is gated on GT elbow flexion >20
  deg and GT arm >=15 deg off vertical (61-78 % of frames used). The GT row has its own skate (2.8-5.5 cm/s), so the memo green line
  "< 3" cannot be met even by mocap at this threshold; compare to the GT row.
* The model gets a skeleton-id one-hot (CMU and Xsens rigs place hips->knee differently, a ~7 cm lateral knee difference that
  rotation canonicalisation cannot remove) and the 3 noisy calibration scalars (train: true x U(0.95,1.05)). The oracle passes the
  dataset name to predictors with `needs_meta`. Design question below.
* hmdposer: 5 tokens (head, hands, hands in head frame) + body token, 2 x [per-token LSTM, 3-layer transformer], d=256, windowed
  (40 frames, left-padded with frame 0), canonical heading and origin from the newest head frame (causal). Loss weights rot 2,
  FK pos 10, hand 10, velocity (1/3/5) 10; AdamW 3e-4, cosine, warm-up 500, batch 256, fp32/TF32 (bf16 gave no speed-up; 5.5 it/s).
  Sampling 50 % Xsens / 50 % CMU frames. Wrist augmentation on CMU hand trackers is ON (swing +-35, twist +-20 deg).
* Not implemented: the optional two-bone hand post-fix. Not run: ablations.

### Gates
| gate | result |
|---|---|
| v1 columns identical for gt / gt_rot / basis under v2 | PASS (key by key); GT: MPJPE 0, pops 0, swivel 0, skate = GT own value |
| retarget FK < 1 mm, 50 random clips per dataset | PASS with per-frame GT lengths (3e-12 m; test); with clip-median lengths the mean error is 5.1 mm CMU / 3.9 mm Xsens (the oracle-v2 floor) |
| sign / handedness | PASS: GT targets through the model pipeline (canonical->world->quats->FK) give 7.1 mm (CMU) / 3.9 mm (Xsens) mean error; left elbow on the head-forward left side in 98 % / 100 % of frames |
| one-clip overfit (Xsens S01_A01, 1500 frames) | PASS: oracle-v2 MPJPE-full 0.44 cm after 5000 steps (lr 1e-3 failed at 8.5 cm; 3e-4 gave 1.5 cm after 1500 steps) |
| 5-min GPU smoke | PASS: val loss 1.80 -> 1.23 in 1476 steps |
| CMU forearm probe | angle(hand-tracker bone axis, elbow->hand): CMU 0.0 deg (it is the forearm frame), Xsens 18.2 deg |

### E1 result (details `validation/reports/sprint-2026-10/e1.md`)
Selected checkpoint = best on val (step 10 000 of 50 000). Clean val: Xsens S09 upper 5.41 (Basis 7.73), lower 19.29 (25.03), jitter
2.62 vs GT 2.22 (1.18x); CMU val upper 5.36 (11.07), lower 19.55 (34.18), jitter 12.42 vs 8.50 (1.46x). Round property MET on val.
Test (one run): CMU upper 5.41 (Basis 10.86), lower 12.72 (25.81); Xsens eval (subject overlap with train) upper 3.49 (10.37), lower 11.91 (27.72).
Kill criterion (S09 upper < 6.6 after 3 GPU-h): best.pt passes (5.41); last.pt at the end of the 2.6 GPU-h run does not (6.92): the
run overfits Xsens after about 10k steps (train-subset upper 1.4 cm vs 5.4-7.2 held out). Skate (36 cm/s), hand placement (2-5 cm)
and corrupted-input degradation are bad. GPU-h: about 2.6 training + 0.3 gates/smokes/evals. Wall-clock about 6 h including lock queueing.

### Deviations / surprises
* Oracle-v2 has no toe joint: feet = ankle (Xsens) / mid-foot (CMU). Another builder ran `tmux kill-server` on sayu at about 00:20 and
  killed my first overfit job (rerun; nothing else lost). Jobs now run under `systemd-run --user` + tmux + flock.
* The AvatarPoser-style model trains about 10x faster (60 it/s) and at 5.4k steps already shows Xsens S09 upper 5.2-5.8 / lower
  15.3-16.2 and CMU val upper 5.8 / lower 21: at least as good as hmdposer best. Smoke only; Round 3 should compare properly.

## Round 3: ablations, jitter, foot lock, streaming, E2 (tags `oracle-v3`, `r3-final`)

Builder: Claude Sonnet 5.5 (`claude-sonnet-5-5`). Owner-judged property (round): a val-only ablation table that says which choices matter (seed noise measured),
plus a final config that fixes foot skate and hand error, plus the corruption 2x2. Full tables and one paragraph per ablation: `validation/reports/sprint-2026-10/ablations.md`.
Strike counter: skate, strike 2 reached (contact head + skate loss failed; the foot lock worked on CMU, S09 stays 1.7x Basis, inside the 2x stop line, so no stop-and-diagnose was needed; one more failure mode, the uncapped lock on CMU test, was fixed with a drift cap).

### Built
`splits-v2` + `dedupe.py` (content-level duplicates; 56 pairs, 54 clips removed; LOCK.md), `oracle_v3.py` (GT-validity mask; tag `oracle-v3`), `post.py` (two-bone hand fix, causal foot lock with drift cap,
One-Euro filter), `train.py` flags (`--contact-loss --skate-w --contact-w --jit-loss --gt-mask --inputs --window --corrupt-aug --streaming`), `StreamSampler`/TBPTT streaming training, `baselines.basis_debiased`,
`r3_queue.py` (job queue), `r3_pod.sh` (RunPod helper), `r3_report.py` / `r3_final_tables.py` (tables), `r3_latency.py` (filter latency), `r3_cost.py` (MACs), tests (`tests/test_sprint_round3.py`, 6).

### Gates / results
| gate | result |
|---|---|
| jitter <= 1.5x GT, CMU val + S09, clean | MET (final 1.03 / 0.98; E1 on v3: 1.49 / 1.41); corrupted: not met (2.5-2.9x with post-process on, 1.9 / 2.2 raw) |
| hand error ~0 | MET with the post-fix: 0.12 / 0.04 cm val, 0.77 / 0.07 cm test (CMU test 0.77: tracker dropouts / unreachable targets) |
| skate vs Basis | CMU test 16.0 vs 26.0 cm/s; Xsens eval 6.5 vs 9.0; val S09 13.3 vs 7.9 (1.7x, inside the 2x line) |
| streaming cost <= 0.05 GMAC | 0.0351 GMAC/frame, 11.5 M params |
| streaming loses <= 0.5 cm upper vs windowed | mean of val sets +0.21 (met), CMU alone +1.06 (not met); both reported |
| E2 kill (aug costs > 1 cm clean upper) | mean 0.94 (not triggered), CMU 1.01 (triggered); clean model kept as final |
| beats Basis on test MPJPE and jitter | MPJPE yes (all columns); jitter: ratio to GT 1.28 / 1.11 vs 1.27 / 1.68 |
| survives `basis_debiased` | about 73 % (upper) and 62-68 % (lower) of the Basis win |

### Test-set discipline
Test was run once for the pre-registered final (streaming + footlock p>0.35 + postfix), Basis, `basis_debiased`, E1, final raw / honest FK, and (reported, not selected) the windowed all-in and E2 models.
The pre-registered final failed on CMU test (uncapped lock, lower 21.3 cm). I then added a lock drift cap, validated it on val (3 caps), and ran test a **second time** for the capped final only (`final_cap`, plus its v2 row);
that row is the headline but it is a second look, labelled in the tables.

### Deviations / surprises
* Mid-round orders from the coordinator: splits-v2 dedupe (audit), oracle-v3 mask (rule changed to jump > 0.5 m or bone +-35 %), streaming mode, `basis_debiased`, RunPod, sayu schedule; the ablation list was cut accordingly. **Not run:** (a) data, (c) windows, mask-only, streaming-only (estimates in ablations.md).
* VR runtime was up on sayu 10-20 10:40-14:18 (a job was killed with exit 137 at about 10:35) and the quota cut me off 10-21 00:12-14:25; sayu was reserved 20:00-23:00.
* `r3_win_full` was time-capped at step 14046 of 15000 (110 min per call on a 3090), `best.pt` at that step; `r3_stream_aug` and the ablations trained on pods were otherwise full 15k runs.
* Eval bug found and fixed: `--smooth` alone did not set `needs_gt`, so the first smoothing evals were no-ops; they were deleted and re-run. The first postfix evals were re-run after the stable-pole change.
* The probe `probe_conventions.py` quick-sample step and one threshold (0.85 -> 0.84 walking-forward fraction) were adjusted for the deduped clip lists; the full probe passes.
* The pop metric is yaw-dependent (ill-conditioned swing for bones opposite their rest direction); noted in ablations.md.

### Compute
* Sayu 4090 (GPU lock): about 6.5 h training (base x3 2.4 h, contact 0.8, contact_w5 0.8, jit ~1.4 incl. a killed first attempt, avatarposer 0.54, stream_full 0.8) + about 2.5 h of evals (52 eval reports, 70 min of oracle wall-clock in the logs alone; tests incl.) = about 9 GPU-h.
* RunPod (secure-cloud RTX 3090, 24 GB; community 4090/3090/A5000 had no capacity; the REST API has no terminate-after, so a sayu systemd timer deleted each pod at its deadline):
  | pod | GPU | wall | runs | result |
  |---|---|---|---|---|
  | A (`94zxzeytw9x0b7`) | RTX 3090 secure | 16:22-21:16 (4.9 h, timer deadline) | noskel, nowrist, win_full | all 3 trained, results above |
  | B (`rn036xepvf9mfx`) | RTX 3090 secure | 17:36-21:04 (3.5 h, timer deadline) | in_pos, in_posrot, stream_aug | all 3 trained |
  Balance 15.42 -> 7.93 over the Round 3 pods (about 7.5 USD, that is **1.5 USD over the 6 USD project cap**: 8.4 pod-hours billed at about 0.9 USD/h, not the 0.5 listed). `pods: []` confirmed 10-21 afternoon.
* Wall-clock: 10-20 04:07 to 10-21 15:50 including about 3 h blocked by VR, 14 h of the quota outage, and the reserved window.

### Pickup
Host sayu, `/mnt/s/code/godot-vr-humanoid-pose`, branch `sprint/2026-10-ml-direction`, tag `r3-final`; checkpoints `.cache/sprint/runs/r3_*/best.pt`, eval reports `.cache/sprint/r3/eval/` (52 JSON; also summarized in ablations.md), queue `python3 validation/sprint/r3_queue.py` (jobs in `.cache/sprint/r3/jobs.json`). Human review gate: `ready to review`: final = `r3_stream_full/best.pt` (step 10500) with `--footlock --contact-thr 0.35 --postfix --lock-drift 0.20`.

## Round 5 (2026-12-23): foot controller without retraining, streaming runtime

Question: does replacing the foot lock with a planted/swing/free controller stop the feet dragging?
Written before building: "if lower error rises > 1 cm or knee pops double, the planner needs the model's phase and a retrain".

| test sets (cmu_test + xsens_eval) | real | lock + clamp | controller |
|---|---|---|---|
| walk: glide of low feet, m/min | 3.3 | 18.1 | 0.3 |
| walk: median slide per stance, cm | 1.1 | 8.1 | 1.4 |
| walk: 95th percentile slide per stance, cm | 2.6 | 45.7 | 66.6 |
| walk: steps relative to real | 1.00 | 0.93 | 1.16 |
| walk: step timing F1 | 1.00 | 0.62 | 0.54 |
| walk: lower-body error, cm | 0 | 13.0 | 17.1 |
| crouch-walk: glide, m/min | 3.4 | 40.3 | 6.2 |
| getting up: glide, m/min | 1.9 | 29.9 | 15.0 |
| getting up: knee pops per min | 0 | 24.7 | 28.7 |
| all: lower-body error, cm | 0 | 13.6 | 15.5 |

Verdict: the drag is gone, and **the pre-written criterion fails** (+1.9 cm lower body, +4.1 cm in walks): the
feet step cleanly but at the wrong moment. The step phase is not in the output of a regression model, so the next gain needs a
model that commits to a phase. The controller stays behind a flag until S judges it.

* Test discipline: test was scored **three times**. After the first look I added `heel_rise` and a longer reach, tuned on val
  (step count 1.34 -> 1.01 in val walks). After the second I fixed four bugs that an outside review (Codex astra) found: limb state
  advanced per drawn frame instead of per tick, a crash when recalibrating between ticks, and jumps in `clear_hip` and `heel_rise`.
  The table is the third score; the second differed by at most 2 knee pops per minute. The first had lower-body error 14.6 all / 15.0 walk.
* The slide metrics compare the shown foot with the real contact, so a clean step at the wrong time counts as a long slide (95th percentile).
* Known faults: planted foot stays far behind in deep crouches (shin on the floor); no pelvis correction; no foot yaw or roll;
  floor sitting is barely measured (the "low" val clips are mostly swimming and gymnastics).
* Model judges: none beat "always pick learned" (0.76) on S's 29 decisive pairs: Opus 0.78, Gemini 0.74, astra 0.71. None is used as a gate.
* Outside check on seeded random clips, blind: astra preferred the controller for walking, the lock slightly for deep crouches and
  getting up, and saw no difference standing. It passed neither against the mirror property: the body does not look like it carries its weight.
* Tried on val and dropped: shrinking the step triggers in a crouch (13-18 % more steps, no better timing).

### S's verdict (2026-12-23), and what replaces the 1 cm limit

S picked "depends on the clip". He prefers the controller for walking and crouch-walking (planted feet over sliding) and finds its
standing leg pose "a little more natural too". Getting up has "a few awkward large swings". He named the methods, so count it as **not fully blind**.

**S's eye overrides the pre-written criterion.** Lower-body error rose past the limit and he still prefers the look, so that limit
measured the wrong thing. Position error punishes a clean step at the wrong moment as much as a slide. From here on:

* A foot change is judged on glide, **false swings** (new column `swing` in `feet_eval.py`), knee pops and step count, each against the old lock.
  Position error is reported, not gated. This rests on one answer about four clip sets; recheck it against his next one.
* False swing: a shown foot ends up > 20 cm away within 0.5 s although the real foot stays within 10 cm for 1.5 s around it.

Why he saw what he saw, measured in the same clips:

* Getting up: **both** versions swing. In `75_19` the real feet travel 0.17 m, the old lock's 1.2-1.3 m, the controller's 1.3 m, and the raw model's
  1.6 m. The swings come from the body model.
* Standing: the controller's feet do not move at all, while the lock's twitch at up to 122 cm/s in two of the three clips. The knees are bent more than the real
  ones in both (real 11 degrees, lock 14-20, controller 22). That the stillness is what he liked is my reading, not something he said.

### RoboMoCap baseline: the current model fails on the floor

`robomocap.py` converts 41 takes (1.1 h, 13 people, CC BY 4.0, revision 9f8bd3f): standing still, kneeling, sitting on the floor, lying on
back and front, and rising from each. `r3_stream_full` with the controller, all people:

| false swings per minute (real people: 0) | rising | head low | whole take |
|---|---|---|---|
| standing still (D01) | - | - | 0.3 |
| kneeling (D08) | 47 | 5 | 14 |
| sitting on the floor (D09) | 50 | 20 | 20 |
| lying down (D10, D11) | 37 | 37 | 32 |
| old validation sets, for scale | 4.4 | 3.4 | 2.7 |

The raw model alone makes 36-56 per minute while rising, so the controller is not the source. Tuning the controller on p03 and p05 (dead-band, follow speed, when "low" starts) got rising from 58
to 36 at best, so nothing was changed. Hips sit lower in this skeleton than in Xsens, which adds a constant part to the lower-body error (10 cm
while standing still).

### Next training run (written before it starts; replaces the balance-only run)

**Changed because** the scores above show missing data, not only a skewed mix. The balance-only run could not fix what S complained about.

**Hypothesis:** the model swings its legs on the floor because it has hardly seen floor motion. A finetune with 30 % RoboMoCap frames at least halves the
false swings while rising, on people it has not seen, without getting worse at walking.
**Run:** `r5_robo`: start from `r3_stream_full/best.pt`, lr 1e-4, 10,000 steps, frames 35 % Xsens / 35 % CMU / 30 % RoboMoCap (`--fixed-slots
--robo-frac 0.3`), otherwise the old settings, seed 0. It changes the mix and the data together, so it cannot say which one helped.
**People:** train on nine, validate on p03 and p05, test on p01 and p08 (one look, only if it passes). The dataset marks p03's floor takes "excluded" without
saying why; the skeleton is 99.96 % valid, so they are used for validation, never for training.
**Pass, on validation only, all three:**
1. p03 and p05, D08-D11, with the controller: false swings while rising at most 29 per minute (now 57.9).
2. The same takes: lower-body error at most 18.6 cm (now 23.2, so 20 % better).
3. cmu_val and xsens_val, each: upper body at most 0.3 cm worse, lower body at most 0.5 cm worse, false swings in walks at most 0.5 per minute higher.

Otherwise keep `r3_stream_full`.
**Stop:** 75 minutes, or as soon as S starts VR. Only at night, after S is done with VR. One run, no sweep.

### Result of `r5_robo` (2026-12-24): passes the written bar, but its feet move too little

Started 00:01 after S ended VR at 23:51 (planned 22:10), all 10,000 steps in 32 minutes; `best.pt` is step 9000. Scored on the CPU with the same foot controller for both models.

| validation, with the controller | old | new | bar |
|---|---|---|---|
| p03+p05, D08-D11: false swings/min while rising | 57.9 | **12.1** | <= 29 |
| p03+p05, D08-D11: lower-body error, cm | 23.2 | **10.4** | <= 18.6 |
| cmu_val: upper / lower error, cm; walk swings/min | 6.55 / 26.20; 3.05 | 6.07 / 24.32; 2.79 | +0.3 / +0.5; +0.5 |
| xsens_val: upper / lower error, cm; walk swings/min | 5.43 / 17.18; 0.00 | 4.96 / 16.97; 0.00 | same |

Test, scored once after the pass: rising 36.7 -> 8.9 swings/min, lower error 29.6 -> 17.2 cm. This is **one person** (p08; sitting, back, front): p01 only
has a standing take, so there is no kneeling test.

**The bar had a hole, found by an outside check (astra) and confirmed here.** False swings score zero for a foot that never moves. When the real foot travels
over 15 cm in half a second while rising, the shown foot (with the controller) travels over 7.5 cm this often:

| | p03 (val) | p05 (val) | p08 (test) |
|---|---|---|---|
| old model | 53 % | 56 % | 65 % |
| new model | **33 %** | **40 %** | **35 %** |

So the new model holds a pose closer to the real one but often keeps its feet still through real steps. On p08's rises astra matched 20 of 35 real steps with
the old model and none with the new one. Walking keeps its steps (step F1 on cmu_val 0.54 -> 0.53, xsens_val 0.46 -> 0.46).
Future bars need this share next to false swings.
`75_19`, one of the clips behind S's "awkward large swings": 122 -> 9 swings/min over the whole clip.

What did not get better:

* **Rising from lying on the front (D11, val):** still 71 swings/min (was 82), and lower error while rising is 30 cm.
* **Getting up in the older CMU clips as a whole:** 5.6 -> 6.0 swings/min, although lower error fell from 44.9 to 40.6 cm (astra: that slice includes swimming).
* xsens_val over all activities: 0.8 -> 1.3 swings/min (not part of the bar).
* The controller adds swings on these takes, as it did before (rising: raw 8.4, controller 12.1; old model 47.6 and 57.9).

**Limits:** RoboMoCap train and test share one capture setup and script, so part of the gain may be that setup (skeleton proportions, routine) and not floor motion
in general. The mix and the data changed together. Two validation people and one test person.
"Upper" is the mean over `conventions.UPPER_IDX` on the cached output. Old checkpoint `r3_stream_full` is kept; S's blinded look decides which one ships.

### S's verdict on `r5_robo` (2026-12-24): the new model wins, and is now the runtime default

Blind item with 9 seeded random clips (getting up, on the floor, getting up in older recordings), both models with the same foot controller.
A = `r5_robo`, B = `r3_stream_full`. S: "A looks better". "In these A has the edge in all 3. B has more odd steps/leg crossings/backwards knees
while A keeps them all pretty stable even in the on the floor version."

New column `follow` in `feet_eval.py`: share of real foot moves (over 15 cm in 0.5 s) in which the shown foot moves over 7.5 cm. With the controller:

| | follow, all, old | follow, all, new | knee pops/min, old | new |
|---|---|---|---|---|
| floor takes, p03+p05 (val) | 0.51 | **0.21** | 4.8 | 0.1 |
| floor takes, p08 (test) | 0.63 | **0.26** | 16.5 | 1.6 |
| cmu_val | 0.68 | 0.69 | 9.9 | 8.8 |
| xsens_val | 0.50 | 0.52 | 0.0 | 0.0 |

**Shows:** S prefers still, plausible legs on the floor over legs that move more but swing, cross and bend wrong. The missing foot motion is
limited to floor motion; walking did not lose any.
**Does not show:** that feet staying still is right. S judged 9 short clips of stick figures from outside, not his own legs in a mirror, where he knows when
he moved a foot. Nine clips and one judge. The run's description was in the chat before he answered; the item asked him not to read it.
**Next training bar:** false swings and `follow` together. Floor `follow` must rise from 0.21 towards the old 0.51 with swings at or below today's 12.1.

Runtime with `r5_robo`: ONNX plus controller vs torch 2.4e-6 m worst (gate 1e-4); Godot headless at a paced 90 Hz: 540 of 540 answered, none skipped, round trip
p50 1.6-1.8 / p99 2.4-3.0 ms, one thread.

### Calibration from one T-pose (2026-12-24)

Property: the model gets the same kind of input from a real headset as it had in training. Before this, Godot sent height 1.7 m
for everyone, the headset position was used as if it were the head tracker, and the hand rotation was a guess.

Two differences found by reading the training conventions: the training head tracker stays 8 cm above the head joint whatever the head
does, while a headset swings around that joint (looking 45 degrees down moves it by about 13 cm); and a controller grip sits past the wrist.
`live_tracker_calibration.gd::body_from_tpose` measures height, arm length and both hand mappings from one frame and refuses poses that
are not a T-pose; `learned_estimator._raw` applies them.

Effect, with devices synthesised from recorded motion (headset 9 cm in front of and 8 cm above the head joint, grip 8 cm past the wrist, arbitrary fixed grip
axes) through the full sidecar path. `r5_robo` plus foot controller, 12 val clips (10 CMU, 2 Xsens), first 30 s, mean error in cm:

| condition | CMU upper | CMU lower | CMU head | Xsens upper | Xsens lower | Xsens head |
|---|---|---|---|---|---|---|
| all calibrated | 7.48 | 28.87 | 4.47 | 4.41 | 21.16 | 2.82 |
| headset point not corrected | 12.03 | 31.44 | 11.83 | 9.30 | 23.30 | 10.13 |
| height 1.7 m, default arms | 8.36 | 30.18 | 6.96 | 6.12 | 21.95 | 6.37 |
| both of these | 12.66 | 32.59 | 12.78 | 8.79 | 23.39 | 12.68 |
| grip taken as the wrist | 9.61 | 29.42 | 4.47 | 7.33 | 22.95 | 3.63 |
| floor 5 cm wrong | 7.57 | 29.12 | 4.72 | 4.09 | 20.26 | 2.36 |
| headset offset 3 cm wrong | 7.44 | 29.03 | 5.99 | 3.77 | 20.62 | 2.53 |

**Shows:** the headset point matters most (4 to 5 cm on the upper body), then the wrist offset and the height. Errors of 3 cm in the assumed
headset offset or 5 cm in the floor cost at most 2 cm.
(The first version of this table, in commits fb8bb54 and 1a63c18, had put the floor at ankle height, 4 to 8 cm too high. These are the corrected numbers.)
**Does not show:** that the assumed offsets fit a real headset and controllers. The synthetic devices use the same offsets the correction
assumes, so "all calibrated" is a best case, and hand rotation was exact in every row. The Xsens columns are two clips. No headset has run this.

Review by a different model (astra, from the code) confirmed the hand axes, height, floor and transport, and found three defects, now fixed with tests:
one skeletal wrist plus one grip got the same 8 cm offset; a measured mapping that happens to be identity was replaced by the 90 degree fallback;
a refused T-pose still started the recording (it now says why and starts over).
Left as is: training also puts the head tracker 2 cm along world +Z, which has no fixed direction for a user. Adding it changes the errors above by
0.5 cm or less, in both directions. Open: arms held 15 degrees low during the T-pose are accepted and move the elbows by up to 6 cm; a controller that switches
between grip and skeletal wrist after the T-pose needs a new one.

### Which skeleton flag a real headset needs (2026-12-24)

Found by looking at the mirror test's pictures: on `cmu/56/56_02` the body leaned back with its feet 28.5 cm ahead of its hips (recorded: 6.2).
The model has an input saying which dataset's skeleton the trackers come from, and the live path always said "xsens". A real headset is neither.

Settled with real headset recordings that also carry pelvis and foot trackers (`validation/scripts/eval_real_headset.py`: 25 sessions of May 2026, one
person, about 10 to 50 s each at 29 Hz; calibrated from each session's own T-pose; standing frames only; `r5_robo` plus foot controller). The flag also
picks which skeleton's proportions are drawn, so both were varied. Mean horizontal error, cm:

| flag to the model | drawn proportions | hips | feet | ankles ahead of head: shown | recorded |
|---|---|---|---|---|---|
| **cmu (new default)** | **cmu** | **6.0** | **14.1** | 1.4 | -2.2 |
| cmu | xsens | 6.0 | 14.4 | -0.7 | -2.2 |
| xsens | cmu | 11.1 | 34.8 | 25.5 | -2.2 |
| xsens (old default) | xsens | 11.1 | 32.5 | 22.8 | -2.2 |

The flag does it, not the proportions. It is better in 25 of 25 sessions, by a median of 24 cm at the feet.
Commit 6a06187 had 18.1 and 36.4 cm here: the foot trackers' sides were swapped in six sessions and the stored T-pose's hands in four of them. A review by a
different model (astra) asked for that check. The script now finds and undoes swaps from where the head faces.

**What the switch costs on the floor.** RoboMoCap clips were trained with the xsens flag. On p03+p05, D08-D11: lower-body error 10.6 -> 12.2 cm (bar 18.6),
false swings while rising 13.3 -> 7.2 per minute, `follow` 0.22 -> 0.24. Rising from the front stays bad either way (32 cm).

**Also changed:** the drawn bones added up to 3 % more than the measured height, which pushed the ankles down to 3.5 cm above the floor; now 6.5 (recordings:
6.4). Tried and dropped: shortening the drawn arms so a T-pose is exactly straight. It looked better in one picture, but over 24 clips the elbow error did
not improve (+0.18 +- 0.20 cm) and the arms came out straighter than the real ones.

**Mirror scene, end to end without a headset:** 36 of 36 checks pass on `56_02` and `S09_A05` at 90 Hz (round trip p50 2.1 to 2.8, p99 up to 5.5 ms); `19_10` passed the
29 checks that existed before the review and was not rerun. The balance check fails with the old flag, as it should. After the review the mirror also hides the
body when a controller or the headset is lost, stops asking the model while the headset is off, moves itself after recentering, waits for real head tracking
before placing itself, and keeps the shoes on the floor. Headset-off and recentering were tested by raising the signals, not by a runtime doing it.

**Shows:** for one real person on real devices, standing or walking upright, the old flag put the feet 33 cm off and the new one 14.
**Does not show:** other people; sitting or lying on real devices (no usable session has both a T-pose and floor poses); hands and elbows (no trackers there); or how
it feels in a mirror. The true joints under the trackers are estimated from the T-pose, so differences under about 5 cm mean nothing. Xsens-like
input now gets the wrong flag: `xsens_val` upper error 4.6 -> 7.3 cm.
Open from the review: an answer that misses its frame is drawn with the newer hand rotation, and the 7 ms wait is over half a 90 Hz frame (5 of 1994 answers
were late).
**Next training idea:** drop the flag, or hide it at random, so the model cannot depend on something a headset cannot know.

## Round 6 (2026-12-24): steps instead of leaning

S in the headset: arms, floor and standing-to-sitting are good. Three faults in the feet: "too much leaning vs stepping into place", odd step placement
while moving, and "sometimes the feet lift off a little bit and stay there".

New columns in `feet_eval.py` (definitions there): `lean50/90`, `prelean`, `late`, `missed`, `extra`, `land`, `hang`. Real feet score 0 on late, missed, extra and land.

**Where each fault comes from** (S's own mirror session replayed through every stage, 26,779 frames, and real feet as reference):

* **Leaning: the controller.** It waits until the planted foot is 20 to 30 cm from the network's foot. When a walking step starts, the body hangs 10.8 cm
  outside the feet on cmu_val; real people 5.9, the network without the controller 4.8.
* **Feet that lift and stay: the controller and the drawing.** When a planted foot is out of reach the leg solver raises its ankle in place (`heel_rise`), up to 12 cm
  and for up to 1.8 s, and only 110 % of leg length forces a step. The mirror kept the shoe level below 12 cm, so the whole shoe floated.
  The height of a planted foot also followed the network's feet, which sink below the floor (0 to 7 cm within one session).
* **Odd placement: both.** To be split below.

### Bar for the new step trigger (written before it was built)

No retraining. On cmu_val and xsens_val, `r5_robo`, cmu flag, against today's controller; all must hold:

1. walk `prelean` closes at least half of the gap to real people.
2. `hang` over all frames at most 1.5 times real people.
3. walk `stepF1` and `land` no worse; walk `steps` between 0.8 and 1.25 of real.
4. all: `swing` at most 0.5 per minute higher, `glide` at most 1 m/min higher; floor takes (RoboMoCap p03+p05): `swing` while rising no higher than 7.2.
5. S's own session and his tracked recordings, not used for tuning: `prelean` and `hang` fall too.

If 1 fails after tuning, the trigger is not enough and step timing needs a network output (step phase).

### Result of the new trigger (2026-12-24): passes 1, 2 and 5; misses parts of 3 and 4 by a little

A step now starts when the **capture point** (body middle + 0.32 s of its velocity) lies more than 6 cm outside the line between the ankles. On cmu_val that
signal separates real step starts from other frames at AUC 0.79; how far the head hangs over does it at 0.55. The network's contact output helps choose
the foot. Out of reach now means 102 % of leg length, not 110 %. Below 85 % of standing height the Round 5 triggers stay, because S liked those transitions.
Knobs were tuned on half of cmu_val.

| with `r5_robo`, cmu flag | real | network alone | Round 5 | new | bar |
|---|---|---|---|---|---|
| cmu_val walk: `prelean`, cm | 5.8 | 4.7 | 10.9 | **8.3** | <= 8.34 |
| cmu_val all: `hang`, s/min | 5.5 | 1.8 | 8.9 | **4.4** | <= 8.3 |
| cmu_val walk: `stepF1` | 1 | 0.55 | 0.54 | 0.56 | >= 0.54 |
| cmu_val walk: `land`, cm | 0 | 18.4 | 21.9 | 23.2 | <= 21.9, **missed** |
| cmu_val walk: `steps` | 1 | 0.64 | 1.05 | 1.27 | 0.8 to 1.25, **missed** |
| cmu_val all: `swing` / `glide` per min | 0 / 6.9 | 2.5 / 20.7 | 4.1 / 6.0 | 4.0 / 6.9 | +0.5 / +1 |
| RoboMoCap p03+p05 rising: `swing` per min | 0 | 6.0 | 7.2 | 9.0 | <= 7.2, **missed** (15 events instead of 12 in 1.7 min) |
| S's tracked recordings, all (corrected, see below): `prelean`, cm | 5.3 | 6.9 | 16.2 | 6.2 | lower |
| S's tracked recordings, all (corrected): `hang`, s/min | 5.6 | 6.1 | 12.0 | 2.9 | lower |
| S's mirror session: shoe hovering while still, s | - | - | 23.5 | 6.3 | lower |
| S's mirror session: feet from under the hips at step start, cm | - | - | 21.5 | 13.0 | lower |

Three choices were made after looking at validation results: the 85 % gate, the fixed ankle height only while upright, and `glide` measured from resting height
(planted ankles now sit 5.5 cm up, where the old rule could not see them; older `glide` numbers are not comparable).

**Odd placement:** landing points are 18 cm off for the network alone and 23 with either controller, so most of it is the network. Of the real steps in S's
tracked recordings, mostly small shifts while standing, 98 % have no answer from the network. Three points hold little about those.

**Xsens is no reference for lean.** Of 1,536 s of real Xsens standing still at full height, 280 s (18 %) have the head more than 25 cm outside the feet, the whole body tilted
as one piece. Some may lean on furniture; most cannot stand like that, which fits drift in inertial capture. These frames are in the training set. A
retrain should mask them.

**Shoulders:** relative to the chest the shown shoulders are 2.5 cm (cmu_val) and 1.3 cm (xsens_val) off. On Xsens they follow real shrugs with correlation 0.66 and
forward reaches with 0.37; in most CMU clips the real ones do not move at all, so they teach nothing. The mirror now draws collarbones and a spine line, and
shoes turn around their toes when the heel lifts.

### Small networks and two data changes (written before they started, 2026-12-24 21:50)

Purpose: points for S's accuracy/cost choice, and a cheap test of two training changes. All train from scratch on the cluster's CPUs, same settings and data mix as `r5_robo`
(35 % Xsens / 35 % CMU / 30 % RoboMoCap frames, contact and motion losses, streaming), lr 3e-4, 20,000 steps (128x2x2: 15,000), seed 0. Size = width x transformer layers x blocks.

* `s_128x2x2`, `s_128x1x1`, `s_64x1x1`, `s_32x1x1`: the size curve. **Expect** foot error to rise by under 2 cm down to 64x1x1, because three points hold little
  about the legs whatever the size.
* `n_128x1x1`: 128x1x1 without the skeleton flag. **Expect** S's tracked feet within 1 cm of the flagged one with the right flag, so the input a headset cannot know can go.
* `t_128x1x1`: also without loss on tilted Xsens frames (`--drop-tilted`). **Expect** the network's own feet to move under the head: on S's recordings foot error at least 1 cm lower than `n_128x1x1`,
  no worse on cmu_val. If not, the tilted frames do not matter and the option goes.

**Judge on** cmu_val and S's tracked recordings, not xsens_val (tilted itself). **Stop:** 4 hours wall clock or 03:00.
Limits known now: one seed each; the full model had 15,000 + 10,000 steps, a different start and a GPU; S's recordings are 8 minutes of one person.

**Correction (2026-12-25).** 2 of S's 49 tracked clips have a broken head track (it jumps; third difference 123 and 1,709 against under 1 for the rest). They
were in the first table. Without them 7.6 minutes remain with no walking in them (standing, small shifts, 97 low frames): every "walking" number on S's tracked recordings was tracking
fault and is withdrawn. The two rows above are recomputed. `cost_curve.py` now skips such clips and refuses a missing checkpoint (it had scored Basis under that name).

**Result** (same scorer, same foot controller; plain Basis uses its own feet). Times are p50 of the network arithmetic in a single-thread C program on one
Cortex-A720 of the Steam Frame, run flat out, not in a VR app. The same program takes 1.08 ms for the full size on sayu, where ONNX Runtime takes 1.19.

| body | checkpoint step | ms, Frame | whole body cm | upper cm | step landing, walking, cm | step F1, walking | false swings /min | jitter trunk / legs | S's tracked feet cm |
|---|---|---|---|---|---|---|---|---|---|
| real person | | | 0 | 0 | 0 | 1 | 0 | 6.0 / 9.2 | 0 |
| current (256x3x2) | 10,500 + 9,000 | 4.6 | 11.9 | 6.1 | 22.9 | 0.55 | 4.1 | 6.4 / 7.7 | 15.4 |
| 128x2x2 | 11,679 | 0.54 | 12.4 | 6.5 | 25.3 | 0.53 | 5.5 | 6.8 / 8.2 | 15.7 |
| 128x1x1 | 14,000 | 0.20 | 13.0 | 7.3 | 27.6 | 0.54 | 6.0 | 6.5 / 8.1 | 18.4 |
| 128x1x1, no skeleton flag | 13,000 | 0.20 | 12.7 | 6.7 | 27.2 | 0.52 | 7.1 | 6.6 / 8.4 | 16.1 |
| same, no tilted frames | 10,000 | 0.20 | 12.9 | 7.0 | 28.8 | 0.51 | 7.1 | 6.7 / 8.1 | 16.5 |
| 64x1x1 | 17,000 | 0.057 | 12.7 | 7.1 | 27.6 | 0.51 | 7.7 | 7.0 / 8.3 | 15.3 |
| 32x1x1 | 19,000 | 0.022 | 13.1 | 7.5 | 27.8 | 0.49 | 8.1 | 7.2 / 8.5 | 16.2 |
| Basis upper body + our steps |  | ~0.01 (estimate) | 16.9 | 11.1 | 29.1 | 0.48 | 15.9 | 5.8 / 8.8 | 18.5 |
| Basis |  | ~0.01 (estimate) | 17.8 | 11.1 | 36.3 | 0.54 | 13.8 | 5.8 / 7.1 | 18.1 |

* **Size:** average foot error rises by 2 cm, as expected, but walking steps land 2 to 5 cm worse and false swings up to double. So size does matter for steps, less for the body.
  On cmu_val every network beats both classical bodies; on S's tracked feet the flagged 128x1x1 does not (18.4 against 18.1).
* **Time through ONNX Runtime:** its overhead hides most of the gain. On one sayu core 32x1x1 takes 0.14 ms and the full size 0.78, so 5 times and not 200. Reaching the
  times in the table needs a small hand-written forward pass. ONNX Runtime was not run on the Frame.
* **Skeleton flag:** nothing found in its favour: S's tracked feet are 2.3 cm better without it. One seed each, so exploratory.
* **Tilted frames:** no gain (16.5 against 16.1 on S's feet; level with its twin on cmu_val at equal steps up to 9,000). Cut short at about 10,500 steps. The option stays off.
* **Limits:** one seed each. The table shows the best checkpoint of each run, picked partly on 48 clips that are also in the scored cmu_val set.
* **Basis** gets the measured height, arm length and floor but not the other bone lengths, and it puts its head joint at the headset (0.6 cm of its whole-body error). Its hybrid
  is a baseline built here, not a published method. The classical times are not measured: only the Python version was (0.16 ms on sayu).
* **Published methods:** none are comparable (AMASS recordings, 22 joints, other skeleton), so none are in the table.
* **Shoe drawing:** with the ankle still and only its height rising, the toe slides back up to 9 cm. The mirror's shoe is a drawing aid, not a planted toe.

### Next change, written before any work on it (2026-12-25): predict the next footstep

**Why:** a 200-fold range of arithmetic moves the landing error only from 28 to 23 cm. The network is trained on where the feet are now; the controller then chases that
moving guess through a swing. Nothing is trained on where or when the next step lands.
**Change:** one extra output per foot, the next landing point (relative to the head, in the heading frame) and the time until it. The controller swings to that point.
No skeleton flag. Elbow, wrist, hand, floor and crouch code stay as they are.
**First, without training:** give the controller the true landing points, once with the scorer's own step ends and once with the ones the contact labels give (they differ:
of 1,989 walking steps, 110 have no later contact and 426 have one over 0.2 s away). If the first does not bring landing below 12 cm the controller is at fault; if only the second fails, the labels are.
**Cheap test:** 128x2x2 with and without the new output, both without the flag, two seeds, equal steps, about 4 hours each on CPU.
**Full size, only if that passes:** about 35 minutes of GPU, going by `r5_robo`'s 1,911 s for its second stage; twice that from scratch.
**Bar, cmu_val walking, on clips never used to pick a checkpoint:** landing 18.5 cm or less, and at least 3 cm better on the steps both versions match; share of real steps matched and step F1 no lower
than now (F1 0.55); steps 1.0 to 1.25x real (now 1.27); head no more than 8.3 cm ahead of the feet at step start (now 7.8). All of cmu_val: whole body 12.1, upper body 6.3 cm, false swings 4.1/min or less.
S's tracked feet 15.9 cm or less. S then judges clips.
**Stop:** if the cheap test, over both seeds, improves landing on shared steps by less than 2 cm, the direction ends there.


## Round 7 (2026-12-29): footstep prediction, a published method reproduced, and what separates us from it

**In short.** Predicting the next footstep: no. AvatarPoser, reproduced to 4.22 cm against the paper's 4.18, is better than our network at the chest and hips and clearly worse at S's feet, so it does
not replace it. Training our own network longer is a small gain at no run-time cost: S's feet 0.9 and 0.4 cm closer over two seeds.
*Corrected the same day after a Fable review; what changed is under Round 9.*

### Footsteps: the answer is no
* **Ceiling:** with the true place and time the controller lands walking steps at 0.1 cm (now 23), so the controller is not at fault.
* **Small network (128x2x2, two seeds):** landing on the report half 28.3 / 29.0 cm without, 25.4 / 23.6 with `--step-loss`. Passed the 2 cm stop rule. The gain came from the training, not from steering.
* **Full size (10,000 steps on from `r5_robo`, one seed each), report half:**

| | bar | `r7_fb0`, without | `r7_fp0`, with | `r7_fp0`, steered, 0.1 s early |
|---|---|---|---|---|
| landing cm | 18.5 | 21.2 | 23.3 | 20.0 |
| real steps matched | no fewer | 0.84 | 0.84 | 0.88 |
| step F1 | 0.55 | 0.53 | 0.51 | 0.61 |
| steps / real | 1.0 to 1.25 | 1.23 | 1.24 | 1.52 |
| head ahead of feet at step start, cm | 8.3 | 7.8 | 7.7 | 11.3 |
| whole body cm | 12.1 | 11.8 | 11.8 | 12.3 |

  On shared steps steering is 1.7 cm better (95 % by clip: 5.4 better to 1.2 worse); on ordinary clips 0.6. The bar asked for 3.
* 0.3 s before landing the predicted point is 26 cm off, the network's current foot 53. It does know something; not enough. `--step-loss` stays off.

### The CMU clips, sorted by whether someone in VR would do that
All 2,361 train and val clips were labelled from pose sheets by Sonnet (`cmu_fit.json`; test left unlabelled on purpose). On 326 recordings that exist twice in CMU the two blind labels agree on the group in 95 %.
12 clips are broken (0.3 % of frames). `unlikely` (swimming, climbing, acrobatics) is a third of val time and 62 % of its leg error. Legs, `r5_robo`: 12.6 cm typical, 11.9 active, 41.7 unlikely.
* **Leaving those out of training does not help** (`--drop-clips`, small network, two seeds): typical legs 13.7 / 14.3 against 13.9 / 14.0 cm, landing 29.7 / 29.4 against 28.3 / 29.0.
* **Use them for scoring:** report typical and active on their own. `fit_eval.py` does.

### AvatarPoser, reproduced
`published.py` is a port from the paper and its MIT code; no released weights. On its own CMU lists: 4.22 cm (paper, on three AMASS sets: 4.18). People it never saw: 8.59 / 8.57 (two seeds) (paper: 8.37). Differences: the learning rate halves every 20,000 steps (theirs 60,000), CMU only, our 14 joints weighted as
their 22, no arm IK step. **Testing on new people doubles the error** (with different test clips too), so published numbers around 3 cm say nothing about an unseen player.
Our network on the same data and lists (36,000 steps, no wrist turns, no skeleton flag, one seed; joints weighted as their 22). An earlier version of this table used 12,000 steps, too few (6.67 and 9.12 cm):

| | AvatarPoser | ours |
|---|---|---|
| **people neither has seen**, mean over clips | 8.59 / 8.57 | **8.20** |
| same, mean over frames (first seed) | 9.63 | 9.31 |
| same, upper body | 3.52 / 3.46 | 3.10 |
| same, joint angle error, degrees | 14.2 / 14.0 | 14.1 |
| same, speed error, cm/s | 42.7 / 42.5 | 30.2 |
| **paper lists** (same people in training and test), mean over clips | **4.22** | 5.00 |
| same, mean over frames | 5.00 | 4.60 |
| same, joint angle error, degrees | 6.9 | 11.2 |

* **On new people ours is ahead; on the paper's lists it depends on the average.** AvatarPoser wins the clip mean, which the paper reports, and the joint angles; ours wins when long clips count by length.
* Both had levelled off: ours gained 0.08 cm (new people) and 0.10 (paper lists) of validation error over the last 9,000 steps. One seed of ours, and 0.4 cm is not a large lead.
* Checked for a scoring mismatch on 41 paper-list clips, with the 12,000-step network: hands agree to 2 cm; our joint angles are about twice as far off at nearly every joint, hips 7.5 cm against 4.2. We weight angles 2 and positions 10, they weight both 1.

On our training mix, with a causal One-Euro filter (3 Hz, 0.5) because it shakes 2 to 3 times as much as people do, and our foot controller. cmu_val typical and active clips, n=203; S's tracked takes, n=47 (standing and small shifts):

| | chest | elbow | hips | walking steps land | step F1 | S's hips | S's feet | S's false swings /min |
|---|---|---|---|---|---|---|---|---|
| `r5_robo` (now) | 4.2 | 5.8 | 7.1 | 22.5 | 0.59 | 6.7 | 15.4 | 1.5 |
| 10,000 more steps, `r7_fb0` / `r7_fb1` | 4.0 / 3.9 | 5.6 | 6.7 | 19.9 / 20.8 | 0.60 / 0.59 | 6.6 / 6.5 | 14.6 / 15.0 | 1.7 / 1.3 |
| AvatarPoser as published | 2.7 | 4.1 | 6.0 | 23.0 | 0.54 | 8.0 | 19.2 | 22 |
| + random wrists (2 seeds) | 3.0 | 5.4 / 5.5 | 6.5 | 23.1 / 23.3 | 0.54 / 0.53 | 6.3 / 6.4 | 17.6 / 18.1 | 13 / 16 |
| + random wrists, head-relative input (2 seeds) | 2.9 | 5.4 / 5.5 | 5.9 / 6.0 | 22.0 / 21.3 | 0.54 / 0.55 | 7.1 / 7.2 | 19.3 / 18.7 | 17 / 16 |

* **The elbow lead was a leak:** CMU's hand rotation comes from the forearm. With our random wrists on top it is nearly gone.
* **The false steps are the network's own feet wandering.** Not the missing contact output: with our contacts it still makes 12 a minute, and ours without contacts makes 1.3.
* **Memory explains part:** our network with its memory wiped to the same 40 frames goes from 1.6 to 5.0 a minute, S's feet from 15.4 to 15.9.

### Training longer
`r5_robo` for 10,000 more steps with nothing changed (`r7_fb0`, `r7_fb1`: the controls of the footstep test).
* **S's feet:** 0.88 cm closer (95 % by take 0.56 to 1.23; 40 of 47 takes) and 0.44 (0.16 to 0.73; 33 of 47).
* **Landing on shared steps, report half:** 2.2 cm better (4.8 better to 1.6 worse) and 1.2 (4.5 better to 1.5 worse). Same direction, not shown.
* Runtime exports: `.cache/runtime/longer_fb0.onnx` and `longer_fb1.onnx` on sayu; `VRHP_LEARNED_MODEL` picks one for `tools/mirror.sh`.

### Gap table: us against the published methods
"Tested" names what was measured. "Accidental" means nobody chose it on evidence.

| | published | ours | status | what it does |
|---|---|---|---|---|
| test protocol | most: random 90/10 of three AMASS sets, same people in both | people held out | on purpose | theirs halves the error |
| input frame | room (AvatarPoser), head-centred (EgoPoser) | relative to the head's place and heading | tested here | CMU hips 0.5 cm, landing 1 to 2 cm better; S's feet about 1.1 cm and S's hips 0.8 worse. Tested on AvatarPoser, not on ours |
| hand rotation | used as recorded | random wrist turns on CMU | tested here | gives up 1.3 cm of elbow that would not exist in VR |
| time | 40 to 96 frame window, run again every frame | LSTM that carries state | tested, round 3 and here | upper +1.1 cm on CMU; needs 1/40 of the arithmetic of the same network re-reading its window; fewer false steps |
| motion losses | none (AvatarPoser), velocity or acceleration (most later ones) | acceleration-type, strong | tested, round 3 | shaking near real; legs +1.3 cm |
| feet | nothing (most), contact and ground losses (AvatarJLM), predicted contacts (DivaTrack), physics (QuestSim) | contact output and a separate foot controller | tested, rounds 5 and 6 | S preferred it |
| player's proportions | often the true body shape, or a default | height and arm length with noise | tested, round 5 | |
| skeleton flag | none | on at full size | **accidental** | the small network did better on S's feet without it (one seed) |
| hands | near or at the controllers (MANIKIN), or left off | pulled on afterwards by IK | tested, round 3 | hand error about 0 |
| loss weights | rotation, root and position tuned per paper | our own | angles tested here (Round 8), the rest **accidental** | angles times 5: chest unchanged |
| training length | 100,000 steps of 256 frames (AvatarPoser), 400 epochs (HMD-Poser) | about 25,000 steps of 7,680 frames | **accidental** | 10,000 more helped; beyond that nothing shown (Round 8) |
| data | AMASS, research use only | CMU, Xsens, RoboMoCap | on purpose, licences | Xsens legs 15 cm ours, 17 to 18 AvatarPoser |

**Cost**, one thread on sayu: AvatarPoser 1.37 ms a frame (p99 1.74), ours 0.90 (p99 1.54). Longer training costs nothing at run time. Neither was measured on the Frame this round; ours took 4.6 ms there on 12-24.

**MMVR** (body heading from three points): its number cannot be reproduced from what was released. The plain "faces where the head faces" baseline is 24.8 degrees on the released test session and 14.5 in the paper, before any network is involved.

### Limits
One seed for `r7_fp0`; the bar was missed on several counts. S's takes have a reference for hips and feet only, 7.6 minutes, no walking. cmu_val has been used to choose between versions many times; the test sets were not touched. Nothing here was seen in a headset.

### Recommendation
1. **Keep our streaming network.** Trained out, it is ahead of AvatarPoser on people neither has seen (8.2 cm against 8.6, one seed). On S's takes AvatarPoser steps on the spot 13 to 22 times a minute, ours 1 to 2. It ran through a controller built around our network, so part of that may be the fit.
2. **Use `r7_fb0` in place of `r5_robo`** if S agrees in the mirror. Both seeds are better on S's feet; expect 0.4 to 0.9 cm, since `fb0` is the better of two seeds on the takes that scored them. `r8_long` has shown nothing more.
3. **Drop footstep prediction and the loss weight of the angles.**
4. **Next real lever: more training data.** See the curve in Round 9.

## Round 8, set before any result (2026-12-29)
Two guesses from the gap table, one full-size run each, compared with the plain 10,000-step continuation (`r7_fb0`, `r7_fb1`) on typical and active cmu_val clips and S's takes, with the foot controller.
* **`r8_rot`**: joint angles weighted 10 instead of 2 (`--rot-w 10`), equal to positions as in AvatarPoser. Seed 0, otherwise as `r7_fb0`.
  Pass: chest 3.6 cm or less (now 4.0; AvatarPoser 2.7 to 3.0), walking steps land no more than 1 cm worse and S's feet no more than 0.5 cm worse than `r7_fb0`. A pass gets a second seed before anyone uses it.
  Fail: the loss weights are not the main reason for the chest gap.
* **`r8_long`**: `r7_fb0` for 20,000 more steps. Pass: S's feet at least 0.5 cm or landing at least 1 cm better than the mean of the two seeds. Fail: training length is used up at about 30,000 steps.
* Then this line of work stops whatever comes out: cmu_val has been looked at too often for a third round of tuning.

### Results
**`r8_rot`: fail.** Chest stays at 4.0 cm (asked for 3.6). The weight of the joint angles is not why AvatarPoser's chest is closer; the guess in the gap table was wrong. It did no harm (landing 19.6 cm, S's feet 14.7, false swings 1.3 a minute, S's hips 6.1 against 6.6 / 6.5). One seed; only landing (0.3 cm) and the hips (0.4) fall outside the two controls. `--rot-w` stays at 2.
What is left for the chest gap: carrying memory instead of re-reading a window cost 1.06 cm in the upper body on CMU in round 3 (0.21 over all val sets), and that was a choice we made for speed. Not tested again here.

**`r8_long`: passes its mark, but the gain does not hold up.** 30,000 steps on from `r5_robo` in all, one seed.

| with the foot controller | `r5_robo` (now) | +10,000 (`r7_fb0` / `r7_fb1`) | +30,000 (`r8_long`) |
|---|---|---|---|
| walking steps land, cm | 22.5 | 19.9 / 20.8 | 19.1 |
| false swings a minute, CMU | 2.9 | 2.7 / 2.8 | 2.2 |
| chest / hips, cm | 4.2 / 7.1 | 4.0 / 6.7, 3.9 / 6.7 | 3.9 / 6.5 |
| S's feet, cm | 15.4 | 14.6 / 15.0 | 15.3 |
| S's false swings a minute | 1.5 | 1.7 / 1.3 | 0.8 |

* The mark was cleared against the mean of two seeds (1.25 cm, asked for 1). Against `r7_fb0`, which it continued, it is 0.8.
* **The gain is all on the tuning half** (19.0 cm against 21.9). On the report half it lands at 21.3 against 21.2, with fewer real steps matched (0.81 against 0.84).
* S's feet through the controller are 0.5 cm behind the shorter runs. The network's own feet are not: 13.7 cm against 13.4 and 13.8 (`r5_robo` 14.3). The controller adds 1.6 cm here and 1.15 for `r7_fb0`.
* So more steps on the same data are not shown to help further, and not shown to hurt.

## Round 9, set before any result (2026-12-29): two checks an outside review asked for
A Fable review found two conclusions above stronger than their evidence. These runs choose no setting.
* **Our network on the paper's data, trained out** (`lit_ours_paper_long`, `lit_ours_person_long`: 36,000 steps instead of 12,000, where validation was still falling). Replaces the comparison table of Round 7 whatever it shows.
* **Do more people help?** AvatarPoser on 25 and 50 % of the training people of the person split, two seeds, against the full set (8.59 / 8.57), scored on the same unseen people; and on as many frames as the 25 % run drawn from everyone (`--spread`).
  More people help if error falls at each doubling by more than the seeds differ. It is people and not footage if `--spread` clearly beats the 25 % run. If 50 to 100 % gains under 0.2 cm, "record more people" is dropped as the next step.

### Results
**More people help.** Clip mean on the same unseen people, 22-weighted, two seeds (a seed also draws other people):

| training set | people | frames (seed 0) | error, cm | mean |
|---|---|---|---|---|
| 25 % of the people | 22 | 351,000 | 10.40 / 10.00 | 10.20 |
| as many frames, from everyone | 78 | 351,000 | 9.95 / 9.34 | 9.65 |
| 50 % of the people | 44 | 905,000 | 9.66 / 9.53 | 9.60 |
| all | 89 | 1,796,000 | 8.59 / 8.57 | 8.58 |

* **Passes:** the doublings gain 0.6 and 1.0 cm; two seeds of one size differ by at most 0.4. The mark for dropping the idea was 0.2 for the last doubling. The curve has not flattened.
* **People or footage: both, not cleanly separated.** The same footage from 3.5 times the people is better in both seeds (0.45 and 0.66 cm), but the seeds of that set differ by 0.6 themselves, so it does not "clearly beat" the 25 % run. Five times the footage from about the same people gains another 1.1 cm.
* This is AvatarPoser on CMU, not our network on our mix.

**Our network trained out** (`lit_ours_person_long`, `lit_ours_paper_long`): the comparison turns round on new people, 9.12 to 8.20 cm against 8.59 / 8.57. The table in Round 7 is replaced.

### What the review changed
Withdrawn: that `r8_long` trades standing for walking, that AvatarPoser mostly remembers known people, and 0.9 cm as the size of the gain. Kept on its evidence: recommendations 1 to 3. The data recommendation was a guess when written; the curve above now supports it. Our network trained out also removed the lead AvatarPoser seemed to have on new people.

## S in the mirror, 2026-12-29: the longer-trained network is the default
S compared `r5_robo` and `r7_fb0` in the headset: "maybe slightly better but I dunno if I could actually tell in a blind test", so it goes by the numbers. `live.onnx` is now `r7_fb0` (parity 2e-6 m, mirror test 36/36 without a headset); the old one is `.cache/runtime/r5_robo.onnx`.

What still looks wrong to S: the feet "pivot around their heels when you move the head around", "clip into eachother/step on eachother's toes pretty often", and have "a bit of 'skittishness'" compared with walking slowly; the balance would look uncanny to someone not used to 3-point tracking.

`python -m validation.sprint.mirror_replay` replays the four sessions (3.2 minutes) through the default network:

| | S's sessions | recorded people (CMU, 49 min) |
|---|---|---|
| planted foot turns, median per plant | 16 to 20 degrees; over 15 in 52 to 61 % of plants | 4 degrees; over 15 in 3 % (still feet) |
| time for a step of 15 to 35 cm | **0.20 s** | **0.32 s** |
| time for a step of 35 to 70 cm | 0.20 to 0.27 s | 0.35 s |
| shoes touch, share of the time | 4 to 14 % | 0.8 % |

`r5_robo` gives about the same on the same input, so this is not the network choice.
* **Pivoting: cause found.** `FootController` holds only the ankle's position. The foot joint carries the shin's rotation, and the shin follows the hips, so a planted foot turns with the body.
* **Skittish: likely cause.** Swing time is set by hand (`swing_base` 0.20 s + 0.25 s per metre), about a third too short for ordinary steps. Steps per minute can't be compared: different motion.
* **Stepping on toes:** nothing in the controller keeps the feet apart. (The recorded share first read 5 %: joint rotations were taken for world rotations. Corrected in Round 10.)
* **Balance: open.** None of this explains it. The controller steps when the capture point leaves the line between the ankles; the hips themselves are never corrected.

S said yes the same evening (Round 10): plant the foot's direction with its position and turn it only while it swings; swing times from recorded steps; landing points that keep the shoes apart. All in the controller, no training.

## Round 10, set before any result (2026-12-29): the feet S saw
What S judges it by: standing, turning and walking slowly in the mirror, the feet stay where they stand, do not step on each other, and step at a person's pace.
Changes, all in `feet.py`: a planted foot keeps its direction and turns only while it swings; swing time from recorded steps (23,804 of them in the CMU training people); a swinging foot goes around the standing one.

Tuned on half 0 of the cmu_val clips, reported on half 1 (as in Round 7), S's 47 tracked takes and the four mirror sessions. Network: `r7_fb0`.
* **Pass, all of:** a planted foot turns 0 degrees; steps of 15 to 35 cm take 0.28 to 0.36 s and 35 to 70 cm 0.31 to 0.39 (recorded 0.32 / 0.35); shoes touch at most half as long as now, on S's sessions and on cmu_val.
* **No harm:** walking steps land at most 1 cm worse, real steps matched at most 0.03 fewer, S's feet at most 0.5 cm worse, S's false swings at most 0.5 a minute more, no more knee pops.
* A part that fails is left out; the others stand on their own. Then S looks at it: numbers cannot say whether it stops looking skittish.
* Two tries at the settings at most. The balance complaint is not part of this round.

### Results
Two of three parts pass and are on by default. Slower steps miss their mark and stay a switch (`VRHP_FEET=calm`; `VRHP_FEET=before` is what S saw).

| | before | **new** | calm | mark |
|---|---|---|---|---|
| planted foot turns, degrees (median; S's sessions 16 to 20) | 21.7 | **0** | 0 | 0 |
| shoes touch, cmu_val report half, % | 2.5 | **0.3** | 0.2 | half |
| shoes touch, S's four sessions, % | 3.9 / 7.0 / 7.1 / 13.8 | **0 / 0 / 0.3 / 0.4** | 0 / 0.7 / 0.2 / 0.3 | half |
| time of a 15 to 35 cm step, S's sessions, s | 0.20 | 0.20 | 0.23 to 0.25 | 0.28 to 0.36 |
| walking steps land, report half, cm | 18.4 | 19.3 | 19.7 | +1 |
| real steps matched, report / tuning half | 0.830 / 0.808 | 0.836 / 0.807 | 0.809 / 0.774 | -0.03 |
| S's feet, cm / false swings a minute | 14.57 / 1.72 | 14.56 / 1.58 | 14.50 / 1.45 | +0.5 / +0.5 |
| knee pops a minute, report half | 0.85 | 0.98 | 1.05 | no more |

* **Knee pops are slightly up** (0.85 to 0.98, a handful of events), so that mark is missed by a little. Kept, because the two faults it removes are the ones S named.
* **Why slow steps cost something:** a step starts only after the foot has fallen behind, and only one foot swings at a time. Swings as long as a person's then make it late for the next step. Longer still (0.27 / 0.35 s) loses 0.13 of the real steps. Real steps start before the body has left; that needs a step to be foreseen, which Round 7 could not do well enough.
* Two tries were used on the settings (`feet_ab.py`, half 0); no more.
* Recorded swing times shorten strongly with body speed (a 0.35 to 0.5 m step: 0.40 s standing, 0.25 at 0.6 to 1 m/s). `CALM` follows that.
* Mirror test 36/36 without a headset; estimate p50 1.4 to 1.6 ms. Not seen in a headset.

**Balance, first measurement** (`balance.py`, report half, 93 clips, upright): the centre of mass is no further outside the shoes than a person's (95th percentile 18 cm for both). What differs is the capture point in motion (45 cm outside against 37) and how far the weight sits towards one foot (90th percentile 0.65 against 0.42). Our body over the real feet looks like the person (36, 0.49); the real body over our feet looks like ours (45, 0.64). **By this measure the feet are in the wrong place at the wrong time; the hips are not the main fault.** Crude: standard body-part masses, boxes for shoes, and a heel-up foot counts as lifted.

## Round 11, set before any result (2026-12-29): a step settles on its landing point
Astra (Codex) watched the Round 10 clips and read the code. It noticed that a swing's landing point is recomputed every frame to the end. Measured on the report half (1,301 swings, `r7_fb0`, new feet): it moves 17 cm during a swing (median; the steps are 33 cm long), 6.1 cm of that in the last 0.1 s. A person's foot does not change its mind that late.
Change: `commit`, the part of the swing after which the landing point stays. One batch of values on half 0, with quick and calm swings; one choice, reported on half 1.
* **Pass:** the landing point moves at most 2 cm in the last 0.1 s (median), and none of Round 10's no-harm limits is broken against the Round 10 default: landing +1 cm, matched -0.03, S's feet +0.5 cm, S's false swings +0.5 a minute, knee pops no more than +0.15.
* Fail: it stays off. No second batch.

### Results: fail, stays off (`commit=1`)
Half 0, against the Round 10 default (landing 21.9 cm, matched 0.807, feet 19.12 cm):

| landing point stays after | landing, cm (max 22.9) | matched (min 0.777) | feet, cm | S's feet, cm |
|---|---|---|---|---|
| 0.75, quick | 23.6 | 0.793 | 19.63 | 14.71 |
| 0.6, quick | 25.2 | 0.797 | 19.84 | 14.78 |
| 0.75, calm | 22.3 | 0.761 | 20.11 | 14.68 |
| 0.6, calm | 24.0 | 0.770 | 20.47 | 14.81 |

Earlier values are worse. No value passes on half 0, so nothing was chosen, half 1 was not scored, and the late movement in the last 0.1 s was not measured for them. Gliding feet fall by about a third (2.2 to 1.5 a minute) at every value.
Reading: the late corrections are needed because the landing point is not known when the foot lifts. Settling it early keeps an early mistake.

## Two blind viewings by Astra (Codex, 2026-12-29)
Three cmu_val clips (19_10, 90_27, 56_05), four unlabelled panels each, seen as timestamped frames.
* **First, before / new / calm / person:** it picked the person in all three (91, 80, 97 % sure). New ranked 2nd, 3rd, 3rd.
* **Second, body and feet swapped:** it picked the person in one of three (76, 48, 68 % sure). Ranks, most human first:

| clip | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 19_10 | person | our body, real feet | new | real body, our feet |
| 90_27 | real body, our feet | new | our body, real feet | person |
| 56_05 | new | person | real body, our feet | our body, real feet |

**No verdict on hips against feet.** The order differs in every clip, and new went from 3rd to above the person on 56_05 between the viewings. One viewing by Astra does not separate close variants. The swapped panels also have knees from a fresh leg solve; it often named their knees as the giveaway, so they are not a clean test of balance. The balance measurement in Round 10 stands alone, and is crude.
Scripts (not in git): `.cache/feet/r10_scripts/` on sayu: clip export, renderer, swap, landing drift, and the frame tool `eye-mcp.mjs` for Codex.

## Round 12, set before any result (2026-12-29): stand as wide as a person
S in the mirror, new and calm feet: calm looks "a bit better", so it becomes the default. Both are still "unnatural in human obvious ways": the avatar leans for longer where S lunges or shifts the hips; small corrections on heels and toes; feet too close together.
`human.py` measures these in upright frames, each person counting the same:

| | width standing, cm | sideways lean the hips follow | heel lifts a minute | steps under 12 cm a minute |
|---|---|---|---|---|
| S, trackers (7 min) | 28 | 0.80 | 4.2 | 12.4 |
| S, calm | 20 | 0.73 | 2.9 | 11.6 |
| 9 people, cmu_val | 27 | 0.62 | 3.3 | 12.3 |
| the same, calm | 20 | 0.73 | 9.5 | 5.7 |

The network itself stands at 24 to 26 cm. The controller loses 5 cm: a foot lands while walking, where feet are close, and then stays because it is within the error a planted foot may have.
Change: while slow, a foot lands at least a standing width from the other; and a body that has come to rest with its feet much closer takes one step out. Values chosen on half 0 in one batch, reported on half 1 and on S's takes, which are not used to choose.
* **Pass:** standing width within 3 cm of the person's on both. No harm against calm: S's feet +0.5 cm, matched -0.03, false swings +0.5 a minute, knee pops +0.15, time spent leaning no longer.
* Heel lifts are traced first; a change for them gets its own mark.

### Results on half 0
| | width, cm | time leaning, % | feet, cm | matched | false swings | knee pops |
|---|---|---|---|---|---|---|
| people | 27.0 | 20.8 | | | | |
| calm | 20.1 | 22.3 | 19.25 | 0.777 | 2.77 | 0.92 |
| stance 0.15 / with settle 0.6 | 22.5 / 22.5 | 25.1 / 24.9 | 19.49 / 19.44 | 0.781 / 0.781 | 3.10 / 3.10 | 1.25 / 1.25 |
| stance 0.17 / with settle 0.6 | 23.8 / 25.4 | 25.3 / 25.3 | 19.55 / 19.35 | 0.775 / 0.778 | 3.23 / 3.23 | 1.12 / 1.12 |
| **stance 0.17, settle 0.8** | **27.4** | 25.9 | 18.62 | 0.779 | 3.10 | 1.06 |

The width is solved, the time spent leaning gets longer: **misses that mark, so Round 12 alone does not ship.** Heel lifts: 294 traced, 85 % on a planted foot at the end of its reach (leg 98 % straight, median), 65 % of those while the other foot swings. The body hangs behind its own step, which is also what leaning is.

## Round 13, set before any result: step before hanging
On top of stance 0.17 / settle 0.8. One batch on half 0: the wide landing only when nearly stopped (`stance_fast` 0.5); a step sooner when the capture point leaves the feet (`xcom_margin` 0.03), also for shorter steps (`min_step` 0.12); a shorter reach (`reach` 1.0). Alone and together.
* **Pass, against calm:** width within 3 cm of the person's, time leaning no longer than calm's, heel lifts not up, and Round 12's no-harm limits. The passing setting with the least leaning is reported on half 1 and on S's takes, where the same must hold.
* No second batch. If none passes, the wider stance is offered to S as a switch.

### Results: passes on people, misses on S; then fails in the mirror replays
`wide` = calm + stance 0.17, settle 0.8, stance_fast 0.5, min_step 0.12: the only setting of the batch to pass on half 0 (width 27.7, leaning 20.5 %, heel lifts 6.8).

| | width, cm | leaning, % | heel lifts/min | feet, cm | matched | false swings | small steps/min |
|---|---|---|---|---|---|---|---|
| half 1: person | 30.4 | 20.7 | 4.7 | | | | 14.5 |
| half 1: calm / wide | 19.8 / 27.6 | 22.3 / 21.1 | 11.8 / 11.0 | 20.43 / 19.24 | 0.815 / 0.806 | 3.14 / 3.07 | 5.5 / 13.9 |
| S, trackers | 28.1 | 10.2 | 4.2 | | | | 12.4 |
| S: calm / wide | 20.2 / 25.7 | 9.1 / 7.4 | 2.9 / 3.1 | 14.76 / 14.06 | - | 1.32 / 0.79 | 11.6 / 19.0 |
| mirror sessions: calm / wide | 19.1 / 27.5 | 23.9 / 26.7 | 23.8 / 26.4 | | | | 12.5 / 31.2 |

Heel lifts on S's takes are up by 0.3 a minute, so it misses there. The mirror sessions were not part of the marks and show the real problem: small steps 12 to 31 a minute, which is the fidgeting S named. Not shown to S in this form.

## Round 14, set before any result: one step out, not many
The step out at rest must be worth it (`settle_min`: the foot has at least this far to go) and wait longer (`settle_time`). One batch on half 0 and the mirror sessions: settle_min 0.08 with settle_time 0.35 and 0.8, each with min_step 0.12 and 0.20.
* **Pass, against calm:** mirror sessions: small steps at most 16 a minute, leaning no longer (+1 point), width at least 24 cm. Half 0, then half 1 and S's takes: width within 3 cm of the person's, S's feet and everyone's feet no worse, false swings +0.5, matched -0.03, knee pops +0.15.
* No second batch. A pass becomes `VRHP_FEET=wide` for S to judge; calm stays the default until then.

### Results: fail, all four
Mirror sessions, small steps a minute (max 16): 31.8, 30.5, 27.1, 26.9; leaning 25.9 to 31.2 % (max 24.9). So the step out at rest is not what makes them.
Traced (`why2`): of 278 wide swings under 12 cm, 89 % start with the foot already within 8 cm of the spot it goes to; for calm 78 % of 94. The error of a planted foot is measured from the network's foot, not from the widened spot it was put on, so it is lifted again and set down in place.

## Round 15, set before any result: do not lift a foot that has nowhere to go
A repair of that fault, one setting, nothing to choose: the error is measured from the widened spot, and a step that would move the foot less than 8 cm (`min_go`) does not start unless the leg is out of reach or the foot must turn. `wide` = Round 13's setting plus this; `calm+go` = calm plus the second half only, to see it alone.
* **Pass:** the same marks as Round 14. Fail: no wider stance tonight.

### Results: the fault is repaired, three marks missed narrowly
| | calm | wide | person | mark |
|---|---|---|---|---|
| mirror sessions: small steps/min | 12.5 | 16.0 | | 16 |
| mirror sessions: leaning, % / width, cm | 23.9 / 19.1 | 22.9 / 27.5 | | 24.9 / 24 |
| half 0: width / leaning | 20.1 / 22.3 | 27.7 / 19.7 | 27.0 / 20.8 | 3 cm |
| half 0: feet, cm / matched | 19.25 / 0.777 | 18.39 / 0.777 | | no worse / -0.03 |
| half 0: false swings / knee pops per min | 2.77 / 0.92 | **3.30 / 1.12** | | +0.5 / +0.15 |
| half 1: width / leaning | 19.8 / 22.3 | **27.2** / 20.7 | 30.4 / 20.7 | 3 cm |
| half 1: feet / matched | 20.43 / 0.815 | 19.12 / 0.814 | | |
| half 1: false swings / knee pops | 3.14 / 1.18 | 3.14 / 1.05 | | |
| S: width / leaning | 20.2 / 9.1 | 25.9 / 6.8 | 28.1 / 10.2 | 3 cm |
| S: feet / false swings / small steps | 14.76 / 1.32 / 11.6 | 13.86 / 0.66 / 15.1 | - / - / 12.4 | |

Missed: false swings on half 0 by 0.03 a minute, knee pops there by 0.05, width on half 1 by 0.2 cm. By the rule above that is a fail.
**Departure from the rule, on purpose:** it is still offered to S as `VRHP_FEET=wide`, with the misses told, because his eye decides and the misses are a few events in 15 minutes. It is not the default. `min_go` alone (calm + go) takes calm's small steps from 12.5 to 9.0 a minute in the mirror sessions.
Mirror test 36/36 with `VRHP_FEET=wide`; not seen in a headset.
Open: heel lifts stay two to four times a person's in walking (planted leg at full stretch while the other foot swings); the network's hips follow a sideways lean less than S's do (0.66 against 0.80).

## Diagnosis: a lifted back heel is a late foot, not a wrong hip (2026-12-29)
107 heel lifts of a planted foot, half 0, `wide`, against the person in the same frame (cm, 25 / 50 / 75 %):

| | 25 % | median | 75 % |
|---|---|---|---|
| hips too high | -2.0 | 0.6 | 1.8 |
| hips too far toward the foot | -4.0 | -1.5 | 2.5 |
| foot too far from the hips, same direction | -2.8 | 6.4 | 27.7 |
| foot away from the real foot | 9.1 | 19.3 | 33.6 |

The person's ankle rises too in many of these (2.0 cm median, ours 4.5). So a hip shift of a few cm was **not built**: it would hide a late step. Nor does the sideways lean ask for it in general: the hips follow 0.71 of it in people on half 1 and 0.64 on half 0, `wide` 0.65 and 0.71; only S's own takes show a gap (0.80 against 0.72, 7 minutes).
A shorter reach before stepping was tried in Round 13 and gave more lifts. What is left is knowing the step earlier, which Round 7 could not learn from the present data.
