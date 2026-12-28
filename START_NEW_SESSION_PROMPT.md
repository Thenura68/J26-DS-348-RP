This is a new session for my research project. My previous Claude Code chat was deleted, so you
have no history. Rebuild your context from the repo before doing anything else.

Read, in this order:
1. CLAUDE.md (repo root): team project and rules.
2. src/snn_depression/c3_adapter/CLAUDE.md: my component guide and the decisions that are fixed.
3. src/snn_depression/c3_adapter/PROGRESS.md: the full memory of Milestones 1–2, the frontend,
   PP1, prepared viva answers and open items.
4. src/snn_depression/c3_adapter/reports/ (M1_report.md, M1_manual_testing_guide.md,
   M2_report.md): skim the headings now; read sections only when you need the detail.
5. The actual code: src/snn_depression/c3_adapter/*.py, configs/c3_adapter.yaml,
   scripts/c3_*.py, tests/c3/, Frontend/components/c3_adapter/, src/snn_depression/common/contracts.py,
   docs/interface_contract.md and docs/decision_log.md.

Then check the real state. This is read-only: do not edit, create or delete any file.
- git branch --show-current, git status, git log --oneline -15
- pytest tests/c3 and pytest (PROGRESS.md says 54 and 69 passed)
- python scripts/c3_toy_train.py (PROGRESS.md says test accuracy ≈ 0.79 with data seed 0 and
  training seed 42; small differences are fine)

Then reply, in simple English, with:
a) a short summary (10–15 lines) of my component and what is done,
b) every mismatch between PROGRESS.md / CLAUDE.md and the real code or results (missing files,
   uncommitted or unpushed work, failing tests, different numbers, frontend state),
c) the open items from PROGRESS.md section 9, and what you suggest I do first.

Do not start Milestone 3 or change any code until I say so. From now on, after each finished
step, update PROGRESS.md and suggest a commit message starting with "c3:".
