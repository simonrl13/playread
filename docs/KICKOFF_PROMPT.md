# First prompt to paste into Claude Code

Open the repo folder in a terminal, run `claude`, and paste:

---

Read CLAUDE.md, docs/ROADMAP.md and SECURITY.md fully. Then:

1. Ask me the open questions in CLAUDE.md (GPU, which games) before anything that depends on them.
2. Set up Phase 0 only: uv project (pyproject already exists — adjust it if needed), ruff,
   pytest, pre-commit and a GitHub Actions workflow running lint + tests.
3. Implement `court/` (CourtSpec for FIBA and NBA in meters + draw_court), `data/schema.py`,
   and `data/sportvu.py` that loads one game from the raw .7z files of
   linouk23/NBA-Player-Movements (download into data/raw/, no trust_remote_code loaders).
4. Write `scripts/animate_possession.py` and generate one top-down animation so I can check it.
5. Add tests for the schema validation and the feet→meters / origin conversion.

Work in small commits. Stop at the end of Phase 0, show me the animation, and summarize what's
done vs. the "done when" criteria before starting Phase 1.
