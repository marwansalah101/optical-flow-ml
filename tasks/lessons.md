# Lessons

## 2026-12-10: Match the size of the solution to the project, not to "production quality"
- What happened: I delivered a 1,333-line package (7 modules, CLI, notebook generator, CSV export, synthetic data,
  many metrics). The user wanted something ~10x smaller: "simplify it to the max".
- Rule: for course / demo ML projects, start with ONE short script that covers each required block once,
  in the simplest form that works. Add modules, CLIs, configs and extra evaluation only when asked.
- Rule: when asking clarifying questions up front, also ask about the expected size or complexity of the code
  (e.g. "single short script vs. structured package").
- Rule: the Colab path should be "upload one file, run one command", with no packaging steps.
