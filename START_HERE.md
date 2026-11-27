# Start here for the course branch

Use the [classmate handover](docs/COURSE_HANDOFF.md), [research record](docs/COURSE_RESEARCH.md)
and [README](README.md) for the current course workflow.

Tests: `uv run pytest -m "not slow"` runs the project suite (`tests/`). The course tests are not part
of that default run, because `pyproject.toml` is a frozen Study 2 source (D-100) and `testpaths` must
not change. Run them with `uv run pytest course/regularisation`.

The original archive guide follows.

# START HERE — AATC kit v2 (plný autopilot)

Codex prejde celý projekt sám: dáta → simulátor → stratégie → modely → zmrazenie protokolu →
walk-forward → evaluácia → report. Ty spravíš 4 kroky a potom zasiahneš len vtedy, keď sa Codex
zastaví s `⛔ BLOCKED`.

## 1. Nový priečinok

Rozbaľ kit do **nového prázdneho priečinka bez medzier v ceste**, napríklad
`C:\_Programming\_GitHub\aatc`. Starý repozitár nechaj tak, ako je; tento ho nahrádza.

Na GitHube si môžeš vytvoriť **nový prázdny** repozitár (bez README, bez .gitignore) a skopírovať jeho
URL. Je to voliteľné: bez neho Codex pracuje lokálne.

## 2. Setup (PowerShell v tom priečinku)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Skript skontroluje git a uv, nastaví tvoje meno a e-mail pre commity (ak chýbajú), nainštaluje
prostredie, spustí rovnaké kontroly, aké bude používať Codex, vytvorí git repozitár s prvým commitom
a voliteľne ho pošle na GitHub. Ak čokoľvek zlyhá, skončí s chybou. Vtedy mi pošli výstup.

## 3. Codex vo VS Code

1. **File → Open Folder** → tento priečinok.
2. V Codexe nastav režim **Agent (full access)**. Codex tak môže commitovať, sťahovať dáta a spúšťať
   testy bez prerušení.
3. Ak sa aj tak pýta na povolenia, pridaj do `%USERPROFILE%\.codex\config.toml` tieto riadky a reštartuj VS Code:
   ```toml
   sandbox_mode = "danger-full-access"
   approval_policy = "never"
   ```
   Po skončení projektu tieto dva riadky zmaž.

**Riziko, ktoré berieš na vedomie:** v tomto režime Codex beží s tvojimi právami bez sandboxu.
AGENTS.md mu zakazuje pracovať mimo priečinka projektu a používať internet na niečo iné než balíčky
a dáta. Je to však pravidlo pre agenta, nie technická zábrana. Nenechávaj v tomto priečinku žiadne heslá ani kľúče.

## 4. Hlavný prompt (nové vlákno v Codexe)

```text
FULL AUTOPILOT.

Read AGENTS.md, HANDOVER.md, docs/TASKS.md, docs/PROTOCOL.md, docs/TEST_PLAN.md and docs/DECISIONS.md.
Then execute the tasks in docs/TASKS.md in order, starting with the first task that HANDOVER.md does not
mark as done, exactly as AGENTS.md "Operating mode: full autopilot" describes: plan file, implementation,
acceptance checks, self-review, commit, HANDOVER update, push if a remote exists — then immediately the
next task. Do not ask me for confirmation between tasks. Stop only on a hard stop from AGENTS.md; then
write the ⛔ BLOCKED section at the top of HANDOVER.md, commit it, and summarize.
If this thread ends before the project is complete, I will paste this same prompt into a new thread;
keep HANDOVER.md current enough for that.
```

## Počas behu

- **Kde vidíš postup:** v `HANDOVER.md` (tabuľka úloh) a v `git log --oneline`.
- **Keď vlákno skončí skôr, než je projekt hotový:** otvor nové vlákno a vlož **ten istý** prompt.
  Codex pokračuje podľa HANDOVER.md.
- **Keď HANDOVER.md začína `⛔ BLOCKED`:** pošli mi ten blok. Po vyriešení vlož do nového vlákna ten
  istý prompt a pridaj jednu vetu, napríklad `The blocker is resolved: <čo sa urobilo>.`
- **Počítač nech nezaspí:** walk-forward môže bežať niekoľko hodín.

## Na konci (pred prezentáciou)

Prečítaj si všetky záznamy `[auto]` v `docs/DECISIONS.md` (rozhodnutia, ktoré Codex urobil sám),
`results/final/` a `notebooks/report.ipynb`. `docs/LLM_USE.md` je podklad pre povinnú deklaráciu
použitia LLM.
