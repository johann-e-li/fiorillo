#!/usr/bin/env bash
# Session 6 (docs/prompt_session6.md, steps 5, 7, 8 and 9): the only way Jev is called. Run by Johann, by hand, in
# Terminal on the project Mac, one stage at a time, in this order:
#     cd ~/Documents/Research/ed-decision-model
#     bash scripts/run_jev_macos.sh pilot         (40 requests; Claude then checks the cost projection)
#     bash scripts/run_jev_macos.sh validation    (21,441 requests less the pilot's 40; about 36 minutes; then Claude runs choose)
#     bash scripts/run_jev_macos.sh test          (only after jev_choice.json is committed)
# The TypeSafe key is read from the macOS Keychain item eddm-typesafe. Add it once with
#     security add-generic-password -a "$USER" -s eddm-typesafe -w
# which asks for the key and does not show it. The key is passed only to the client's process, in its environment; it is
# never printed or written. caffeinate keeps the Mac awake while a stage runs. A stage that stops resumes where it
# stopped when run again. Nothing is deleted. Nothing from session 6 is published unless TypeSafe says yes (correction 2).
set -euo pipefail
STAGE="${1:-}"
case "$STAGE" in
  pilot|validation|test) ;;
  *) echo "Usage: bash $0 pilot|validation|test"; exit 1 ;;
esac
cd "$HOME/Documents/Research/ed-decision-model"
if ! command -v uv >/dev/null 2>&1 && [ -x "$HOME/.local/bin/uv" ]; then export PATH="$HOME/.local/bin:$PATH"; fi
export PYTHONDONTWRITEBYTECODE=1
if ! security find-generic-password -a "$USER" -s eddm-typesafe >/dev/null 2>&1; then
  echo "Stop: there is no Keychain item eddm-typesafe. Add your TypeSafe key once with:"
  echo '    security add-generic-password -a "$USER" -s eddm-typesafe -w'
  echo "(it asks for the key and does not show it), then run this again."
  exit 1
fi

printf '\n== 1/3 records and questions\n'
uv run python src/eval/jev_run.py check

printf '\n== 2/3 the %s stage (the key is read from the Keychain and not shown)\n' "$STAGE"
TYPESAFE_API_KEY="$(security find-generic-password -a "$USER" -s eddm-typesafe -w)" \
  caffeinate -i uv run python src/eval/jev_run.py run --stage "$STAGE"

printf '\n== 3/3 spend so far\n'
uv run python - <<'PY'
import json
c = json.load(open("results/jev_head_to_head/cost.json", encoding="utf-8"))
t = c["total"]
print(f"Jev spend so far: ${t['dollars']:.4f} of the ${c['cap_dollars']:.2f} cap "
      f"({t['requests']:,} requests, {t['input_tokens']:,} input tokens)")
if "projection_after_pilot" in c:
    print(f"Projection after the pilot for the whole session: ${c['projection_after_pilot']['session_total_dollars']:.4f}")
PY
printf '\nThe %s stage is finished. Tell Claude in the chat; it checks the files and runs the next step.\n' "$STAGE"
