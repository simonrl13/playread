# Action tapping (milestone 3 reference, g1, one arena)

30 Unifacisa half-court possessions of g1, drawn at random and fixed before tapping (10 to tune
the detectors, 20 to test them; you don't see which is which). Each clip is the possession
plus 2 s before and after, plain video at half speed: no rings, letters, arrows or detector
output. Only "clock was stopped, cut" appears where dead time was taken out. About 1.5–2 min
per possession, 45–60 min in all; stop and come back any time.

Start it (the same command resumes):

```
uv run --no-sync python scripts/tap_actions.py tap --dir data/interim/cv/Yft3KKokLs4 --game-id g1
```

Fresh test set (20 possessions of games A and B, 2026-12-29), same keys and rules:

```
uv run --no-sync python scripts/tap_actions.py tap --dir data/interim/cv/m3_fresh --game-id m3_fresh
```

Open the link it prints. Press a key **at the moment** of each action by the attacking team
(Unifacisa, in white), anywhere in the clip including the 2 s before and after. Enter saves
and moves on.

| key | action | tap at the moment … |
|---|---|---|
| `P` | pick-and-roll (any ball screen: roll, pop, slip that still makes contact) | the ball handler passes the screener (closest, shoulder to shoulder) |
| `O` | off-ball screen (down, flare, pin-down, back, cross, stagger: one tap per screen) | the player coming off it passes the screener |
| `H` | handoff (also a dribble handoff) | the ball changes hands |
| `C` | cut (backdoor, basket cut, flash into open space) | the first hard step of the cut |
| `I` | isolation (others spaced away, one-on-one, no screen coming) | the first attacking dribble of the one-on-one |

Examples: **P**: the centre steps up at the top, the guard drives right off his hip; tap as the
guard passes the centre. **O**: a down screen frees the shooter coming up to the wing; tap as
the shooter passes the screener. **C**: the wing goes backdoor when his defender overplays; tap
on his first step to the basket.

Rules:
- One key per action. A screen used twice (re-screen) is two taps. A handoff where the giver
  then screens again is `H`, plus `P` if the receiver later drives past him again.
- Running around a screen is `O`, not `C`. Sprints back in transition are not cuts.
- A ball screen is `P` whatever the defence does: a switch is still `P`. If the switch is then
  attacked one-on-one, add `I` at the first attacking dribble. A screen the ball handler turns
  down (never passes the screener), or a ghost screen with no contact, is not `P`; a screener
  who then runs hard to the basket is `C`.
- `H` is hand to hand, or a flip from about arm's length as the two pass each other; a normal
  pass is never tapped.
- `C` counts whether or not the cutter gets the ball; a slow drift to a new spot is not a cut.
- A transition possession with none of the five actions is `N`; actions inside it are tapped.
- Unsure whether something happened: tap it if you think it more likely than not, else skip.
- Nothing at all in the possession: `N`, then Enter. Keep these; they count.
- Space pauses and plays, the arrows step, `R` plays again, `Z` removes your last tap. You may
  pause and step to the exact moment before tapping; it is never required.

**Why these moments.** The screen detectors (`plays/screens.py`, `plays/candidates.py`) put a
screen at the frame where the player using it is closest to the screener. On clean NBA
tracking (461 screens, 2 games) that moment is sharp: the two stay within 0.5 m of their
closest distance for a median 0.7 s (90% under 1.4 s on ball, 1.7 s off ball). First contact
between the screener and the defender comes a median 0.5 s earlier but 1.5 s or more earlier in
1 of 10, so tapping at contact would miss the 1 s window on definition alone. Handoff, cut and
isolation have no detector yet: the moments above are fixed now and their detectors will be
built to report them (handoff: the frame the holder changes between two attackers; cut: the
start of the run; isolation: the start of the holder's drive). Reaction time is handled in the
scoring, not by you: a constant time shift per action type may be tuned on the 10 tuning
possessions (docs/RESULTS.md, pre-registration).

Numbers afterwards: `uv run --no-sync python scripts/tap_actions.py score ...` (see the script).
