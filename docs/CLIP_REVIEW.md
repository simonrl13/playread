# Clip review: check ids, ball holder and possessions

One sitting, about 35 minutes: 30 clips of Unifacisa half-court possessions from g1 (one arena),
drawn at random, good and bad ones alike. Nothing to place or draw, only keys to press.

Start it (the same command resumes later):

```
uv run --no-sync python scripts/clip_review.py review --dir data/interim/cv/Yft3KKokLs4 --game-id g1
```

Open the link it prints. Each clip plays at half speed, with a letter and a ring on each
attacker and an orange arrow over the player the program thinks has the ball.

1. **Watch.** Press `J` each time a letter jumps to a different player. A letter that only
   disappears, or changes at a "clock was stopped, cut" mark, is not a jump. `Enter` when done.
2. **Is the white team attacking?** `Y` / `N` / `U` (can't tell).
3. **Do START and END come at the right moments** (within about 2 s)? `Y` both right, `S` start
   wrong, `E` end wrong, `B` both wrong, `U` can't tell.
4. **Three ball checks.** The clip stops: does that player have the ball, or is the ball in the
   air? `Y` / `N` / `U`. Arrow keys step back and forward if the picture is unclear.

`Space` pauses, `R` plays again, `Z` undoes the last answer. A clip is saved when its last
question is answered; a clip left half done starts again.

Numbers afterwards: `uv run --no-sync python scripts/clip_review.py score --game-id g1`
