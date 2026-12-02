# Snap Vanish

Snap your fingers on camera and you turn to dust. With several people in view,
only the one who snapped disappears.

## Setup (once)

```bash
./setup.sh
```

This creates `.venv`, installs MediaPipe, OpenCV and NumPy, and downloads two
Google MediaPipe models into `models/`.

## Run

```bash
./run.sh
```

macOS will ask to let your terminal use the camera. Allow it. If you had to
change it in System Settings, restart the terminal.

1. Press **B** and leave the frame within 5 seconds. Stay out until the
   terminal says the background is saved. The video window shows no text;
   status messages appear in the terminal.
2. Walk back in, showing at least your head and shoulders.
3. Movie style: raise your hand beside your face with the **back of your hand**
   to the camera, index and middle fingers up. Press your thumb to your middle
   finger and snap. Keep your **index finger up** and let the middle finger drop
   all the way. A palm or side view works too.

| Key | Action |
| --- | --- |
| B | Capture the background (again) |
| R | Bring everyone back |
| Space | Test the effect without snapping |
| D | Show hand points, snap values and person numbers |
| S | Save the camera view, background, result and masks to `captures/` |
| Q / Esc | Quit |

Options: `./run.sh --camera 1`, `./run.sh --people 1` (faster for one person).

## How it works

| File | Job |
| --- | --- |
| `gesture.py` | Detects thumb + middle finger touching, then the finger landing on the palm |
| `tracking.py` | Keeps each person's identity and matches the snapping hand to a body |
| `effects.py` | Replaces the person with the saved background and animates the dust |
| `main.py` | Camera loop, MediaPipe models, keys and on-screen text |

Detection is visual only. The microphone is not used.

## For a clean result

- Keep the camera completely still. If it moves, press B again.
- Use steady, even light. Shadows and reflections stay visible.
- Wear clothes that stand out from the background.
- Things you hold or sit on may not be erased with you.

## Troubleshooting

- **Space works but snapping doesn't:** press **D**. Pressing the fingers
  together should show `gap` below 0.35. After the snap, `gap` should be above
  0.55 and `reach` below 1.20. Adjust the constants at the top of `gesture.py`.
  Hold the "ready" pose for a moment before snapping.
- **Movie style doesn't work:** press **D**. Before the snap, `reach` and
  `index` should both be 1.45 or more. After it, `reach` should be 1.20 or less
  while `index` stays 1.45 or more. Adjust `RAISED_MIN`, `INDEX_UP_MIN` or
  `LANDED_MAX` in `gesture.py`.
- **It triggers by accident:** lower `TOUCH_MAX` or `LANDED_MAX`. Quickly folding
  only the middle finger counts as a movie-style snap.
- **An outline is left behind:** raise `EDGE_GROW` in `effects.py`.
- **Too much around you dissolves:** raise `DIFF_THRESHOLD` or lower
  `SEARCH_GROW` in `effects.py`.
- **The dissolve is too fast or slow:** change `DISSOLVE_SECONDS` in `effects.py`.
- **You reappear after moving:** tracking lost you and treated you as a new
  person. Move more slowly, or snap again.
- **Someone new is invisible:** they stepped where a vanished person was. Press R.

## Tests

```bash
python3 -m unittest test_logic -v
```
