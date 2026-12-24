# Use from Python
<!-- agent-hint
covers: the public names of the package and how to read detection scores
source: ovos_ww_plugin_efficientword/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: docs/wake-words.md
-->

Use the engine without the listener to test recordings and to choose a `threshold`.

## Read the scores of a recording

This script prints the highest score that a recording gets. Put your own paths in it:

```python
import numpy as np
from ovos_ww_plugin_efficientword import EfficientWordHotwordPlugin, read_wav

engine = EfficientWordHotwordPlugin("hey computer", {"samples": "~/wakewords/hey_computer"})
silence = np.zeros(16000, dtype=np.float32)
audio = np.concatenate([silence, read_wav("test.wav"), silence])
pcm = (audio * 32767).astype(np.int16).tobytes()

hop_bytes = engine.hop_samples * 2
best = 0.0
for i in range(0, len(pcm), hop_bytes):
    engine.update(pcm[i:i + hop_bytes])
    best = max(best, engine.last_score)
print(f"{best:.3f}")
```

1. Run the script on recordings that hold the wake word.
2. Run it on recordings of other speech from the same room.
3. Set `threshold` between the two groups of scores.

## The engine

The class is `EfficientWordHotwordPlugin(key_phrase, config)`. The `config` dictionary takes the keys of the [README](../README.md). When `config` is empty or absent, the base class reads the `hotwords` entry of `mycroft.conf` with the name `key_phrase`. The default `key_phrase` is `hey mycroft`, which has no bundled reference, so give a name.

| Member | Effect |
|---|---|
| `update(chunk)` | Takes 16 kHz, 16-bit, mono PCM bytes, in chunks of any number of samples. |
| `found_wake_word()` | Returns `True` one time after a detection. |
| `reset()` | Clears the buffered audio and a detection that you did not read. It does not restart the relaxation time. |
| `last_score` | The score of the latest window. It is `0.0` before the first score. |
| `references` | The reference embeddings, one row for each reference. |

## Helper functions

| Function | Effect |
|---|---|
| `bundled_wakewords()` | Returns the names of the bundled references, in alphabetical order. |
| `read_wav(path)` | Reads a 16-bit PCM WAV file as mono float32 audio at 16 kHz. |

---
[← Prev](wake-words.md) · [Home](index.md)
