# Wake words
<!-- agent-hint
covers: recordings, bundled references, reference files, scoring, tuning and load errors
source: ovos_ww_plugin_efficientword/__init__.py, ovos_ww_plugin_efficientword/inference.py, ovos_ww_plugin_efficientword/references/
generated: no
verify: python3 docs/check_examples.py
see: docs/python.md
-->

This page tells you how to give the plugin a wake word and how to tune its detection.

## Add your own wake word

This entry adds a second wake word from 4 recordings. `"active": true` makes the listener load it when `listener.wake_word` names another entry:

```json
{
  "hotwords": {
    "hey_computer": {
      "module": "ovos-ww-plugin-efficientword-net",
      "samples": [
        "~/wakewords/1.wav",
        "~/wakewords/2.wav",
        "~/wakewords/3.wav",
        "~/wakewords/4.wav"
      ],
      "listen": true,
      "active": true
    }
  }
}
```

1. Record the wake word at least 4 times, one time in each file. Use the room and the microphone of the device.
2. Save each recording as a 16-bit PCM WAV file. The plugin accepts any sample rate and any number of channels.
3. Cut each file close to the word.
4. Set `samples` to the folder, or to the list of files.
5. Restart OpenVoiceOS.

The plugin reads each `.wav` file of a folder, but not of its subfolders. It computes the references each time it loads.

For each recording, the plugin removes the samples at the start and at the end that are exactly zero. It does not detect silence that contains noise. Then it puts the audio in the center of a 1.5 s window. It keeps only the middle 1.5 s of a longer recording.

## Bundled references

| Reference name | Embeddings |
|---|---|
| `alexa` | 7 |
| `balloon` | 7 |
| `computer` | 7 |
| `lights_off` | 7 |
| `lights_on` | 7 |
| `mobile` | 7 |
| `mycroft` | 7 |

The plugin takes the reference name from the `wakeword` key. Without that key, it uses the hotword name with `_` for spaces. The reference names are English words. The files are the sample references of EfficientWord-Net.

To use the `mycroft` reference, name the entry `mycroft`, or set `"wakeword": "mycroft"` in an entry with another name.

## Use a reference file

Set `reference_file` to a `*_ref.json` file that EfficientWord-Net makes with `python -m eff_word_net.generate_reference`. The file must hold 4 or more `embeddings`. If the file has a `model_type` key, its value must be `resnet_50_arc`.

## How the plugin scores audio

```mermaid
flowchart LR
    A["16 kHz, 16-bit,<br/>mono audio"] --> B["Last 1.5 s,<br/>every hop_seconds"]
    B --> C["64-band<br/>log mel features"]
    C --> D["ResNet-50 ArcFace<br/>embedding"]
    D --> E["Best score against<br/>the references"]
    E --> F{"score >= threshold<br/>and relaxation<br/>time passed?"}
    F -->|yes| G["Detection"]
```

The score is `(cosine similarity + 1) / 2` against the closest reference, so it is between 0 and 1. The model runs on the CPU.

## Tune detection

| Symptom | Change |
|---|---|
| Detections without the wake word | Increase `threshold`. |
| The plugin misses the wake word | Record more samples on the device, or decrease `threshold`. |
| High CPU load | Increase `hop_seconds`, to 1.5 at most. |
| Two detections for one utterance | Increase `relaxation_seconds`. |

Each score runs the model one time, so a larger `hop_seconds` uses less CPU. A `hop_seconds` value of more than 1.5 makes each score fail, and the plugin detects nothing. The plugin counts `relaxation_seconds` in the audio that it receives, not in clock time.

To find a `threshold`, read the scores of your own recordings, as [Use from Python](python.md) shows. Measure on your own audio before you depend on a wake word.

## Load errors

The listener writes `Failed to load hotword` to its log when the plugin raises one of these errors:

| Message contains | Cause |
|---|---|
| `no bundled reference for` | The name has no bundled reference. Set `samples`, `reference_file` or `wakeword`. |
| `samples folder not found` | The `samples` folder does not exist. |
| `EfficientWord-Net needs at least` | `samples` holds fewer than 4 recordings. |
| `only 16-bit PCM WAV is supported` | A recording has another sample width. |
| `expected at least` | The reference file holds fewer than 4 embeddings. |
| `is not supported` | The reference file has a `model_type` other than `resnet_50_arc`. |
| `threshold must be between 0 and 1` | `threshold` is 0 or less, or 1 or more. |
| `EfficientWord-Net model not found` | The `model` path is not a file. A default `model` key in the entry also causes this error. |

## Tested cases

`test/test_e2e.py` runs these cases on real audio:

- The bundled `alexa` reference detects a human recording one time.
- The bundled `alexa` reference gives no detection on the 20 other speech clips.
- References from 4 synthetic recordings detect a fifth recording.
- The same references give no detection on the 20 other speech clips.

These clips are too few to give a false activation rate.

---
[Home](index.md) · [Next →](python.md)
