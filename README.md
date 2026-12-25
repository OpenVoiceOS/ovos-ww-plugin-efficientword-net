# ovos-ww-plugin-efficientword-net
<!-- agent-hint
covers: install, configuration keys and a Python example of the EfficientWord-Net wake word plugin
source: ovos_ww_plugin_efficientword/__init__.py, pyproject.toml, test/test_e2e.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) wake word plugin runs [EfficientWord-Net](https://github.com/Ant-Brain/EfficientWord-Net), a few-shot hotword detector. You give it 4 or more recordings of a wake word, and it detects that word. It needs no training.

The plugin compares the last 1.5 s of audio with reference embeddings of the wake word. It has 7 bundled references, or it makes references from your recordings.

## Install

```bash
uv pip install --prerelease=allow ovos-ww-plugin-efficientword-net
```

Use `--prerelease=allow` because each release of the plugin on PyPI is a prerelease. Run the command in the environment that runs OpenVoiceOS, then restart OpenVoiceOS.

The package contains the quantized EfficientWord-Net model (22 MB) and the references. The plugin needs no internet connection. It has no language setting.

## Configuration

Add these blocks to `mycroft.conf`. This example uses the bundled reference `computer`:

```json
{
  "listener": {
    "wake_word": "computer"
  },
  "hotwords": {
    "computer": {
      "module": "ovos-ww-plugin-efficientword-net",
      "listen": true
    }
  }
}
```

The bundled references are `alexa`, `balloon`, `computer`, `lights_off`, `lights_on`, `mobile` and `mycroft`.

To use your own wake word, put 4 or more WAV recordings of it in a folder. Set `samples` to that folder:

```json
{
  "listener": {
    "wake_word": "hey_computer"
  },
  "hotwords": {
    "hey_computer": {
      "module": "ovos-ww-plugin-efficientword-net",
      "samples": "~/wakewords/hey_computer",
      "listen": true
    }
  }
}
```

The listener loads a hotword entry that has `"active": true`. Without an `active` key, it loads only the entries that `listener.wake_word` and `listener.stand_up_word` name. A prerelease of `ovos-dinkum-listener` also loads the entry that `listener.stop_word` names. With the stable release, set `"active": true` on a stop word.

Give your entry a name that the default `mycroft.conf` does not have. OpenVoiceOS merges an entry with the default entry of the same name, so the default keys stay. For example, the default `hey_mycroft` entry has a `model` URL. This plugin reads `model` as a file path, so it fails to load. The listener then tries the `fallback_ww` engine of that entry.

The plugin reads these keys from the hotword entry:

| Key | Default | Effect |
|---|---|---|
| `wakeword` | the hotword name, with `_` for spaces | Selects a bundled reference. |
| `samples` | none | A folder of WAV recordings, or a list of WAV paths. It overrides `reference_file` and `wakeword`. |
| `reference_file` | none | An EfficientWord-Net `*_ref.json` file. It overrides `wakeword`. |
| `threshold` | `0.7` | The minimum score for a detection. It is more than 0 and less than 1. |
| `hop_seconds` | `0.5` | The audio between two scores, in seconds. Use 1.5 or less. |
| `relaxation_seconds` | `2.0` | The audio after a detection that gives no second detection, in seconds. |
| `model` | the bundled quantized model | The path of an EfficientWord-Net ResNet-50 ArcFace ONNX file. |

## Example

Run this example from a clone of this repository, which contains the recording. It streams one recording of "alexa" through the engine and counts the detections:

```python
import numpy as np
from ovos_ww_plugin_efficientword import EfficientWordHotwordPlugin, read_wav

engine = EfficientWordHotwordPlugin("alexa", {"wakeword": "alexa"})
silence = np.zeros(8000, dtype=np.float32)
audio = np.concatenate([silence, read_wav("test/clips/alexa_human.wav"), silence])
pcm = (audio * 32767).astype(np.int16).tobytes()

detections = 0
for i in range(0, len(pcm), 2048):
    engine.update(pcm[i:i + 2048])
    detections += engine.found_wake_word()
print(detections)
```

The test `test/test_e2e.py` asserts one detection for this audio:

```text
1
```

## Documentation

| Page | What you get there |
|---|---|
| [Wake words](docs/wake-words.md) | Recordings, bundled references, scores, tuning and load errors |
| [Use from Python](docs/python.md) | The engine class, its methods and how to read scores |
| [Wake-word plugins (OVOS technical manual)](https://openvoiceos.github.io/beta-technical-manual/wake-word-plugins/) | How the listener uses hotword entries, and the other wake word plugins |

## Credits

EfficientWord-Net is by ANT-BRaiN, Apache-2.0. The plugin contains its model, its sample references and a numpy version of its inference code. [NOTICE](NOTICE) lists the changes. The filterbank code follows [python_speech_features](https://github.com/jameslyons/python_speech_features), MIT.

Report problems at [the issue tracker](https://github.com/OpenVoiceOS/ovos-ww-plugin-efficientword-net/issues).

## Funding

[![NGI0 Commons Fund](ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund), a fund established by [NLnet](https://nlnet.nl) with financial support from the European Commission's [Next Generation Internet](https://ngi.eu) programme, under the aegis of DG Communications Networks, Content and Technology under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

Apache-2.0. See [LICENSE](LICENSE).
