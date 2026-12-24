# ovos-ww-plugin-efficientword-net

An OpenVoiceOS wake word plugin that runs the EfficientWord-Net few-shot hotword detector with `onnxruntime` and `numpy`. The entry point is `ovos-ww-plugin-efficientword-net` in the group `opm.wake_word`.

## Map

| Path | Content |
|---|---|
| `ovos_ww_plugin_efficientword/__init__.py` | `EfficientWordHotwordPlugin`, the config keys, `read_wav`, `bundled_wakewords` |
| `ovos_ww_plugin_efficientword/inference.py` | Log mel features, window fit, ONNX model and score |
| `ovos_ww_plugin_efficientword/models/` | Quantized ResNet-50 ArcFace ONNX model |
| `ovos_ww_plugin_efficientword/references/` | Bundled `*_ref.json` reference embeddings |
| `ovos_ww_plugin_efficientword/version.py` | Version, written by the release workflows |
| `test/` | Unit tests, end-to-end tests and audio clips |
| `docs/` | User documentation and `check_examples.py` |
| `NOTICE` | Origin of the upstream files and the changes to them |

## Commands

`.github/workflows/build_tests.yml` builds the wheel, installs it with the `test` extra and runs `pytest test`. Local equivalent:

```bash
uv venv .venv
uv pip install --python .venv/bin/python --prerelease=allow -e '.[test]'
.venv/bin/pytest test
```

`.github/workflows/lint.yml` runs ruff through the shared `gh-automations` workflow:

```bash
uvx ruff@0.15.22 check .
```

The documentation check needs only the standard library:

```bash
python3 docs/check_examples.py
```

## Rules

- `test/test_plugin.py` asserts the list of bundled references. Change the test when you add or remove a reference.
- `test/test_plugin.py` asserts these limits: `threshold` is more than 0 and less than 1, `samples` holds 4 or more recordings, and `model_type` is `resnet_50_arc`.
- `test/test_plugin.py` asserts one score for each hop, for any chunk size.
- `test/test_inference.py` asserts that `log_fbank` gives the same values as `python_speech_features`.
- `test/test_e2e.py` asserts that OPM finds the entry point and that the real clips give the expected detections.
- `.github/workflows/opm-check.yml` reports if OPM finds the plugin and if its interface is valid. It does not fail on these results, so read the report. `test/test_e2e.py` is the check that fails when OPM does not find the entry point.
- Do not edit `version.py` by hand.
- `docs/check_examples.py` compares the documentation with the source. Run it after a change to a config key, a default, a reference or an error message.
