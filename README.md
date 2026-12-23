# reader-voices

Offline **ONNX** Russian TTS voice pack built from the **MIT-licensed** Silero `v5_cis_base` model (`LICENSE_CIS`) and the **MIT-licensed** RUAccent stress dictionary (`stress_ru.bin`, ~3.18M word forms).

Converted from TorchScript (`.pt`) to standalone `.onnx` so it runs fast on CPU via ONNX Runtime without PyTorch — designed for [Forzac](https://github.com/Gandalf-Rus/forzac-desktop) and any other offline reader or TTS tool.

> **Why `v5_cis_base`?** Unlike some other Silero Russian checkpoints that carry a non-commercial license, `v5_cis_base` is released under the permissive **MIT License**, making this ONNX pack safe to redistribute and use freely.

## Sources & Credits

- **Silero Models (GitHub):** <https://github.com/snakers4/silero-models> (`v5_cis_base`, MIT / `LICENSE_CIS`)
- **RUAccent Stress Dictionary (Hugging Face):** <https://huggingface.co/ruaccent/accentuator> (MIT)
- **RUAccent (GitHub):** <https://github.com/Den4ikAI/ruaccent>
- **Interactive Demo Space (Hugging Face):** <https://huggingface.co/spaces/NeuroSenko/tts-silero>
  *(Note: the demo Space hosts several Silero Russian models, such as `v3_1_ru` by default and others; this repository specifically exports the MIT-licensed `v5_cis_base` model to `.onnx`.)*

## Release Files (`voices-ru-v1`)

Download the assets from the [latest release (`voices-ru-v1`)](https://github.com/Gandalf-Rus/reader-voices/releases/tag/voices-ru-v1):

| File | Size | Description |
| --- | ---: | --- |
| `model.onnx` | ~103 MB | Silero `v5_cis_base` exported to ONNX opset 17 (all 29 Russian speakers embedded) |
| `stress_ru.bin` | ~9.3 MB | Gzipped UTF-8 stress dictionary (3,179,245 Russian word forms with `+` before the stressed vowel) |
| `manifest.json` | ~2 KB | Symbol vocabulary, `sos_id`/`eos_id`, speaker name → ID map, sample rate (`24000`) |
| `SHA256SUMS.txt` | — | SHA-256 checksums for all release assets |

## How to Use

### With Forzac

Forzac downloads and verifies this pack automatically on first Russian narration.

To install manually (offline):

```bash
mkdir -p ~/.local/share/forzac/voices/ru
cp model.onnx stress_ru.bin manifest.json ~/.local/share/forzac/voices/ru/
```

### Standalone (Python + ONNX Runtime)

`model.onnx` expects three inputs and outputs mono 24 kHz float32 PCM (`audio [1, N]`):

- `input_ids`: `int64 [1, T]` — `[sos_id, *token_ids, eos_id]` using `symbols` from `manifest.json` (`+` marks the stressed vowel, e.g. `прив+ет, м+ир.`)
- `speaker_id`: `int64 [1]` — speaker ID from `manifest.json` (e.g. `57` for `ru_zinaida`)
- `speed`: `float32 [1]` — playback speed multiplier (e.g. `1.0`)

```python
import json
import wave
import numpy as np
import onnxruntime as ort

manifest = json.loads(open("manifest.json", encoding="utf-8").read())
vocab = manifest["symbols"]
text = "прив+ет, +это тест+овая з+апись."
ids = [manifest["sos_id"]] + [vocab[ch] for ch in text if ch in vocab] + [manifest["eos_id"]]

sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
audio = sess.run(
    None,
    {
        "input_ids": np.asarray([ids], dtype=np.int64),
        "speaker_id": np.asarray([manifest["speakers"]["ru_zinaida"]], dtype=np.int64),
        "speed": np.asarray([1.0], dtype=np.float32),
    },
)[0][0]

pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
with wave.open("out.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(manifest["sample_rate"])
    wf.writeframes(pcm16.tobytes())
```

## Voice Samples (All 29 Russian Speakers)

All samples were generated locally from `model.onnx` at `speed = 1.0` (24 kHz mono WAV).
Click **Listen** to open a sample directly in your browser's audio player. *(GitHub strips embedded `<audio>` tags in README files, so direct links are provided.)*

| Speaker | ID | Preset in Forzac | Sample |
| --- | ---: | --- | --- |
| `ru_zinaida` | 57 | Curated (default) | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_zinaida.wav) |
| `ru_miyau` | 33 | Curated | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_miyau.wav) |
| `ru_saida` | 47 | Curated | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_saida.wav) |
| `ru_kermen` | 28 | Curated | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_kermen.wav) |
| `ru_alfia` | 7 | Curated | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_alfia.wav) |
| `ru_safarhuja` | 45 | Curated | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_safarhuja.wav) |
| `ru_igor` | 22 | Curated | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_igor.wav) |
| `ru_aigul` | 1 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_aigul.wav) |
| `ru_albina` | 3 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_albina.wav) |
| `ru_alexandr` | 5 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_alexandr.wav) |
| `ru_alfia2` | 9 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_alfia2.wav) |
| `ru_bogdan` | 12 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_bogdan.wav) |
| `ru_dmitriy` | 14 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_dmitriy.wav) |
| `ru_eduard` | 58 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_eduard.wav) |
| `ru_ekaterina` | 16 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_ekaterina.wav) |
| `ru_gamat` | 20 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_gamat.wav) |
| `ru_karina` | 24 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_karina.wav) |
| `ru_kejilgan` | 26 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_kejilgan.wav) |
| `ru_marat` | 31 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_marat.wav) |
| `ru_nurgul` | 35 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_nurgul.wav) |
| `ru_oksana` | 37 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_oksana.wav) |
| `ru_onaoy` | 39 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_onaoy.wav) |
| `ru_ramilia` | 41 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_ramilia.wav) |
| `ru_roman` | 43 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_roman.wav) |
| `ru_sibday` | 49 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_sibday.wav) |
| `ru_vika` | 18 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_vika.wav) |
| `ru_zara` | 51 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_zara.wav) |
| `ru_zhadyra` | 53 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_zhadyra.wav) |
| `ru_zhazira` | 55 | — | [Listen](https://raw.githubusercontent.com/Gandalf-Rus/reader-voices/main/samples/ru_zhazira.wav) |

## Reproducing the Build

The export scripts used to build `voices-ru-v1` are included in `scripts/`:

```bash
python3 scripts/build-stress-ru.py --out out/stress_ru.bin
python3 scripts/export-silero-cis.py --out out --stress-dict out/stress_ru.bin
```

## License

MIT License — see [LICENSE](LICENSE).
