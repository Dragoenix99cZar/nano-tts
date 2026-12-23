# Experimenting With NanoTTS


[NanoTTS](https://huggingface.co/drmhse/nano-edge-tts-standalone)

```
https://pytorch.org/get-started/locally/
```

```bash
pip3 install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu134
```

cmds:

```bash
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu134
```

# Create the virtual environment named 'env'
```bash
python -m venv env
```

# Activate the environment
```bash
.\.venv\Scripts\Activate.ps1
```

```bash
$env:PYTHONUTF8=1
```

```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

```bash
python .\process_file.py .\sample_text.txt --voice af_heart --out cindrella.wav
```

```bash
python .\process_file.py .\sample_text.txt --voice am_fenrir --out cindrella.wav
```

```bash
python .\process_multi_voice.py .\multi_speaker.txt --out podcast_test.wav
```

```bash
python .\batch_gpu.py
```

```bash
python nano_tts.py "Warning, You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads." --voice af_heart --out offline_test2.wav
```

```json
voices_to_test = {
    "US_Female_Heart": "af_heart",
    "US_Female_Bella": "af_bella",
    "US_Male_Adam"   : "am_adam",
    "UK_Female_Emma" : "bf_emma",
    "UK_Male_George" : "bm_george",
    "US_Male_Fenrir" : "am_fenrir",
    "US_Male_Michael": "am_michael"
}
```

```python
text_sample = (
    "Testing the hardware-accelerated audio synthesis pipelines. "
    "Processing sequential voice structures directly inside the graphics card compute cores."
)
```
---
### Voice Samples
|        Sample         |   voice_id   |                                         Audio sample                                            |
| :-------------------: | :----------: | :---------------------------------------------------------------------------------------------: |
| **UK_Female_Default** | `af_heart`   | [![Listen to Demo](https://shields.io▶_Listen_to_Audio-blue)](./matrix_US_Female_Default.wav)   |
| **US_Female_Alloy**   | `af_alloy`   | [![Listen to Demo](https://shields.io▶_Listen_to_Audio-blue)](matrix_US_Female_Alloy.wav)       |
| **UK_Female_Bella**   | `af_bella`   | [![Listen to Demo](https://shields.io▶_Listen_to_Audio-blue)](matrix_US_Female_Bella.wav)       |
| **UK_Female_Emma**    | `bf_emma"`   | [![Listen to Demo](https://shields.io▶_Listen_to_Audio-blue)](matrix_UK_Female_Emma.wav)        |
| **US_Female_Heart**   | `af_heart`   | [![Listen to Demo](https://shields.io▶_Listen_to_Audio-blue)](matrix_US_Female_Heart.wav)       |
| **UK_Male_George**    | `bm_george`  | [![Listen to Demo](https://shields.io▶_Listen_to_Audio-blue)](matrix_UK_Male_George.wav)        |
| **US_Male_Adam**      | `am_adam"`   | [![Listen to Demo](https://shields.io▶_Listen_to_Audio-blue)](matrix_US_Male_Adam.wav)          |
| **US_Male_Fenrir**    | `am_fenrir`  | [![Listen to Demo](https://shields.io▶_Listen_to_Audio-blue)](matrix_US_Male_Fenrir.wav)        |
| **US_Male_Michael**   | `am_michael` | [![Listen to Demo](https://shields.io▶_Listen_to_Audio-blue)](matrix_US_Male_Michael.wav)       |


---