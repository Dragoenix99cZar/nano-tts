import time
import soundfile as sf
import torch
from nano_tts import load

# 1. Force execution on your RTX 5070 Ti
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Initializing hardware acceleration device: {device.upper()}")
if device == "cuda":
    print(f"Active GPU: {torch.cuda.get_device_name(0)}")

# 2. Initialize the model pipeline straight into VRAM
print("\nLoading nano-edge-tts into GPU memory space...")
start_load = time.perf_counter()
tts = load(device=device)
print(f"Model loaded successfully in {time.perf_counter() - start_load:.3f} seconds.")

# 3. Define the evaluation paragraph
text_sample = (
    "Testing the hardware-accelerated audio synthesis pipelines. "
    "Processing sequential voice structures directly inside the graphics card compute cores."
)

# 4. Map the core distinct voice styles
voices_to_test = {
    "US_Female_Default": "af_heart",
    "US_Female_Alloy": "af_alloy",
    "US_Male_Adam": "am_adam",
    "UK_Female_Emma": "bf_emma",
    "UK_Male_George": "bm_george",
    "US_Male_Fenrir": "am_fenrir",
    "US_Male_Michael": "am_michael"
}

print("\n--- Starting GPU Voice Matrix Batch Job ---")
for profile_name, voice_key in voices_to_test.items():
    try:
        print(f"Synthesizing: {profile_name:20} Key: [{voice_key}]...", end="", flush=True)

        # Track speed precisely
        t0 = time.perf_counter()
        audio = tts(text_sample, voice=voice_key)
        duration = time.perf_counter() - t0

        # Calculate sample output characteristics
        sample_rate = 24000
        audio_len_seconds = len(audio) / sample_rate
        speed_ratio = audio_len_seconds / duration if duration > 0 else 0

        # Save output track
        filename = f"matrix_{profile_name}.wav"
        sf.write(filename, audio, sample_rate)

        print(f" Done! {audio_len_seconds:.2f}s audio generated in {duration:.3f}s ({speed_ratio:.1f}x real-time factor)")

    except Exception as e:
        print(f" Failed! Error logic: {e}")

print("\nBatch synthesis pipeline complete! Check your folder for the 'matrix_*.wav' tracks.")
