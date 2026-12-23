import soundfile as sf
from nano_tts import load

# Initialize the model
print("Loading nano-edge-tts into memory...")
tts = load()

# Define the sample text to read
text_sample = "Testing the audio synthesis speed and quality of this local voice profile."

# A selection of popular distinct voice profiles
voices_to_test = {
    "US_Female_Heart": "af_heart",
    "US_Female_Bella": "af_bella",
    "US_Male_Adam":    "am_adam",
    "UK_Female_Emma": "bf_emma",
    "UK_Male_George": "bm_george",
    "US_Male_Fenrir": "am_fenrir",
    "US_Male_Michael": "am_michael"
}

print("\n--- Generating Voice Matrix ---")
for name, voice_id in voices_to_test.items():
    try:
        print(f"Generating sample for: {name} ({voice_id})...")
        intext = name.replace('_', ' ') + ' ' + text_sample
        audio = tts(intext, voice=voice_id)

        # Save output
        filename = f"matrix_{name}.wav"
        sf.write(filename, audio, 24000)
    except Exception as e:
        print(f"Could not generate {name}: {e}")

print("\nAll samples generated! Check your folder for 'matrix_*.wav' files.")
