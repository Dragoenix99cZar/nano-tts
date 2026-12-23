import sys
import os
import argparse
import time
import numpy as np
import soundfile as sf
import torch
from nano_tts import load

def parse_args():
    parser = argparse.ArgumentParser(description="Process a dialog text file with multiple voices using GPU acceleration.")
    parser.add_argument("input_file", type=str, help="Path to the dialog .txt file (Format -> voice_id: text).")
    parser.add_argument("--out", type=str, default="dialogue_mix.wav", help="Filename for the compiled audio output. Default: dialogue_mix.wav")
    return parser.parse_args()

def main():
    args = parse_args()

    if not os.path.exists(args.input_file):
        print(f"Error: The file '{args.input_file}' does not exist.")
        sys.exit(1)

    # 1. Initialize RTX 5070 Ti Hardware Layout
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Hardware Compute Device: {device.upper()}")
    if device == "cuda":
        print(f"Active GPU Asset: {torch.cuda.get_device_name(0)}")

    print("Loading model core architecture...")
    tts = load(device=device)

    # 2. Parse the script file line by line
    audio_segments = []
    sample_rate = 24000

    # Optional: Natural pause duration between speaker transitions (0.3 seconds)
    pause_buffer = np.zeros(int(sample_rate * 0.3), dtype=np.float32)

    print(f"\nParsing dialogue structures from '{args.input_file}'...")
    start_time = time.perf_counter()

    with open(args.input_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):  # Skip empty lines and comments
                continue

            if ":" not in line:
                print(f"Warning: Skipping line {line_num} due to missing 'voice_id:' separator.")
                continue

            # Split the voice ID from the dialogue text
            voice_id, text = line.split(":", 1)
            voice_id = voice_id.strip()
            text = text.strip()

            print(f" -> Processing line with profile [{voice_id}]: \"{text[:40]}...\"")

            try:
                # Generate audio frame array for this line
                segment = tts(text, voice=voice_id)
                audio_segments.append(segment)
                audio_segments.append(pause_buffer)  # Add a tiny natural breathing pause
            except Exception as e:
                print(f"Error processing line {line_num} with voice '{voice_id}': {e}")

    if not audio_segments:
        print("Error: No audio segments were successfully compiled.")
        sys.exit(1)

    # 3. Concatenate all tracks into a single contiguous array
    print("\nMerging audio data stream...")
    final_audio = np.concatenate(audio_segments)
    elapsed = time.perf_counter() - start_time

    # 4. Save file and print structural statistics
    audio_duration = len(final_audio) / sample_rate
    speed_factor = audio_duration / elapsed if elapsed > 0 else 0

    sf.write(args.out, final_audio, sample_rate)
    print(f"\nSuccess! Compiled conversation saved to '{args.out}'")
    print(f"Total metrics: {audio_duration:.2f}s of dialogue compiled in {elapsed:.3f}s ({speed_factor:.1f}x real-time speed factor)")

if __name__ == "__main__":
    os.environ["PYTHONUTF8"] = "1"
    main()


# Usage:
# python process_multi_voice.py multi_script.txt --out podcast_test.wav
