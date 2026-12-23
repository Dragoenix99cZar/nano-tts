import sys
import os
import argparse
import time
import soundfile as sf
import torch
from nano_tts import load

def parse_args():
    parser = argparse.ArgumentParser(description="Batch process a text file to speech using GPU acceleration.")
    parser.add_argument("input_file", type=str, help="Path to the input .txt file containing your script/text.")
    parser.add_argument("--voice", type=str, default="af_heart", help="Voice ID key (e.g., af_heart, am_adam, bf_emma). Default: af_heart")
    parser.add_argument("--out", type=str, default="output.wav", help="Filename for the compiled audio output. Default: output.wav")
    return parser.parse_args()

def main():
    args = parse_args()

    # 1. Validate file input
    if not os.path.exists(args.input_file):
        print(f"Error: The file '{args.input_file}' does not exist.")
        sys.exit(1)

    with open(args.input_file, "r", encoding="utf-8") as f:
        text_content = f.read().strip()

    if not text_content:
        print("Error: The provided input file is empty.")
        sys.exit(1)

    # 2. Configure RTX 5070 Ti Hardware
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device status: {device.upper()}")
    if device == "cuda":
        print(f"Hardware asset: {torch.cuda.get_device_name(0)}")

    # 3. Initialize pipeline into VRAM
    print("Loading model weights...")
    tts = load(device=device)

    # 4. Synthesize text block
    print(f"\nProcessing '{args.input_file}' using voice profile [{args.voice}]...")
    start_time = time.perf_counter()

    try:
        audio = tts(text_content, voice=args.voice)
        elapsed = time.perf_counter() - start_time

        # 5. Save track metrics
        sample_rate = 24000
        audio_duration = len(audio) / sample_rate
        speed_factor = audio_duration / elapsed if elapsed > 0 else 0

        sf.write(args.out, audio, sample_rate)
        print(f"Success! Saved to '{args.out}'")
        print(f"Metrics: {audio_duration:.2f}s of audio generated in {elapsed:.3f}s ({speed_factor:.1f}x real-time speed factor)")

    except Exception as e:
        print(f"Synthesis failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # Forces windows consoles to properly handle UTF-8 symbols natively
    os.environ["PYTHONUTF8"] = "1"
    main()


# # Example 1: Use the default voice (af_heart)
# python process_file.py story.txt
#
# # Example 2: Specify an American Male voice and custom output filename
# python process_file.py story.txt --voice am_adam --out male_reading.wav
#
# # Example 3: Specify a British Female voice
# python process_file.py story.txt --voice bf_emma --out uk_reading.wav
