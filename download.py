from huggingface_hub import snapshot_download
import urllib3

print("Downloading model files...")
try:
    snapshot_download(
        repo_id="drmhse/nano-edge-tts-standalone",
        local_dir=".",
        allow_patterns=["nano_*.py", "config.json", "nano-tts.safetensors", "frontend/*"],
        force_download=True,  # Overwrites incomplete files
        max_workers=1         # Prevents your router/firewall from closing multi-threaded connections
    )
    print("Download complete!")
except Exception as e:
    print(f"\nDownload failed with error: {e}")
