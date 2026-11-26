import os
from huggingface_hub import snapshot_download, login

def download_model(repo_id):
    print(f"⬇️ Downloading {repo_id}...")
    try:
        # Download to default cache
        path = snapshot_download(
            repo_id=repo_id,
            resume_download=True,
            local_files_only=False
        )
        print(f"✅ Successfully downloaded {repo_id} to {path}")
        return True
    except Exception as e:
        print(f"❌ Failed to download {repo_id}: {e}")
        return False

if __name__ == "__main__":
    # Ensure token is set
    token = os.environ.get("HF_TOKEN")
    if token:
        login(token=token)
    else:
        print("⚠️ Warning: HF_TOKEN not set. Gated models might fail.")

    # Models to download
    models = [
        "meta-llama/Meta-Llama-3-8B-Instruct",
        # "Qwen/Qwen2.5-7B-Instruct" # Uncomment if needed
    ]

    for model in models:
        download_model(model)
