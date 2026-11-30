Model weights are not in the repository. setup.ps1 downloads them here from Hugging Face:

  whisper/    mobiuslabsgmbh/faster-whisper-large-v3-turbo
  ecapa/      speechbrain/spkrec-ecapa-voxceleb
  yamnet/     litert-community/MediaPipe-AudioClassifier-YAMNet
  community/  pyannote/speaker-diarization-community-1 (gated: accept its terms
              and use a Hugging Face read token, see README.md)

Each model is under its own licence, as listed on its Hugging Face page.
Run ".\setup.ps1 -CommunityOnly" to fetch only the gated pyannote model.
