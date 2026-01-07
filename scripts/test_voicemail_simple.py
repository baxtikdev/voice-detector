import os
import librosa
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification, pipeline

AUDIO_DIR = "/Users/baxtikdev/Projects/CONNECTA/voice-detector/dataset/test"
MODEL = "jakeBland/wav2vec-vm-finetune"

for file in os.listdir(AUDIO_DIR):
    if not file.lower().endswith((".mp3", ".wav")):
        continue

    path = os.path.join(AUDIO_DIR, file)

    audio, sr = librosa.load(
        path,
        sr=16000,
        mono=True
    )

    clf = pipeline(
        "audio-classification",
        model="jakeBland/wav2vec-vm-finetune",
        device=-1
    )

    result = clf({"raw": audio, "sampling_rate": 16000})
    print(f"{file}: {result}")
