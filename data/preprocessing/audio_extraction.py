import subprocess
from pathlib import Path
from typing import Optional
import numpy as np
import librosa
import soundfile as sf
from config import settings


class AudioExtractor:
    def __init__(self, sample_rate: int = None):
        self.sample_rate = sample_rate or settings.AUDIO_SAMPLE_RATE

    def extract_audio(self, video_path: str, output_path: Optional[str] = None) -> str:
        if output_path is None:
            output_path = str(Path(video_path).with_suffix(".wav"))

        cmd = [
            "ffmpeg", "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(self.sample_rate),
            "-ac", "1",
            "-y", output_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return output_path

    def load_audio(self, audio_path: str) -> tuple:
        waveform, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        return waveform, sr

    def get_mel_spectrogram(self, waveform: np.ndarray) -> np.ndarray:
        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.sample_rate,
            n_mels=128,
            fmax=8000
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db

    def get_mfcc(self, waveform: np.ndarray, n_mfcc: int = 40) -> np.ndarray:
        mfcc = librosa.feature.mfcc(
            y=waveform,
            sr=self.sample_rate,
            n_mfcc=n_mfcc
        )
        return mfcc

    def extract_audio_features(self, video_path: str) -> dict:
        audio_path = self.extract_audio(video_path)
        waveform, sr = self.load_audio(audio_path)
        mel_spec = self.get_mel_spectrogram(waveform)
        mfcc = self.get_mfcc(waveform)

        return {
            "waveform": waveform,
            "sample_rate": sr,
            "mel_spectrogram": mel_spec,
            "mfcc": mfcc,
            "duration": len(waveform) / sr
        }

    def extract_voice_activity(self, waveform: np.ndarray) -> np.ndarray:
        try:
            import webrtcvad
            vad = webrtcvad.Vad(2)
            frames = []
            for i in range(0, len(waveform), 320):
                chunk = waveform[i:i + 320]
                if len(chunk) < 320:
                    break
                is_speech = vad.is_speech((chunk * 32767).astype(np.int16).tobytes(), self.sample_rate)
                frames.append(is_speech)
            return np.array(frames)
        except ImportError:
            return np.array([])
