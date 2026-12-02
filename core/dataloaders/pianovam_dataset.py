from pathlib import Path
from typing import Dict
import pandas as pd
from core.dataloaders.youtube_dataset import Sample, YoutubeDataset


class PianoVAMDataset(YoutubeDataset):

    @staticmethod
    def build_samples_from_dataframe(df: pd.DataFrame, streams: Dict[str, str]):
        stream_dirs = {k: Path(v) for k, v in streams.items()}
        samples = []

        for _, row in df.iterrows():
            vid = str(row["record_time"] if "record_time" in row else row["vid"])
            sample = Sample(
                vid=vid,
                start_time=float(row.get("start_time", 0.0)),
                duration=float(row["duration"]),
                row=row.to_dict(),
            )

            if "midi" in stream_dirs:
                sample.midi_path = str(stream_dirs["midi"] / f"{vid}.mid")
            if "pose" in stream_dirs:
                sample.pose_path = str(stream_dirs["pose"] / f"{vid}.npy")
            if "rgb" in stream_dirs:
                sample.rgb_path = str(stream_dirs["rgb"] / f"{vid}.npy")
            if "flow" in stream_dirs:
                sample.flow_path = str(stream_dirs["flow"] / f"{vid}.npy")
            if "audio" in stream_dirs:
                sample.audio_path = str(stream_dirs["audio"] / f"{vid}.wav")

            samples.append(sample)

        return samples