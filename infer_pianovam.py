import argparse
from pathlib import Path

import numpy as np
import pretty_midi
import torch
from pyhocon import ConfigFactory
from scipy.io import wavfile

from core.models import ModelFactory


def main(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = Path(args.checkpoint)
    config_path = Path(args.config)

    # Load original training configuration
    cfg = ConfigFactory.parse_file(str(config_path))

    # Load model
    model = ModelFactory(cfg).build(device=device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # Load handskeleton
    pose = np.load(args.pose).astype(np.float32)

    assert pose.ndim == 4 and pose.shape[1:] == (2, 42, 1), (
        f"Unexpected pose shape: {pose.shape}"
    )

    fps = cfg.get_float("dataset.fps")
    duration = cfg.get_float("dataset.duration")
    frames_per_window = int(duration * fps)
    # first limit to 18 seconds
    pose = pose[:int(18 * fps)]

    # Output MIDI
    instrument_name = cfg.get_string(
        "dataset.instrument", "Acoustic Grand Piano"
    )
    program = pretty_midi.instrument_name_to_program(
        instrument_name
    )

    result = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=program)

    # Process consecutive windows
    for start_frame in range(0, len(pose), frames_per_window):

        window = pose[
            start_frame:start_frame + frames_per_window
        ]

        actual_frames = len(window)

        # Pad the final window
        if actual_frames < frames_per_window:
            padding = np.repeat(
                window[-1:],
                frames_per_window - actual_frames,
                axis=0
            )
            window = np.concatenate([window, padding])

        # [T, 2, 42, 1] -> [1, 2, T, 42, 1]
        x = torch.from_numpy(
            window.transpose(1, 0, 2, 3)
        ).unsqueeze(0).to(device)

        # Generate MIDI tokens
        with torch.no_grad():
            events = model.generate(
                x,
                target_seq_length=cfg.get_int(
                    "model.decoder_max_seq", 512
                ),
                beam=0,
                pad_idx=242,
                sos_idx=240,
                eos_idx=241,
            )

        # Convert tokens to MIDI
        from core.utils.midi import tensor_to_pm

        segment = tensor_to_pm(
            events[0],
            instrument=instrument_name
        )

        offset = start_frame / fps
        window_duration = actual_frames / fps

        # Combine MIDI from consecutive windows
        for note in segment.instruments[0].notes:
            if note.start >= window_duration:
                continue

            start = offset + note.start
            end = offset + min(note.end, window_duration)

            if end > start:
                piano.notes.append(
                    pretty_midi.Note(
                        velocity=note.velocity,
                        pitch=note.pitch,
                        start=start,
                        end=end
                    )
                )

    result.instruments.append(piano)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Save MIDI
    result.write(str(output.with_suffix(".mid")))

    # Generate basic synthesized audio
    sample_rate = 22050
    audio = result.synthesize(fs=sample_rate)

    # Match the recording duration
    target_length = round(len(pose) / fps * sample_rate)

    audio = np.pad(
        audio[:target_length],
        (0, max(0, target_length - len(audio)))
    )

    # Convert to 16-bit audio
    peak = np.max(np.abs(audio)) if len(audio) else 0
    if peak > 0:
        audio = audio / peak

    audio = (audio * 32767).astype(np.int16)

    wavfile.write(
        str(output.with_suffix(".wav")),
        sample_rate,
        audio
    )

    print("Inference completed!")
    print("MIDI:", output.with_suffix(".mid"))
    print("Audio:", output.with_suffix(".wav"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--pose", required=True)
    parser.add_argument("--output", required=True)

    main(parser.parse_args())
