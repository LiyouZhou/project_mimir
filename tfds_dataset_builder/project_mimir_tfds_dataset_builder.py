"""project_mimir_tfds dataset."""

from anyio import Path
import tensorflow_datasets as tfds

from pathlib import Path
import cv2
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation

# dataset_dir = Path("./liyou_small_dataset")


def parse_run_folder(folder):
    print("Parsing", folder.name)
    run_data = {}

    if folder.is_dir():
        run_id = folder.name

        def get_frames_from_video(video_path):
            cap = cv2.VideoCapture(str(video_path))
            frames = []
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            cap.release()
            frames = tuple(frames)
            return frames

        run_data["wrist_r"] = get_frames_from_video(folder / "wrist_r.mp4")
        run_data["static"] = get_frames_from_video(folder / "static.mp4")

        eef_pose_path = folder / "trajectory.csv"
        eef_poses = []
        with open(eef_pose_path, "r") as f:
            f.readline()  # Skip header
            for line in f:
                values = list(map(float, line.strip().split(",")))
                eef_poses.append(values[3:10] + values[11:12])
        run_data["eef_poses"] = eef_poses

    return run_id, run_data


class Builder(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for project_mimir_tfds dataset."""

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {
        "1.0.0": "Initial release.",
    }

    def _info(self) -> tfds.core.DatasetInfo:
        """Returns the dataset metadata."""
        # TODO(memorybench_tfds): Specifies the tfds.core.DatasetInfo object
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    "image": tfds.features.Image(
                                        shape=(224, 224, 3),
                                        dtype=np.uint8,
                                        encoding_format="png",
                                        doc="camera image.",
                                    ),
                                    "image2": tfds.features.Image(
                                        shape=(224, 224, 3),
                                        dtype=np.uint8,
                                        encoding_format="png",
                                        doc="secondary image",
                                    ),
                                    "state": tfds.features.Tensor(
                                        shape=(8,),
                                        dtype=np.float32,
                                        doc="absolute x y z yaw (world coordinate)",
                                    ),
                                }
                            ),
                            "action": tfds.features.Tensor(
                                shape=(7,),
                                dtype=np.float32,
                                doc="dx dy dz dyaw",
                            ),
                            "is_terminal": tfds.features.Scalar(
                                dtype=np.bool_,
                                doc="True on last step of the episode if it is a terminal step, True for demos.",
                            ),
                            "is_first": tfds.features.Scalar(
                                dtype=np.bool_,
                                doc="True on first step of the episode.",
                            ),
                            "is_last": tfds.features.Scalar(
                                dtype=np.bool_,
                                doc="True on last step of the episode.",
                            ),
                            "language_instruction": tfds.features.Text(
                                doc="Natural language instruction for the task."
                            ),
                            "step": tfds.features.Scalar(
                                dtype=np.int32,
                                doc="Step number in the episode.",
                            ),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict(
                        {
                            "file_path": tfds.features.Text(
                                doc="Path to the original data file."
                            ),
                            "task_name": tfds.features.Text(
                                doc="Name of the task, e.g., 'ShellGameTouch-v0'."
                            ),
                        }
                    ),
                }
            )
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        """Returns SplitGenerators."""
        # TODO(project_mimir_tfds): Downloads the data and defines the splits
        # path = dl_manager.download_and_extract('https://todo-data-url')

        dataset_dir = Path("./liyou_small_dataset")

        # TODO(project_mimir_tfds): Returns the Dict[split names, Iterator[Key, Example]]
        return {
            "train": self._generate_examples(dataset_dir),
        }

    def _generate_examples(self, path):
        """Yields examples."""
        for folder in path.iterdir():
            if folder.is_dir():
                run_id, run_data = parse_run_folder(folder)

                steps = []
                episode_len = len(run_data["wrist_r"])
                for i, wrist_frame, static_frame, eef_pose in zip(
                    range(episode_len),
                    run_data["wrist_r"],
                    run_data["static"],
                    run_data["eef_poses"],
                ):

                    wrist_frame = cv2.resize(wrist_frame, (224, 224))
                    static_frame = cv2.resize(static_frame, (224, 224))

                    next_eef_pose = (
                        run_data["eef_poses"][i + 1]
                        if i < episode_len - 1
                        else run_data["eef_poses"][i]
                    )
                    eef_quaternion = eef_pose[3:7]
                    next_eef_quaternion = next_eef_pose[3:7]
                    # Calculate rotation from current to next quaternion
                    current_rot = Rotation.from_quat(eef_quaternion)
                    next_rot = Rotation.from_quat(next_eef_quaternion)
                    rotation_delta = next_rot * current_rot.inv()

                    delta_pos = np.array(next_eef_pose[:3]) - np.array(
                        eef_pose[:3]
                    )  # Placeholder for action, should be replaced with actual action data if available
                    delta_rot = rotation_delta.as_euler('xyz')
                    gripper_absolute = next_eef_pose[7]
                    action = delta_pos.tolist() + delta_rot.tolist() + [gripper_absolute]
                    action = np.array(action, dtype=np.float32)

                    step_data = {
                        "is_first": i == 0,
                        "is_last": i == episode_len - 1,
                        "observation": {
                            "image": wrist_frame,
                            "image2": static_frame,  # secondary image
                            "state": eef_pose,
                        },
                        "action": action,
                        "is_terminal": i == episode_len - 1,
                        "language_instruction": "Pick up a strawberry from the left punnet and place it in the right punnet.",
                        "step": i,
                    }

                    steps.append(step_data)

                # create output data sample
                sample = {
                    "steps": steps,
                    "episode_metadata": {
                        "file_path": str(folder),
                        "task_name": "pick_strawberry",
                    },
                }

                yield str(folder), sample
