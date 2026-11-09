import json
import logging
import pathlib
import time
from typing import Any

import numpy as np
import open3d as o3d
import viser.transforms as vtf
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as SciRotation

logger = logging.getLogger(__name__)

from capx.envs.base import (
    BaseEnv,
)
from capx.integrations.base_api import ApiBase
from capx.integrations.franka.common import (
    apply_tcp_offset,
    close_gripper as _close_gripper,
    extract_arm_joints,
    get_oriented_bounding_box_from_3d_points as _get_obb,
    open_gripper as _open_gripper,
    solve_ik_with_convergence,
)
from capx.integrations.vision.graspnet import init_contact_graspnet, init_contact_graspnet_point_clouds
from capx.integrations.vision.perception import PerceptionProvider, build_perception_provider
from capx.integrations.vision.sam3 import init_sam3, init_sam3_point_prompt
from capx.integrations.motion.pyroki import init_pyroki

from capx.utils.camera_utils import obs_get_rgb
from capx.utils.depth_utils import (
    deproject_pixel_to_camera,
    depth_color_to_pointcloud,
    depth_to_pointcloud,
    depth_to_rgb,
)

_curobo_api = None

def _get_curobo_api():
    """Lazy import of cuRobo API to avoid warp init before Isaac Sim."""
    global _curobo_api
    if _curobo_api is None:
        from capx.integrations.motion import curobo_api as _mod
        _curobo_api = _mod
    return _curobo_api

from sklearn.cluster import DBSCAN

# ------------------------------- Control API ------------------------------
class FrankaLiberoApiReduced(ApiBase):
    """Robot control helpers for Franka.
    """
    _TCP_OFFSET = np.array([0.0, 0.0, -0.1], dtype=np.float64)

    def __init__(self, env: BaseEnv) -> None:
        super().__init__(env)
        # Initialize perception models for non-privileged API
        # if self.use_sam3:
        self.sam3_seg_fn = init_sam3()
        self.sam3_point_prompt_fn = init_sam3_point_prompt()

        self.grasp_net_plan_fn = init_contact_graspnet()
        self.grasp_net_plan_point_clouds_fn = init_contact_graspnet_point_clouds()
        self.ik_solve_fn = init_pyroki()
        self.camera_name = "agentview"
        self.wrist_camera_name = "robot0_eye_in_hand"
        self.cfg = None
        self._debug_output_dir: pathlib.Path | None = None
        self._sam3_point_debug_counter = 0
        self._contact_point_debug_counter = 0
        self._execution_trace: list[dict[str, Any]] = []
        self._point_coordinate_mode = "native"
        self._perception_provider: PerceptionProvider = build_perception_provider(
            observation_fn=self.get_observation,
            sam3_point_prompt_fn=self.sam3_point_prompt_fn,
            config=None,
        )

        # JIT warmup: trigger JAX compilation with a dummy IK call
        try:
            self.ik_solve_fn(
                target_pose_wxyz_xyz=np.array([1, 0, 0, 0, 0.3, 0, 0.5]),
                prev_cfg=None,
            )
        except Exception:
            pass


    def functions(self) -> dict[str, Any]:
        fns = {}
        fns["get_observation"] = self.get_observation
        fns["ground_point"] = self.ground_point
        fns["segment_sam3_point_prompt"] = self.segment_sam3_point_prompt
        fns["plan_grasp"] = self.plan_grasp
        fns["solve_ik"] = self.solve_ik
        fns["move_to_joints"] = self.move_to_joints
        fns["open_gripper"] = self.open_gripper
        fns["close_gripper"] = self.close_gripper

        fns["goto_home_joint_position"] = self.goto_home_joint_position

        # # CuRobo, uncomment these for the coding agent to use them!
        # fns["parse_grasp_poses_for_curobo"] = self.parse_grasp_poses_for_curobo
        # fns["plan_grasp_trajectory"] = self.plan_grasp_trajectory
        # fns["plan_with_grasped_object"] = self.plan_with_grasped_object
        # fns["execute_joint_trajectory"] = self.execute_joint_trajectory
        return fns

    def configure_perception(self, config: dict[str, Any] | None) -> None:
        """Configure the internal visual/oracle perception provider.

        This is a runner hook, not a function exposed to generated code.  The
        provider determines *how* semantic queries are grounded for the public
        ``ground_point`` API.
        """
        self._perception_provider = build_perception_provider(
            observation_fn=self.get_observation,
            sam3_point_prompt_fn=self.sam3_point_prompt_fn,
            config=config,
        )

    def set_point_coordinate_mode(self, mode: str) -> None:
        """Configure the hidden coordinate adapter for SAM3 point prompts."""
        if mode not in {"native", "0to1000"}:
            raise ValueError(f"Unsupported SAM3 point coordinate mode: {mode!r}")
        self._point_coordinate_mode = mode

    def _sam3_point_to_native_pixels(
        self, rgb: np.ndarray, point_coords: tuple[float, float]
    ) -> tuple[float, float]:
        """Map the configured model-facing point convention to image pixels."""
        point_x, point_y = float(point_coords[0]), float(point_coords[1])
        if self._point_coordinate_mode == "native":
            return point_x, point_y

        height, width = rgb.shape[:2]
        if not (0.0 <= point_x <= 1000.0 and 0.0 <= point_y <= 1000.0):
            raise ValueError(
                "0--1000 SAM3 point coordinates must lie in [0, 1000], got "
                f"({point_x}, {point_y})"
            )
        return (
            point_x * (width - 1) / 1000.0,
            point_y * (height - 1) / 1000.0,
        )


    def get_observation(self) -> dict[str, Any]:
        """Get the observation of the environment.
        Returns:
            observation:
                A dictionary containing the observation of the environment.
                The dictionary contains the following keys:
                - ["agentview"]["images"]["rgb"]: Current color camera image as a numpy array of shape (H, W, 3), dtype uint8.
                - ["agentview"]["images"]["depth"]: Current depth camera image as a numpy array of shape (H, W), dtype float32.
                - ["agentview"]["intrinsics"]: Camera intrinsic matrix as a numpy array of shape (3, 3), dtype float64.
                - ["agentview"]["pose_mat"]: Camera extrinsic matrix as a numpy array of shape (4, 4), dtype float64.
                - ["robot0_eye_in_hand"]["images"]["rgb"]: Current wrist camera image as a numpy array of shape (H, W, 3), dtype uint8.
                - ["robot0_eye_in_hand"]["images"]["depth"]: Current wrist camera depth image as a numpy array of shape (H, W), dtype float32.
                - ["robot0_eye_in_hand"]["intrinsics"]: Wrist camera intrinsic matrix as a numpy array of shape (3, 3), dtype float64.
                - ["robot0_eye_in_hand"]["pose_mat"]: Wrist camera extrinsic matrix as a numpy array of shape (4, 4), dtype float64.
                - ["robot_cartesian_pos"]: Current end-effector (panda_hand) pose in the robot/world frame as a numpy array of shape (8,), dtype float64. The first 3 elements are the robot's end-effector XYZ, the next 4 elements are the quaternion wxyz, and the last element is the gripper position normalized, 0 (closed) to 1 (open).
                - ["robot_joint_pos"]: Current Franka arm joint positions as a numpy array of shape (7,), dtype float64.
        """
        obs = self._env.get_observation()
        obs[self.camera_name]["images"]["depth"] = obs[self.camera_name]["images"]["depth"].squeeze(-1)
        obs[self.wrist_camera_name]["images"]["depth"] = obs[self.wrist_camera_name]["images"]["depth"].squeeze(-1)
        return obs

    def set_debug_output_dir(self, output_dir: str | pathlib.Path | None) -> None:
        """Set the per-trial directory used for automatic diagnostic artifacts.

        This is an internal runner hook, not an API exposed to the coding agent.
        """
        self._debug_output_dir = pathlib.Path(output_dir) if output_dir else None
        self._sam3_point_debug_counter = 0
        self._contact_point_debug_counter = 0

    # The following trace methods are runner hooks, not functions exposed to
    # the coding agent. They only report facts about public API calls.
    def reset_execution_trace(self) -> None:
        self._execution_trace = []

    def get_execution_trace(self) -> list[dict[str, Any]]:
        return [dict(event) for event in self._execution_trace]

    def _trace_api(
        self,
        api: str,
        stage: str,
        status: str,
        **details: Any,
    ) -> None:
        self._execution_trace.append(
            {"api": api, "stage": stage, "status": status, **details}
        )

    def _save_sam3_point_debug(
        self,
        rgb: np.ndarray,
        point_coords: tuple[float, float],
        results: list[dict[str, Any]],
    ) -> None:
        """Save every SAM3 point-prompt candidate for diagnostics."""
        if self._debug_output_dir is None:
            return

        debug_dir = self._debug_output_dir / "sam3_segments"
        debug_dir.mkdir(parents=True, exist_ok=True)
        call_idx = self._sam3_point_debug_counter
        self._sam3_point_debug_counter += 1

        rgb_array = np.asarray(rgb, dtype=np.uint8)
        if rgb_array.ndim != 3 or rgb_array.shape[2] < 3:
            logger.warning("Skipping SAM3 visualization for invalid RGB shape %s", rgb_array.shape)
            return

        point_x, point_y = (int(round(point_coords[0])), int(round(point_coords[1])))
        metadata: dict[str, Any] = {
            "call_index": call_idx,
            "point_coords": [float(point_coords[0]), float(point_coords[1])],
            "image_shape": list(rgb_array.shape),
            "candidate_count": len(results),
            "candidates": [],
        }

        for candidate_idx, candidate in enumerate(results):
            mask = np.asarray(candidate.get("mask", []), dtype=bool)
            score = float(candidate.get("score", 0.0))
            candidate_info: dict[str, Any] = {
                "index": candidate_idx,
                "score": score,
                "area_pixels": int(mask.sum()),
            }
            if mask.shape != rgb_array.shape[:2]:
                logger.warning(
                    "Skipping SAM3 visualization for invalid candidate %s mask shape %s",
                    candidate_idx,
                    mask.shape,
                )
                candidate_info["visualized"] = False
                metadata["candidates"].append(candidate_info)
                continue

            candidate_image = rgb_array.astype(np.float32).copy()
            candidate_image[mask] = (
                0.52 * candidate_image[mask] + 0.48 * np.array([255, 70, 70])
            )
            candidate_pil = Image.fromarray(candidate_image.astype(np.uint8))
            candidate_draw = ImageDraw.Draw(candidate_pil)
            candidate_draw.ellipse(
                (point_x - 7, point_y - 7, point_x + 7, point_y + 7),
                outline=(255, 255, 255),
                width=2,
            )
            candidate_draw.line(
                (point_x - 10, point_y, point_x + 10, point_y),
                fill=(255, 255, 255),
                width=1,
            )
            candidate_draw.line(
                (point_x, point_y - 10, point_x, point_y + 10),
                fill=(255, 255, 255),
                width=1,
            )
            candidate_draw.text(
                (8, 8),
                f"candidate {candidate_idx}: score={score:.3f}, "
                f"area={candidate_info['area_pixels']}, point=({point_x}, {point_y})",
                fill=(255, 255, 255),
            )
            image_name = f"sam3_point_{call_idx:03d}_candidate_{candidate_idx:02d}.png"
            candidate_pil.save(debug_dir / image_name)
            candidate_info["visualized"] = True
            candidate_info["image"] = image_name
            metadata["candidates"].append(candidate_info)

        (debug_dir / f"sam3_point_{call_idx:03d}.json").write_text(json.dumps(metadata, indent=2))

    def _save_contact_point_debug(
        self,
        rgb: np.ndarray,
        query: str,
        requested_pixel_xy: tuple[float, float],
        depth_pixel_xy: tuple[int, int],
        depth_m: float,
        point_robot_base_m: np.ndarray,
    ) -> None:
        """Save one image and compact metadata record for a selected contact point."""
        if self._debug_output_dir is None:
            return

        rgb_array = np.asarray(rgb, dtype=np.uint8)
        if rgb_array.ndim != 3 or rgb_array.shape[2] < 3:
            logger.warning("Skipping contact-point visualization for invalid RGB shape %s", rgb_array.shape)
            return

        debug_dir = self._debug_output_dir / "contact_points"
        debug_dir.mkdir(parents=True, exist_ok=True)
        call_idx = self._contact_point_debug_counter
        self._contact_point_debug_counter += 1
        request_x, request_y = (int(round(requested_pixel_xy[0])), int(round(requested_pixel_xy[1])))
        depth_x, depth_y = (int(depth_pixel_xy[0]), int(depth_pixel_xy[1]))

        image = Image.fromarray(rgb_array.copy())
        draw = ImageDraw.Draw(image)
        draw.ellipse(
            (request_x - 7, request_y - 7, request_x + 7, request_y + 7),
            outline=(255, 210, 0), width=3,
        )
        draw.line((request_x - 10, request_y, request_x + 10, request_y), fill=(255, 210, 0), width=1)
        draw.line((request_x, request_y - 10, request_x, request_y + 10), fill=(255, 210, 0), width=1)
        draw.rectangle((depth_x - 4, depth_y - 4, depth_x + 4, depth_y + 4), outline=(60, 220, 255), width=2)
        draw.text(
            (8, 8),
            f"contact point: {query}; depth={depth_m:.3f} m",
            fill=(255, 255, 255),
        )
        image.save(debug_dir / f"contact_point_{call_idx:03d}.png")
        metadata = {
            "call_index": call_idx,
            "query": query,
            "requested_pixel_xy": [float(requested_pixel_xy[0]), float(requested_pixel_xy[1])],
            "depth_pixel_xy": [depth_x, depth_y],
            "depth_m": float(depth_m),
            "point_robot_base_m": [float(value) for value in point_robot_base_m],
        }
        (debug_dir / f"contact_point_{call_idx:03d}.json").write_text(json.dumps(metadata, indent=2))


    def segment_sam3_point_prompt(
        self,
        rgb: np.ndarray,
        point_coords: tuple[float, float],
    ) -> list[dict[str, Any]]:
        """Run SAM3 segmentation on an RGB image conditioned on a 2D point prompt.

        Args:
            rgb:
                RGB image array of shape (H, W, 3), dtype uint8.
            point_coords:
                `(x, y)` pixel coordinates of the point prompt.
                The `pixel_xy` returned by `ground_point(query)` can be used
                directly.

        Returns:
            masks:
                A list of dictionaries. Each dict may contain:

                  - "mask":  np.ndarray of shape (H, W), dtype bool,
                              where True means the pixel belongs to the instance.
                  - "score": float confidence score.

        Example:
            >>> rgb = obs["agentview"]["images"]["rgb"]
            >>> masks = segment_sam3_point_prompt(rgb, (100, 100))
        """
        try:
            native_point_coords = self._sam3_point_to_native_pixels(rgb, point_coords)
            results = self.sam3_point_prompt_fn(Image.fromarray(rgb), native_point_coords)
            self._save_sam3_point_debug(rgb, native_point_coords, results)
            candidates = [
                {
                    "score": round(float(result.get("score", 0.0)), 4),
                    "area_pixels": int(np.asarray(result.get("mask", []), dtype=bool).sum()),
                }
                for result in results
            ]
            self._trace_api(
                "segment_sam3_point_prompt",
                "segmentation",
                "ok",
                point_input=[round(float(point_coords[0]), 2), round(float(point_coords[1]), 2)],
                point_coordinate_mode=self._point_coordinate_mode,
                point_xy=[round(native_point_coords[0], 2), round(native_point_coords[1], 2)],
                candidate_count=len(results),
                candidates=candidates,
            )
            return results
        except Exception as exc:
            self._trace_api(
                "segment_sam3_point_prompt",
                "segmentation",
                "error",
                point_input=[round(float(point_coords[0]), 2), round(float(point_coords[1]), 2)],
                point_coordinate_mode=self._point_coordinate_mode,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise

    def ground_point(self, query: str) -> dict[str, Any]:
        """Ground a semantic query to a 2D point in the current agentview image.

        Args:
            query:
                Concise description of the target, preferably using the task
                wording. Add a visual qualifier only when needed to disambiguate.

        Returns:
            result:
                A dictionary containing the grounding result.
                The dictionary contains the following keys:
                - ["pixel_xy"]: Grounded point in native agentview image pixel
                  coordinates `(x, y)`, where `(0, 0)` is the top-left corner
                  and `(W - 1, H - 1)` is the bottom-right corner. A numpy array
                  of shape (2,), dtype float64.
                - ["grounding_confidence"]: Grounding confidence as a float,
                  or None if unavailable.
        """
        try:
            grounded = self._perception_provider.ground(
                query, intent="object", camera=self.camera_name
            )
            trace = self._perception_provider.get_last_trace()
            self._trace_api("ground_point", "grounding", "ok", **trace)
            return {
                "pixel_xy": np.asarray(grounded.pixel_xy, dtype=np.float64),
                "grounding_confidence": grounded.grounding_confidence,
            }
        except Exception as exc:
            trace = self._perception_provider.get_last_trace()
            self._trace_api(
                "ground_point",
                "grounding",
                "error",
                **{**trace, "query": query, "camera": self.camera_name},
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise

    def segment_object(self, query: str) -> dict[str, Any]:
        """Segment an object specified by a semantic query in the current agentview image.
        The returned mask can be used for grasp planning with plan_grasp().

        Args:
            query:
                Concise description of the target object, preferably using the task
                wording. Add a visual qualifier only when needed to disambiguate.

        Returns:
            result:
                A dictionary containing the segmentation result.
                The dictionary contains the following keys:
                - ["mask"]: Boolean object mask as a numpy array of shape (H, W), dtype bool.
                - ["pixel_xy"]: Grounded point in native image coordinates as a numpy array of shape (2,), dtype float64.
                - ["grounding_confidence"]: Grounding confidence as a float, or None if unavailable.
                - ["segmentation_score"]: Score of the selected segmentation mask as a float.
        """
        try:
            result = self._perception_provider.segment_object(query, self.camera_name)
            trace = self._perception_provider.get_last_trace()
            debug = self._perception_provider.get_last_debug_payload()
            if debug.get("kind") == "segmentation":
                self._save_sam3_point_debug(debug["rgb"], debug["point_xy"], debug["results"])
            self._trace_api("segment_object", "perception", "ok", **trace)
            return result
        except Exception as exc:
            trace = self._perception_provider.get_last_trace()
            self._trace_api(
                "segment_object",
                "perception",
                "error",
                **{**trace, "query": query, "camera": self.camera_name},
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise

    def locate_contact_point(self, query: str) -> dict[str, Any]:
        """Locate an interactive component specified by a semantic query in the current
        agentview image. Returns a metric contact point for motion planning.

        Args:
            query:
                Concise description of the target component, preferably using the
                task wording. Add a visual qualifier only when needed to disambiguate.

        Returns:
            result:
                A dictionary containing the contact point information.
                The dictionary contains the following keys:
                - ["point_robot_base_m"]: Contact point in the robot-base frame as a numpy array of shape (3,), dtype float64.
                - ["pixel_xy"]: Grounded point in native image coordinates as a numpy array of shape (2,), dtype float64.
                - ["depth_pixel_xy"]: Pixel used to read the contact-point depth as a numpy array of shape (2,), dtype int64.
                - ["depth_m"]: Depth at depth_pixel_xy in metres as a float.
                - ["grounding_confidence"]: Grounding confidence as a float, or None if unavailable.
        """
        try:
            result = self._perception_provider.locate_contact_point(query, self.camera_name)
            trace = self._perception_provider.get_last_trace()
            debug = self._perception_provider.get_last_debug_payload()
            if debug.get("kind") == "contact_point":
                self._save_contact_point_debug(
                    debug["rgb"],
                    query,
                    debug["requested_pixel_xy"],
                    debug["depth_pixel_xy"],
                    debug["depth_m"],
                    result["point_robot_base_m"],
                )
            self._trace_api("locate_contact_point", "perception", "ok", **trace)
            return result
        except Exception as exc:
            trace = self._perception_provider.get_last_trace()
            self._trace_api(
                "locate_contact_point",
                "perception",
                "error",
                **{**trace, "query": query, "camera": self.camera_name},
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise

    def segment_sam3_text_prompt(
        self,
        rgb: np.ndarray,
        text_prompt: str,
    ) -> list[dict[str, Any]]:
        """Run SAM3 segmentation on an RGB image conditioned on a text prompt.

        Args:
            rgb:
                RGB image array of shape (H, W, 3), dtype uint8.
            text_prompt:
                Text prompt for SAM3 segmentation.

        Returns:
            masks:
                A list of dictionaries. Each dict may contain:

                  - "mask":  np.ndarray of shape (H, W), dtype bool,
                              where True means the pixel belongs to the instance.
                  - "box": list [x1, y1, x2, y2] in pixel coordinates.
                  - "score": float confidence score.
        Note:
            Returns an empty list if no results are found.

        Example:
            >>> rgb = obs["agentview"]["images"]["rgb"]
            >>> masks = segment_sam3(rgb, text_prompt="red mug")
        """
        results = self.sam3_seg_fn(rgb, text_prompt=text_prompt)
        if len(results) == 0:
            print(f"[segment_sam3_text_prompt] SAM3 returned no results for prompt: '{text_prompt}'")
            return []
        return results

    def get_oriented_bounding_box_from_3d_points(self, points: np.ndarray) -> dict[str, Any]:
        """Get the oriented bounding box from 3D points.

        Args:
            points: np.ndarray: The 3D points to get the oriented bounding box from.
                Shape: (N, 3), dtype float64.

        Returns:
            dict[str, Any]: The oriented bounding box. The dictionary contains the following keys:
                - "center": np.ndarray: The center of the oriented bounding box in point cloud frame.
                - "extent": np.ndarray: The extent of the oriented bounding box.
                - "R": np.ndarray: The rotation matrix of the oriented bounding box in point cloud frame.

        Example:
            >>> points = np.random.randn((100, 3))
            >>> obb = get_oriented_bounding_box_from_3d_points(points)
        """
        return _get_obb(points)

    # --------------------------------------------------------------------- #
    # Grasp planner (Contact-GraspNet)
    # --------------------------------------------------------------------- #
    def plan_grasp(
        self,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        segmentation: np.ndarray,
        z_range: tuple[float, float] = (0.05, 5.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Plan grasp candidates using Contact-GraspNet for a single instance.

        This is a thin wrapper around the Contact-GraspNet planner. It does not
        apply any camera/world transforms, but already includes the internal TCP
        offset: the caller is responsible for transforming the resulting grasp
        poses into the desired frame.

        Args:
            depth:
                Depth image in meters.
                Shape: (H, W) or (H, W, 1), dtype float32/float64.
            intrinsics:
                Camera intrinsic matrix.
                Shape: (3, 3), dtype float64.
            segmentation:
                Instance segmentation map where each integer > 0 corresponds to a
                unique object instance ID.
                Shape: (H, W) or (H, W, 1), dtype int32/int64.
            z_range:
                Camera-depth range in metres retained for grasp
                planning. The LIBERO default is ``(0.05, 5.0)``; narrow it only
                when the relevant object distance is known.

        Returns:
            grasp_poses:
                np.ndarray of shape (K, 4, 4), dtype float64.
                Homogeneous transforms for each candidate grasp IN THE CAMERA FRAME.
            grasp_scores:
                np.ndarray of shape (K,), dtype float64.
                Confidence score for each candidate grasp.

        Example:
            >>> import numpy as np
            >>> cam = obs["agentview"]
            >>> grounded = ground_point("red mug")
            >>> masks = segment_sam3_point_prompt(
            ...     cam["images"]["rgb"], tuple(grounded["pixel_xy"])
            ... )
            >>> chosen_mask = max(masks, key=lambda candidate: candidate["score"])["mask"]
            >>> segmentation = chosen_mask.astype(np.int32)
            >>> grasps_cam, grasp_scores = plan_grasp(
            ...     depth=cam["images"]["depth"],
            ...     intrinsics=cam["intrinsics"],
            ...     segmentation=segmentation,
            ... )
            >>> best_idx = grasp_scores.argmax()
            >>> T_camera_grasp = grasps_cam[best_idx]  # (4, 4)
            >>> T_world_grasp = cam["pose_mat"] @ T_camera_grasp
        """
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if segmentation.ndim == 3 and segmentation.shape[-1] == 1:
            segmentation = segmentation[:, :, 0]

        z_min, z_max = map(float, z_range)
        if not z_min < z_max:
            self._trace_api(
                "plan_grasp", "grasp_planning", "error",
                error_type="ValueError", error="invalid_z_range", z_range=[z_min, z_max],
            )
            raise ValueError(f"z_range must satisfy min < max, got {z_range}")

        finite_depth = np.isfinite(depth)
        valid_depth = finite_depth & (depth > z_min) & (depth < z_max)
        if not np.any(valid_depth):
            finite_values = depth[finite_depth]
            observed_range = (
                "no finite depth values"
                if finite_values.size == 0
                else f"observed depth range [{finite_values.min():.3f}, {finite_values.max():.3f}] m"
            )
            self._trace_api(
                "plan_grasp", "grasp_planning", "error",
                error_type="ValueError", error="no_valid_scene_depth", z_range=[z_min, z_max],
            )
            raise ValueError(
                "No scene depth lies inside plan_grasp z_range "
                f"[{z_min:.3f}, {z_max:.3f}] m ({observed_range})."
            )

        if not np.any(valid_depth & (segmentation > 0)):
            self._trace_api(
                "plan_grasp", "grasp_planning", "error",
                error_type="ValueError", error="mask_has_no_valid_depth", z_range=[z_min, z_max],
            )
            raise ValueError(
                "The segmentation mask contains no pixels with valid depth inside "
                f"plan_grasp z_range [{z_min:.3f}, {z_max:.3f}] m."
            )

        try:
            grasp_sample, grasp_scores, _ = self.grasp_net_plan_fn(
                depth,
                intrinsics,
                segmentation,
                1,
                z_range=[z_min, z_max],
            )
        except Exception as exc:
            self._trace_api(
                "plan_grasp", "grasp_planning", "error",
                error_type=type(exc).__name__, error=str(exc), z_range=[z_min, z_max],
            )
            raise

        if len(grasp_sample) == 0:
            self._trace_api(
                "plan_grasp", "grasp_planning", "error",
                error_type="NoCandidates",
                error="No grasp candidates found",
                candidate_count=0,
                mask_pixels=int((segmentation > 0).sum()),
                z_range=[z_min, z_max],
            )
            raise AssertionError("No grasp candidates found")

        grasp_sample_tf = (
            vtf.SE3.from_matrix(grasp_sample) @ vtf.SE3.from_translation(np.array([0, 0, 0.12]))
        ).as_matrix()
        self._trace_api(
            "plan_grasp", "grasp_planning", "ok",
            candidate_count=int(len(grasp_sample_tf)),
            top_score=round(float(np.max(grasp_scores)), 4),
            mask_pixels=int((segmentation > 0).sum()),
            z_range=[z_min, z_max],
        )
        return grasp_sample_tf, grasp_scores

    def plan_grasp_from_point_clouds(
        self,
        pc_full: np.ndarray,
        pc_segment: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Plan grasp candidates using Contact-GraspNet given a full point cloud and a segmented point cloud of the object wanting to be grasped. These point clouds can be composed from multiple viewpoints.

        Args:
            pc_full:
                Point cloud of the full environment, including the object to be grasped.
                Shape: (N, 3), dtype float32.
            pc_segment:
                Point cloud of the segmented object to be grasped.
                Shape: (N, 3), dtype float32.
        Returns:
            grasp_sample_tf: (4, 4) homogeneous transform for the grasp pose in THE POINT CLOUD FRAME.
            grasp_scores: (N,) array of grasp scores.
        """
        grasp_sample, grasp_scores, _ = self.grasp_net_plan_point_clouds_fn(pc_full, pc_segment, segmap_id=1)
        
        assert len(grasp_sample) > 0, "No grasp candidates found"

        grasp_sample_tf = (
            vtf.SE3.from_matrix(grasp_sample) @ vtf.SE3.from_translation(np.array([0, 0, 0.12]))
        ).as_matrix()
        return grasp_sample_tf, grasp_scores

    # --------------------------------------------------------------------- #
    # IK / motion primitives
    # --------------------------------------------------------------------- #
    def solve_ik(
        self,
        position: np.ndarray,
        quaternion_wxyz: np.ndarray,
    ) -> np.ndarray:
        """Solve inverse kinematics for the panda_hand link.

        Args:
            position:
                Target position in world frame.
                Shape: (3,), dtype float64.
            quaternion_wxyz:
                Target orientation as a unit quaternion in world frame.
                Shape: (4,), [w, x, y, z], dtype float64.

        Returns:
            joints:
                np.ndarray of shape (7,), dtype float64.
                Joint angles for the 7 DoF Franka arm.

        Example:
            >>> target_pos = np.array([0.5, 0.0, 0.3])
            >>> target_quat = np.array([1.0, 0.0, 0.0, 0.0])  # identity, wxyz
            >>> joints = solve_ik(target_pos, target_quat)
            >>> move_to_joints(joints)
        """
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        # Clamp to reachable workspace to avoid IK timeouts
        pos = np.clip(pos, [-0.1, -0.5, 0.005], [0.75, 0.5, 0.9])
        quat_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        offset_pos = apply_tcp_offset(pos, quat_wxyz, self._TCP_OFFSET)

        # Try requested orientation first, then fallbacks
        orientations = [
            ("requested", quat_wxyz),
            ("top-down", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)),
            ("45-tilt", np.array([0.707, 0.707, 0.0, 0.0], dtype=np.float64)),
            ("side-approach", np.array([0.707, 0.0, 0.707, 0.0], dtype=np.float64)),
        ]

        for label, quat in orientations:
            try:
                off_pos = apply_tcp_offset(pos, quat, self._TCP_OFFSET) if label != "requested" else offset_pos
                self.cfg = solve_ik_with_convergence(
                    self.ik_solve_fn, quat, off_pos, self.cfg
                )
                if label != "requested":
                    logger.info("IK solved with fallback orientation: %s", label)
                joints = extract_arm_joints(self.cfg)
                self._trace_api(
                    "solve_ik", "ik", "ok",
                    target_position=np.round(pos, 4).tolist(),
                    target_quaternion_wxyz=np.round(quat_wxyz, 4).tolist(),
                    orientation=label,
                )
                return joints
            except Exception:
                logger.warning("IK failed with orientation '%s', trying next fallback", label)
                continue

        error = f"IK failed for position {pos} with all orientation fallbacks"
        self._trace_api(
            "solve_ik", "ik", "error",
            target_position=np.round(pos, 4).tolist(),
            target_quaternion_wxyz=np.round(quat_wxyz, 4).tolist(),
            error_type="IKFailure", error=error,
        )
        raise RuntimeError(error)

    # Single arm control APIs

    def move_to_joints(self, joints: np.ndarray) -> None:
        """Move the robot to a given joint configuration in a blocking manner.

        Each call already performs interpolation. Use a small number of
        task-level waypoints and avoid dense Cartesian/IK interpolation loops.
        For grasping, consider a pre-grasp pose before the final approach.
        Keep pre-grasp Cartesian offsets small, e.g. 0.075 m.

        Args:
            joints:
                Target joint angles for the 7-DoF Franka arm.
                Shape: (7,), dtype float64.

        Returns:
            None

        Example:
            >>> joints = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]) # this is an example home joint configuration for the Franka arm
            >>> move_to_joints(joints)
        """
        joints = np.asarray(joints, dtype=np.float64).reshape(7)
        try:
            self._env.move_to_joints_blocking(joints)
        except Exception as exc:
            self._trace_api(
                "move_to_joints", "motion_execution", "error",
                target_joints=np.round(joints, 4).tolist(),
                error_type=type(exc).__name__, error=str(exc),
            )
            raise
        self._trace_api("move_to_joints", "motion_execution", "ok")

        # self._env.move_to_joints_non_blocking(joints)

    def open_gripper(self) -> None:
        """Open gripper fully.

        Args:
            None
        """
        try:
            _open_gripper(self._env, steps=30)
        except Exception as exc:
            self._trace_api(
                "open_gripper", "motion_execution", "error",
                error_type=type(exc).__name__, error=str(exc),
            )
            raise
        self._trace_api("open_gripper", "motion_execution", "ok")

    def close_gripper(self) -> None:
        """Close gripper fully.

        Args:
            None
        """
        try:
            _close_gripper(self._env, steps=30)
        except Exception as exc:
            self._trace_api(
                "close_gripper", "motion_execution", "error",
                error_type=type(exc).__name__, error=str(exc),
            )
            raise
        self._trace_api("close_gripper", "motion_execution", "ok")

    def goto_pose(
        self,
        position: np.ndarray,
        quaternion_wxyz: np.ndarray,
        z_approach: float = 0.0,
    ) -> None:
        """Go to pose using Inverse Kinematics with optional approach motion.

        Combines solve_ik + move_to_joints into a single call. If z_approach > 0,
        first moves to position offset by z_approach in the gripper's Z axis,
        then moves to the final position.

        Args:
            position: (3,) XYZ target in meters (world frame).
            quaternion_wxyz: (4,) WXYZ unit quaternion (world frame).
            z_approach: Z offset for approach motion (meters). Default 0.0.

        Example:
            >>> goto_pose(np.array([0.5, 0.0, 0.3]), np.array([0.0, 1.0, 0.0, 0.0]), z_approach=0.075)
        """
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)

        if z_approach > 0.0:
            approach_pos = pos.copy()
            approach_pos[2] += z_approach
            joints = self.solve_ik(approach_pos, quat)
            self.move_to_joints(joints)

        joints = self.solve_ik(pos, quat)
        self.move_to_joints(joints)
    
    def goto_home_joint_position(self) -> None:
        """Return the arm to its reset joint configuration with high manipulability"""
        home = getattr(self._env, "home_joint_position", None)
        if home is None:
            raise RuntimeError("Home joint position is unavailable in the current environment.")
        joints = np.asarray(home, dtype=np.float64).reshape(7)
        try:
            self._env.move_to_joints_blocking(joints)
        except Exception as exc:
            self._trace_api(
                "goto_home_joint_position", "motion_execution", "error",
                error_type=type(exc).__name__, error=str(exc),
            )
            raise
        self._trace_api("goto_home_joint_position", "motion_execution", "ok")
    
    def subsample_point_cloud(self, pc: np.ndarray, max_points: int = 10000) -> np.ndarray:
        """Randomly subsample a point cloud to a maximum number of points.
        
        Args:
            pc: (N, 3) array of points.
            max_points: The maximum number of points to subsample to. Default is 10000.
        Returns:
            subsampled_pc: (M, 3) array of subsampled points where M <= max_points.
        """
        if len(pc) > max_points:
            return pc[np.random.choice(len(pc), max_points, replace=False)]
        return pc
    
    def filter_noise(self, points: np.ndarray, colors: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """Filter noise from the point cloud.
        Args:
            points: (N, 3) array of points.
            colors: (N, 3) array of colors. Optional, default is None.
        Returns:
            (M, 3) array of points.
            (M, 3) array of colors. Optional, default is None.
        """
        eps = 0.005  # Maximum distance between samples to be neighbors
        min_samples = 10
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(points)
        filtered_pointcloud = points[labels != -1]
        if colors is not None:
            filtered_colors = colors[labels != -1]
        else:
            filtered_colors = None
        return filtered_pointcloud, filtered_colors

    def parse_grasp_poses_for_curobo(
        self, grasp_poses_world: np.ndarray, grasp_scores: np.ndarray, top_k: int = 15
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Parses grasp poses from the world frame into a format compatible with CuRobo.

        Args:
            grasp_poses_world: (N, 4, 4) array of grasp poses in world frame
            grasp_scores: (N,) array of grasp scores
            top_k: number of top grasp poses to return. Default is 15.
        Returns:
            positions: (N, 3) array of grasp positions
            quaternions: (N, 4) array of grasp quaternions
            scores: (N,) array of grasp scores sorted by score
        
        Example:
            >>> grasp_poses_cam, grasp_scores = plan_grasp_from_point_clouds(...)
            >>> positions, quaternions, scores = parse_grasp_poses_for_curobo(grasp_poses_cam, grasp_scores, top_k=15)
        """
        grasp_poses_world = np.asarray(grasp_poses_world)
        positions = grasp_poses_world[..., 3][:, :3]
        rotations = grasp_poses_world[..., :3][:, :3, :3]
        quaternions = vtf.SO3.from_matrix(rotations).wxyz
        scores = grasp_scores
        k = min(top_k, len(positions))
        order = np.argsort(-scores)[:k]
        return positions[order], quaternions[order], scores[order]
    
    ### CuRobo-related functions ###
    def create_curobo_world_from_depth(
        self,
        depth_image: np.ndarray,
        object_mask: np.ndarray,
        intrinsics: np.ndarray,
        camera_pose: np.ndarray | None = None,
        **kwargs: Any,
    ):
        """Create a CuRobo WorldConfig from a depth image and object mask. Stores the result for use by plan_grasp_trajectory."""
        world = _get_curobo_api().create_curobo_world_from_depth(
            depth_image, object_mask, intrinsics, camera_pose=camera_pose, **kwargs
        )
        self._curobo_world_config = world
        return world

    def create_curobo_world_from_pointcloud(
        self, point_cloud: np.ndarray, object_mask: np.ndarray, **kwargs: Any
    ):
        """Create a CuRobo WorldConfig from a point cloud and per-point object mask. Stores the result for use by plan_grasp_trajectory."""
        world = _get_curobo_api().create_curobo_world_from_pointcloud(point_cloud, object_mask, **kwargs)
        self._curobo_world_config = world
        return world

    def create_curobo_world_from_observation(
        self,
        object_mask: np.ndarray,
        *,
        camera_name: str | None = None,
        object_name: str = "object",
        scene_name: str = "scene",
        **kwargs: Any,
    ):
        """Create a CuRobo WorldConfig from the current observation: uses this camera's depth, intrinsics, and pose to build the world, split by object_mask. Stores the result for use by plan_grasp_trajectory.
        
        """
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        intrinsics = obs[cam]["intrinsics"]
        pose = obs[cam]["pose"]
        camera_pose_4x4 = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=pose[3:]),
            translation=pose[:3],
        ).as_matrix()
        world = _get_curobo_api().create_curobo_world_from_depth(
            depth,
            object_mask,
            intrinsics,
            camera_pose=camera_pose_4x4,
            object_name=object_name,
            scene_name=scene_name,
            **kwargs,
        )
        self._curobo_world_config = world
        return world

    def update_curobo_world(
        self,
        *,
        camera_name: str | None = None,
        robot_distance_threshold: float = 0.15,
        robot_file: str = "franka.yml",
        **kwargs: Any,
    ) -> Any:
        """Build CuRobo world from current observation (full depth, robot excluded) and store it.

        Uses create_curobo_world_from_depth_full: single scene mesh with points near the
        robot removed (robot_distance_threshold) so start/IK configs are not in collision.
        Same logic as curobo_test script. Use before plan_grasp_trajectory when using
        collision checking.

        Args:
            camera_name: Camera to use; default is self.camera_name.
            robot_distance_threshold: Distance (m) to exclude points near the robot. Default is 0.15.
            robot_file: CuRobo robot config for segmenter. Default is 'franka.yml'.
            **kwargs: Passed to create_curobo_world_from_depth_full.

        Returns:
            The WorldConfig that was stored in self._curobo_world_config.
        """
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = np.asarray(depth[:, :, 0], dtype=np.float64)
        else:
            depth = np.asarray(depth, dtype=np.float64)
        intrinsics = np.asarray(obs[cam]["intrinsics"], dtype=np.float64)
        pose = obs[cam]["pose"]
        camera_pose_4x4 = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=pose[3:]),
            translation=np.asarray(pose[:3], dtype=np.float64),
        ).as_matrix()
        robot_joint_pos = np.asarray(obs["robot_joint_pos"], dtype=np.float64)
        world = _get_curobo_api().create_curobo_world_from_depth_full(
            depth,
            intrinsics,
            camera_pose=camera_pose_4x4,
            robot_joint_position=robot_joint_pos,
            robot_file=robot_file,
            robot_distance_threshold=robot_distance_threshold,
            **kwargs,
        )
        self._curobo_world_config = world
        return world

    def plan_grasp_trajectory(
        self,
        object_name: str,
        *,
        object_mask: np.ndarray, #| None = None,
        grasp_poses: list[tuple[np.ndarray, np.ndarray]], #| None = None,
        top_k_grasps: int = 15,
        use_world_collision: bool = True,
        robot_distance_threshold: float = 0.15,
        robot_collision_sphere_buffer: float | None = -0.01,
        collision_activation_distance: float | None = 0.001,
        world_config: Any = None,
        # use_multiview: bool = False,
        **kwargs: Any,
    ) -> tuple[bool, np.ndarray | None, int | None]:
        """Plan a collision-free trajectory to one of the top-k grasp poses.

        Builds a CuRobo world with object mesh + scene mesh (robot excluded via segmenter).
        Collision between the object and the rest of the world is disabled so the robot
        can approach the object. If grasp_poses is None, samples grasps for object_name.

        Args:
            object_name: Name of the object (used for mask and grasps if not provided).
            object_mask: precomputed mask (H, W) of the object.
            grasp_poses: list of (position (3,), quaternion_wxyz (4,)) in world frame.
            top_k_grasps: Number of top grasps to try (by score). Default 15.
            use_world_collision: If True, use world for collision (scene only; object ignored for grasp). Default is True.
            robot_distance_threshold: Passed when building world. Default is 0.15.
            robot_collision_sphere_buffer: Passed to plan_to_grasp_poses. Default is -0.01.
            collision_activation_distance: Passed to plan_to_grasp_poses. Default is 0.001.
            world_config: Optional WorldConfig. If None, builds via update_curobo_world_with_object. Default is None.
            **kwargs: Passed through to plan_to_grasp_poses.

        Returns:
            (success, joint_trajectory, goalset_index): joint_trajectory is (T, 7) or None.
        """
        if grasp_poses is None:
            # positions, quaternions, scores = self._sample_grasp_poses_for_object(object_name, use_multiview=use_multiview)
            # if len(positions) == 0:
            #     return False, None, None
            # k = min(top_k_grasps, len(positions))
            # order = np.argsort(-scores)[:k] if scores is not None and len(scores) else np.arange(k)
            # grasps_to_try = [(positions[i], quaternions[i]) for i in order]
            assert grasp_poses is not None, "grasp_poses must be provided"
        else:
            grasps_to_try = [(np.asarray(p), np.asarray(q)) for p, q in grasp_poses]

        world = world_config
        if world is None:
            self.update_curobo_world_with_object(
                object_name,
                object_mask=object_mask,
                robot_distance_threshold=robot_distance_threshold,
            )
            world = self._curobo_world_config
            # Disable collision with the object so the robot can reach into it
            ignore_obstacle_names = [getattr(self, "_curobo_world_object_name", object_name.replace(" ", "_"))]
        else:
            ignore_obstacle_names = []

        obs = self._env.get_observation()
        start_joint_position = obs["robot_joint_pos"]

        success, joint_traj, goalset_idx = _get_curobo_api().plan_to_grasp_poses(
            world,
            start_joint_position,
            grasps_to_try,
            use_world_collision=use_world_collision,
            robot_collision_sphere_buffer=robot_collision_sphere_buffer,
            collision_activation_distance=collision_activation_distance,
            ignore_obstacle_names=ignore_obstacle_names if use_world_collision else None,
            **kwargs,
        )
        return success, joint_traj, goalset_idx

    def execute_joint_trajectory(
        self,
        joint_trajectory: np.ndarray,
        *,
        subsample: int = 1,
        tolerance: float = 0.01,
        max_steps: int = 120,
    ) -> None:
        """Execute a joint-space trajectory (T, 7) by moving to each waypoint with move_to_joints_blocking.

        Args:
            joint_trajectory: (T, 7) joint positions in radians.
            subsample: Use every Nth waypoint (1 = all). Larger values speed up execution. Default is 1.
            tolerance: Passed to move_to_joints_blocking. Default is 0.01.
            max_steps: Passed to move_to_joints_blocking. Default is 120.
        """
        traj = np.asarray(joint_trajectory, dtype=np.float64)
        if traj.ndim != 2 or traj.shape[1] < 7:
            raise ValueError(f"joint_trajectory must be (T, 7), got shape {traj.shape}")
        indices = list(range(0, len(traj), subsample))
        if indices and indices[-1] != len(traj) - 1:
            indices.append(len(traj) - 1)
        for i in indices:
            joints = traj[i, :7]
            self._env.move_to_joints_blocking(
                joints, tolerance=tolerance, max_steps=max_steps
            )
    
    def update_curobo_world_with_object(
        self,
        object_name: str,
        *,
        object_mask: np.ndarray | None = None,
        camera_name: str | None = None,
        robot_distance_threshold: float = 0.15,
        robot_file: str = "franka.yml",
        object_name_in_world: str | None = None,
        scene_name: str = "scene",
        **kwargs: Any,
    ) -> Any:
        """Build CuRobo world from current observation with object/scene split (robot excluded) and store it.

        Uses create_curobo_world_from_depth_with_object: creates two separate meshes:
        - Object mesh (from object_mask)
        - Scene mesh (everything else)

        Robot points are excluded so the start configuration is not in collision. Use this
        before plan_with_grasped_object to attach the object and plan motion.

        Args:
            object_name: Name of the object (used to get object_mask if object_mask is None).
            object_mask: Optional precomputed mask (H, W). If None, get_object_mask(object_name) is used.
            camera_name: Camera to use; default is self.camera_name.
            robot_distance_threshold: Distance (m) to exclude points near the robot. Default is 0.15.
            robot_file: CuRobo robot config for segmenter. Default is 'franka.yml'.
            object_name_in_world: Name for the object in WorldConfig (default: object_name, spaces → underscores).
            scene_name: Name for the scene mesh in WorldConfig. Default is 'scene'.
            **kwargs: Passed to create_curobo_world_from_depth_with_object.

        Returns:
            The WorldConfig that was stored in self._curobo_world_config.
        """
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        elif depth.ndim == 2:
            pass
        else:
            raise ValueError(f"Depth image has invalid shape: {depth.shape}")
        depth = np.asarray(depth, dtype=np.float64)
        intrinsics = np.asarray(obs[cam]["intrinsics"], dtype=np.float64)
        pose = obs[cam]["pose"]
        camera_pose_4x4 = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=pose[3:]),
            translation=np.asarray(pose[:3], dtype=np.float64),
        ).as_matrix()
        robot_joint_pos = np.asarray(obs["robot_joint_pos"], dtype=np.float64)

        if object_mask is None:
            object_mask = self.get_object_mask(object_name)
        if object_mask is None:
            raise ValueError(f"Could not get object mask for '{object_name}' to create world with object/scene split")
        mask_bool = np.asarray(object_mask, dtype=bool)
        if getattr(self._env, "output_dir", None):
            rgb = np.asarray(obs[cam]["images"]["rgb"])
            self._save_rgb_with_object_mask(rgb, mask_bool, object_name, suffix="world")

        # World-safe name (no spaces) for CuRobo lookup
        world_object_name = object_name_in_world if object_name_in_world is not None else object_name
        mesh_name = world_object_name.replace(" ", "_")
        # Place object mesh at current EE pose so the world matches the grasped location (fixes wrong position in planning/debug)
        ee_pos, ee_quat_wxyz = self.get_ee_pose()
        world = _get_curobo_api().create_curobo_world_from_depth_with_object(
            depth,
            object_mask,
            intrinsics,
            camera_pose=camera_pose_4x4,
            robot_joint_position=robot_joint_pos,
            robot_file=robot_file,
            robot_distance_threshold=robot_distance_threshold,
            object_name=mesh_name,
            scene_name=scene_name,
            object_pose_override=(ee_pos, ee_quat_wxyz),
            **kwargs,
        )
        self._curobo_world_config = world
        self._curobo_world_object_name = mesh_name
        return world

    def plan_with_grasped_object(
        self,
        target_pose: tuple[np.ndarray, np.ndarray],
        object_name: str,
        *,
        object_pose: tuple[np.ndarray, np.ndarray] | None = None,
        object_mask: np.ndarray | None = None,
        world_config: Any = None,
        robot_collision_sphere_buffer: float | None = -0.01,
        collision_activation_distance: float | None = 0.01,
        **kwargs: Any,
    ) -> tuple[bool, np.ndarray | None]:
        """Plan a collision-free trajectory to move a grasped object to a target pose.

        NOTE: the grasped object must not be in collision with the scene before calling this function. First lift the object then plan the trajectory to the target pose.

        If object_mask is provided, the CuRobo world is rebuilt from the current observation
        so the object mesh is at its current (e.g. post-lift) position; collision between
        object and scene is enabled. The object is then attached to the robot and motion
        is planned to the target pose.

        Args:
            target_pose: (position (3,), quaternion_wxyz (4,)) target pose in world frame (e.g. basket).
            object_name: Name of the object to attach (used for world mesh name: spaces → underscores).
            object_pose: Optional (position, quat_wxyz) of object; unused for now, for API consistency. Default is None.
            object_mask: If provided, rebuild world from current observation with this mask before planning. Default is None.
            world_config: Optional WorldConfig. If None, uses stored or rebuilds when object_mask given. Default is None.
            robot_collision_sphere_buffer: Override robot collision_sphere_buffer (m). Default is -0.01m.
            collision_activation_distance: Distance (m) to activate collision cost. Default is 0.01m.
            **kwargs: Passed through to plan_with_grasped_object.

        Returns:
            (success, joint_trajectory): joint_trajectory is (T, 7) or None.
        """
        if object_mask is not None:
            self.update_curobo_world_with_object(
                object_name,
                object_mask=object_mask,
                robot_distance_threshold=0.15,
            )
        world = world_config if world_config is not None else self._curobo_world_config
        if world is None:
            raise ValueError(
                "No world_config available. Call update_curobo_world_with_object (or pass object_mask) first."
            )

        obs = self._env.get_observation()
        start_joint_position = obs["robot_joint_pos"]
        object_name_for_attach = getattr(
            self, "_curobo_world_object_name", None
        ) or object_name.replace(" ", "_")

        debug_out_dir = getattr(self._env, "output_dir", None)
        success, joint_traj = _get_curobo_api().plan_with_grasped_object(
            world,
            start_joint_position,
            target_pose,
            object_name_for_attach,
            robot_collision_sphere_buffer=robot_collision_sphere_buffer,
            collision_activation_distance=collision_activation_distance,
            debug_out_dir=debug_out_dir,
            **kwargs,
        )
        return success, joint_traj
