# envs/ur5_grasp_env.py

import os
import time
import numpy as np
import pybullet as p
import pybullet_data


class SimplePandaGraspEnv:
    """
    Minimal PyBullet-based grasping environment using a Panda arm.

    The environment supports:
      - curriculum over object spawn range
      - simple three-phase control (APPROACH / CLOSE / LIFT)
      - dense reward shaping for distance, lifting, holding and upward motion
      - camera rendering for RGB observations
    """

    def __init__(self, gui: bool = False, debug_camera: bool = True,
                 max_steps: int = 160, sim_substeps: int = 24):
        # basic simulation setup
        self.sim_substeps = sim_substeps
        self.gui = gui
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1 / 240.0)

        # scene and robot
        self.plane = p.loadURDF("plane.urdf")
        self.table = p.loadURDF(
            "table/table.urdf",
            [0.5, 0, -0.62],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,
        )
        self.robot = p.loadURDF(
            "franka_panda/panda.urdf",
            [0, 0, 0],
            useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION,
        )

        # indices
        self.ee_link = 11
        self.finger_joint_indices = [9, 10]

        # episode settings
        self.max_steps = max_steps
        self.step_counter = 0

        # physical parameters
        self._grip_force = 120.0
        self.obj_mass = 0.03
        self.friction_robot = 2.0
        self.friction_obj = 1.5

        # curriculum level: 0 (easy), 1 (medium), 2 (hard)
        self._curriculum_level = 0

        # success / hold thresholds
        self.success_lift_thresh = 0.035
        self.success_hold_steps = 3
        self.hold_bonus = 0.08

        # reward weights
        self.w_dist = 0.4
        self.w_lift = 5.0
        self.w_near_grip = 0.10
        self.pen_collision = 0.5
        self.bonus_success = 10.0
        self.w_act = 0.0

        # gating for "near + closed" reward
        self._near_grip_enabled = True

        # upward motion reward after object is held
        self.w_up_held = 0.12
        self._prev_ee_z = None

        # phase control (APPROACH / CLOSE / LIFT)
        self.phase = "APPROACH"
        self.pregrasp_z = 0.15
        self.lift_z_offset = 0.06
        self.lift_target_z = self.pregrasp_z + self.lift_z_offset

        # current gripper opening
        self.gripper_opening = 0.04

        # action smoothing
        self.prev_action = np.zeros(4, dtype=np.float32)

        # target object
        self.obj_id = self._spawn_cube()
        self._apply_dynamics()

        # initial pose and camera
        self._home()
        if debug_camera and gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=1.3,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=[0.5, 0, 0],
            )

        # initial object height and hold state
        self.obj_init_z = p.getBasePositionAndOrientation(self.obj_id)[0][2]
        self._hold_steps = 0

        # pre-grasp and lift target heights
        self.pregrasp_z = self.obj_init_z + 0.18
        self.lift_target_z = self.pregrasp_z + self.lift_z_offset

        # camera / rendering related
        self.rgb_size = (128, 128)  # (W, H)
        self._view_matrix = None
        self._proj_matrix = None
        self._renderer = (
            p.ER_TINY_RENDERER
            if not self.gui
            else p.ER_BULLET_HARDWARE_OPENGL
        )
        self._last_rgb = None

    # ------------------------------------------------------------------
    # basic environment setup
    # ------------------------------------------------------------------
    def _spawn_cube(self) -> int:
        """
        Spawn a cube at a position determined by the current curriculum level.
        """
        level = getattr(self, "_curriculum_level", 0)

        if level == 0:
            dx = np.random.uniform(-0.02, 0.02)
            dy = np.random.uniform(-0.02, 0.02)
        elif level == 1:
            dx = np.random.uniform(-0.04, 0.04)
            dy = np.random.uniform(-0.05, 0.05)
        else:
            dx = np.random.uniform(-0.06, 0.06)
            dy = np.random.uniform(-0.08, 0.08)

        obj_pos = [0.58 + dx, 0.02 + dy, 0.00]

        col_id = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[0.02, 0.02, 0.02]
        )
        vis_id = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.02, 0.02, 0.02],
            rgbaColor=[1, 0, 0, 1],
        )
        obj_id = p.createMultiBody(
            baseMass=self.obj_mass,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=obj_pos,
        )
        return obj_id

    def _apply_dynamics(self) -> None:
        """Apply friction and mass settings for fingers and object."""
        for link in self.finger_joint_indices:
            p.changeDynamics(
                self.robot,
                link,
                lateralFriction=self.friction_robot,
                rollingFriction=0.01,
                spinningFriction=0.01,
            )
        p.changeDynamics(
            self.obj_id,
            -1,
            lateralFriction=self.friction_obj,
            rollingFriction=0.01,
            spinningFriction=0.01,
            mass=self.obj_mass,
        )

    def set_curriculum(self, level: int) -> None:
        """
        Set curriculum level:
            0: object near table center (easiest)
            1: medium random range
            2: larger random range
        Takes effect on next reset().
        """
        level = int(level)
        level = max(0, min(level, 2))
        self._curriculum_level = level

    def _home(self) -> None:
        """Reset arm joints to a fixed home pose and open the gripper."""
        home = [0, -0.5, 0, -2.6, 0, 2.1, 0.8]
        for j, q in enumerate(home):
            p.resetJointState(self.robot, j, q)
        self._set_gripper(opening=0.04)

    def _set_gripper(self, opening: float = 0.04) -> None:
        """Set symmetric gripper opening angle."""
        opening = np.clip(opening, 0.0, 0.08)
        self.gripper_opening = float(opening)
        p.setJointMotorControlArray(
            self.robot,
            self.finger_joint_indices,
            controlMode=p.POSITION_CONTROL,
            targetPositions=[opening, opening],
            forces=[self._grip_force, self._grip_force],
        )

    def move_ee_to(self, target_pos, target_rpy=None, steps: int = 240) -> None:
        """
        Move end-effector to the target pose using inverse kinematics.
        """
        if target_rpy is None:
            target_rpy = [-np.pi, 0, np.pi / 2]
        quat = p.getQuaternionFromEuler(target_rpy)
        joint_positions = p.calculateInverseKinematics(
            self.robot,
            self.ee_link,
            target_pos,
            quat,
            maxNumIterations=200,
        )
        p.setJointMotorControlArray(
            self.robot,
            jointIndices=list(range(7)),
            controlMode=p.POSITION_CONTROL,
            targetPositions=joint_positions[:7],
            forces=[200] * 7,
        )
        for _ in range(steps):
            p.stepSimulation()
            if self.gui:
                time.sleep(1 / 240.0)

    # ------------------------------------------------------------------
    # observation / helpers
    # ------------------------------------------------------------------
    def _get_ee_pos(self) -> np.ndarray:
        """Return end-effector position as np.array."""
        return np.array(
            p.getLinkState(self.robot, self.ee_link)[0], dtype=np.float32
        )

    def _get_obj_pos(self) -> np.ndarray:
        """Return object base position as np.array."""
        return np.array(
            p.getBasePositionAndOrientation(self.obj_id)[0],
            dtype=np.float32,
        )

    def _get_gripper_opening(self) -> float:
        """Return current average opening of finger joints."""
        js = p.getJointStates(self.robot, self.finger_joint_indices)
        return float((js[0][0] + js[1][0]) * 0.5)

    def _robot_object_collision(self) -> bool:
        """
        Check if any non-finger robot link collides with the table, plane or object.
        """
        # robot-table
        if p.getContactPoints(self.robot, self.table):
            return True
        # robot-plane
        if p.getContactPoints(self.robot, self.plane):
            return True

        # robot-object
        cps = p.getContactPoints(self.robot, self.obj_id)
        if not cps:
            return False

        for cp in cps:
            linkA = cp[3]
            if linkA not in self.finger_joint_indices:
                return True
        return False

    def _is_held(self) -> bool:
        """
        Heuristic: object is held if fingers contact the object and gripper is mostly closed.
        """
        opening = self._get_gripper_opening()
        cps = p.getContactPoints(self.robot, self.obj_id)
        finger_contacts = [
            cp for cp in cps if cp[3] in self.finger_joint_indices
        ]
        return (len(finger_contacts) >= 1) and (opening < 0.02)

    # ------------------------------------------------------------------
    # camera rendering
    # ------------------------------------------------------------------
    def _ensure_camera(self) -> None:
        """Initialize camera view / projection matrices if needed."""
        if self._view_matrix is not None and self._proj_matrix is not None:
            return
        cam_target = [0.55, 0.0, 0.02]
        cam_distance = 0.85
        yaw, pitch, roll = 55, -35, 0
        self._view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=cam_target,
            distance=cam_distance,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            upAxisIndex=2,
        )
        self._proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=1.0, nearVal=0.01, farVal=3.0
        )

    def _render_rgb(self) -> np.ndarray:
        """Return an (H, W, 3) uint8 RGB image."""
        self._ensure_camera()
        W, H = self.rgb_size
        w_, h_, rgba, depth, seg = p.getCameraImage(
            width=W,
            height=H,
            viewMatrix=self._view_matrix,
            projectionMatrix=self._proj_matrix,
            renderer=self._renderer,
        )
        rgb = np.reshape(rgba, (h_, w_, 4))[..., :3].astype(np.uint8)
        return rgb

    def get_rgb(self) -> np.ndarray:
        """Public API for fetching the latest RGB frame."""
        self._last_rgb = self._render_rgb()
        return self._last_rgb

    def render(self, mode: str = "human"):
        """
        Gym-style render API.
        mode == "rgb_array" returns an RGB image, otherwise None.
        """
        if mode == "rgb_array":
            return self._render_rgb()
        return None

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def reset(self):
        """Reset simulation, robot, object and internal state."""
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1 / 240.0)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        self.plane = p.loadURDF("plane.urdf")
        self.table = p.loadURDF(
            "table/table.urdf",
            [0.5, 0, -0.62],
            useFixedBase=True,
        )
        self.robot = p.loadURDF(
            "franka_panda/panda.urdf",
            [0, 0, 0],
            useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION,
        )
        self.ee_link = 11
        self.finger_joint_indices = [9, 10]

        self.obj_id = self._spawn_cube()
        self._apply_dynamics()
        self._home()

        self.step_counter = 0
        self._hold_steps = 0
        self.obj_init_z = p.getBasePositionAndOrientation(self.obj_id)[0][2]

        self.phase = "APPROACH"
        self.prev_action = np.zeros(4, dtype=np.float32)

        self._near_grip_enabled = True
        self._prev_ee_z = self._get_ee_pos()[2]

        self.pregrasp_z = self.obj_init_z + 0.18
        self.lift_target_z = self.pregrasp_z + self.lift_z_offset

        self._view_matrix = None
        self._proj_matrix = None

        return self._get_obs()

    def _get_obs(self):
        """Return observation dict with state and RGB image."""
        ee = self._get_ee_pos()
        obj = self._get_obj_pos()
        state = np.array(list(ee) + list(obj), dtype=np.float32)
        rgb = self._render_rgb()
        return {"state": state, "rgb": rgb}

    def step(self, action):
        """
        Step the environment with a 4D action:
            action[:3]: end-effector XY/Z delta (after smoothing)
            action[3]:  gripper control signal
        Uses a simple phase controller (APPROACH, CLOSE, LIFT).
        """
        self.step_counter += 1
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # smooth actions to reduce jitter
        alpha = 0.3
        action = (1.0 - alpha) * self.prev_action + alpha * action
        self.prev_action = action.copy()

        scale = 0.02
        cur = self._get_ee_pos()

        # phase-dependent control of target pose and gripper
        if self.phase == "APPROACH":
            target_x = np.clip(cur[0] + scale * action[0], 0.35, 0.75)
            target_y = np.clip(cur[1] + scale * action[1], -0.25, 0.25)
            target_z = self.pregrasp_z

            opening = float((action[3] + 1.0) * 0.5 * 0.08)
            self._set_gripper(opening)

        elif self.phase == "CLOSE":
            target_x, target_y = cur[0], cur[1]
            target_z = self.pregrasp_z

            new_opening = max(self.gripper_opening - 0.002, 0.0)
            self._set_gripper(new_opening)

        else:  # LIFT
            target_x, target_y = cur[0], cur[1]
            target_z = min(cur[2] + 0.01, self.lift_target_z)
            self._set_gripper(self.gripper_opening)

        target_z = np.clip(target_z, 0.0, 0.6)
        target = [target_x, target_y, target_z]
        self.move_ee_to(target, steps=self.sim_substeps)

        ee = self._get_ee_pos()
        obj = self._get_obj_pos()
        dist = np.linalg.norm(ee - obj)
        lift_height = max(0.0, obj[2] - self.obj_init_z)

        # phase transitions
        if self.phase == "APPROACH":
            if dist < 0.025:
                self.phase = "CLOSE"
        elif self.phase == "CLOSE":
            if self.gripper_opening < 0.01 or self._is_held():
                self.phase = "LIFT"

        # reward components
        r_dist = -self.w_dist * dist
        r_lift = self.w_lift * lift_height

        opening_now = self.gripper_opening
        near = dist < 0.05
        closed = opening_now < 0.02
        r_near_grip = 0.0
        if self._near_grip_enabled and near and closed:
            r_near_grip = self.w_near_grip

        collision = self._robot_object_collision()
        r_collision = -self.pen_collision if collision else 0.0
        r_act = -self.w_act * float(np.linalg.norm(action[:3]))

        held_now = self._is_held()
        if held_now:
            self._hold_steps += 1
            self._near_grip_enabled = False
        else:
            self._hold_steps = 0

        r_hold = (
            self.hold_bonus
            if (held_now and lift_height > self.success_lift_thresh)
            else 0.0
        )

        r_up = 0.0
        if self._prev_ee_z is not None:
            dz = float(ee[2] - self._prev_ee_z)
            if held_now and dz > 0.0:
                r_up = self.w_up_held * dz / 0.02
        self._prev_ee_z = ee[2]

        reward = (
            r_dist
            + r_lift
            + r_near_grip
            + r_collision
            + r_act
            + r_hold
            + r_up
        )

        # success and termination
        success = (
            lift_height > self.success_lift_thresh
            and self._hold_steps >= self.success_hold_steps
        )
        if success:
            reward += self.bonus_success

        done = (self.step_counter >= self.max_steps) or success

        # early failure termination
        workspace_xy = (
            0.3 <= obj[0] <= 0.8 and -0.3 <= obj[1] <= 0.3
        )
        dropped = (
            lift_height < 0.005
            and self._hold_steps == 0
            and self.step_counter > 60
        )
        too_far = dist > 0.30 and self.step_counter > 80

        if (not success) and (not done) and (
            (not workspace_xy) or dropped or too_far
        ):
            reward += -1.0
            done = True

        info = {
            "r_dist": float(r_dist),
            "r_lift": float(r_lift),
            "r_near_grip": float(r_near_grip),
            "r_collision": float(r_collision),
            "r_act": float(r_act),
            "r_hold_bonus": float(r_hold),
            "r_up": float(r_up),
            "r_total": float(reward),
            "success": bool(success),
            "held": bool(held_now),
            "hold_steps": int(self._hold_steps),
            "ee_obj_dist": float(dist),
            "lift_height": float(lift_height),
            "gripper_opening": float(opening_now),
            "step_count": int(self.step_counter),
            "phase": self.phase,
        }

        return self._get_obs(), float(reward), bool(done), info

    # ------------------------------------------------------------------
    # simple scripted demo
    # ------------------------------------------------------------------
    def attempt_simple_grasp(self) -> bool:
        """
        Scripted grasp attempt for debugging: move above, touch, close, then lift.
        """
        obj_pos = self._get_obj_pos()
        above = [obj_pos[0], obj_pos[1], obj_pos[2] + 0.20]
        touch = [obj_pos[0], obj_pos[1], obj_pos[2] + 0.02]
        lift = [obj_pos[0], obj_pos[1], obj_pos[2] + 0.25]

        self.move_ee_to(above)
        self.move_ee_to(touch)
        self._set_gripper(0.0)

        for _ in range(120):
            p.stepSimulation()
            if self.gui:
                time.sleep(1 / 240.0)

        self.move_ee_to(lift)
        final_pos = self._get_obj_pos()
        return final_pos[2] > obj_pos[2] + 0.05

    def close(self) -> None:
        """Disconnect pybullet client."""
        if self.cid >= 0:
            p.disconnect(self.cid)
            self.cid = -1
