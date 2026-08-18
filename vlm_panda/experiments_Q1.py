import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
import json
import csv
import math
import os
import argparse
from pathlib import Path
import numpy as np
import time
from scipy.spatial.transform import Rotation as R
from vla_policy_helpers import parse_whole_robot_distance_event

class MetricEvaluator(Node):
    def __init__(self, scenario, difficulty, results_root=None):
        super().__init__('metric_evaluator')
        self.scenario = scenario
        self.task_difficulty = difficulty.upper()
        self.sub_command = self.create_subscription(String, '/vla/command', self.command_callback, 10)
        self.sub_status = self.create_subscription(String, '/vla/execution_status', self.status_callback, 10)
        self.sub_robot_distance = self.create_subscription(
            String, '/vla/robot_distance', self.robot_distance_callback, 10)
        
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_timer = self.create_timer(0.05, self.record_tf) # 20Hz 기록

        self.is_recording = False
        self.is_carrying = False  # 💡 [핵심] C++에서 물체를 들고 있는 구간만 True가 됨
        self.episode_count = 0
        
        self.current_trajectory = [] # 전체 궤적 (Q1S2 거리 측정용)
        self.carry_trajectory = []   # 들고 이동하는 구간 궤적 (Q1S1 각도 측정용)
        
        self.start_orientation = None
        self.carry_planning_time = 0.0
        self.failure_reason: str = "" 
        self.approach_dir: str = "TOP_DOWN"
        self.obstacle_pos = None
        self.obstacle_tag = None
        self.obstacle_name = "Unknown"
        self.robot_distance_samples = []
        self.robot_distance_invalid_reason = ""
        self.current_mode = "Unknown"
        self.last_failure_reason = ""
        self.results_root = Path(results_root).expanduser().resolve() if results_root else Path(__file__).resolve().parent
        self.results_root.mkdir(parents=True, exist_ok=True)

        self.init_csv()

    def init_csv(self):
        script_dir = str(self.results_root)

        if self.scenario == "Q1S1":
            self.csv_filename = os.path.join(script_dir, "q1s1_safety_metrics.csv")
            if not os.path.exists(self.csv_filename):
                with open(self.csv_filename, mode='w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["Episode", "Difficulty", "Mode", "Success", "Max_Angle_Error_deg", "Is_Violated", "Planning_Time_s", "Path_Length_m", "Failure_Reason"])
        elif self.scenario == "Q1S2":
            self.csv_filename = os.path.join(script_dir, "q1s2_detour_metrics.csv")
            if not os.path.exists(self.csv_filename):
                with open(self.csv_filename, mode='w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["Episode", "Mode", "Obstacle_Type", "Min_Distance_m", "Success", "Path_Length_m"])
        elif self.scenario == "Q3":
            self.csv_filename = os.path.join(script_dir, "q3_success_metrics.csv")
            if not os.path.exists(self.csv_filename):
                with open(self.csv_filename, mode='w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["Episode", "Difficulty", "Success", "Failure_Reason", "Path_Length_m"])

    def command_callback(self, msg):
        try:
            data = json.loads(msg.data)
            if data.get("task_type") in ["PICK_AND_PLACE", "PICK", "POUR", "MOVE_TO"]:
                self.get_logger().info(f"▶️ [Episode {self.episode_count + 1}] 명령 수신! (전체 궤적 기록 대기)")
                self.is_recording = True
                self.approach_dir = data.get("target", {}).get("approach_direction", "TOP_DOWN")
                self.is_carrying = False
                
                target_data = data.get("target", {})
                kinematics_data = target_data.get("kinematics", data.get("kinematics", {}))
                keep_upright = kinematics_data.get("keep_upright", False)
                self.current_mode = "ours" if keep_upright else "baseline"
                
                self.current_trajectory = []
                self.carry_trajectory = []
                self.start_orientation = None
                
                if self.scenario == "Q1S2":
                    obstacles = data.get("obstacles", [])
                    self.obstacle_pos = None
                    self.obstacle_tag = None
                    self.robot_distance_samples = []
                    self.robot_distance_invalid_reason = ""
                    best_dist_to_center = 999.0
                    
                    target_x, target_y = 0.45, 0.05 
                    
                    for obs in obstacles:
                        bbox = obs.get("bbox_3d", [0, 0, 0])
                        dist = math.hypot(bbox[0] - target_x, bbox[1] - target_y)
                        
                        if dist < best_dist_to_center:
                            best_dist_to_center = dist
                            self.obstacle_pos = (bbox[0], bbox[1], bbox[2])
                            raw_tag = obs.get("tag", "Unknown").lower()
                            self.obstacle_tag = obs.get("tag")
                            
                            if "spam" in raw_tag or "meat" in raw_tag or "can" in raw_tag:
                                self.obstacle_name = f"SPAM_Low [{raw_tag}]"
                            elif "mug" in raw_tag or "cup" in raw_tag or "ceramic" in raw_tag:
                                self.obstacle_name = f"MUG_High [{raw_tag}]"
                            else:
                                self.obstacle_name = f"Detected [{raw_tag}]"
                                
                    if self.obstacle_pos:
                        self.get_logger().info(f"🎯 중앙 장애물 포착: {self.obstacle_name} @ {self.obstacle_pos}")

        except Exception as e:
            self.get_logger().error(f"Command 파싱 에러: {e}")

    def robot_distance_callback(self, msg):
        if not self.is_recording or self.scenario != "Q1S2" or not self.obstacle_tag:
            return
        try:
            sample = parse_whole_robot_distance_event(
                json.loads(msg.data), self.obstacle_tag)
            if sample is None:
                return
            if sample["valid"]:
                self.robot_distance_samples.append(sample)
                self.robot_distance_invalid_reason = ""
            else:
                self.robot_distance_invalid_reason = sample["failure_reason"]
        except (json.JSONDecodeError, ValueError) as error:
            self.robot_distance_invalid_reason = f"INVALID_DISTANCE_EVENT:{error}"
            self.get_logger().error(
                f"Q1S2 whole-robot distance event rejected: {error}")

    def status_callback(self, msg):
        if not self.is_recording:
            return
            
        try:
            data = json.loads(msg.data)
            status = data.get("status", "")
            
            if status == "CARRY_START":
                self.is_carrying = False
                self.get_logger().info("📦 [C++] 파지 신호 수신!")

            elif status == "CARRY_END":
                self.is_carrying = False
                self.carry_planning_time = data.get("planning_time_s", 0.0)
                self.get_logger().info("🎯 [C++] 하강 신호 수신!")
            
            elif status == "CARRY_MOVE_START":
                self.is_carrying = True   # 이제부터 carry_trajectory 쌓기
                if len(self.current_trajectory) > 0:
                    self.start_orientation = self.current_trajectory[-1][3]
                self.get_logger().info("🚀 [C++] 이동 시작!")
            
            elif status == "ABORTED":
                self.failure_reason = f"{data.get('failed_step', '')}:{data.get('reason', '')}"
                self.is_recording = False
                self.is_carrying = False
                self.episode_count += 1
                self.get_logger().info(f"⏹️ [Episode {self.episode_count}] 태스크 종료. (상태: ABORTED, 원인: {self.failure_reason})")
                self.evaluate_metrics(False)

            elif status == "SUCCESS":
                self.failure_reason = ""
                self.is_recording = False
                self.is_carrying = False
                self.episode_count += 1
                self.get_logger().info(f"⏹️ [Episode {self.episode_count}] 태스크 종료. (상태: SUCCESS)")
                self.evaluate_metrics(True)
                
        except Exception as e:
            pass

    def record_tf(self):
        if not self.is_recording: return
        try:
            t = self.tf_buffer.lookup_transform('panda_link0', 'panda_link8', rclpy.time.Time())
            x, y, z = t.transform.translation.x, t.transform.translation.y, t.transform.translation.z
            quat = [t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w]
            
            pt = (x, y, z, quat, time.time())
            self.current_trajectory.append(pt)
            
            if self.is_carrying:
                self.carry_trajectory.append(pt)
                    
        except Exception:
            pass 

    def evaluate_metrics(self, is_success):
        if len(self.current_trajectory) == 0 and self.scenario != "Q1S2":
            if not is_success:
                with open(self.csv_filename, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if self.scenario == "Q1S1":
                        writer.writerow([self.episode_count, self.task_difficulty,
                                        self.current_mode, False, 0.0, False,
                                        0.0, 0.0, self.failure_reason])
            return

        if self.scenario == "Q1S1":
            max_angle_error = 0.0
            path_length = 0.0
            angle_errors_over_time = [] 
            
            if len(self.carry_trajectory) > 0 and self.start_orientation:
                r_start = R.from_quat(self.start_orientation)
                z_vec_start = r_start.apply([0.0, 0.0, 1.0])

                for pt in self.carry_trajectory:
                    r_current = R.from_quat(pt[3])
                    z_vec_current = r_current.apply([0.0, 0.0, 1.0])
                    cos_theta = np.clip(np.dot(z_vec_start, z_vec_current), -1.0, 1.0)
                    angle_deg = math.degrees(np.arccos(cos_theta))
                    max_angle_error = max(max_angle_error, angle_deg)
                    angle_errors_over_time.append({
                        "t": pt[4] - self.carry_trajectory[0][4],
                        "angle_deg": angle_deg
                    })

                trajectory_points = np.array([p[:3] for p in self.carry_trajectory])
                path_length = np.sum(np.linalg.norm(np.diff(trajectory_points, axis=0), axis=1))
            
            if angle_errors_over_time:
                log_path = os.path.join(str(self.results_root),
                    f"tilt_log_ep{self.episode_count}_{self.current_mode}.csv")
                with open(log_path, 'a', newline='') as f:
                    lw = csv.DictWriter(f, fieldnames=["t", "angle_deg"])
                    lw.writeheader()
                    lw.writerows(angle_errors_over_time)
            else:
                self.get_logger().warn("⚠️ Carry 구간 데이터가 충분하지 않습니다 (Pick 중단 등)")

            is_violated = True if max_angle_error > 15.0 else False
            
            self.get_logger().info(f"📉 [Q1S1 결과] 비행 구간({len(self.carry_trajectory)}프레임) 순수 기울기 오차: {max_angle_error:.2f}도 | 위반: {is_violated}")
            
            with open(self.csv_filename, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([self.episode_count, self.task_difficulty, self.current_mode, is_success, round(max_angle_error, 2), is_violated, round(self.carry_planning_time, 4), round(path_length, 3), self.failure_reason])


        elif self.scenario == "Q1S2":
            min_dist = None
            closest_robot_link = ""
            in_collision = False
            distance_failure_reason = self.robot_distance_invalid_reason
            path_length = 0.0

            if self.robot_distance_samples:
                minimum_sample = min(
                    self.robot_distance_samples,
                    key=lambda sample: sample["robot_min_distance_m"])
                min_dist = minimum_sample["robot_min_distance_m"]
                closest_robot_link = minimum_sample["closest_robot_link"]
                in_collision = any(
                    sample["in_collision"]
                    for sample in self.robot_distance_samples)
                distance_failure_reason = ""
            elif not distance_failure_reason:
                distance_failure_reason = "WHOLE_ROBOT_DISTANCE_UNAVAILABLE"
                    
            if len(self.current_trajectory) > 1:
                trajectory_points = np.array([p[:3] for p in self.current_trajectory])
                path_length = np.sum(np.linalg.norm(np.diff(trajectory_points, axis=0), axis=1))
            
            distance_text = f"{min_dist:.3f}m" if min_dist is not None else "INVALID"
            self.get_logger().info(
                f"📉 [Q1S2 결과] 대상: {self.obstacle_name} | "
                f"whole-robot 최소 이격 거리: {distance_text} | "
                f"closest_link={closest_robot_link or 'N/A'} | "
                f"collision={in_collision} | 경로 길이: {path_length:.3f}m")
            
            with open(self.csv_filename, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.episode_count,
                    self.current_mode,
                    self.obstacle_name,
                    round(min_dist, 3) if min_dist is not None else "",
                    is_success,
                    round(path_length, 3),
                ])
                
            traj_filename = str(
                self.results_root /
                f"q1s2_traj_{self.obstacle_name.split(' ')[0]}.csv")
            file_exists = os.path.exists(traj_filename)
            with open(traj_filename, mode='a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Episode", "X", "Y", "Z"])
                for pt in self.current_trajectory:
                    writer.writerow([self.episode_count, round(pt[0], 4), round(pt[1], 4), round(pt[2], 4)])
        elif self.scenario == "Q3":
            path_length = 0.0
            if len(self.current_trajectory) > 1:
                trajectory_points = np.array([p[:3] for p in self.current_trajectory])
                path_length = np.sum(np.linalg.norm(np.diff(trajectory_points, axis=0), axis=1))

            q3_failure_reason = self.failure_reason.rsplit(":", 1)[-1] if self.failure_reason else ""

            self.get_logger().info(
                f"📉 [Q3 결과] 난이도={self.task_difficulty} | "
                f"Success={is_success} | Path={path_length:.3f}m | Reason={q3_failure_reason}")

            with open(self.csv_filename, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.episode_count, self.task_difficulty,
                    is_success, q3_failure_reason, round(path_length, 3)
                ])

def main():
    parser = argparse.ArgumentParser(description="MoveIt2 Semantic Contract Metric Evaluator")
    parser.add_argument("--scenario", type=str, required=True, choices=["Q1S1", "Q1S2", "Q3"], help="측정할 시나리오")
    parser.add_argument("--difficulty", type=str, default=os.getenv("TASK_DIFFICULTY", "HARD"), choices=["EASY", "HARD", "easy", "hard"], help="태스크 난이도 (EASY / HARD)")
    parser.add_argument(
        "--results-root",
        default=os.getenv("Q1_RESULTS_ROOT"),
        help="Q1 CSV output directory (default: script directory)")
    args = parser.parse_args()

    rclpy.init()
    node = MetricEvaluator(
        scenario=args.scenario,
        difficulty=args.difficulty,
        results_root=args.results_root)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
