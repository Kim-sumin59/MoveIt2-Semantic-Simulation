import rclpy
from rclpy.node import Node
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import PositionIKRequest
from geometry_msgs.msg import PoseStamped
import numpy as np
import matplotlib.pyplot as plt

class WorkspaceExplorer(Node):
    def __init__(self):
        super().__init__('workspace_explorer')
        
        # MoveIt 2의 IK 계산 서비스 클라이언트 생성
        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
        while not self.ik_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('MoveIt IK 서비스를 기다리는 중...')
            
        self.get_logger().info('✅ MoveIt IK 서비스 연결 완료! Task Space 스캔을 시작합니다.')

    def check_ik(self, x, y, z):
        req = GetPositionIK.Request()
        ik_request = PositionIKRequest()
        
        # 기본 Panda MoveGroup 이름 (설정에 따라 'panda_arm' 또는 'manipulator'일 수 있음)
        ik_request.group_name = 'panda_arm' 
        
        # 검증할 3D 좌표 세팅
        pose = PoseStamped()
        pose.header.frame_id = 'panda_link0' # 로봇 베이스 기준
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)
        
        # TOP_DOWN 파지 자세 고정 (Panda 기본 수직 하강 쿼터니언 - 환경에 따라 수정 필요)
        pose.pose.orientation.x = 1.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = 0.0
        pose.pose.orientation.w = 0.0
        
        ik_request.pose_stamped = pose
        ik_request.timeout.sec = 0
        ik_request.timeout.nanosec = 50000000 # 0.05초 타임아웃 (빠른 스캔을 위해)
        
        req.ik_request = ik_request
        
        # 동기식 서비스 호출
        future = self.ik_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        
        response = future.result()
        # error_code.val == 1 이면 SUCCESS (IK 해가 존재하고 충돌이 없음)
        return response.error_code.val == 1

def main():
    rclpy.init()
    explorer = WorkspaceExplorer()
    
    # 1. 탐색할 3D 격자(Grid) 범위 설정 (미터 단위)
    # X: 로봇 앞 0.2m ~ 0.8m / Y: 좌우 0.5m / Z: 바닥 근처 0.05m ~ 0.4m
    x_range = np.arange(-0.8, 0.85, 0.05)
    y_range = np.arange(-0.8, 0.85, 0.05)
    z_range = np.arange(0.05, 0.45, 0.05)
    
    reachable_points = []
    total_points = len(x_range) * len(y_range) * len(z_range)
    count = 0
    
    explorer.get_logger().info(f'🔍 총 {total_points}개의 격자점을 검사합니다. (약 1~2분 소요)')
    
    # 2. 3D 공간 스캔 루프
    for z in z_range:
        for x in x_range:
            for y in y_range:
                count += 1
                if explorer.check_ik(x, y, z):
                    reachable_points.append([x, y, z])
                
                if count % 100 == 0:
                    explorer.get_logger().info(f'진행률: {count}/{total_points} ...')

    explorer.destroy_node()
    rclpy.shutdown()
    
    # 3. 도달 가능한 작업 공간(Task Space) 3D 시각화
    if not reachable_points:
        print("도달 가능한 점이 없습니다. base_frame 이름이나 group_name을 확인해주세요.")
        return
        
    pts = np.array(reachable_points)
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 로봇 베이스 위치(0,0,0) 표시 (빨간 별)
    ax.scatter(0, 0, 0, c='red', marker='*', s=200, label='Robot Base')
    # 도달 가능한 Task Space 표시 (파란 점)
    ax.scatter(pts[:,0], pts[:,1], pts[:,2], c='blue', marker='o', alpha=0.3, label='Reachable Task Space')
    
    ax.set_xlabel('X (Forward) [m]')
    ax.set_ylabel('Y (Left/Right) [m]')
    ax.set_zlabel('Z (Up) [m]')
    ax.set_title('Panda Robot Reachable Task Space (Top-Down Orientation)')
    ax.legend()
    
    plt.show()

if __name__ == '__main__':
    main()