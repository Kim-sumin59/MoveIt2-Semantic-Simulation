import sys
import os
import numpy as np
import pinocchio as pin
import time
from scipy.spatial import KDTree

# 1. 방금 다운로드한 example-robot-data 폴더 경로 지정
# (현재 폴더에 git clone 했다고 가정)
current_dir = os.path.dirname(os.path.abspath(__file__))
erd_path = os.path.join(current_dir, "example-robot-data")
urdf_path = os.path.join(erd_path, "robots", "panda_description", "urdf", "panda.urdf")
mesh_dir = os.path.join(erd_path, "robots")

if not os.path.exists(urdf_path):
    print(f"❌ URDF 파일을 찾을 수 없습니다: {urdf_path}")
    print("터미널에서 'git clone https://github.com/Gepetto/example-robot-data.git'를 먼저 실행하세요.")
    sys.exit(1)

print("🔥 Franka 동역학 기반 2.0m LUT 굽기를 시작합니다...")

# 2. Pinocchio를 이용해 URDF 직접 로드
print("Franka 로봇 모델을 불러오는 중...")
# Mesh 파일들을 찾을 수 있도록 mesh_dir을 같이 넘겨줍니다.
model = pin.buildModelFromUrdf(urdf_path)
data = model.createData()

# 끝단 관절(panda_joint7 또는 link8) ID 가져오기
# 모델에 따라 이름이 다를 수 있으니 안전하게 확인
try:
    end_effector_id = model.getJointId("panda_joint7")
except:
    end_effector_id = model.getJointId("panda_joint7_joint") # 대체 이름 확인

# --- 이후 27만 개 격자 생성 및 연산 로직은 이전과 동일합니다 ---
grid_res = 0.05
x_vals = np.arange(-2.0, 2.0 + grid_res, grid_res)
y_vals = np.arange(-2.0, 2.0 + grid_res, grid_res)
z_vals = np.arange(0.0, 2.0 + grid_res, grid_res)
X, Y, Z = np.meshgrid(x_vals, y_vals, z_vals, indexing='ij')
grid_points = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T

def solve_ik_and_get_mass(target_pos):
    """주어진 위치(x,y,z)에 대한 역구동학(IK)을 풀고 최대 유효 질량을 반환합니다."""
    # 로봇 팔의 물리적 한계 (약 0.85m)를 넘어가면 계산하지 않음
    if np.linalg.norm(target_pos) > 0.85:
        return 9999.0 # 팔이 닿지 않는 구역 (무한대 질량 -> 최대 속도 허용)

    oMdes = pin.SE3(np.eye(3), np.array(target_pos))
    q = pin.neutral(model) # 초기 관절 각도
    
    # [Pinocchio 기본 IK 솔버]
    eps, IT_MAX, DT = 1e-4, 1000, 1e-1
    success = False
    for i in range(IT_MAX):
        pin.forwardKinematics(model, data, q)
        dMi = oMdes.actInv(data.oMi[end_effector_id])
        err = pin.log(dMi).vector
        if np.linalg.norm(err) < eps:
            success = True
            break
        J_ik = pin.computeJointJacobian(model, data, q, end_effector_id)
        v = - J_ik.T.dot(np.linalg.solve(J_ik.dot(J_ik.T) + 1e-6 * np.eye(6), err))
        q = pin.integrate(model, q, v * DT)
        
    if not success:
        return 9999.0 # 특이점(Singularity) 구역

    # [동역학 계산: 질량 행렬(M)과 자코비안(J)]
    pin.computeJointJacobians(model, data, q)
    pin.crba(model, data, q) 
    
    M = data.M
    J = pin.getJointJacobian(model, data, end_effector_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    J_v = J[:3, :] # 위치 제어용(병진) 자코비안만 추출
    
    # [최대 유효 질량 계산]
    M_inv = np.linalg.inv(M)
    Lambda_inv = J_v @ M_inv @ J_v.T
    
    # 고유값(Eigenvalues) 분석을 통해 가장 무거운(Worst-case) 방향의 질량 추출
    eigvals = np.linalg.eigvals(Lambda_inv)
    min_eigval = np.min(eigvals)
    
    if min_eigval < 1e-6:
        return 9999.0
        
    m_eff_max = 1.0 / min_eigval
    return float(m_eff_max)

# 3. 모든 27만 개 격자점에 대해 연산 수행
start_time = time.time()
m_eff_values = np.zeros(len(grid_points))

total_points = len(grid_points)
print(f"총 {total_points}개의 좌표에 대한 IK 및 동역학 연산을 시작합니다. (약 1~2분 소요)")

for i, pos in enumerate(grid_points):
    m_eff_values[i] = solve_ik_and_get_mass(pos)
    if i % 20000 == 0 and i > 0:
        print(f"진행률: {i}/{total_points} ({(i/total_points)*100:.1f}%)")

print(f"✅ 연산 완료! 총 소요 시간: {time.time() - start_time:.2f}초")

# 4. KDTree 생성 및 파일로 저장
valid_mask = m_eff_values < 9999.0
valid_points = grid_points[valid_mask]
valid_m_eff = m_eff_values[valid_mask]

print(f"저장되는 유효 데이터(팔이 닿는 공간) 개수: {len(valid_points)}개")

np.savez_compressed("franka_lut_data.npz", points=valid_points, m_eff=valid_m_eff)
print("🎉 franka_lut_data.npz 파일로 완벽하게 구워졌습니다!")