import cv2
import os

def play_depth_segment(rgb_video_path, depth_folder_path, start_time_sec, end_time_sec):
    # 1. RGB 영상에서 원래의 FPS 확인하기
    cap = cv2.VideoCapture(rgb_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    if fps == 0 or fps != fps:
        fps = 30.0
        
    # 2. 입력받은 시간을 프레임 번호로 변환
    start_frame = int(start_time_sec * fps)
    end_frame = int(end_time_sec * fps)
    
    print("-" * 50)
    print(f"▶ 원본 영상 FPS: {fps}")
    print(f"▶ 타겟 시간대: {start_time_sec}초 ~ {end_time_sec}초")
    print(f"▶ 추출된 프레임 구간: {start_frame}번째 ~ {end_frame}번째 프레임")
    print("-" * 50)
    
    # 3. Depth 폴더에서 png 파일 목록 불러오기 및 숫자 오름차순 정렬
    if not os.path.exists(depth_folder_path):
        print(f"에러: Depth 폴더 경로를 찾을 수 없습니다 -> {depth_folder_path}")
        return

    depth_files = [f for f in os.listdir(depth_folder_path) if f.endswith('.png')]
    depth_files.sort(key=lambda x: int(x.split('.')[0]))
    
    if start_frame >= len(depth_files):
        print("에러: 시작 프레임이 폴더에 있는 Depth 이미지 개수를 초과했습니다.")
        return
        
    # 4. 재생할 구간의 파일 목록 슬라이싱
    target_files = depth_files[start_frame:min(end_frame + 1, len(depth_files))]
    
    # 5. 영상 재생 루프
    print(f"총 {len(target_files)}장의 Depth 프레임 재생을 시작합니다. (종료하려면 'q' 입력)")
    delay = int(1000 / fps)
    
    for file_name in target_files:
        img_path = os.path.join(depth_folder_path, file_name)
        
        # 16비트 Depth 이미지 읽기
        depth_img = cv2.imread(img_path, cv2.IMREAD_ANYDEPTH)
        
        if depth_img is not None:
            # 8비트 정규화 및 히트맵 컬러 적용
            normalized_img = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            color_depth = cv2.applyColorMap(normalized_img, cv2.COLORMAP_JET)
            
            # 프레임 번호 텍스트 추가
            current_frame_num = file_name.split('.')[0]
            cv2.putText(color_depth, f"Frame: {current_frame_num}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            cv2.imshow('Depth Video Playback', color_depth)
            
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            print("재생이 사용자에 의해 중단되었습니다.")
            break
            
    cv2.destroyAllWindows()
    print("재생이 완료되었습니다.")

# ==========================================
# 실행 부분
# ==========================================
if __name__ == "__main__":
    # 알려주신 RGB 영상 절대 경로
    RGB_VIDEO = "/home/junhee/Sim2Real_Intentions/2026_02_19_1/2026_02_19_12_23_21/t_cam2_rgb.mp4"
    
    # RGB 영상과 같은 폴더 내의 depth 폴더로 추정 (실제 폴더명에 맞게 수정 필요)
    DEPTH_DIR = "/home/junhee/Sim2Real_Intentions/2026_02_19_1/2026_02_19_12_23_21/t_cam2_depth" 
    
    # 시간 설정 (1분 54초 = 114초, 3분 48초 = 228초)
    START_SEC = 114
    END_SEC   = 228
    
    play_depth_segment(RGB_VIDEO, DEPTH_DIR, START_SEC, END_SEC)