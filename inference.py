import argparse
import os
import os.path as osp

import torch
from torch import Tensor

from pathlib import Path
import cv2
import numpy as np

from time import time
from PIL import Image
from torchvision.transforms import transforms

from models.model import ViTPose
from utils.visualization import draw_points_and_skeleton, joints_dict
from utils.dist_util import get_dist_info, init_dist
from utils.top_down_eval import keypoints_from_heatmaps

__all__ = ['inference']


def load_model(model_cfg: dict, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    """
    ViTPose 모델을 로드하는 함수.
    이미지/동영상 공통으로 한 번만 로드해서 사용하기 위해 분리함.
    """
    vit_pose = ViTPose(model_cfg)

    # ckpt 로드 (device에 맞게 로드)
    ckpt = torch.load(ckpt_path, map_location=device)

    # 학습 시 state_dict 형태로 저장된 경우/그냥 파라미터 dict인 경우 둘 다 대응
    if 'state_dict' in ckpt:
        vit_pose.load_state_dict(ckpt['state_dict'])
    else:
        vit_pose.load_state_dict(ckpt)

    vit_pose.to(device)
    vit_pose.eval()
    print(f">>> Model loaded: {ckpt_path}")

    return vit_pose


def run_pose_on_pil_image(
    vit_pose: torch.nn.Module,
    img: Image.Image,
    img_size: tuple[int, int],
    device: torch.device,
    verbose: bool = True
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    PIL 이미지를 입력으로 받아서 포즈 추정을 수행하는 공통 함수.
    - vit_pose : 이미 로드된 ViTPose 모델
    - img      : PIL Image (RGB)
    - img_size : (width, height)
    - device   : torch.device
    - verbose  : True이면 이미지 크기, 속도 정보 출력
    반환:
      points : (N, K, 3)  (x, y, score)
      prob   : (N, K, 1)  keypoints_from_heatmaps에서 나온 score
      elapsed_time : 처리에 걸린 시간 (초)
    """
    org_w, org_h = img.size  # (width, height)

    if verbose:
        print(f">>> Original image size: {org_h} X {org_w} (height X width)")
        print(f">>> Resized image size: {img_size[1]} X {img_size[0]} (height X width)")
        print(f">>> Scale change: {org_h / img_size[1]}, {org_w / img_size[0]}")

    # 이미지 전처리 (리사이즈 + 텐서 변환)
    img_tensor = transforms.Compose(
        [
            transforms.Resize((img_size[1], img_size[0])),  # (height, width)
            transforms.ToTensor()
        ]
    )(img).unsqueeze(0).to(device)

    # 모델 추론
    tic = time()
    heatmaps = vit_pose(img_tensor).detach().cpu().numpy()  # N, 17, h/4, w/4
    elapsed_time = time() - tic

    if verbose:
        print(
            f">>> Output size: {heatmaps.shape} "
            f"---> {elapsed_time:.4f} sec. elapsed [{(elapsed_time ** -1): .1f} fps]\n"
        )

    # heatmap을 keypoints로 변환
    # center, scale은 원본 이미지 기준으로 설정
    points, prob = keypoints_from_heatmaps(
        heatmaps=heatmaps,
        center=np.array([[org_w // 2, org_h // 2]]),
        scale=np.array([[org_w, org_h]]),
        unbiased=True,
        use_udp=True
    )

    # (y, x) -> (x, y) 로 바꾸고, 확률(prob)을 마지막 채널로 concat
    points = np.concatenate([points[:, :, ::-1], prob], axis=2)  # (N, K, 3)

    return points, prob, elapsed_time


@torch.no_grad()
def inference(
    img_path: Path,
    img_size: tuple[int, int],
    model_cfg: dict,
    ckpt_path: Path,
    device: torch.device,
    save_result: bool = True
) -> np.ndarray:
    """
    단일 이미지 파일에 대해 포즈 추정을 수행하는 함수.
    기존 코드와 동일한 인터페이스를 유지하면서 내부를 공통 함수 기반으로 정리함.
    """
    # 모델 준비
    vit_pose = load_model(model_cfg=model_cfg, ckpt_path=ckpt_path, device=device)

    # 이미지 로드 (PIL Image, RGB)
    img = Image.open(img_path).convert("RGB")

    # 포즈 추론 수행
    points, prob, elapsed_time = run_pose_on_pil_image(
        vit_pose=vit_pose,
        img=img,
        img_size=img_size,
        device=device,
        verbose=True
    )

    # 시각화 및 결과 이미지 저장
    if save_result:
        for pid, point in enumerate(points):
            # PIL(RGB) -> numpy BGR (cv2용)
            img_bgr = np.array(img)[:, :, ::-1]
            img_vis = draw_points_and_skeleton(
                img_bgr.copy(),
                point,
                joints_dict()['coco']['skeleton'],
                person_index=pid,
                points_color_palette='gist_rainbow',
                skeleton_color_palette='jet',
                points_palette_samples=10,
                confidence_threshold=0.4
            )

            # 파일명 뒤에 _result 붙여 저장 (jpg 기준)
            img_path_str = str(img_path)
            if img_path_str.lower().endswith(".jpg"):
                save_name = img_path_str.replace(".jpg", "_result.jpg")
            elif img_path_str.lower().endswith(".jpeg"):
                save_name = img_path_str.replace(".jpeg", "_result.jpeg")
            elif img_path_str.lower().endswith(".png"):
                save_name = img_path_str.replace(".png", "_result.png")
            else:
                # 확장자를 모르면 그냥 뒤에 _result.jpg 붙이기
                save_name = img_path_str + "_result.jpg"

            cv2.imwrite(save_name, img_vis)
            print(f">>> Result image saved to: {save_name}")

    return points


@torch.no_grad()
def inference_video(
    video_path: Path,
    img_size: tuple[int, int],
    model_cfg: dict,
    ckpt_path: Path,
    device: torch.device,
    save_result: bool = True,
    output_fps: float | None = None
) -> None:
    """
    동영상 파일에 대해 프레임 단위로 포즈 추정을 수행하는 함수.
    결과를 <원본파일명>_result.<확장자> 형식의 동영상으로 저장.

    재생 속도 / 길이 규칙:
      - output_fps 인자를 주면 그 값을 그대로 사용 (수동 오버라이드)
      - 아니면,
        1) OpenCV로 전체 프레임을 1-pass로 읽으면서 실제 프레임 수 N 세고
           동시에 CAP_PROP_POS_MSEC을 매 프레임마다 읽어서 마지막 시각(ms)을 기록
        2) duration_sec = last_msec / 1000.0 으로 재생 시간 추정
        3) fps = N / duration_sec 으로 계산
           → 이 fps로 저장하면 결과 영상 길이 = N / fps ≒ duration_sec (원본과 같아짐)
      - POS_MSEC도 못 얻으면 CAP_PROP_FPS 사용
      - CAP_PROP_FPS가 240fps 이상처럼 비정상적으로 크면 버리고 30fps로 fallback
    """
    video_path_str = str(video_path)

    # ------------------------
    # 0. output_fps 강제 지정 시: 그 값 그대로 사용
    # ------------------------
    if output_fps is not None and output_fps > 0:
        fps = float(output_fps)
        print(f">>> 사용자가 지정한 output FPS 사용: {fps:.6f}")

        cap = cv2.VideoCapture(video_path_str)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {video_path_str}")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        base, ext = osp.splitext(video_path_str)
        if ext == "":
            ext = ".mp4"
        save_video_path = base + "_result" + ext

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(save_video_path, fourcc, fps, (width, height))

        vit_pose = load_model(model_cfg=model_cfg, ckpt_path=ckpt_path, device=device)

        frame_idx = 0
        total_tic = time()

        print(f">>> Start video inference (manual FPS)")
        print(f">>> Input video : {video_path_str}")
        print(f">>> Output video: {save_video_path}")
        print(f">>> Resolution  : {width} x {height}, FPS (output): {fps:.6f}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)

            points, prob, elapsed_time = run_pose_on_pil_image(
                vit_pose=vit_pose,
                img=img_pil,
                img_size=img_size,
                device=device,
                verbose=False
            )

            vis_frame = frame.copy()
            for pid, point in enumerate(points):
                vis_frame = draw_points_and_skeleton(
                    vis_frame,
                    point,
                    joints_dict()['coco']['skeleton'],
                    person_index=pid,
                    points_color_palette='gist_rainbow',
                    skeleton_color_palette='jet',
                    points_palette_samples=10,
                    confidence_threshold=0.4
                )

            out.write(vis_frame)

            if frame_idx % 50 == 0:
                print(f">>> Processed {frame_idx} frames...")

        total_elapsed = time() - total_tic
        print(f">>> Finished video inference. Total frames: {frame_idx}, "
              f"Total time: {total_elapsed:.2f} sec, "
              f"Avg FPS (processing speed): {frame_idx / total_elapsed:.2f}")

        cap.release()
        out.release()

        if save_result:
            print(f">>> Result video saved to: {save_video_path}")

        return

    # ------------------------
    # 1. OpenCV로 전체 프레임 수 N 세면서 POS_MSEC으로 duration 추정 (1-pass)
    # ------------------------
    cap_count = cv2.VideoCapture(video_path_str)
    if not cap_count.isOpened():
        print(f"[ERROR] Cannot open video for counting: {video_path_str}")
        return

    width = int(cap_count.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_count.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_count = 0
    last_msec = 0.0

    while True:
        ret, frame = cap_count.read()
        if not ret:
            break
        frame_count += 1
        msec = cap_count.get(cv2.CAP_PROP_POS_MSEC)
        if msec > 0:
            last_msec = msec

    cap_count.release()

    print(f">>> Actual frame_count (counted by reading): {frame_count}")
    print(f">>> Last CAP_PROP_POS_MSEC: {last_msec:.3f} ms")

    # ------------------------
    # 2. duration_sec 및 fps 계산: fps = N / duration_sec
    # ------------------------
    fps = -1.0
    if last_msec > 0 and frame_count > 0:
        duration_sec = last_msec / 1000.0
        fps = frame_count / duration_sec
        print(f">>> Estimated duration (from POS_MSEC): {duration_sec:.6f} sec")
        print(f">>> frame_count / duration 으로 계산한 FPS: {fps:.6f}")
    else:
        print(">>> POS_MSEC 기반 duration 추정 실패.")

    # ------------------------
    # 3. duration 기반 계산 실패 시: CAP_PROP_FPS 시도 (비정상 값 필터링)
    # ------------------------
    if fps <= 0 or np.isnan(fps) or fps > 240.0:
        cap_tmp = cv2.VideoCapture(video_path_str)
        if cap_tmp.isOpened():
            fps_cap = cap_tmp.get(cv2.CAP_PROP_FPS)
            cap_tmp.release()
            print(f">>> OpenCV CAP_PROP_FPS raw value: {fps_cap}")
            if fps_cap > 0 and not np.isnan(fps_cap) and fps_cap <= 240.0:
                fps = fps_cap
                print(f">>> CAP_PROP_FPS를 사용합니다: {fps:.6f}")
            else:
                print(">>> CAP_PROP_FPS 값이 0이거나 240fps 초과라서 무시합니다.")
        else:
            print(">>> CAP_PROP_FPS를 읽기 위해 비디오를 다시 열지 못했습니다.")

    # ------------------------
    # 4. 최후의 수단: 여전히 비정상이면 30fps
    # ------------------------
    if fps <= 0 or np.isnan(fps) or fps > 240.0:
        fps = 30.0
        print(">>> FPS 계산 실패 또는 비정상 값. 30fps로 저장합니다.")

    # 이 시점에서 이론상: duration_sec를 잘 얻었으면 결과 영상 길이 ≒ duration_sec
    if frame_count > 0 and (last_msec > 0):
        expected_out_len = frame_count / fps
        print(f">>> Expected output duration (frames / fps): {expected_out_len:.6f} sec")

    # ------------------------
    # 5. 실제 포즈 추정 + 출력 (2-pass)
    # ------------------------
    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video for inference: {video_path_str}")
        return

    width2 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height2 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width2 > 0:
        width = width2
    if height2 > 0:
        height = height2

    base, ext = osp.splitext(video_path_str)
    if ext == "":
        ext = ".mp4"
    save_video_path = base + "_result" + ext

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_video_path, fourcc, fps, (width, height))

    vit_pose = load_model(model_cfg=model_cfg, ckpt_path=ckpt_path, device=device)

    frame_idx = 0
    total_tic = time()

    print(f">>> Start video inference (2-pass, POS_MSEC-duration matched)")
    print(f">>> Input video : {video_path_str}")
    print(f">>> Output video: {save_video_path}")
    print(f">>> Resolution  : {width} x {height}, FPS (output): {fps:.6f}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        points, prob, elapsed_time = run_pose_on_pil_image(
            vit_pose=vit_pose,
            img=img_pil,
            img_size=img_size,
            device=device,
            verbose=False
        )

        vis_frame = frame.copy()
        for pid, point in enumerate(points):
            vis_frame = draw_points_and_skeleton(
                vis_frame,
                point,
                joints_dict()['coco']['skeleton'],
                person_index=pid,
                points_color_palette='gist_rainbow',
                skeleton_color_palette='jet',
                points_palette_samples=10,
                confidence_threshold=0.4
            )

        out.write(vis_frame)

        if frame_idx % 50 == 0:
            print(f">>> Processed {frame_idx} frames...")

    total_elapsed = time() - total_tic
    print(f">>> Finished video inference. Total frames (second pass): {frame_idx}, "
          f"Total time: {total_elapsed:.2f} sec, "
          f"Avg FPS (processing speed): {frame_idx / total_elapsed:.2f}")

    cap.release()
    out.release()

    if save_result:
        print(f">>> Result video saved to: {save_video_path}")


if __name__ == "__main__":
    # 기본 모델/데이터 설정 import (기존과 동일)
    from configs.ViTPose_base_coco_256x192 import model as model_cfg
    from configs.ViTPose_base_coco_256x192 import data_cfg

    parser = argparse.ArgumentParser()
    # 이미지 여러 장 입력 가능
    parser.add_argument(
        '--image-path',
        nargs='+',
        type=str,
        default=None,
        help='image path(s)'
    )
    # 동영상 경로 한 개 입력
    parser.add_argument(
        '--video-path',
        type=str,
        default=None,
        help='video path'
    )
    # 출력 비디오 FPS를 강제로 지정하고 싶을 때 사용하는 옵션
    parser.add_argument(
        '--output-fps',
        type=float,
        default=None,
        help='output video fps (지정하면 이 값을 그대로 사용, 지정 안 하면 POS_MSEC 기반으로 계산)'
    )

    args = parser.parse_args()

    CUR_DIR = osp.dirname(__file__)

    # 체크포인트 경로 (필요하면 이 부분만 네 환경에 맞게 수정)
    CKPT_PATH = "/home/gyeongtae/ViTPose_pytorch/runs/vitpose-b-multi-coco.pth"

    # data_cfg에서 이미지 크기 가져오기
    img_size = data_cfg['image_size']  # (width, height)

    # device 설정 (cuda 가능하면 cuda, 아니면 cpu)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f">>> Using device: {device}")

    # 이미지/동영상 아무것도 안 넣었으면 안내 메시지 출력
    if args.image_path is None and args.video_path is None:
        print("이미지 또는 비디오 경로를 인자로 전달하세요. 예:")
        print("  이미지: python inference.py --image-path ./examples/img1.jpg")
        print("  동영상: python inference.py --video-path ./examples/video1.mp4")
        raise SystemExit(0)

    # 동영상 처리
    if args.video_path is not None:
        video_path = args.video_path
        print(f">>> Video path: {video_path}")
        inference_video(
            video_path=video_path,
            img_size=img_size,
            model_cfg=model_cfg,
            ckpt_path=CKPT_PATH,
            device=device,
            save_result=True,
            output_fps=args.output_fps
        )

    # 이미지 처리
    if args.image_path is not None:
        # argparse에서 리스트가 아닐 수 있는 경우 방어 코드 (거의 필요 없지만 유지)
        if type(args.image_path) is not list:
            args.image_path = [args.image_path]

        for img_path in args.image_path:
            print(img_path)
            keypoints = inference(
                img_path=img_path,
                img_size=img_size,
                model_cfg=model_cfg,
                ckpt_path=CKPT_PATH,
                device=device,
                save_result=True
            )
