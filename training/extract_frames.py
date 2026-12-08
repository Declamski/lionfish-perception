#NEEDS TO BE TESTED

import cv2
import os
import argparse

def extract_frames(video_path, output_dir, interval):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f'Could not open video: {video_path}')
        return

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % interval == 0:
            filename = f'{video_name}_frame{saved_count:05d}.jpg'
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f'Saved {saved_count} frames from {frame_count} total frames -> {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video', help='Path to input video file')
    parser.add_argument('--output', default='extracted_frames', help='Output directory')
    parser.add_argument('--interval', type=int, default=15, help='Save every Nth frame')
    args = parser.parse_args()

    extract_frames(args.video, args.output, args.interval)