from pathlib import Path
import argparse
import cv2
import numpy as np
import panorama as hw

HERE = Path(__file__).parent
DATA = HERE / 'data'
OUT = HERE / 'out'


def cylindrical_warp(image, focal):
    height, width = image.shape[:2]
    y, x = np.indices((height, width), np.float32)
    center_x, center_y = (width - 1) / 2, (height - 1) / 2
    theta = (x - center_x) / focal
    map_x = focal * np.tan(theta) + center_x
    map_y = (y - center_y) / np.cos(theta) + center_y
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def make_panorama():
    files = sorted(DATA.glob('photo_*.jpg'))[:4]
    images = [cv2.resize(hw.read_image(str(p)), None, fx=0.5, fy=0.5) for p in files]
    images = [cylindrical_warp(im, focal=390) for im in images]
    pano, stats = hw.stitch(images, seed=0)
    hw.write_image(OUT / 'my_panorama.png', pano)
    print('Панорама комнаты:',pano.shape, stats)


def make_parallax():
    files = sorted(DATA.glob('photo_*.jpg'))[4:7]
    images = [cv2.resize(hw.read_image(str(p)), None, fx=0.5, fy=0.5) for p in files]
    pano, stats = hw.stitch(images, seed=0)
    hw.write_image(OUT / 'my_parallax.png', pano)
    print('Параллакс:', pano.shape, stats)


def make_ar(small=False):
    ref = hw.read_image(str(DATA / 'reference.png'))
    tex = hw.read_image(str(DATA / 'texture.png'))
    video_path = DATA / 'IMG_5924.mp4'
    if small:
        input_path = OUT / 'input_small.mp4'
        OUT.mkdir(exist_ok=True)
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter(str(input_path), cv2.VideoWriter_fourcc(*'mp4v'),fps,(360,640))
        if not cap.isOpened() or not writer.isOpened():
            raise ValueError('Не удалось создать видео')
        while True:
            ok, frame=cap.read()
            if not ok: break
            writer.write(cv2.resize(frame,(360,640)))
        writer.release();cap.release()
        video_path = input_path
        ref=cv2.resize(ref,(300,490))
        tex=cv2.resize(tex,(300,490))
    result=hw.ar_video(ref, tex, str(video_path), str(OUT / 'my_ar.mp4'), alpha=0.4)
    print('AR:',result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['panorama','parallax','ar','ar-small'])
    args = parser.parse_args()
    {'panorama':make_panorama,'parallax':make_parallax,
     'ar':lambda:make_ar(small=False),'ar-small':lambda:make_ar(small=True)}[args.task]()
