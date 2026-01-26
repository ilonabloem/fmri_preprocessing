from tempfile import TemporaryDirectory, TemporaryFile
from PIL import Image, ImageDraw
import cv2
from pathlib import Path
import numpy as np
from ants import (
    image_read,
    image_write,
    from_numpy
)
from IPython.display import HTML
from base64 import b64encode

def draw_images_niis(
    nii_list: list[Path],
    out_dir: Path,
    overlay: Path = None,
    overlay_alpha: float = 0.8,
    titles: list[str] = None,
):
    """
    Draw images from a list of nifti files.

    Parameters
    ----------
    nii_list : list[Path]
        List of nifti files to draw images from.
    out_dir : Path
        Directory to save the drawn images.

    Returns
    -------
    list[Path]
        List of paths to the drawn images.
    """
    out_dir.mkdir(exist_ok=True, parents=True)
    if titles is None:
        titles = [nii.stem for nii in nii_list]
    # Compute common width from all titles
    titles = [str(t) for t in titles]
    width = max(len(t) for t in titles) if titles else 0
    norm_titles = [t.ljust(width) for t in titles]

    out_pngs = []
    for i,nii in enumerate(nii_list):
        out_png = out_dir / f"{nii.stem}_{str(i).zfill(2)}.png"
        if overlay is not None:
            image_read(str(overlay)).plot(filename=str(out_png),
                                  overlay=image_read(str(nii)),
                                  overlay_alpha=overlay_alpha,
                                  title=titles[i])
        else:
            img = image_read(str(nii))
            # If sum == 0, add a tiny offset
            if img.sum() == 0:
                arr = img.numpy()
                offset = np.abs(arr.min())
                arr = arr + offset
                img = from_numpy(arr, origin=img.origin, spacing=img.spacing, direction=img.direction)
            img.plot(filename=str(out_png), title=norm_titles[i])

        out_pngs.append(out_png)
    return out_pngs


def make_gif(
    image_files,
    loop = 0,
    duration = 600,
    labels = None,
):
    """
    Creates a GIF from a list of image files.

    Parameters
    ----------
    image_files : list[Path]
        A list of paths to the image files to be included in the GIF.
    loop : int, optional
        The number of times the GIF should loop, by default 0. If set to 0, the GIF will loop indefinitely.
    duration : float, optional
        The duration each frame should be displayed in the GIF, in milliseconds, by default 1000.

    Returns
    -------
    Path
        The path to the created GIF file.

    Raises
    ------
    FileNotFoundError
        If any of the image files cannot be found.
    """
    from PIL import Image, ImageDraw
    from pathlib import Path
    from ants import image_read
    import numpy as np

    opd = Path('/tmp/')
    opf = opd / (str(np.random.randint(0,1e6)).zfill(6)+'.gif')

    print(image_files, opf)

    if image_files[0][-7::] == ".nii.gz":
        for f in image_files:
            image_read(f).plot(crop=False, filename=str(opd / Path(f).name.replace('.nii.gz', '.png')))
        image_files = [str(opd / Path(f).name.replace('.nii.gz', '.png')) for f in image_files]
    print(image_files)
    images = [Image.open(f) for f in image_files]
    out_images = []
    if labels is None:
        labels = [str(i).zfill(4) for i in range(len(images))]

    for i, img in enumerate(images):
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), labels[i], fill="white")
        out_images.append(img)

    images[0].save(
        opf, save_all=True, append_images=images[1:], loop=loop, duration=duration
    )
    return opf

def make_mov(
    image_files,
    loop = 1,
    duration = 1,
    labels = None,
    opd : Path = None,
    opf : Path = None
):
    """
    Creates a GIF from a list of image files.

    Parameters
    ----------
    image_files : list[Path]
        A list of paths to the image files to be included in the GIF.
    loop : int, optional
        The number of times the GIF should loop, by default 0. If set to 0, the GIF will loop indefinitely.
    duration : float, optional
        The duration each frame should be displayed in the GIF, in milliseconds, by default 1000.

    Returns
    -------
    Path
        The path to the created GIF file.

    Raises
    ------
    FileNotFoundError
        If any of the image files cannot be found.
    """
    from PIL import Image, ImageDraw
    from pathlib import Path
    from ants import image_read
    import numpy as np
    from pyffmpeg import FFmpeg

    if opd is None:
        opd = Path('/tmp/')
    opd.mkdir(exist_ok=True, parents=True)
    opfs = [opd / (str(i).zfill(4)+'.png') for i in range(len(image_files))]
    if opf is None:
        opf = opd / (str(np.random.randint(0,1e9)).zfill(9)+'.mp4')

    if image_files[0][-7::] == ".nii.gz":
        for f in image_files:
            image_read(f).plot(crop=False, filename=str(opd / Path(f).name.replace('.nii.gz', '.png')))
        image_files = [str(opd / Path(f).name.replace('.nii.gz', '.png')) for f in image_files]
    images = [Image.open(f) for f in image_files]
    out_images = []
    if labels is None:
        labels = [str(i).zfill(4) for i in range(len(images))]

    for i, img in enumerate(images):
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), labels[i], fill="white")
        img.save(opfs[i])
        out_images.append(img)

    mp4_from_pngs(opfs, opf, fps=1/duration, loop=loop)

    # FFmpeg.input(opd / '%04d.png',
    #              pattern_type='glob',
    #              framerate=len(image_files)/duration,
    #              loop=loop,
    #              vcodec="h264",
    #              crf=0).output(opf).run()

    return opf


def mp4_from_pngs(image_pngs,
                  output_mp4,
                  fps=6,
                  loop=1):
    """
    Create a mp4 movie from a list of png files using opencv.

    Parameters
    ----------
    image_pngs : list[Path]
        List of paths to the png files to include in the movie.
    output_mp4 : Path
        Path to the output mp4 file.
    fps : int, optional
        Frames per second, by default 6.
    loop : int, optional
        Number of times the movie should loop, by default 1.
    """
    sizes = [cv2.imread(str(p)).shape[:2] for p in image_pngs]
    h_max = max(h for h, w in sizes)
    w_max = max(w for h, w in sizes)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(str(output_mp4), fourcc, fps, (w_max, h_max))
    for png in image_pngs:
        img = cv2.imread(str(png))
        # pad image to largest im size 
        img_padded = pad_to_size(img, w_max, h_max)
        video.write(img_padded)
    video.release()

def pad_to_size(img, target_w, target_h):
    h, w = img.shape[:2]
    top = (target_h - h) // 2
    bottom = target_h - h - top
    left = (target_w - w) // 2
    right = target_w - w - left
    return cv2.copyMakeBorder(
        img, top, bottom, left, right,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255),  # white padding
    )

def play_video(filename):
    html = ''
    video = open(filename,'rb').read()
    src = 'data:video/mp4;base64,' + b64encode(video).decode()
    html += '<video width=1000 controls autoplay loop><source src="%s" type="video/mp4"></video>' % src
    return HTML(html)

