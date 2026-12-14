from pathlib import Path
import cv2
import math
from PIL import Image, ImageDraw
ROOT=Path("D:/CodexProjects/board-misuse")
OUT=Path(__file__).resolve().parent

def file_for(video):
    return next((ROOT/"待导入视频").glob(f"*{video}*.mp4"))

def get(video, frames):
    cap=cv2.VideoCapture(str(file_for(video)))
    result={}
    for f in frames:
        assert cap.set(cv2.CAP_PROP_POS_FRAMES,f)
        ok,img=cap.read()
        assert ok
        result[f]=img
    cap.release()
    return result

def grid(video, frames, filename, coord=False, cols=3, w=400,h=225):
    imgs=get(video,frames)
    a=Image.new("RGB",(cols*w,math.ceil(len(frames)/cols)*(h+27)),(27,30,37))
    d=ImageDraw.Draw(a)
    for i,(f,bgr) in enumerate(imgs.items()):
        iw,ih=bgr.shape[1],bgr.shape[0]
        im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        im.thumbnail((w,h))
        off=(i%cols*w+(w-im.width)//2,i//cols*(h+27))
        a.paste(im,off)
        d.text((i%cols*w+4,off[1]+h+3),f"{video} F{f} ({iw}x{ih})",fill="white")
        if coord:
            for x in range(0,iw,100):
                v=off[0]+x*im.width/iw
                d.line((v,off[1],v,off[1]+im.height),fill="#ffd23e",width=1)
                d.text((v+2,off[1]+8),str(x),fill="#ffd23e")
            for y in range(0,ih,100):
                v=off[1]+y*im.height/ih
                d.line((off[0],v,off[0]+im.width,v),fill="#ffd23e",width=1)
                d.text((off[0]+3,v+3),str(y),fill="#ffd23e")
    a.save(OUT/filename,quality=94)

if __name__=="__main__":
    grid("BV1Vc411b7ov",[13843,13852,13860,13916,13928,13939,15699,15720,15744,27710,27724,27732],"scout_vc.jpg")
    grid("BV1Zq4y1j7mm",[712,715,718,721,725,728,749,755,759,1065,1074,1084,3419,3426,3429],"scout_zq.jpg")
    grid("BV1Mg411U7SV",[200,350,500,690,860,1040,1220,1440,1660,1840,2000,2160,2340,2520,2700,2880,3050,3200,3400,3560,3700,3900,4060,4200],"scout_mg.jpg",cols=4,w=310,h=174)

